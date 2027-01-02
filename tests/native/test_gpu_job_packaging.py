"""CPU-only synthetic evidence tests; these do not qualify CUDA numerics."""
import base64
import copy
import lzma
import hashlib
import importlib.util
import io
import json
import os
import shutil
import shlex
from pathlib import Path
import subprocess
import struct
import sys
import tarfile
import tempfile
import time
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
TEMP = ROOT / 'build/local-tmp'
TEMP.mkdir(parents=True, exist_ok=True)
os.environ['TMPDIR'] = str(TEMP)
tempfile.tempdir = str(TEMP)


def load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'scripts' / (name + '.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


pack = load('pack_gemv_gpu_job')
runner = load('run_gemv_gpu_job')


def synthetic_numeric():
    """Explicitly synthetic data for verifier sensitivity, never GPU evidence."""
    rows = [dict(name='native_rejections_no_output_mutation', passed=True,
                 actual_status=[4,7,9,6,12], expected_status=[4,7,9,6,12], output_unchanged=True),
            dict(name='two_graphs_disjoint_writable_storage', passed=True, replays_per_graph=16),
            dict(name='quant_zero_tails_small_normal', passed=True, guards_ok=True,
                 actual=[0]*896, reference=[0]*896, scale_actual=[1.]*27, scale_reference=[1.]*27)]
    for name in sorted(runner.EXPECTED_CASES - {r['name'] for r in rows}):
        if name.startswith('eager_'):
            index = int(name.split('_')[-1])
            shape, seed, epoch = runner.EAGER[index], index+1, 0
            counters = runner.EAGER_COUNTERS[index]
        else:
            fp8 = int(name.startswith('graph_fp8_'))
            shape, seed = (3,48,2080 if fp8 else 3136,1,fp8,1-fp8,0,3), 202 if fp8 else 101
            epoch = int(name.split('_')[-1]) + (3 if fp8 else 0)
            counters = 1 if fp8 else 2
        m,n,k,g,fp8,fold,swiglu,split = shape
        row = dict(zip(('m','n','k','groups','input_fp8','folded','swiglu','split_k'),shape))
        row.update(name=name, passed=True, seed=seed, epoch=epoch, mismatches=0, nonfinite=0,
                   max_abs=0., max_rel=0., guards_ok=True, padding_ok=True,
                   counters=[0]*counters,
                   output_bf16_bits=[0x3f80]*(m*g*(n//2 if swiglu else n)),
                   actual=[1.]*(m*g*(n//2 if swiglu else n)),
                   reference=[1.]*(m*g*(n//2 if swiglu else n)))
        if fp8:
            row.update(quant_exact=True, quant_actual=[0]*(m*g*k+(m-1)*8),
                       quant_reference=[0]*(m*g*k+(m-1)*8),
                       scale_actual=[1.]*(m*g*k//32), scale_reference=[1.]*(m*g*k//32))
        rows.append(row)
    cleanup = []
    owners = ['rejections', 'quant_edges'] + ['eager_'+str(i) for i in range(10)] + ['graph_bf16','graph_fp8']
    for owner in owners:
        quant = owner == 'quant_edges'
        graph = owner.startswith('graph_')
        active = ({0,1,2} if quant else {0,1,2,3} if owner == 'eager_0'
                  else set(range(8)) if owner in ('eager_7','eager_8','eager_9','graph_fp8')
                  else set(range(6)))
        steps = [('stream_drain',0,True), ('graph_exec_destroy',0,graph),
                 ('graph_destroy',0,graph)]
        steps += [('buffer_free',i,i in active) for i in range(3 if quant else 8)]
        steps += [('stream_destroy',0,not quant)]
        cleanup.append(dict(owner=owner, passed=True, drained=True, blocked_prior_error=False,
                            events=[dict(step=s,index=i,status=0,performed=p) for s,i,p in steps]))
    return dict(schema=1, kind='native_cuda_numerical', complete=True, passed=True,
                cleanup_complete=True, cleanup_incomplete=False, cleanup_owners=14,
                cleanup=cleanup, graph_cleanup_qualified=False,
                fatal='', atol=.015, rtol=.015, cases=rows,
                device=dict(uuid='a'*32, major=12, minor=0, runtime=12080, driver=12080))


class PackagingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=TEMP)
        self.root = Path(self.temp.name)
        self.source = self.root / 'fixture'
        for name in pack.FILES:
            path = self.source / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text('CPU packaging fixture\n')
        (self.source / 'scripts/run_gemv_gpu_job.py').write_bytes(
            (ROOT / 'scripts/run_gemv_gpu_job.py').read_bytes())
        self.output = self.root / 'package'
        pack.package(self.source, self.output)
        self.manifest = json.loads((self.output / 'manifest.json').read_text())
        self.archive = (self.output / 'source.tar.xz').read_bytes()

    def tearDown(self):
        self.temp.cleanup()

    def decode(self, archive=None, manifest=None, extract=True):
        archive = self.archive if archive is None else archive
        manifest = copy.deepcopy(self.manifest if manifest is None else manifest)
        script = self.root / 'decode.sh'
        script.write_text(pack.render_script(manifest, base64.b85encode(archive).decode()))
        args = ['bash', str(script), '--output', str(self.root / 'result')]
        if extract:
            args.append('--extract-only')
        result = subprocess.run(args, capture_output=True, text=True, timeout=10,
                                env={**os.environ, 'TMPDIR': str(self.root)})
        return result

    def extract_checked(self):
        result = self.decode()
        self.assertEqual(result.returncode, 0, result.stderr)
        extracted = Path(result.stdout.strip())
        self.assertTrue(extracted.is_absolute() and extracted.is_relative_to(self.root))
        return extracted

    def changed_archive(self, change):
        stream = io.BytesIO()
        with tarfile.open(fileobj=stream, mode='w', format=tarfile.USTAR_FORMAT) as tar:
            for index, name in enumerate(pack.FILES):
                content = (self.source / name).read_bytes()
                entry = tarfile.TarInfo(name)
                entry.size = len(content)
                if index == 0:
                    change(entry)
                tar.addfile(entry, io.BytesIO(content) if entry.isreg() else None)
                if change.__name__ == 'duplicate' and index == 0:
                    tar.addfile(entry, io.BytesIO(content))
        archive = lzma.compress(stream.getvalue())
        manifest = copy.deepcopy(self.manifest)
        manifest.update(archive_bytes=len(archive), archive_sha256=hashlib.sha256(archive).hexdigest())
        return archive, manifest

    def test_deterministic_and_extract(self):
        second = self.root / 'second'
        pack.package(self.source, second)
        for name in ('source.tar.xz','manifest.json','member_job.sh'):
            self.assertEqual((second/name).read_bytes(), (self.output/name).read_bytes())
        result = self.decode()
        self.assertEqual(result.returncode, 0, result.stderr)
        extracted = Path(result.stdout.strip())
        for name in pack.FILES:
            self.assertEqual((extracted/name).read_bytes(), (self.source/name).read_bytes())
        self.assertLessEqual((self.output/'member_job.sh').stat().st_size, pack.SCRIPT_LIMIT)
        self.assertEqual(set(pack.FILES), runner.SOURCE_FILES)

    def test_archive_and_file_hash_defenses(self):
        self.assertNotEqual(self.decode(self.archive+b'x').returncode, 0)
        manifest = copy.deepcopy(self.manifest)
        manifest['files'][pack.FILES[0]]['sha256'] = '0'*64
        self.assertNotEqual(self.decode(manifest=manifest).returncode, 0)

    def test_paths_links_duplicates(self):
        def duplicate(entry):
            pass
        mutations = [lambda e: setattr(e, 'name', '../escape'),
                     lambda e: setattr(e, 'name', '/absolute'),
                     lambda e: setattr(e, 'name', 'unknown'),
                     lambda e: setattr(e, 'name', './CMakeLists.txt'),
                     lambda e: setattr(e, 'type', tarfile.SYMTYPE),
                     lambda e: setattr(e, 'type', tarfile.LNKTYPE), duplicate]
        for mutation in mutations:
            with self.subTest(mutation=mutation):
                archive, manifest = self.changed_archive(mutation)
                self.assertNotEqual(self.decode(archive, manifest).returncode, 0)

    def test_oversized_expansion_and_file(self):
        archive = lzma.compress(b'0'*(pack.ARCHIVE_LIMIT+1))
        manifest = copy.deepcopy(self.manifest)
        manifest.update(archive_bytes=len(archive), archive_sha256=hashlib.sha256(archive).hexdigest())
        self.assertNotEqual(self.decode(archive, manifest).returncode, 0)
        (self.source/pack.FILES[0]).write_bytes(b'x'*(pack.FILE_LIMIT+1))
        with self.assertRaises(ValueError):
            pack.package(self.source, self.root/'oversized')

    def test_entry_size_and_missing_whitelist(self):
        (self.source/pack.FILES[0]).write_bytes(b'x'*(pack.FILE_LIMIT+1))
        archive, manifest = self.changed_archive(lambda entry: None)
        manifest['files'][pack.FILES[0]] = {
            'bytes': pack.FILE_LIMIT+1,
            'sha256': hashlib.sha256((self.source/pack.FILES[0]).read_bytes()).hexdigest()}
        self.assertNotEqual(self.decode(archive, manifest).returncode, 0)
        manifest = copy.deepcopy(self.manifest)
        manifest['files'].pop(pack.FILES[0])
        self.assertNotEqual(self.decode(manifest=manifest).returncode, 0)

    def test_source_symlink_rejected(self):
        path = self.source/pack.FILES[0]
        path.unlink()
        path.symlink_to(self.source/pack.FILES[1])
        with self.assertRaises(ValueError):
            pack.package(self.source, self.root/'links')

    def test_decoder_failure_result(self):
        result = self.decode(self.archive+b'bad', extract=False)
        # Outer container mode exits 0 only after writing non-PASS result.json for platform archiving.
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads((self.root/'result/result.json').read_text())
        self.assertFalse(report['passed'])
        self.assertFalse(report['evidence_complete'])
        self.assertFalse(report['collection_complete'])
        self.assertTrue(report['terminal'])
        self.assertEqual(report['failure_exit_code'], 1)
        self.assertEqual(report['failure_category'], 'source_rejected')
        self.assertIn('SHA256', report['failure_reason'])
        self.assertTrue(report['diagnostic']['exception_message_omitted'])

    def test_mount_blocker(self):
        (self.source/pack.FILES[0]).write_bytes(os.urandom(30000))
        summary = pack.package(self.source, self.root/'mount')
        self.assertEqual(summary['source_delivery'], 'approved_source_mount_required')
        self.assertLessEqual(summary['script_bytes'], pack.SCRIPT_LIMIT)
        self.assertGreater(summary['embedded_script_bytes'], pack.SCRIPT_LIMIT)
        result = subprocess.run(['bash',str(self.root/'mount/member_job.sh'), '--extract-only',
            '--source-archive',str(self.root/'mount/source.tar.xz')], capture_output=True,
            text=True, timeout=10, env={**os.environ,'TMPDIR':str(self.root)})
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual((Path(result.stdout.strip())/pack.FILES[0]).read_bytes(),
                         (self.source/pack.FILES[0]).read_bytes())

    def test_runner_local_process_pipeline_and_failure_retention(self):
        # Local fake CMake and executable are CPU test fixtures, not production fallbacks.
        extracted = self.extract_checked()
        binpath = self.root/'bin'
        binpath.mkdir()
        cmake = binpath/'cmake'
        executable = ('#!'+sys.executable+'\nimport os, pathlib, sys\n'
            'pathlib.Path(sys.argv[2]).write_bytes(pathlib.Path(os.environ["SYNTHETIC_JSON"]).read_bytes())\n'
            'print("CPU TEST synthetic native output")\n'
            'sys.exit(int(os.environ.get("TEST_EXIT","0")))\n')
        cmake.write_text('#!'+sys.executable+'\nimport os, pathlib, sys\n'
            'print("CPU TEST fixture CMake", flush=True)\n'
            'if "--build" in sys.argv:\n'
            ' p=pathlib.Path(sys.argv[sys.argv.index("--build")+1])/"test_gemv_cuda"\n'
            ' p.write_text('+repr(executable)+')\n'
            ' p.chmod(0o700)\n')
        cmake.chmod(0o700)
        synthetic = self.root/'synthetic.json'
        failed_cleanup = synthetic_numeric()
        failed_cleanup['cleanup'][-1]['events'][-1]['status'] = 17
        failed_cleanup['cleanup'][-1]['passed'] = False
        for label, code, raw in [('success', 0, json.dumps(synthetic_numeric())),
                                  ('cleanup_nonzero', 1, json.dumps(failed_cleanup)),
                                  ('cleanup_hidden', 0, json.dumps(failed_cleanup)),
                                  ('nonzero', 7, json.dumps(synthetic_numeric())),
                                  ('invalid', 0, '{"actual":[NaN]}'),
                                  ('overflow', 0, '{"actual":[1e999]}')]:
            synthetic.write_text(raw)
            output = self.root/('run'+label)
            # Explicit CPU-only override: fixture remains unbound, never fake Git history.
            with mock.patch.object(runner, 'validate_source_binding', return_value=True), \
                    mock.patch.dict(os.environ, {
                        'PATH':str(binpath)+os.pathsep+os.environ['PATH'],
                        'SYNTHETIC_JSON':str(synthetic), 'TEST_EXIT':str(code)}):
                status = runner.main(['--source',str(extracted),'--output',str(output)])
            self.assertEqual(status, int(label != 'success'))
            report = json.loads((output/'result.json').read_text())
            self.assertEqual(report['passed'], label == 'success')
            self.assertEqual(report['commands'][-1]['exit_code'], code)
            if label in ('invalid','overflow'):
                self.assertEqual(report['numeric_raw'], raw)
                self.assertIsNotNone(report['failure_reason'])
            else:
                self.assertEqual(report['numeric']['kind'], 'native_cuda_numerical')
                if label.startswith('cleanup_'):
                    self.assertEqual(report['numeric']['cleanup'][-1]['events'][-1]['status'], 17)
            self.assertIn('CPU TEST', report['commands'][-1]['raw_log'])
            self.assertLessEqual((output/'result.json').stat().st_size, runner.OUTPUT_LIMIT)
            self.assertIn('-DBUILD_TESTING=OFF', report['commands'][0]['argv'])
            self.assertIn('test_gemv_cuda', report['commands'][1]['argv'])
            self.assertEqual([p.name for p in output.iterdir()], ['result.json'])
            build_path = Path(report['commands'][1]['argv'][2])
            self.assertEqual(build_path.parent, TEMP)
            self.assertFalse(build_path.exists())
            self.assertFalse(report['graph_cleanup_qualified'])

    def test_unbound_fixture_cannot_execute(self):
        self.assertIsNone(self.manifest['commit'])
        self.assertFalse(self.manifest['source_matches_commit'])
        self.assertFalse(self.manifest['submission_ready'])
        result = self.decode(extract=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads((self.root/'result/result.json').read_text())
        self.assertFalse(report['passed'])
        self.assertTrue(report['terminal'])
        self.assertEqual(report['failure_exit_code'], 1)
        self.assertEqual(report['failure_category'], 'source_rejected')
        self.assertIn('not commit-bound', report['failure_reason'])
        self.assertEqual(report['commands'], [])

    def test_actual_git_provenance_is_not_claimed_for_dirty_bytes(self):
        files = {name: dict(bytes=(ROOT/name).stat().st_size,
                           sha256=hashlib.sha256((ROOT/name).read_bytes()).hexdigest())
                 for name in pack.FILES}
        binding = pack.provenance(ROOT, files)
        actual = subprocess.run(['git','-C',str(ROOT),'rev-parse','HEAD'],
                                capture_output=True, text=True, check=True).stdout.strip()
        self.assertEqual(binding['commit'], actual)
        # A deliberately different digest cannot be claimed to match HEAD.
        files[pack.FILES[0]]['sha256'] = '0'*64
        binding = pack.provenance(ROOT, files)
        self.assertFalse(binding['source_matches_commit'])
        self.assertFalse(binding['submission_ready'])
        self.assertIn(pack.FILES[0], binding['source_commit_mismatches'])
        for name, metadata in self.manifest['files'].items():
            self.assertEqual(metadata['repository_path'], name)

    def test_cleanup_exception_overrides_success_and_retains_evidence(self):
        extracted = self.extract_checked()
        real_temporary = tempfile.TemporaryDirectory
        class FailingCleanup:
            def __init__(self, *args, **kwargs):
                self.inner = real_temporary(*args, **kwargs)
            def __enter__(self):
                return self.inner.__enter__()
            def __exit__(self, *args):
                self.inner.__exit__(*args)
                raise OSError('CPU injected cleanup failure')
        def command(argv, timeout, cwd):
            if '--output' in argv:
                Path(argv[-1]).write_text(json.dumps(synthetic_numeric()))
            return dict(argv=argv, exit_code=0, evidence_complete=True,
                        raw_log='CPU synthetic retained log')
        output = self.root/'cleanup-result'
        with mock.patch.object(runner, 'validate_source_binding', return_value=True), \
                mock.patch.object(runner, 'run_command', side_effect=command), \
                mock.patch.object(runner.tempfile, 'TemporaryDirectory', FailingCleanup):
            status = runner.main(['--source',str(extracted),'--output',str(output)])
        report = json.loads((output/'result.json').read_text())
        self.assertEqual(status, 1)
        self.assertFalse(report['passed'])
        self.assertFalse(report['evidence_complete'])
        self.assertIn('cleanup failure', report['failure_reason'])
        self.assertEqual(len(report['numeric']['cases']), 45)
        self.assertIn('retained log', report['commands'][-1]['raw_log'])
        self.assertEqual([p.name for p in output.iterdir()], ['result.json'])

    def test_runner_rejects_output_as_tmpdir(self):
        extracted = self.extract_checked()
        output = self.root/'output-is-temp'
        output.mkdir()
        with mock.patch.object(runner, 'validate_source_binding', return_value=True), \
                mock.patch.dict(os.environ, {'TMPDIR':str(output)}):
            self.assertEqual(runner.main(['--source',str(extracted),'--output',str(output)]), 1)
        report = json.loads((output/'result.json').read_text())
        self.assertIn('outside result output', report['failure_reason'])
        self.assertEqual(report['commands'], [])
        self.assertEqual([p.name for p in output.iterdir()], ['result.json'])

    def test_runner_launch_failure_final_gate(self):
        extracted = self.extract_checked()
        output = self.root/'launch-failure'
        with mock.patch.object(runner, 'validate_source_binding', return_value=True), \
                mock.patch.object(runner.subprocess, 'Popen', side_effect=OSError('CPU launch failed')):
            self.assertEqual(runner.main(['--source',str(extracted),'--output',str(output)]), 1)
        report = json.loads((output/'result.json').read_text())
        self.assertFalse(report['passed'])
        self.assertFalse(report['evidence_complete'])
        self.assertEqual(report['commands'][0]['error'], 'subprocess launch failed')
        self.assertEqual(report['commands'][0]['diagnostic']['phase'], 'subprocess_launch')
        self.assertEqual(report['commands'][0]['diagnostic']['exception_type'], 'OSError')
        self.assertNotIn('CPU launch failed', json.dumps(report))
        self.assertEqual([p.name for p in output.iterdir()], ['result.json'])

    def test_missing_python_or_lzma_produces_bounded_failure_artifact(self):
        tools = self.root/'prerequisite-tools'
        tools.mkdir()
        for name in ('mktemp','mkdir','mv','rm'):
            (tools/name).symlink_to(shutil.which(name))
        bash = shutil.which('bash')
        for missing, expected in [('python3',127), ('_lzma',1)]:
            if missing == '_lzma':
                stub = tools/'python3'
                stub.write_text('#!/bin/sh\nexec '+shlex.quote(sys.executable)+
                    ' -c '+shlex.quote('import sys; sys.modules["_lzma"]=None; sys.argv.pop(1) if sys.argv[1:2]==["-"] else None; exec(sys.stdin.read())')+
                    ' "$@"\n')
                stub.chmod(0o700)
            output = self.root/('missing-'+missing)
            result = subprocess.run([bash,str(self.output/'member_job.sh'), '--output',str(output)],
                capture_output=True, env={**os.environ,'PATH':str(tools),'TMPDIR':str(self.root)}, timeout=10)
            # Container mode exits 0 only because failure result.json was written; original nonzero code is preserved.
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads((output/'result.json').read_text())
            self.assertFalse(report['passed'])
            self.assertFalse(report['evidence_complete'])
            self.assertFalse(report['collection_complete'])
            self.assertTrue(report['terminal'])
            self.assertEqual(report['failure_exit_code'], expected)
            self.assertEqual(report['failure_category'], 'collection_error')
            self.assertTrue(report['diagnostic']['exception_message_omitted'])
            self.assertEqual([p.name for p in output.iterdir()], ['result.json'])
            self.assertLess((output/'result.json').stat().st_size, 1024)
            extract_only = subprocess.run([bash,str(self.output/'member_job.sh'), '--extract-only'],
                capture_output=True, env={**os.environ,'PATH':str(tools),'TMPDIR':str(self.root)}, timeout=10)
            self.assertEqual(extract_only.returncode, expected)
        self.assertIsNone(self.manifest['final_request_fits'])
        self.assertEqual(self.manifest['request_limit_bytes'], 49152)
        self.assertEqual(self.manifest['script_limit_bytes'], 32768)

    def test_unwritable_output_returns_nonzero_in_container_mode(self):
        blocked = self.root/'not-a-directory'
        blocked.write_text('blocks mkdir and result.json creation')
        result = subprocess.run(['bash',str(self.output/'member_job.sh'), '--output',str(blocked)],
            capture_output=True, text=True, env={**os.environ,'TMPDIR':str(self.root)}, timeout=10)
        self.assertNotEqual(result.returncode, 0)

    def test_shell_cleanup_failure_is_reported(self):
        binpath = self.root/'cleanup-bin'
        binpath.mkdir()
        rm = binpath/'rm'
        rm.write_text('#!/bin/sh\nexit 7\n')
        rm.chmod(0o700)
        with mock.patch.dict(os.environ, {'PATH':str(binpath)+os.pathsep+os.environ['PATH']}):
            result = self.decode(extract=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads((self.root/'result/result.json').read_text())
        self.assertTrue(report['scratch_cleanup_failed'])
        self.assertEqual(report['scratch_cleanup_exit_code'], 7)
        self.assertEqual(report['failure_exit_code'], 1)
        self.assertFalse(report['passed'])
        self.assertFalse(report['evidence_complete'])
        self.assertTrue(report['terminal'])

    def test_runner_expired_deadline_and_source_tamper(self):
        extracted = self.extract_checked()
        for tamper in (False, True):
            if tamper:
                (extracted/pack.FILES[0]).write_text('tampered')
            output = self.root/str(tamper)
            code = runner.main(['--source',str(extracted),'--output',str(output),'--deadline','0'])
            self.assertEqual(code, 1)
            result = json.loads((output/'result.json').read_text())
            self.assertFalse(result['passed'])
            self.assertEqual(result['commands'], [])
            self.assertIsNotNone(result['failure_reason'])

    def test_ds4f_8g_recipe_embedded_size_builtin_parity_and_tamper_defenses(self):
        out = self.root / 'ds4f-8g-pkg'
        summary = pack.package(ROOT, out, recipe='ds4f-8g')
        manifest = json.loads((out / 'manifest.json').read_text())
        self.assertEqual(manifest['pool'], 'bench-8')
        self.assertEqual(manifest['candidate_ref'], 'ds4f-8g')
        self.assertEqual(manifest['recipe_ref'], 'ds4f-8g-f6513a567b24')
        self.assertEqual(manifest['requested_gpu_count'], 8)
        self.assertEqual(manifest['requested_allocation_seconds'], 600)
        self.assertEqual(manifest['job_budget_seconds'], 540)
        self.assertEqual(manifest['image_sha256'], '12b5a20685f1c7700f38ba7c21c6e214de8cb492168c41d359a1dc1b04c1310a')
        self.assertEqual(manifest['builtin_ops_commit'], '1a56e14811ca3656390314347c51dc42ef77fb82')
        self.assertEqual(manifest['source_delivery'], 'embedded_with_verified_builtin_kernels')
        self.assertLessEqual(summary['script_bytes'], pack.SCRIPT_LIMIT)
        script_text = (out / 'member_job.sh').read_text()
        request_v1 = {
            'schema': 'team.request.v1', 'pool': 'bench-8', 'candidate_ref': 'ds4f-8g',
            'recipe_ref': 'ds4f-8g-f6513a567b24', 'commit': manifest['commit'],
            'script': script_text, 'script_sha256': manifest['script_sha256'],
        }
        self.assertLessEqual(len(json.dumps(request_v1, ensure_ascii=True).encode('utf-8')), 45000)
        self.assertEqual(set(manifest['builtin_files']), set(pack.BUILTIN_KERNEL_FILES))
        self.assertEqual(len(manifest['archive_files']), 11)
        self.assertEqual(set(manifest['files']), set(pack.FILES))

        builtin_root = self.root / 'builtin-ops'
        for rel in pack.BUILTIN_KERNEL_FILES:
            dst = builtin_root / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes((ROOT / rel).read_bytes())
        env = {**os.environ, 'TMPDIR': str(self.root)}
        res = subprocess.run(['bash', str(out / 'member_job.sh'), '--extract-only',
                              '--builtin-ops-root', str(builtin_root)],
                             capture_output=True, text=True, env=env, timeout=15)
        self.assertEqual(res.returncode, 0, res.stderr)
        extracted = Path(res.stdout.strip())
        self.assertTrue(extracted.is_absolute() and extracted.is_relative_to(self.root))
        for name in pack.FILES:
            self.assertEqual((extracted / name).read_bytes(), (ROOT / name).read_bytes())

        # Negative 1: missing builtin root
        miss_out = self.root / 'ds4f-miss-out'
        r_miss_e = subprocess.run(['bash', str(out / 'member_job.sh'), '--extract-only',
                                   '--builtin-ops-root', str(self.root / 'no-such-root')],
                                  capture_output=True, text=True, env=env, timeout=15)
        self.assertEqual(r_miss_e.returncode, 1)
        r_miss_c = subprocess.run(['bash', str(out / 'member_job.sh'), '--output', str(miss_out),
                                   '--builtin-ops-root', str(self.root / 'no-such-root')],
                                  capture_output=True, text=True, env=env, timeout=15)
        self.assertEqual(r_miss_c.returncode, 0, r_miss_c.stderr)
        rep = json.loads((miss_out / 'result.json').read_text())
        self.assertFalse(rep['passed'])
        self.assertEqual(rep['failure_category'], 'source_rejected')
        self.assertEqual(rep['failure_exit_code'], 1)

        # Negative 2: tampered builtin kernel byte
        tamper_root = self.root / 'builtin-tamper'
        for rel in pack.BUILTIN_KERNEL_FILES:
            dst = tamper_root / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            data = bytearray((ROOT / rel).read_bytes())
            if rel.endswith('.cu'):
                data[0] ^= 1
            dst.write_bytes(data)
        t_out = self.root / 'ds4f-tamper-out'
        r_tamper_e = subprocess.run(['bash', str(out / 'member_job.sh'), '--extract-only',
                                     '--builtin-ops-root', str(tamper_root)],
                                    capture_output=True, text=True, env=env, timeout=15)
        self.assertEqual(r_tamper_e.returncode, 1)
        self.assertIn('SHA256', r_tamper_e.stderr)
        r_tamper_c = subprocess.run(['bash', str(out / 'member_job.sh'), '--output', str(t_out),
                                     '--builtin-ops-root', str(tamper_root)],
                                    capture_output=True, text=True, env=env, timeout=15)
        self.assertEqual(r_tamper_c.returncode, 0, r_tamper_c.stderr)
        rep = json.loads((t_out / 'result.json').read_text())
        self.assertFalse(rep['passed'])
        self.assertEqual(rep['failure_category'], 'source_rejected')

        # Negative 3: symlinked builtin file rejected
        sym_root = self.root / 'builtin-sym'
        for rel in pack.BUILTIN_KERNEL_FILES:
            dst = sym_root / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            if rel.endswith('.h'):
                dst.symlink_to(ROOT / rel)
            else:
                dst.write_bytes((ROOT / rel).read_bytes())
        r_sym = subprocess.run(['bash', str(out / 'member_job.sh'), '--extract-only',
                                '--builtin-ops-root', str(sym_root)],
                               capture_output=True, text=True, env=env, timeout=15)
        self.assertEqual(r_sym.returncode, 1)

    def test_runner_passes_expected_gpus_and_validates_8gpu_snapshots(self):
        extracted = self.extract_checked()
        man = json.loads((extracted / 'manifest.json').read_text())
        man['requested_gpu_count'] = 8
        man['job_budget_seconds'] = 540
        (extracted / 'manifest.json').write_text(json.dumps(man))
        devs = [dict(index=i, name='NVIDIA RTX PRO 6000', uuid=f'{i:032x}', major=12, minor=0,
                     runtime=12080, driver=12080, mem_free_bytes=90*1024**3, mem_total_bytes=96*1024**3)
                for i in range(8)]
        good = synthetic_numeric()
        good.update(expected_gpus=8, visible_gpus=8, devices_before=devs, devices_after=devs)
        self.assertTrue(runner.validate_numeric(good, expected_gpus=8))
        bad_cnt = copy.deepcopy(good); bad_cnt['visible_gpus'] = 7
        self.assertFalse(runner.validate_numeric(bad_cnt, expected_gpus=8))
        bad_cc = copy.deepcopy(good); bad_cc['devices_after'][3]['major'] = 9
        self.assertFalse(runner.validate_numeric(bad_cc, expected_gpus=8))

        seen_argv = []
        def fake_cmd(argv, timeout, cwd):
            seen_argv.append(list(argv))
            if '--output' in argv:
                Path(argv[argv.index('--output') + 1]).write_text(json.dumps(good))
            return dict(argv=list(argv), exit_code=0, timed_out=False, evidence_complete=True, raw_log='ok', truncated=False)
        out = self.root / 'run-8gpu'
        with mock.patch.object(runner, 'validate_source_binding', return_value=True), \
                mock.patch.object(runner, 'run_command', side_effect=fake_cmd):
            st = runner.main(['--source', str(extracted), '--output', str(out)])
        self.assertEqual(st, 0)
        self.assertIn('--expected-gpus', seen_argv[-1])
        self.assertEqual(seen_argv[-1][seen_argv[-1].index('--expected-gpus') + 1], '8')
        report = json.loads((out / 'result.json').read_text())
        self.assertTrue(report['passed'])
        self.assertEqual(len(report['numeric']['devices_before']), 8)
        self.assertEqual(len(report['numeric']['devices_after']), 8)


class EvidenceTests(unittest.TestCase):
    def test_synthetic_fixture_consistency(self):
        self.assertEqual(len(synthetic_numeric()['cases']), 45)
        self.assertTrue(runner.validate_numeric(synthetic_numeric()))

    def test_cleanup_telemetry_is_required_and_strict(self):
        mutations = [lambda d: d.pop('cleanup'), lambda d: d.update(cleanup_complete=False),
                     lambda d: d.update(cleanup_incomplete=True),
                     lambda d: d.update(cleanup_owners=13),
                     lambda d: d.update(graph_cleanup_qualified=True),
                     lambda d: d['cleanup'].pop(),
                     lambda d: d['cleanup'].__setitem__(0, d['cleanup'][1])]
        for mutate in mutations:
            data = synthetic_numeric()
            mutate(data)
            self.assertFalse(runner.validate_numeric(data))
        for owner in runner.CLEANUP_OWNERS:
            for field, value in [('passed',False), ('drained',False), ('blocked_prior_error',True)]:
                data = synthetic_numeric()
                next(r for r in data['cleanup'] if r['owner']==owner)[field] = value
                self.assertFalse(runner.validate_numeric(data))
            for index in range(len(runner.cleanup_events(owner))):
                for field, value in [('status',1), ('status',False), ('index',True),
                                     ('step','wrong'), ('performed',None)]:
                    data = synthetic_numeric()
                    row = next(r for r in data['cleanup'] if r['owner']==owner)
                    row['events'][index][field] = value
                    self.assertFalse(runner.validate_cleanup(data))
                data = synthetic_numeric()
                row = next(r for r in data['cleanup'] if r['owner']==owner)
                row['events'][index]['performed'] = not row['events'][index]['performed']
                self.assertFalse(runner.validate_cleanup(data))
        data = synthetic_numeric()
        data['cleanup'][0]['events'].reverse()
        self.assertFalse(runner.validate_numeric(data))

    def test_raw_values_and_flags_cannot_hide_failures(self):
        mutations = [lambda r: r['actual'].__setitem__(0, 2.),
                     lambda r: r['actual'].__setitem__(0, float('nan')),
                     lambda r: r['actual'].__setitem__(0, None),
                     lambda r: r['actual'].pop(),
                     lambda r: r.update(mismatches=1), lambda r: r.update(nonfinite=1),
                     lambda r: r.update(padding_ok=False), lambda r: r.update(guards_ok=False),
                     lambda r: r.update(counters=[1]), lambda r: r.update(passed=False)]
        for mutate in mutations:
            data = synthetic_numeric()
            row = next(r for r in data['cases'] if r['name']=='eager_1')
            mutate(row)
            self.assertFalse(runner.validate_numeric(data))

    def test_quant_bytes_scales_coverage(self):
        for field, value in [('quant_actual',1), ('quant_actual',0.1),
                             ('scale_actual',1.00001), ('scale_reference',float('inf'))]:
            data = synthetic_numeric()
            row = next(r for r in data['cases'] if r['name']=='eager_7')
            row[field][0] = value
            self.assertFalse(runner.validate_numeric(data))
        data = synthetic_numeric()
        data['cases'][-1] = data['cases'][0]
        self.assertFalse(runner.validate_numeric(data))
        data = synthetic_numeric()
        data['fatal'] = 'device failure'
        self.assertFalse(runner.validate_numeric(data))

    def test_per_element_tolerance_not_global_maximum(self):
        data = synthetic_numeric()
        row = next(r for r in data['cases'] if r['name']=='eager_0')
        row['reference'][:2] = [9984., 0.]
        row['actual'][:2] = [9984., .015625]
        row['output_bf16_bits'][:2] = [struct.unpack('<I', struct.pack('<f', x))[0] >> 16
                                      for x in row['actual'][:2]]
        self.assertFalse(runner.validate_numeric(data))
        row['actual'][1] = .0146484375
        row['output_bf16_bits'][1] = struct.unpack('<I', struct.pack('<f', row['actual'][1]))[0] >> 16
        self.assertTrue(runner.validate_numeric(data))

    def test_raw_bf16_bits_and_duplicate_json_keys(self):
        for value in (65536, -1, 1.0, 0x3f81, 0x7fc0):
            data = synthetic_numeric()
            row = next(r for r in data['cases'] if r['name']=='eager_0')
            row['output_bf16_bits'][0] = value
            self.assertFalse(runner.validate_numeric(data))
        for raw in ('{"passed":false,"passed":true}', '{"actual":[NaN]}'):
            with self.assertRaises(ValueError):
                runner.strict_json(raw)

    def test_local_process_timeout_logs_and_launch_failure(self):
        record = runner.run_command([sys.executable,'-c','import time; print("before timeout",flush=True); time.sleep(10)'], .2, ROOT)
        self.assertTrue(record['timed_out'])
        self.assertIn('before timeout', record['raw_log'])
        self.assertLess(record['elapsed_seconds'], 3)
        record = runner.run_command([sys.executable,'-c','print("x"*300000)'], 5, ROOT)
        self.assertTrue(record['truncated'])
        self.assertFalse(record['evidence_complete'])
        self.assertLessEqual(len(record['raw_log']), runner.LOG_LIMIT)
        record = runner.run_command([str(TEMP/'does-not-exist')], 1, ROOT)
        self.assertIsNone(record['exit_code'])
        self.assertFalse(record['evidence_complete'])

    def test_descendant_cleanup(self):
        with tempfile.TemporaryDirectory(dir=TEMP) as directory:
            marker = Path(directory)/'escaped'
            child = 'import time,pathlib;time.sleep(.6);pathlib.Path('+repr(str(marker))+').write_text("escaped")'
            parent = 'import subprocess,sys,time;subprocess.Popen([sys.executable,"-c",'+repr(child)+']);time.sleep(10)'
            record = runner.run_command([sys.executable,'-c',parent], .2, ROOT)
            self.assertTrue(record['timed_out'])
            time.sleep(.7)
            self.assertFalse(marker.exists())

    def test_unreaped_process_waits_remain_bounded(self):
        # CPU control-flow injection, not an actual uninterruptible GPU process.
        process = mock.Mock(pid=12345, returncode=None)
        process.wait.side_effect = subprocess.TimeoutExpired('CPU fixture', .1)
        selector = mock.MagicMock()
        selector.__enter__.return_value = selector
        selector.get_map.return_value = {}
        with mock.patch.object(runner.subprocess, 'Popen', return_value=process), \
                mock.patch.object(runner.selectors, 'DefaultSelector', return_value=selector), \
                mock.patch.object(runner.os, 'killpg'):
            record = runner.run_command(['CPU never-launched fixture'], .1, ROOT)
        self.assertTrue(record['timed_out'])
        self.assertFalse(record['evidence_complete'])
        self.assertEqual(process.wait.call_count, 3)
        self.assertTrue(all(0 < call.kwargs['timeout'] <= 5 for call in process.wait.call_args_list))
        self.assertIn('process cleanup failed', record['error'])

    def test_process_cleanup_error_retains_raw_log(self):
        with mock.patch.object(runner.os, 'killpg', side_effect=PermissionError('CPU cleanup denied')):
            record = runner.run_command([sys.executable,'-c','print("CPU retained log")'], 5, ROOT)
        self.assertEqual(record['exit_code'], 0)
        self.assertFalse(record['evidence_complete'])
        self.assertIn('cleanup failed', record['error'])
        self.assertIn('CPU retained log', record['raw_log'])

    def test_result_bound(self):
        with tempfile.TemporaryDirectory(dir=TEMP) as directory:
            result = dict(passed=True, evidence_complete=True, commands=[], numeric=None,
                          oversized='x'*(runner.OUTPUT_LIMIT+1))
            runner.write_result(Path(directory), result)
            path = Path(directory)/'result.json'
            self.assertLessEqual(path.stat().st_size, runner.OUTPUT_LIMIT)
            self.assertFalse(json.loads(path.read_text())['passed'])


if __name__ == '__main__':
    unittest.main()
