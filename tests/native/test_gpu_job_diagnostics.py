"""CPU collector fault injection; no source authorization or GPU qualification."""
import errno
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from test_gpu_job_packaging import ROOT, TEMP, pack, runner, synthetic_numeric

MARKER = 'SYNTHETIC-DIAGNOSTIC-MESSAGE-MUST-NOT-LEAK'


class DiagnosticsTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=TEMP)
        self.root = Path(self.temp.name)
        self.source = self.root/'source';self.source.mkdir()
        self.output = self.root/'output';self.scratch = self.root/'scratch';self.scratch.mkdir()
        content = b'CPU collector fixture; never executable source'
        (self.source/'fixture').write_bytes(content)
        (self.source/'manifest.json').write_text(json.dumps({'kind':'native_cuda_source_snapshot',
            'files':{'fixture':{'bytes':len(content),'sha256':hashlib.sha256(content).hexdigest()}}}))

    def tearDown(self):
        self.temp.cleanup()

    def run_fixture(self, callback):
        # Mock admission only to isolate collector timing, never to authorize a job.
        with mock.patch.object(runner,'SOURCE_FILES',{'fixture'}), \
                mock.patch.object(runner,'validate_source_binding',return_value=True), \
                mock.patch.object(runner,'run_command',side_effect=callback), \
                mock.patch.dict(os.environ,{'TMPDIR':str(self.scratch)}):
            return runner.main(['--source',str(self.source),'--output',str(self.output)])

    def load(self):
        return json.loads((self.output/'result.json').read_text())

    @staticmethod
    def completed(argv, code=0):
        return {'argv':list(map(str,argv)),'exit_code':code,'timed_out':False,
                'evidence_complete':True,'raw_log':'CPU fixture completed','truncated':False}

    def test_launch_exception_metadata_omits_message_filename_and_environment(self):
        with mock.patch.object(runner.subprocess,'Popen',side_effect=OSError(errno.EACCES,MARKER,MARKER)), \
                mock.patch.dict(os.environ,{'API_TOKEN':MARKER}):
            record=runner.run_command(['CPU fixture'],1,ROOT)
        self.assertNotIn(MARKER,json.dumps(record))
        d=record['diagnostic']
        self.assertEqual((d['phase'],d['exception_type'],d['errno']),('subprocess_launch','PermissionError',errno.EACCES))
        self.assertTrue(d['frames']);self.assertTrue(d['exception_message_omitted'])
        self.assertFalse(record['started']);self.assertIsNone(record['exit_code'])
        self.assertNotIn('locals',json.dumps(d));self.assertNotIn('API_TOKEN',json.dumps(d))

    def test_stage_start_end_are_durable_and_interruption_is_not_numerical_failure(self):
        observations=[]
        def callback(argv, timeout, cwd):
            observations.append(self.load())
            if len(observations)==1:
                return self.completed(argv)
            raise KeyboardInterrupt(MARKER)
        status=self.run_fixture(callback)
        self.assertEqual(status,130)
        self.assertEqual(observations[0]['commands'][0]['state'],'running')
        self.assertIsNone(observations[0]['commands'][0]['exit_code'])
        self.assertEqual(observations[1]['commands'][0]['state'],'completed')
        self.assertEqual(observations[1]['commands'][0]['raw_log'],'CPU fixture completed')
        self.assertEqual(observations[1]['commands'][1]['state'],'running')
        self.assertTrue(all(not r['passed'] and not r['terminal'] for r in observations))
        result=self.load()
        self.assertEqual(result['failure_category'],'interrupted')
        self.assertEqual(result['stage_states']['test'],'not_started')
        self.assertEqual(result['case_observation'],{'reported_count':None,'validated_count':None})
        self.assertNotIn(MARKER,json.dumps(result));self.assertFalse(result['passed'])

    def test_collector_exception_retains_completed_stage_and_safe_errno(self):
        calls=[]
        def callback(argv, timeout, cwd):
            calls.append(argv)
            if len(calls)==1:return self.completed(argv)
            raise OSError(errno.EIO,MARKER)
        self.assertEqual(self.run_fixture(callback),1)
        result=self.load()
        self.assertEqual(result['failure_category'],'collection_error')
        self.assertEqual(result['commands'][0]['exit_code'],0)
        self.assertEqual(result['diagnostics'][-1]['errno'],errno.EIO)
        self.assertEqual(result['diagnostics'][-1]['phase'],'build')
        self.assertNotIn(MARKER,json.dumps(result))
        self.assertFalse(result['evidence_complete']);self.assertFalse(result['collection_complete'])

    def test_native_report_exit_three_is_collection_failure_even_with_complete_json(self):
        def callback(argv, *args):
            if '--output' in argv:
                Path(argv[-1]).write_text(json.dumps(synthetic_numeric()))
                return self.completed(argv,3)
            return self.completed(argv)
        self.assertEqual(self.run_fixture(callback),1)
        result=self.load()
        self.assertEqual(result['failure_category'],'collection_error')
        self.assertEqual(result['failure_phase'],'test')
        self.assertFalse(result['passed']);self.assertFalse(result['collection_complete'])
        self.assertEqual(result['commands'][-1]['exit_code'],3)
        self.assertEqual(len(result['numeric']['cases']),45)

    def test_missing_evidence_is_not_observed_failure_or_zero_count(self):
        self.assertEqual(self.run_fixture(lambda argv,*_:self.completed(argv)),1)
        result=self.load()
        self.assertEqual(result['execution_outcome'],'completed')
        self.assertEqual(result['failure_category'],'missing_evidence')
        self.assertEqual(result['case_observation'],{'reported_count':None,'validated_count':None})
        self.assertFalse(result['passed'])

    def test_native_failure_categories_stay_distinct_without_weakening_gate(self):
        data=synthetic_numeric()
        self.assertEqual(runner.numeric_failure(None)[0],'missing_evidence')
        data['complete']=False
        self.assertEqual(runner.numeric_failure(data)[0],'incomplete_evidence')
        data=synthetic_numeric();data['cleanup'][-1]['events'][-1]['status']=17
        self.assertEqual(runner.numeric_failure(data)[0],'observed_cleanup_failure')
        self.assertFalse(runner.validate_numeric(data))
        data=synthetic_numeric();data['cases'][3]['mismatches']=1
        self.assertEqual(runner.numeric_failure(data)[0],'invalid_evidence')
        data['cases'][3]['actual'][0]=1.25;data['cases'][3]['output_bf16_bits'][0]=0x3fa0
        self.assertEqual(runner.numeric_failure(data)[0],'observed_numerical_failure')
        self.assertFalse(runner.validate_numeric(data))
        data=synthetic_numeric();work=next(r for r in data['cases'] if r['name']=='eager_1')
        work.pop('counters')
        self.assertEqual(runner.numeric_failure(data)[0],'missing_evidence')
        self.assertFalse(runner.validate_numeric(data))
        work['counters']=[-1,-1]
        self.assertEqual(runner.numeric_failure(data)[0],'invalid_evidence')
        self.assertFalse(runner.validate_numeric(data))

    def test_initial_record_exists_before_source_admission_failure(self):
        with mock.patch.object(runner.Path,'resolve',side_effect=OSError(errno.EIO,MARKER)):
            self.assertEqual(runner.main(['--source',str(self.source),'--output',str(self.output)]),1)
        result=self.load()
        self.assertEqual(result['execution_outcome'],'not_started')
        self.assertEqual(result['commands'],[])
        self.assertEqual(result['diagnostics'][-1]['phase'],'source_admission')
        self.assertNotIn(MARKER,json.dumps(result))

    def test_atomic_snapshot_retains_old_json_on_write_fsync_or_replace_error(self):
        previous={'passed':False,'evidence_complete':False,'commands':[{'stage':'configure'}],'numeric':None}
        runner.write_result(self.output,previous)
        old=(self.output/'result.json').read_bytes()
        for target in ('fsync','replace'):
            with self.subTest(target=target),mock.patch.object(runner.os,target,side_effect=OSError(errno.EIO,MARKER)):
                with self.assertRaises(OSError):runner.write_result(self.output,{'passed':False,'commands':[],'numeric':None})
            self.assertEqual((self.output/'result.json').read_bytes(),old)
            self.assertEqual([p.name for p in self.output.iterdir()],['result.json'])
        calls=[];real_fsync=runner.os.fsync;real_replace=runner.os.replace
        def synced(fd):calls.append('fsync');return real_fsync(fd)
        def replaced(a,b):calls.append('replace');return real_replace(a,b)
        with mock.patch.object(runner.os,'fsync',side_effect=synced),mock.patch.object(runner.os,'replace',side_effect=replaced):
            runner.write_result(self.output,previous)
        self.assertEqual(calls,['fsync','replace','fsync'])

    def test_result_persistence_error_cannot_publish_pass_or_start_next_stage(self):
        real=runner.write_result; calls=[]
        def writing(output,result):
            if result['commands'] and result['commands'][0]['state']=='completed':
                raise OSError(errno.EIO,MARKER)
            return real(output,result)
        def stage(argv,*args):calls.append(argv);return self.completed(argv)
        with mock.patch.object(runner,'write_result',side_effect=writing):
            self.assertEqual(self.run_fixture(stage),3)
        self.assertEqual(len(calls),1)
        saved=self.load();self.assertFalse(saved['passed']);self.assertFalse(saved['terminal'])
        self.assertNotIn(MARKER,json.dumps(saved))

    def test_packager_exception_metadata_is_safe(self):
        try:raise PermissionError(errno.EACCES,MARKER,MARKER)
        except PermissionError as error:d=pack.safe_exception(error,'local_packaging')
        self.assertNotIn(MARKER,json.dumps(d));self.assertEqual(d['errno'],errno.EACCES)
        self.assertEqual(d['exception_type'],'PermissionError');self.assertTrue(d['frames'])

    def test_terminal_directory_fsync_failure_never_leaves_stale_pass(self):
        real_write = runner.write_result
        real_sync = runner.os.fsync
        real_replace = runner.os.replace
        for fail_fallback_replace in (False, True):
            with self.subTest(fail_fallback_replace=fail_fallback_replace):
                state = {'active': False, 'syncs': 0, 'stages': 0, 'replaces': 0}
                def write(output, result):
                    if result.get('terminal'):
                        state['active'] = True
                    return real_write(output, result)
                def sync(fd):
                    if state['active']:
                        state['syncs'] += 1
                        if state['syncs'] >= 2:
                            raise OSError(errno.EIO, MARKER)
                    return real_sync(fd)
                def replace(src, dst):
                    if state['active']:
                        state['replaces'] += 1
                        if fail_fallback_replace and state['replaces'] >= 2:
                            raise OSError(errno.EIO, MARKER)
                    return real_replace(src, dst)
                def stage(argv, *_):
                    state['stages'] += 1
                    if state['stages'] == 3:
                        Path(argv[-1]).write_text(json.dumps(synthetic_numeric()))
                    return self.completed(argv)
                with mock.patch.object(runner, 'write_result', side_effect=write), \
                        mock.patch.object(runner.os, 'fsync', side_effect=sync), \
                        mock.patch.object(runner.os, 'replace', side_effect=replace):
                    status = self.run_fixture(stage)
                self.assertEqual(status, 3)
                path = self.output / 'result.json'
                if fail_fallback_replace:
                    self.assertFalse(path.exists())
                else:
                    saved = self.load()
                    self.assertFalse(saved['passed'])
                    self.assertFalse(saved['evidence_complete'])
                    self.assertFalse(saved['collection_complete'])
                    self.assertTrue(saved['terminal'])
                    self.assertEqual(saved['failure_category'], 'collection_error')
                    self.assertEqual(saved['failure_phase'], 'result_persistence')
                    self.assertFalse(saved['durability_confirmed'])
                    self.assertNotIn(MARKER, json.dumps(saved))

    def test_extractor_os_error_does_not_echo_sensitive_path(self):
        manifest={'archive_bytes':1,'archive_sha256':'0'*64,'files':{},'archive_encoding':'tar+xz'}
        script=self.root/'extract-error.sh';script.write_text(pack.render_script(manifest,''))
        output=self.root/'extract-output'
        result=subprocess.run(['bash',str(script),'--source-archive',str(self.root/MARKER),
                               '--output',str(output)],capture_output=True,text=True,
                              env={**os.environ,'TMPDIR':str(self.scratch)},timeout=10)
        report=json.loads((output/'result.json').read_text())
        # Container mode exits 0 only after persisting a non-passing result.json for platform archiving.
        self.assertEqual(result.returncode,0)
        self.assertFalse(report['passed']);self.assertTrue(report['terminal'])
        self.assertEqual(report['failure_exit_code'],1)
        self.assertNotIn(MARKER,json.dumps(report));self.assertNotIn(MARKER,result.stderr)
        self.assertEqual(report['diagnostic']['exception_type'],'FileNotFoundError')
        self.assertEqual(report['diagnostic']['phase'],'archive_read')
        self.assertEqual(report['diagnostic']['errno'],errno.ENOENT)
        extract_only=subprocess.run(['bash',str(script),'--extract-only','--source-archive',str(self.root/MARKER)],
                                    capture_output=True,text=True,env={**os.environ,'TMPDIR':str(self.scratch)},timeout=10)
        self.assertEqual(extract_only.returncode,1)
        self.assertNotIn(MARKER,extract_only.stderr)


if __name__=='__main__':unittest.main(verbosity=2)
