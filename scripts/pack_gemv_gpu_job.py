#!/usr/bin/env python3
"""Create an offline GAAC member_job Bash draft; never submit or execute CUDA."""
import argparse, base64, hashlib, io, json, lzma, os, subprocess, tarfile, zlib
from pathlib import Path

BUILTIN_KERNEL_FILES = (
    "python/ominix_cuda/sm120_fp8_block_gemv_csrc/sm120_fp8_block_gemv.h",
    "python/ominix_cuda/sm120_fp8_block_gemv_csrc/sm120_fp8_block_gemv.cu",
)
FILES = (
    "CMakeLists.txt", "include/ominix/fp8_gemv.h",
    "csrc/fp8_gemv/plan.cpp", "csrc/fp8_gemv/launch.cu",
    *BUILTIN_KERNEL_FILES,
    "tests/native/gemv_reference.h", "tests/native/gemv_check.h",
    "tests/native/gemv_cases.h", "tests/native/gemv_cleanup.h", "tests/native/gemv_report_io.h",
    "tests/native/test_gemv_cuda.cpp",
    "scripts/run_gemv_gpu_job.py",
)
BUILTIN_OPS_ROOTS = (
    "/opt/gaac/OminiX-Cuda-ops",
    "/mnt/arena/workspace/OminiX-Cuda-ops",
    "/opt/gaac/src/OminiX-Cuda-ops",
)
RECIPES = {
    "rd-1g": {
        "pool": "bench-8", "candidate_ref": "rd-1g", "recipe_ref": "rd-1g-f6513a567b24",
        "requested_gpu_count": 1, "requested_cpus": 16, "requested_memory_mib": 98304,
        "requested_allocation_seconds": 1800, "job_budget_seconds": 1740,
        "builtin_files": (),
    },
    "ds4f-8g": {
        "pool": "bench-8", "candidate_ref": "ds4f-8g", "recipe_ref": "ds4f-8g-f6513a567b24",
        "requested_gpu_count": 8,
        "requested_allocation_seconds": 600, "job_budget_seconds": 540,
        "image_sha256": "12b5a20685f1c7700f38ba7c21c6e214de8cb492168c41d359a1dc1b04c1310a",
        "builtin_ops_commit": "1a56e14811ca3656390314347c51dc42ef77fb82",
        "builtin_ops_roots": list(BUILTIN_OPS_ROOTS),
        "builtin_files": BUILTIN_KERNEL_FILES,
    },
}
SCRIPT_LIMIT = 32768
FILE_LIMIT = 2 * 1024 * 1024
ARCHIVE_LIMIT = 8 * 1024 * 1024
XZ_FILTERS = [{'id': lzma.FILTER_LZMA2, 'preset': 9 | lzma.PRESET_EXTREME,
               'dict_size': 262144, 'lc': 3, 'lp': 0, 'pb': 0, 'nice_len': 273, 'depth': 512}]


def safe_exception(error, phase):
    frames, tb = [], error.__traceback__
    while tb is not None:
        own = tb.tb_frame.f_code.co_filename == __file__
        fn = tb.tb_frame.f_code.co_name
        frames.append({'file': '<packager>' if own else '<external>',
                       'function': fn if own and fn in ('main','package','provenance','git') else '<frame>',
                       'line': tb.tb_lineno})
        tb = tb.tb_next
    allowed = {'OSError','FileNotFoundError','PermissionError','ValueError','TypeError',
               'CalledProcessError','LZMAError','RuntimeError','UnicodeEncodeError'}
    name = type(error).__name__
    num = getattr(error, 'errno', None) if isinstance(error, OSError) else None
    return {'phase': phase, 'exception_type': name if name in allowed else 'Exception',
            'errno': num if type(num) is int else None, 'frames': frames[-8:],
            'exception_message_omitted': True}


FINALIZER_PY = r'''
import json,os,pathlib,sys,tempfile
p=pathlib.Path(sys.argv[1])/'result.json';fs,cs=int(sys.argv[2]),int(sys.argv[3])
try:
 try:assert p.stat().st_size<=4194304;r=json.loads(p.read_text());assert isinstance(r,dict)
 except Exception:r={'schema':1,'kind':'native_cuda_gpu_job','commands':[],'numeric':None}
 r.update(passed=False,evidence_complete=False,collection_complete=False,graph_cleanup_qualified=False,terminal=True,failure_exit_code=fs)
 if not r.get('failure_category'):r.update(failure_category='collection_error',failure_reason='job failed')
 if not r.get('diagnostic') and not r.get('diagnostics'):r['diagnostic']={'phase':'job_bootstrap','exception_type':'RuntimeError','errno':None,'frames':[],'exception_message_omitted':True}
 if cs:r.update(scratch_cleanup_failed=True,scratch_cleanup_exit_code=cs);r.setdefault('secondary_failures',[]).append({'phase':'scratch_cleanup','failure_category':'collection_error'})
 d=json.dumps(r,allow_nan=False).encode()
 if len(d)>4194304:d=b'{"passed":false,"evidence_complete":false,"collection_complete":false,"terminal":true,"failure_category":"evidence_truncated"}'
 p.parent.mkdir(parents=True,exist_ok=True);fd,nm=tempfile.mkstemp(prefix='.r.',dir=p.parent)
 try:
  with os.fdopen(fd,'wb') as f:f.write(d);f.flush();os.fsync(f.fileno())
  os.replace(nm,p);dd=os.open(p.parent,os.O_RDONLY|getattr(os,'O_DIRECTORY',0))
  try:os.fsync(dd)
  finally:os.close(dd)
 finally:pathlib.Path(nm).unlink(missing_ok=True)
except Exception:sys.exit(1)
'''.strip()


DECODER = r'''
import base64,hashlib,io,json,lzma,os,pathlib,sys,tarfile,tempfile,time
t0=time.monotonic();S=hashlib.sha256;Q=pathlib.Path;B=base64.b85decode
class E(Exception): pass
def dg(e,ph):
 fs,tb=[],e.__traceback__
 while tb: fs.append({'file':'<source-extractor>','function':'<frame>','line':tb.tb_lineno}); tb=tb.tb_next
 n='ExtractionFailure' if isinstance(e,E) else type(e).__name__; en=getattr(e,'errno',None) if isinstance(e,OSError) else None
 return {'phase':ph,'exception_type':n if n in {'OSError','PermissionError','FileNotFoundError','ValueError','TypeError','ExtractionFailure','LZMAError','RuntimeError'} else 'Exception','errno':en if type(en) is int else None,'frames':fs[-8:],'exception_message_omitted':True}
def sv(o,r):
 o.mkdir(parents=True,exist_ok=True); d=json.dumps(r,allow_nan=False).encode()
 if len(d)>4194304: raise ValueError()
 fd,nm=tempfile.mkstemp(prefix='.r.',dir=o)
 try:
  with os.fdopen(fd,'wb') as f: f.write(d); f.flush(); os.fsync(f.fileno())
  os.replace(nm,o/'result.json'); dd=os.open(o,os.O_RDONLY|getattr(os,'O_DIRECTORY',0))
  try: os.fsync(dd)
  finally: os.close(dd)
 finally: Q(nm).unlink(missing_ok=True)
for k in ('archive_sha256','image_sha256','development_status_sha256','commit','builtin_ops_commit'):
 if isinstance(M.get(k),str) and M[k].startswith('~'): M[k]=B(M[k][1:]).hex()
if isinstance(M.get('files'),list) and len(M['files'])==len(A):
 M['files']={k:{'bytes':v[0],'sha256':B(v[1]).hex(),'repository_path':k} for k,v in zip(A,M['files'])}
if isinstance(M.get('builtin_files'),list):
 M['builtin_files']={A[i]:{'bytes':M['files'][A[i]]['bytes'],'sha256':M['files'][A[i]]['sha256']} for i in M['builtin_files']}
eo=False; sa=br=None; out=Q('/output'); av=sys.argv[2:]; i=0
while i<len(av):
 x=av[i]; k,_,v=x.partition('=')
 if x=='--extract-only': eo=True
 elif x in ('--source-archive','--builtin-ops-root','--output'): i+=1; k,v=x,av[i]
 if k=='--source-archive' and v: sa=Q(v)
 elif k=='--builtin-ops-root' and v: br=Q(v)
 elif k=='--output' and v: out=Q(v)
 i+=1
root=Q(sys.argv[1]); ph='archive_read'
rec={'schema':1,'kind':'native_cuda_gpu_job','passed':False,'evidence_complete':False,'collection_complete':False,'terminal':False,'execution_outcome':'not_started','phase':ph,'failure_category':None,'failure_reason':None,'commands':[],'numeric':None,'graph_cleanup_qualified':False,'source_manifest':M}
try:
 if not eo: sv(out,rec)
 if sa:
  if sa.stat().st_size>8388608: raise E('archive limit')
  arc=sa.read_bytes()
 elif P:
  if M.get('payload_encoding')!='base85-rfc1924': raise E('bad payload')
  arc=B(P)
 else: raise E('approved source mount required')
 if len(arc)>8388608: raise E('archive limit')
 ph='archive_integrity'
 if len(arc)!=M['archive_bytes'] or S(arc).hexdigest()!=M['archive_sha256']: raise E('archive SHA256 mismatch')
 if M.get('archive_encoding')!='tar+xz': raise E('bad archive')
 ph='archive_decode'; dec=lzma.LZMADecompressor(format=lzma.FORMAT_XZ,memlimit=67108864)
 raw=dec.decompress(arc,max_length=8388609)
 if len(raw)>8388608 or not dec.eof or dec.unused_data: raise E('expanded limit')
 ph='archive_members'; bf=M.get('builtin_files') or {}; exp=set(A)-set(bf); ver={}
 if set(bf)-set(A) or set(M['files'])!=set(A): raise E('whitelist incomplete')
 with tarfile.open(fileobj=io.BytesIO(raw),mode='r:') as tar:
  for en in tar:
   nm=en.name; p=pathlib.PurePosixPath(nm)
   if p.is_absolute() or '..' in p.parts or str(p)!=nm or nm not in exp or nm in ver: raise E('unsafe path')
   if not en.isreg() or en.type not in (tarfile.REGTYPE,tarfile.AREGTYPE): raise E('non-regular')
   md=M['files'][nm]
   if not 0<=en.size<=2097152 or en.size!=md['bytes']: raise E('size mismatch')
   c=tar.extractfile(en).read(2097153)
   if len(c)!=md['bytes'] or S(c).hexdigest()!=md['sha256']: raise E('source SHA256 mismatch')
   ver[nm]=c
 if set(ver)!=exp: raise E('whitelist incomplete')
 if bf:
  ph='builtin_verification'
  roots=[br] if br is not None else [Q(x) for x in M.get('builtin_ops_roots',('/opt/gaac/OminiX-Cuda-ops','/mnt/arena/workspace/OminiX-Cuda-ops','/opt/gaac/src/OminiX-Cuda-ops'))]
  ch=next((r for r in roots if r is not None and r.is_dir()),None)
  if ch is None: raise E('builtin missing')
  cr=ch.resolve()
  for nm,bm in bf.items():
   rp=pathlib.PurePosixPath(nm)
   if rp.is_absolute() or '..' in rp.parts or str(rp)!=nm: raise E('unsafe path')
   fp=ch/rp
   if not os.path.lexists(fp): raise E('builtin missing')
   if any(q.is_symlink() for q in (fp,*fp.parents) if q==fp or ch in q.parents) or not fp.is_file() or cr not in fp.resolve().parents: raise E('builtin symlink')
   if fp.stat().st_size>2097152: raise E('builtin SHA256 mismatch')
   c=fp.read_bytes(); h=S(c).hexdigest()
   for d in (bm,M['files'][nm]):
    if len(c)!=d['bytes'] or h!=d['sha256']: raise E('builtin SHA256 mismatch')
   ver[nm]=c
 if set(ver)!=set(A): raise E('whitelist incomplete')
 ph='source_materialization'; src=root/'source'; src.mkdir()
 for nm,c in ver.items():
  dst=src/nm; dst.parent.mkdir(parents=True,exist_ok=True)
  with dst.open('xb') as f: f.write(c)
 (src/'manifest.json').write_text(json.dumps(M))
 if eo: print(src)
 else:
  ph='runner_launch'; rec['phase']=ph; sv(out,rec)
  os.execv(sys.executable,[sys.executable,str(src/'scripts/run_gemv_gpu_job.py'),'--source',str(src),'--output',str(out),'--deadline',str(t0+M.get('job_budget_seconds',1740))])
except Exception as e:
 dm=dg(e,ph); rsn=e.args[0] if isinstance(e,E) and e.args else 'source extraction failed'
 rec.update(terminal=True,phase=ph,failure_category='source_rejected' if isinstance(e,E) else 'collection_error',failure_reason=rsn,diagnostic=dm)
 print(json.dumps({'failure_reason':rsn,'diagnostic':dm}),file=sys.stderr)
 if not eo:
  try: sv(out,rec)
  except Exception as w: print(json.dumps({'diagnostic':dg(w,'result_persistence')}),file=sys.stderr)
 sys.exit(1)
'''


def _compact_manifest(manifest):
    m = dict(manifest)
    m.pop('archive_files', None)
    m.pop('requirements', None)
    if m.get('builtin_ops_roots') == list(BUILTIN_OPS_ROOTS):
        m.pop('builtin_ops_roots', None)
    for k in ('archive_sha256','image_sha256','development_status_sha256','commit','builtin_ops_commit'):
        v = m.get(k)
        if isinstance(v, str) and len(v) in (40, 64) and all(c in '0123456789abcdef' for c in v):
            m[k] = '~' + base64.b85encode(bytes.fromhex(v)).decode('ascii')
    orig_f = manifest.get('files')
    if (isinstance(orig_f, dict) and set(orig_f) == set(FILES)
            and all(isinstance(orig_f[k], dict) and isinstance(orig_f[k].get('bytes'), int)
                    and isinstance(orig_f[k].get('sha256'), str) and len(orig_f[k]['sha256']) == 64
                    and orig_f[k].get('repository_path') == k for k in FILES)):
        try:
            m['files'] = [[orig_f[k]['bytes'], base64.b85encode(bytes.fromhex(orig_f[k]['sha256'])).decode('ascii')]
                          for k in FILES]
            bf = m.get('builtin_files')
            if (isinstance(bf, dict) and bf
                    and all(k in orig_f and v.get('bytes') == orig_f[k]['bytes'] and v.get('sha256') == orig_f[k]['sha256'] for k, v in bf.items())):
                m['builtin_files'] = [FILES.index(k) for k in bf]
        except ValueError:
            m['files'] = orig_f
    return m


def render_script(manifest, payload, compressed=True):
    fin_b85 = base64.b85encode(zlib.compress(FINALIZER_PY.encode('utf-8'), 9, wbits=-15)).decode('ascii')
    header = ('''#!/usr/bin/env bash
set -eu
s='';k=0;o=/output;n=0
for a in "$@";do
 [ "$n" = 1 ]&&{ o="$a";n=0;}||:
 case "$a" in --extract-only)k=1;;--output)n=1;;--output=*)o="${a#--output=}";;esac
done
fb(){ mkdir -p -- "$o"&&t=$(mktemp "$o/.r.XXXXXX")&&printf '{"schema":1,"kind":"native_cuda_gpu_job","passed":false,"evidence_complete":false,"collection_complete":false,"terminal":true,"graph_cleanup_qualified":false,"failure_exit_code":%s,"failure_category":"collection_error","phase":"job_bootstrap","failure_reason":"%s","diagnostic":{"phase":"job_bootstrap","exception_type":"OSError","errno":null,"frames":[],"exception_message_omitted":true},"durability_confirmed":false,"commands":[],"numeric":null}\n' "$1" "$2">"$t"&&mv -f -- "$t" "$o/result.json";}
fin(){
 st=$?;cs=0
 [ "$k" = 0 ]&&[ -n "$s" ]&&{ rm -rf -- "$s"||cs=$?;}||:
 if [ "$k" = 0 ]&&{ [ "$st" -ne 0 ]||[ "$cs" -ne 0 ];};then
  fs=$st;[ "$fs" -eq 0 ]&&fs=$cs
  if python3 - "$o" "$fs" "$cs" <<'F' || fb "$fs" 'finalization failed';then
import base64,zlib;exec(zlib.decompress(base64.b85decode(''' + repr(fin_b85) + '''),-15))
F
   [ -s "$o/result.json" ]&&exit 0
  fi
  exit "$fs"
 fi
 exit "$st"
}
trap fin EXIT
s=$(mktemp -d "${TMPDIR:-/tmp}/ominix-gemv-job.XXXXXXXX");mkdir "$s/t"
export TMPDIR="$s/t" PYTHONDONTWRITEBYTECODE=1
python3 - "$s" "$@" <<'E'
''')
    cm = _compact_manifest(manifest)
    stub = "M=" + repr(cm) + "\nA=" + repr(FILES) + "\n" + DECODER.strip() + "\n"
    if compressed:
        b = base64.b85encode(lzma.compress(stub.encode('utf-8'), format=lzma.FORMAT_XZ, filters=XZ_FILTERS)).decode('ascii')
        prog = f"import base64,lzma\nP={payload!r}\nexec(compile(lzma.decompress(base64.b85decode({b!r}),memlimit=67108864),'<d>','exec'))\n"
    else:
        prog = f"P={payload!r}\n{stub}"
    return header + prog + "E\n"


def provenance(source, files):
    result = dict(commit=None, source_prefix='', source_matches_commit=False,
                  submission_ready=False, provenance='unbound_non_git_fixture')
    def git(*args):
        return subprocess.run(['git', '-C', str(source), *args], stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, check=True,
                              env={**os.environ, 'GIT_OPTIONAL_LOCKS': '0'}).stdout
    try:
        top = Path(git('rev-parse', '--show-toplevel').decode().strip()).resolve()
        if source.resolve() != top:
            return result
        commit = git('rev-parse', 'HEAD').decode().strip()
        status = git('status', '--porcelain=v1', '-z', '--untracked-files=all', '--', ':/')
        mismatches = []
        for name, metadata in files.items():
            try:
                blob = git('show', commit + ':' + name)
                matches = (len(blob) == metadata['bytes']
                           and hashlib.sha256(blob).hexdigest() == metadata['sha256'])
            except subprocess.CalledProcessError:
                matches = False
            if not matches:
                mismatches.append(name)
        result.update(commit=commit, provenance='git_head_exact_blob_comparison',
                      source_matches_commit=not mismatches,
                      submission_ready=not mismatches and not status,
                      development_worktree_clean=not status,
                      development_status_sha256=hashlib.sha256(status).hexdigest(),
                      source_commit_mismatches=mismatches)
    except (OSError, subprocess.CalledProcessError) as error:
        result['provenance_diagnostic'] = safe_exception(error, 'git_provenance')
    return result


def package(source, output, recipe="rd-1g"):
    if recipe not in RECIPES:
        raise ValueError("unknown recipe: " + str(recipe))
    cfg = RECIPES[recipe]
    builtin_set = set(cfg["builtin_files"])
    files, builtin_files, archive_files = {}, {}, []
    tar_bytes = io.BytesIO()
    with tarfile.open(fileobj=tar_bytes, mode="w", format=tarfile.USTAR_FORMAT) as archive:
        for name in FILES:
            path = source / name
            if (any(p.is_symlink() for p in (path, *path.parents) if p != source.parent)
                    or not path.is_file() or source.resolve() not in path.resolve().parents):
                raise ValueError("missing or non-regular source: " + name)
            content = path.read_bytes()
            if len(content) > FILE_LIMIT:
                raise ValueError("source exceeds byte limit: " + name)
            digest = hashlib.sha256(content).hexdigest()
            files[name] = {"bytes": len(content), "sha256": digest, "repository_path": name}
            if name in builtin_set:
                builtin_files[name] = {"bytes": len(content), "sha256": digest}
            else:
                archive_files.append(name)
                entry = tarfile.TarInfo(name)
                entry.size, entry.mode, entry.mtime = len(content), 0o644, 0
                archive.addfile(entry, io.BytesIO(content))
    raw = tar_bytes.getvalue()
    if len(raw) > ARCHIVE_LIMIT:
        raise ValueError("expanded archive exceeds byte limit")
    archive = lzma.compress(raw, format=lzma.FORMAT_XZ, filters=XZ_FILTERS)
    manifest = {
        "schema": 1, "kind": "native_cuda_source_snapshot", "files": files,
        "archive_files": archive_files, "builtin_files": builtin_files,
        "archive": "source.tar.xz", "archive_encoding": "tar+xz",
        "payload_encoding": "base85-rfc1924", "archive_bytes": len(archive),
        "archive_sha256": hashlib.sha256(archive).hexdigest(),
        "gpu_execution": "UNRUN", "graph_cleanup_qualified": False,
        "pool": cfg["pool"], "candidate_ref": cfg["candidate_ref"], "recipe_ref": cfg["recipe_ref"],
        "requested_gpu_count": cfg["requested_gpu_count"],
        "requested_allocation_seconds": cfg["requested_allocation_seconds"],
        "job_budget_seconds": cfg["job_budget_seconds"],
        "result_max_bytes": 4194304,
        "requirements": ["Linux", "Python3(_lzma)", "CMake>=3.24", "C++17",
                         "nvcc>=12.8(sm_120a)", f"{cfg['requested_gpu_count']}-SM120-GPU", "no-network"],
    }
    for extra in ("requested_cpus", "requested_memory_mib", "image_sha256", "builtin_ops_commit", "builtin_ops_roots"):
        if extra in cfg:
            manifest[extra] = cfg[extra]
    manifest.update(provenance(source, files))
    payload = base64.b85encode(archive).decode("ascii")
    manifest["source_delivery"] = "embedded_with_verified_builtin_kernels" if builtin_files else "embedded"
    script = render_script(manifest, payload)
    embedded_bytes = len(script.encode("utf-8"))
    uncompressed_embedded_bytes = len(render_script(manifest, payload, compressed=False).encode('utf-8'))
    if embedded_bytes > SCRIPT_LIMIT:
        manifest["source_delivery"] = "approved_source_mount_required"
        manifest["blocker"] = ("embedded draft exceeds 32768 UTF-8 bytes; approve and mount source.tar.xz "
                               "then pass --source-archive PATH; hashes alone do not deliver source")
        script = render_script(manifest, "")
    script_bytes = len(script.encode("utf-8"))
    if script_bytes > SCRIPT_LIMIT:
        raise ValueError("mount-based draft exceeds member_job byte limit")
    manifest['script_bytes'] = script_bytes
    manifest['embedded_script_bytes'] = embedded_bytes
    manifest['uncompressed_embedded_script_bytes'] = uncompressed_embedded_bytes
    manifest['script_encoding'] = 'UTF-8 Bash + single-layer XZ/Base85 archive & bootstrap'
    manifest['request_core_bytes'] = len(json.dumps({
        'commit': manifest['commit'], 'script': script,
        'script_sha256': hashlib.sha256(script.encode('utf-8')).hexdigest()
    }, ensure_ascii=True).encode('utf-8'))
    manifest['request_limit_bytes'] = 48 * 1024
    manifest['script_limit_bytes'] = SCRIPT_LIMIT
    manifest['request_size_status'] = 'final envelope unknown; Lead must measure complete request'
    manifest['final_request_fits'] = None
    if manifest['request_core_bytes'] > manifest['request_limit_bytes']:
        raise ValueError('core request exceeds 48 KiB; no draft emitted')
    manifest['script_sha256'] = hashlib.sha256(script.encode('utf-8')).hexdigest()
    output.mkdir(parents=True, exist_ok=True)
    (output / "source.tar.xz").write_bytes(archive)
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (output / "member_job.sh").write_text(script)
    return {"output": str(output), "recipe": recipe, "script_bytes": script_bytes,
            "embedded_script_bytes": embedded_bytes,
            "uncompressed_embedded_script_bytes": uncompressed_embedded_bytes,
            "request_core_bytes": manifest['request_core_bytes'], "archive_bytes": len(archive),
            "source_delivery": manifest["source_delivery"], "gpu_execution": "UNRUN",
            "archive_sha256": manifest['archive_sha256'],
            "script_sha256": manifest['script_sha256'], "commit": manifest['commit'],
            "source_matches_commit": manifest['source_matches_commit'],
            "submission_ready": manifest['submission_ready']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--recipe", choices=tuple(RECIPES), default="rd-1g")
    args = parser.parse_args()
    try:
        out = args.output or args.source / ('build/gemv-gpu-job' if args.recipe == 'rd-1g' else f'build/gemv-gpu-job-{args.recipe}')
        print(json.dumps(package(args.source, out, recipe=args.recipe), indent=2))
        return 0
    except Exception as error:
        print(json.dumps({'passed': False, 'failure_category': 'collection_error',
                          'failure_reason': 'local packaging failed',
                          'diagnostic': safe_exception(error, 'local_packaging')}))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
