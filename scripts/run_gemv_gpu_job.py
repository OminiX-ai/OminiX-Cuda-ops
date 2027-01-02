#!/usr/bin/env python3
import argparse,hashlib,json,math,os,selectors,signal,struct,subprocess,sys,tempfile,time
from pathlib import Path

SAFE_TYPES={'OSError','FileNotFoundError','PermissionError','TimeoutExpired','ValueError','TypeError','KeyError','OverflowError','RuntimeError','JSONDecodeError','LZMAError','JobFailure','InterruptedError','KeyboardInterrupt'}
FAILURES={
 'persistence':('collection_error','result persistence failed'),
 'manifest_size':('source_rejected','manifest limit'),
 'whitelist':('source_rejected','whitelist'),
 'source_path':('source_rejected','unsafe path'),
 'source_file':('source_rejected','bad file'),
 'source_size':('source_rejected','bad size'),
 'source_hash':('source_rejected','bad hash'),
 'source_binding':('source_rejected','not commit-bound'),
 'deadline':('invalid_request','deadline'),
 'gpu_count':('invalid_request','gpu_count'),
 'scratch_missing':('invalid_request','TMPDIR'),
 'scratch_output':('invalid_request','outside result output'),
}
SOURCE_FILES={
 'CMakeLists.txt','include/ominix/fp8_gemv.h','csrc/fp8_gemv/plan.cpp','csrc/fp8_gemv/launch.cu',
 'python/ominix_cuda/sm120_fp8_block_gemv_csrc/sm120_fp8_block_gemv.h',
 'python/ominix_cuda/sm120_fp8_block_gemv_csrc/sm120_fp8_block_gemv.cu',
 'tests/native/gemv_reference.h','tests/native/gemv_check.h','tests/native/gemv_cases.h',
 'tests/native/gemv_cleanup.h','tests/native/gemv_report_io.h','tests/native/test_gemv_cuda.cpp',
 'scripts/run_gemv_gpu_job.py',
}
LOG_LIMIT,NUMERIC_LIMIT,OUTPUT_LIMIT=128*1024,2*1024*1024,4*1024*1024
EXPECTED_CASES=({'native_rejections_no_output_mutation','quant_zero_tails_small_normal','two_graphs_disjoint_writable_storage'}
 |{f'eager_{i}' for i in range(10)}|{f'graph_{k}_{i}' for k in ('bf16','fp8') for i in range(1,17)})
EAGER=[(1,16,32,1,0,0,0,1),(3,48,2080,2,0,0,0,3),(8,64,8320,1,0,1,0,4),(9,80,1600,1,0,1,0,2),(64,32,128,1,0,0,0,2),
       (5,96,128,1,0,0,1,4),(7,128,128,2,0,1,1,2),(5,48,2080,2,1,0,0,3),(3,96,128,1,1,0,1,4),(17,64,128,1,1,0,0,2)]
EAGER_COUNTERS=(0,2,4,3,1,3,4,2,3,1)
CLEANUP_OWNERS={'rejections','quant_edges','graph_bf16','graph_fp8'}|{f'eager_{i}' for i in range(10)}
ALLOWED_FRAMES={'main','run_command','write_result','persist','strict_json','pairs','constant','number','validate_numeric','validate_cleanup'}
_I=lambda x:type(x) is int
_HX=lambda s,n:isinstance(s,str) and len(s)==n and all(c in '0123456789abcdef' for c in s)

class JobFailure(Exception):
 def __init__(self,code): self.code=code if code in FAILURES else None

def safe_exception(err,phase):
 nm,fs,tb=type(err).__name__,[],err.__traceback__
 while tb:
  own=tb.tb_frame.f_code.co_filename==__file__; fn=tb.tb_frame.f_code.co_name
  fs.append({'file':'<gpu-job-runner>' if own else '<external>','function':fn if own and fn in ALLOWED_FRAMES else '<frame>','line':tb.tb_lineno})
  tb=tb.tb_next
 en=getattr(err,'errno',None) if isinstance(err,OSError) else None
 return {'phase':phase,'exception_type':nm if nm in SAFE_TYPES else 'Exception','errno':en if _I(en) else None,'frames':fs[-8:],'exception_message_omitted':True}

def strict_json(raw):
 def pairs(items):
  d={}
  for k,v in items:
   if k in d: raise ValueError('dup')
   d[k]=v
  return d
 def constant(_): raise ValueError('nan')
 def number(v):
  x=float(v)
  if not math.isfinite(x): raise ValueError('inf')
  return x
 return json.loads(raw,object_pairs_hook=pairs,parse_constant=constant,parse_float=number)

def complete_coverage(num):
 cs=num.get('cases') if isinstance(num,dict) else None
 return isinstance(cs,list) and len(cs)==len(EXPECTED_CASES) and all(isinstance(r,dict) and isinstance(r.get('name'),str) for r in cs) and {r['name'] for r in cs}==EXPECTED_CASES

def finite_array(v,n):
 return isinstance(v,list) and len(v)==n and all(type(x) in (int,float) and math.isfinite(x) for x in v)

def paired(r,ka,kb,n,at,rt,byte=False):
 a,b=r.get(ka),r.get(kb)
 if not finite_array(a,n) or not finite_array(b,n): return False
 if byte and any(not _I(x) or not 0<=x<=255 for x in a+b): return False
 return all(abs(x-y)<=at+rt*abs(y) for x,y in zip(a,b))

def cleanup_events(o):
 q,g,f8,pt=o=='quant_edges',o in ('graph_bf16','graph_fp8'),o in ('graph_fp8','eager_7','eager_8','eager_9'),o!='eager_0'
 return [('stream_drain',0,True),('graph_exec_destroy',0,g),('graph_destroy',0,g)]+[('buffer_free',i,True if q else (i<4 or (i in (4,5) and pt) or (i in (6,7) and f8))) for i in range(3 if q else 8)]+[('stream_destroy',0,not q)]

def validate_cleanup(num):
 if not isinstance(num,dict) or num.get('cleanup_complete') is not True or num.get('cleanup_incomplete') is not False or not _I(num.get('cleanup_owners')) or num['cleanup_owners']!=14 or num.get('graph_cleanup_qualified') is not False: return False
 rows=num.get('cleanup')
 if not isinstance(rows,list) or len(rows)!=14 or any(not isinstance(r,dict) or not isinstance(r.get('owner'),str) for r in rows) or {r['owner'] for r in rows}!=CLEANUP_OWNERS: return False
 for r in rows:
  if r.get('passed') is not True or r.get('drained') is not True or r.get('blocked_prior_error') is not False: return False
  exp,evs=cleanup_events(r['owner']),r.get('events')
  if not isinstance(evs,list) or len(evs)!=len(exp): return False
  for e,(s,i,p) in zip(evs,exp):
   if not isinstance(e,dict) or e.get('step')!=s or not _I(e.get('index')) or e['index']!=i or not _I(e.get('status')) or e['status']!=0 or e.get('performed') is not p: return False
 return True

def _vdev(d,idx=None):
 if not isinstance(d,dict) or not _HX(d.get('uuid'),32) or d.get('major')!=12 or d.get('minor')!=0 or any(not _I(d.get(k)) or d[k]<=0 for k in ('runtime','driver')): return False
 return idx is None or (_I(d.get('index')) and d['index']==idx and isinstance(d.get('name'),str) and bool(d['name']) and _I(d.get('mem_free_bytes')) and _I(d.get('mem_total_bytes')) and 0<=d['mem_free_bytes']<=d['mem_total_bytes'] and d['mem_total_bytes']>0)

def validate_numeric(num,expected_gpus=1):
 if not complete_coverage(num) or not validate_cleanup(num): return False
 if num.get('schema')!=1 or num.get('kind')!='native_cuda_numerical' or num.get('complete') is not True or num.get('passed') is not True or num.get('fatal')!='' or num.get('atol')!=.015 or num.get('rtol')!=.015 or not _vdev(num.get('device')): return False
 if expected_gpus>1 or 'devices_before' in num or 'devices_after' in num:
  if not _I(num.get('expected_gpus')) or num['expected_gpus']!=expected_gpus or not _I(num.get('visible_gpus')) or num['visible_gpus']!=expected_gpus: return False
  for k in ('devices_before','devices_after'):
   ds=num.get(k)
   if not isinstance(ds,list) or len(ds)!=expected_gpus or any(not _vdev(d,i) for i,d in enumerate(ds)): return False
 for r in num['cases']:
  if r.get('passed') is not True: return False
  nm=r['name']
  if nm=='native_rejections_no_output_mutation':
   if r.get('actual_status')!=[4,7,9,6,12] or r.get('expected_status')!=[4,7,9,6,12] or r.get('output_unchanged') is not True: return False
   continue
  if nm=='two_graphs_disjoint_writable_storage':
   if r.get('replays_per_graph')!=16: return False
   continue
  if nm=='quant_zero_tails_small_normal':
   if not (paired(r,'actual','reference',896,0,0,True) and paired(r,'scale_actual','scale_reference',27,0,1e-6) and r.get('guards_ok') is True): return False
   continue
  if nm.startswith('eager_'):
   i=int(nm.split('_')[-1]); sh,sd,ep,cc=EAGER[i],i+1,0,EAGER_COUNTERS[i]
  else:
   f8=int(nm.startswith('graph_fp8_')); sh=(3,48,2080 if f8 else 3136,1,f8,1-f8,0,3); sd,ep,cc=(202 if f8 else 101),int(nm.split('_')[-1])+(3 if f8 else 0),(1 if f8 else 2)
  if any(not _I(r.get(k)) or r[k]!=v for k,v in zip(('m','n','k','groups','input_fp8','folded','swiglu','split_k'),sh)): return False
  m,n,k,g,f8,_,sw,_=sh
  if r.get('seed')!=sd or r.get('epoch')!=ep: return False
  cnt=m*g*(n//2 if sw else n)
  if not paired(r,'actual','reference',cnt,.015,.015): return False
  bs=r.get('output_bf16_bits')
  if not isinstance(bs,list) or len(bs)!=cnt or any(not _I(x) or not 0<=x<=65535 for x in bs) or any(struct.unpack('<f',struct.pack('<I',b<<16))[0]!=v for b,v in zip(bs,r['actual'])): return False
  if any(not _I(r.get(x)) or r[x]!=0 for x in ('mismatches','nonfinite')) or any(r.get(x) is not True for x in ('guards_ok','padding_ok')) or not finite_array([r.get('max_abs'),r.get('max_rel')],2): return False
  c=r.get('counters')
  if not isinstance(c,list) or len(c)!=cc or any(not _I(x) or x!=0 for x in c): return False
  if f8 and (r.get('quant_exact') is not True or not paired(r,'quant_actual','quant_reference',m*g*k+(m-1)*8,0,0,True) or not paired(r,'scale_actual','scale_reference',m*g*k//32,0,1e-6)): return False
 return True

def validate_source_binding(m):
 return (_HX(m.get('commit'),40) and m.get('provenance')=='git_head_exact_blob_comparison' and m.get('source_prefix')==''
  and m.get('source_matches_commit') is True and m.get('submission_ready') is True and m.get('development_worktree_clean') is True
  and m.get('source_commit_mismatches')==[] and all(v.get('repository_path')==k for k,v in m['files'].items()))

def run_command(argv,timeout,cwd):
 t0=time.monotonic()
 rec={'argv':list(map(str,argv)),'exit_code':None,'timed_out':False,'raw_log':'','truncated':False,'evidence_complete':True}
 log,proc,ph=bytearray(),None,'subprocess_launch'
 try:
  proc=subprocess.Popen(argv,cwd=cwd,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,start_new_session=True)
  ph='subprocess_wait'
  with selectors.DefaultSelector() as sel:
   sel.register(proc.stdout,selectors.EVENT_READ)
   while sel.get_map():
    if time.monotonic()-t0>=timeout: rec['timed_out']=True; os.killpg(proc.pid,signal.SIGKILL); break
    for key,_ in sel.select(min(.1,max(0,timeout-(time.monotonic()-t0)))):
     d=os.read(key.fileobj.fileno(),65536)
     if not d: sel.unregister(key.fileobj); continue
     rm=LOG_LIMIT-len(log); log.extend(d[:rm])
     if len(d)>rm: rec['truncated']=True
   try: proc.wait(timeout=max(.001,timeout-(time.monotonic()-t0)))
   except subprocess.TimeoutExpired: rec['timed_out']=True; os.killpg(proc.pid,signal.SIGKILL); proc.wait(timeout=5)
  rec['exit_code']=proc.returncode
 except (OSError,subprocess.TimeoutExpired) as err:
  rec['error']='subprocess launch failed' if proc is None else 'subprocess collection failed'
  rec['diagnostic']=safe_exception(err,ph)
 finally:
  if proc is not None:
   for fn in (lambda:os.killpg(proc.pid,signal.SIGKILL),lambda:(proc.wait(timeout=5),proc.stdout.close())):
    try: fn()
    except ProcessLookupError: pass
    except (OSError,subprocess.TimeoutExpired) as err: rec['error']='process cleanup failed'; rec.setdefault('cleanup_diagnostics',[]).append(safe_exception(err,'process_cleanup'))
  rec.update(started=proc is not None,elapsed_seconds=time.monotonic()-t0,raw_log=log.decode('utf-8',errors='replace'))
  rec['evidence_complete']=not (rec['truncated'] or rec['timed_out'] or 'error' in rec)
 return rec

def _write_result_bytes(output,result,require_sync=True):
 output.mkdir(parents=True,exist_ok=True)
 enc=lambda obj:json.dumps(obj,ensure_ascii=False,allow_nan=False).encode()
 data=enc(result)
 if len(data)>OUTPUT_LIMIT:
  result.update(passed=False,evidence_complete=False,collection_complete=False,failure_category='evidence_truncated',failure_reason='output limit',numeric=None)
  result.pop('numeric_raw',None); data=enc(result)
 if len(data)>OUTPUT_LIMIT:
  data=enc({'schema':1,'kind':'native_cuda_gpu_job','passed':False,'evidence_complete':False,'collection_complete':False,'graph_cleanup_qualified':False,'failure_category':'evidence_truncated','failure_reason':'output limit','commands':[],'numeric':None})
 fd,tmp=tempfile.mkstemp(prefix='.r.',dir=output)
 try:
  with os.fdopen(fd,'wb') as f:
   f.write(data); f.flush()
   if require_sync: os.fsync(f.fileno())
  os.replace(tmp,output/'result.json')
  if require_sync:
   d=os.open(output,os.O_RDONLY|getattr(os,'O_DIRECTORY',0))
   try: os.fsync(d)
   finally: os.close(d)
 finally: Path(tmp).unlink(missing_ok=True)

def write_result(output,result): return _write_result_bytes(output,result,require_sync=True)

def numeric_failure(num):
 if num is None: return 'missing_evidence','missing'
 if not isinstance(num,dict): return 'invalid_evidence','invalid'
 cl=num.get('cleanup')
 if isinstance(cl,list) and any(isinstance(o,dict) and isinstance(o.get('events'),list) and any(isinstance(e,dict) and _I(e.get('status')) and e['status']!=0 for e in o['events']) for o in cl): return 'observed_cleanup_failure','cleanup'
 if num.get('fatal'): return 'native_runtime_failure','fatal'
 rows=num.get('cases')
 if isinstance(rows,list):
  for r in rows:
   if not isinstance(r,dict): continue
   if (_I(r.get('mismatches')) and r['mismatches']>0) or (_I(r.get('nonfinite')) and r['nonfinite']>0):
    a,b,bs=r.get('actual'),r.get('reference'),r.get('output_bf16_bits')
    if (isinstance(a,list) and a and finite_array(a,len(a)) and finite_array(b,len(a)) and any(abs(x-y)>.015+.015*abs(y) for x,y in zip(a,b))) or (isinstance(a,list) and isinstance(bs,list) and len(a)==len(bs) and any(x is None and _I(y) and 0<=y<=65535 and y&0x7f80==0x7f80 for x,y in zip(a,bs))): return 'observed_numerical_failure','mismatch'
    return 'invalid_evidence','bad readback'
   if any(r.get(k) is False for k in ('guards_ok','padding_ok','quant_exact','output_unchanged')) or (isinstance(r.get('counters'),list) and r['counters'] and all(_I(x) and x>=0 for x in r['counters']) and any(r['counters'])): return 'observed_safety_failure','safety'
 if num.get('complete') is not True: return 'incomplete_evidence','incomplete'
 if rows is None or cl is None or any(k not in num for k in ('cleanup_complete','cleanup_incomplete','cleanup_owners','graph_cleanup_qualified')): return 'missing_evidence','summary'
 if isinstance(rows,list) and any(isinstance(r,dict) and isinstance(r.get('name'),str) and r['name'].startswith(('eager_','graph_')) and any(k not in r for k in ('actual','reference','output_bf16_bits','counters','mismatches','nonfinite','padding_ok','guards_ok')) for r in rows): return 'missing_evidence','case field'
 if (isinstance(rows,list) and len(rows)<len(EXPECTED_CASES)) or (isinstance(cl,list) and len(cl)<len(CLEANUP_OWNERS)): return 'incomplete_evidence','coverage'
 return 'invalid_evidence','invalid'

def main(argv=None):
 ap=argparse.ArgumentParser(); ap.add_argument('--source',type=Path,required=True); ap.add_argument('--output',type=Path,default=Path('/output')); ap.add_argument('--deadline',type=float)
 args=ap.parse_args(argv); t0=time.monotonic()
 res={'schema':1,'kind':'native_cuda_gpu_job','passed':False,'evidence_complete':False,'collection_complete':False,'terminal':False,'execution_outcome':'not_started','failure_category':None,'failure_reason':None,'failure_phase':None,'commands':[],'diagnostics':[],'stage_states':{s:'not_started' for s in ('configure','build','test')},'case_observation':{'reported_count':None,'validated_count':None},'source_manifest':None,'numeric':None,'graph_cleanup_qualified':False,'cuda_visible_devices':os.environ.get('CUDA_VISIBLE_DEVICES')}
 ph,cand,intr='source_admission',False,False
 def persist():
  res['phase']=ph; res['elapsed_seconds']=time.monotonic()-t0
  try: write_result(args.output,res)
  except Exception as err: res['diagnostics'].append(safe_exception(err,'result_persistence')); raise JobFailure('persistence') from None
 try:
  persist(); src=args.source.resolve()
  if (src/'manifest.json').stat().st_size>65536: raise JobFailure('manifest_size')
  man=strict_json((src/'manifest.json').read_text())
  if man.get('kind')!='native_cuda_source_snapshot' or set(man.get('files',{}))!=SOURCE_FILES: raise JobFailure('whitelist')
  res['source_manifest']=man
  for nm,md in man['files'].items():
   rel=Path(nm)
   if rel.is_absolute() or '..' in rel.parts: raise JobFailure('source_path')
   p=src/rel
   if any(x.is_symlink() for x in (p,*p.parents) if x!=src.parent) or not p.is_file() or src not in p.resolve().parents: raise JobFailure('source_file')
   if not 0<=md['bytes']<=2*1024*1024 or p.stat().st_size!=md['bytes']: raise JobFailure('source_size')
   if hashlib.sha256(p.read_bytes()).hexdigest()!=md['sha256']: raise JobFailure('source_hash')
  if not validate_source_binding(man): raise JobFailure('source_binding')
  bd=man.get('job_budget_seconds',1740)
  if type(bd) not in (int,float) or not 0<bd<=1740: bd=1740
  dl=min(args.deadline if args.deadline is not None else t0+bd,t0+bd)
  if not math.isfinite(dl): raise JobFailure('deadline')
  eg=man.get('requested_gpu_count',1)
  if not _I(eg) or not 1<=eg<=64: raise JobFailure('gpu_count')
  args.output.mkdir(parents=True,exist_ok=True); tr=os.environ.get('TMPDIR')
  if not tr or not Path(tr).is_dir(): raise JobFailure('scratch_missing')
  if Path(tr).resolve()==args.output.resolve() or args.output.resolve() in Path(tr).resolve().parents: raise JobFailure('scratch_output')
  ph='scratch_setup'; persist()
  with tempfile.TemporaryDirectory(prefix='ominix-gemv-build-',dir=tr) as sc:
   bld=Path(sc); nump=bld/'numeric.json'
   tcmd=[str(bld/'test_gemv_cuda')]+(['--expected-gpus',str(eg)] if eg>1 else [])+['--output',str(nump)]
   for stg,cap,cmd in (('configure',120,['cmake','-S',str(src),'-B',str(bld),'-DOMINIX_BUILD_CUDA=ON','-DOMINIX_BUILD_GPU_TESTS=ON','-DBUILD_TESTING=OFF','-DCMAKE_BUILD_TYPE=Release']),('build',1260,['cmake','--build',str(bld),'--target','test_gemv_cuda','--parallel','2']),('test',300,tcmd)):
    rem=dl-time.monotonic()-10
    if rem<=0: res.update(failure_category='budget_exhausted',failure_reason='budget',failure_phase='budget_check'); break
    ph=stg; res['execution_outcome']='in_progress'; res['stage_states'][stg]='running'
    res['commands'].append({'stage':stg,'argv':list(map(str,cmd)),'state':'running','started':None,'exit_code':None,'timed_out':None,'evidence_complete':False,'raw_log':'','truncated':False})
    persist(); rec=run_command(cmd,min(cap,rem),src); rec['stage']=stg
    started=rec.get('started',rec.get('exit_code') is not None)
    st='interrupted' if rec.get('timed_out') else 'not_started' if not started else 'failed' if rec.get('exit_code')!=0 or not rec.get('evidence_complete') else 'completed'
    rec['state']=st; res['commands'][-1]=rec; res['stage_states'][stg]=st
    if st!='completed':
     cat='interrupted' if rec.get('timed_out') else 'launch_failure' if not started else 'evidence_truncated' if rec.get('truncated') else 'collection_error' if not rec.get('evidence_complete') or (stg=='test' and rec.get('exit_code')==3) else 'command_failure'
     outc='interrupted' if rec.get('timed_out') else 'not_started' if not started and not any(c.get('started') or c.get('exit_code') is not None for c in res['commands'][:-1]) else 'failed'
     res.update(failure_category=cat,failure_reason='stage failed',failure_phase=stg,execution_outcome=outc)
    persist()
    if st!='completed': break
   if all(res['stage_states'][s]=='completed' for s in ('configure','build','test')): res['execution_outcome']='completed'
   ph='numeric_collection'; persist()
   if nump.exists():
    if nump.stat().st_size>NUMERIC_LIMIT: res.update(failure_category='evidence_truncated',failure_reason='numeric limit',failure_phase=ph)
    else:
     raw=nump.read_bytes().decode('utf-8',errors='replace')
     try: res['numeric']=strict_json(raw)
     except ValueError as err: res['numeric_raw']=raw; res.update(failure_category='invalid_evidence',failure_reason='invalid JSON',failure_phase=ph); res['diagnostics'].append(safe_exception(err,ph))
   num=res['numeric']; valid=validate_numeric(num,expected_gpus=eg)
   if isinstance(num,dict) and isinstance(num.get('cases'),list): res['case_observation']['reported_count']=len(num['cases'])
   if valid: res['case_observation']['validated_count']=len(EXPECTED_CASES)
   else:
    cat,rsn=numeric_failure(num); res['native_evidence_outcome']=cat
    if res['failure_category'] is None or (res['failure_category']=='command_failure' and cat.startswith('observed_')): res.update(failure_category=cat,failure_reason=rsn,failure_phase=ph)
   cand=valid and len(res['commands'])==3 and all(c.get('evidence_complete') is True and c.get('exit_code')==0 for c in res['commands']) and res['failure_category'] is None
   persist(); ph='scratch_cleanup'; persist()
  res['collection_complete']=res['failure_category'] not in ('collection_error','evidence_truncated')
  cand=cand and res['failure_category'] is None and res['numeric'] is not None
  res.update(passed=cand,evidence_complete=cand)
  if all(res['stage_states'][s]=='completed' for s in ('configure','build','test')): res['execution_outcome']='completed'
 except (Exception,KeyboardInterrupt) as err:
  res.update(passed=False,evidence_complete=False,collection_complete=False,failure_phase=ph)
  res['diagnostics'].append(safe_exception(err,ph)); intr=isinstance(err,KeyboardInterrupt)
  if ph in res['stage_states'] and (res['stage_states'][ph]=='running' or intr):
   res['stage_states'][ph]='interrupted'; res['commands'][-1]['state']='interrupted'; res['execution_outcome']='interrupted'
  if intr: res.update(execution_outcome='interrupted',failure_category='interrupted',failure_reason='interrupted')
  elif isinstance(err,JobFailure) and err.code in FAILURES: res['failure_category'],res['failure_reason']=FAILURES[err.code]
  else: res.update(failure_category='collection_error',failure_reason='scratch cleanup failure' if ph=='scratch_cleanup' else 'collector exception')
 res.update(terminal=True,phase=ph if res['failure_category'] else 'complete',elapsed_seconds=time.monotonic()-t0)
 was_pass=bool(res['passed'])
 try: write_result(args.output,res)
 except Exception as err:
  res.update(passed=False,evidence_complete=False,collection_complete=False,failure_category='collection_error',failure_reason='result persistence failed',failure_phase='result_persistence')
  res['diagnostics'].append(safe_exception(err,'result_persistence'))
  try: write_result(args.output,res)
  except Exception as retry:
   res['diagnostics'].append(safe_exception(retry,'result_persistence'))
   if was_pass:
    res['durability_confirmed']=False
    try: _write_result_bytes(args.output,res,require_sync=False)
    except Exception as fe:
     try: (args.output/'result.json').unlink(missing_ok=True)
     except OSError: pass
     print(json.dumps({'failure_category':'collection_error','diagnostic':safe_exception(fe,'result_persistence')}),file=sys.stderr)
   print(json.dumps({'failure_category':'collection_error','diagnostic':safe_exception(retry,'result_persistence')}),file=sys.stderr)
  return 3
 return 0 if res['passed'] else 130 if intr else 1

if __name__=='__main__': raise SystemExit(main())
