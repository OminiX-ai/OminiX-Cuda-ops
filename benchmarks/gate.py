"""Compare unmodified SGLang and the packed candidate with identical inputs."""
import json, statistics, sys
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'python'))
from ominix_cuda import pack_weights,residual_gate
from sglang.kernels.ops.embeddings.engram_gate import fused_engram_gate


def timing(fn):
    for _ in range(8):
        fn()
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(64):
            fn()
    times=[]
    for _ in range(11):
        a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        a.record()
        graph.replay()
        b.record()
        b.synchronize()
        times.append(a.elapsed_time(b)*1000/64)
    return times


torch.manual_seed(1214)
for t in (1,16,128,2048):
    d=5120
    a,kv,q,k=[torch.randn(*s,dtype=torch.bfloat16,device='cuda') for s in ((t,4,d),(t,5*d),(4,d),(4,d))]
    w=pack_weights(q,k)
    base=lambda:fused_engram_gate(a,kv,q,k,1e-20,1e-6)
    std=base()
    for n,fn in [('base',base)]+[(n,lambda n=n:residual_gate(a,kv,w,warps=n)) for n in (4,8,2)]:
        exact=torch.equal(std,fn())
        vals=timing(fn)
        print(json.dumps(dict(tokens=t,warps=n,exact=exact,us=vals,median_us=statistics.median(vals))),flush=True)
