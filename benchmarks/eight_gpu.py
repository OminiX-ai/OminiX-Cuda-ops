"""Foreground SM120 screening on eight exclusive GPUs. Record raw CUDA events."""
import argparse
import json
import os
from pathlib import Path
import statistics
import time

ROWS = (1, 6, 16, 96, 128, 512, 768, 8192)
WIDTH = 5120


def samples(torch, op, repeats, sync=None):
    for _ in range(8):
        op()
    torch.cuda.synchronize()
    times = []
    for _ in range(11):
        if sync is not None:
            sync()
            torch.cuda.synchronize()
        start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        start.record()
        for _ in range(repeats):
            op()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) * 1000 / repeats)
    return dict(repeats=repeats, us=times, median_us=statistics.median(times))


def gather(root):
    ranks = [json.loads((root / f"rank{i}.json").read_text()) for i in range(8)]
    if [r['rank'] for r in ranks] != list(range(8)) or len({r["mode"] for r in ranks}) != 1:
        raise ValueError('inconsistent rank set')
    result = {}
    for n in ROWS:
        cells = [r["reduce"][str(n)] for r in ranks]
        if not all(x["exact"] and len(x["us"]) == 11 for x in cells):
            raise ValueError("invalid collective")
        result[n] = statistics.median(max(v) for v in zip(*(x["us"] for x in cells), strict=True))
    return dict(mode=ranks[0]["mode"], slowest_rank_median_us=result,
                copy_GBs=[r["copy_GBs"] for r in ranks], bf16_TFLOPs=[r["bf16_TFLOPs"] for r in ranks],
                graph_kernels=[r.get("graph_kernels") for r in ranks])


def worker(root):
    import torch
    import torch.distributed as dist
    rank = int(os.environ["LOCAL_RANK"])
    if not (int(os.environ["WORLD_SIZE"]) == torch.cuda.device_count() == 8 and
            torch.cuda.get_device_capability(rank) == (12, 0)):
        raise RuntimeError("requires 8 exclusive SM120 GPUs")
    torch.cuda.set_device(rank)
    torch.manual_seed(1214)
    dist.init_process_group("nccl", device_id=torch.device("cuda",rank))
    mode = os.environ.get("NCCL_P2P_READ_ENABLE","unset")
    record = dict(rank=rank, mode=mode, utc_s=time.time(), torch=torch.__version__,
                  cuda=torch.version.cuda, nccl=torch.cuda.nccl.version(),
                  device=torch.cuda.get_device_name(rank),
                  peer=[j != rank and torch.cuda.can_device_access_peer(rank,j) for j in range(8)],
                  reduce={})
    try:
        dev = torch.device("cuda",rank)
        if mode == "unset":
            # Capture and replay a real GPU matmul for the profiler availability test.
            a = torch.randn(512,512,device=dev,dtype=torch.bfloat16)
            c = torch.empty_like(a)
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(4):
                    torch.mm(a,a,out=c)
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                torch.mm(a,a,out=c)
            try:
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
                    graph.replay()
                    torch.cuda.synchronize()
                record["graph_kernels"] = sum('CUDA' in str(e.device_type) for e in prof.events())
            except RuntimeError as e:
                record["profiler_error"] = str(e)[:140]
        dist.barrier()
        x=torch.ones(256*1024**2, dtype=torch.uint8,device=dev)
        y=torch.empty_like(x)
        record["copy"]=samples(torch,lambda: y.copy_(x),12)
        record["copy_GBs"]=2*x.numel()/record["copy"]["median_us"]/1e3
        assert torch.equal(x,y)
        del x,y
        d=4096
        a=torch.randn(d,d,dtype=torch.bfloat16,device=dev)
        b=torch.randn_like(a)
        c=torch.empty_like(a)
        record["mm"]=samples(torch,lambda: torch.mm(a,b,out=c),12)
        record["bf16_TFLOPs"]=2*d**3/record["mm"]["median_us"]/1e6
        for n in ROWS:
            x=torch.full((n,WIDTH),float(rank+1),dtype=torch.bfloat16,device=dev)
            dist.all_reduce(x)
            exact=bool((x==36).all().item())
            x.zero_()
            item=samples(torch,lambda: dist.all_reduce(x),32 if n<=128 else 8,dist.barrier)
            record["reduce"][n]=dict(**item, exact=exact, payload_bytes=x.numel()*x.element_size())
        (root/f"rank{rank}.json").write_text(json.dumps(record,indent=2))
        dist.barrier()
        if rank==0:
            result=gather(root)
            (root/"summary.json").write_text(json.dumps(result,indent=2))
            print(json.dumps(result))
    finally:
        dist.destroy_process_group()


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("--summary",action="store_true")
    args=parser.parse_args()
    if args.summary:
        print(json.dumps(gather(args.root)))
    else:
        worker(args.root)

