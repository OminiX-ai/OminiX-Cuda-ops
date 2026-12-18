"""Inference-only fused normalized dot gate for shared residual values."""
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _gate(A, KV, W, Out, Ids, skip_id, width: tl.constexpr, heads: tl.constexpr,
          eps: tl.constexpr, floor: tl.constexpr, block: tl.constexpr, skip: tl.constexpr):
    r = tl.program_id(0)
    sample = r // heads
    h = r % heads
    col = tl.arange(0, block)
    valid = col < width
    start = sample * (heads + 1) * width
    offset = r * width + col
    q = tl.load(A + offset, valid, 0.).to(tl.float32)
    k = tl.load(KV + start + h*width + col, valid, 0.).to(tl.float32)
    scale = tl.load(W + h*width + col, valid, 0.)
    norm = tl.rsqrt(tl.sum(q*q,0)/width + eps) * tl.rsqrt(tl.sum(k*k,0)/width + eps)
    d = tl.sum((q*scale)*k,0) * norm * (width**-0.5)
    s = tl.sigmoid(libdevice.copysign(tl.sqrt(tl.maximum(tl.abs(d), floor)), d))
    v = tl.load(KV + start + heads*width + col, valid, 0.).to(tl.float32)
    y = q + s*v
    if skip:
        y = tl.where(tl.load(Ids+sample)==skip_id, q, y)
    tl.store(Out + offset, y, valid)


def pack_weights(q, k):
    if q.ndim != 2 or q.shape != k.shape or not q.is_cuda or q.device != k.device:
        raise ValueError("need two [heads,width] weights on the same GPU")
    if any(t.dtype not in (torch.bfloat16,torch.float32) for t in (q,k)):
        raise TypeError("BF16/FP32 required")
    return (q.float() * k.float()).contiguous()


def residual_gate(a, kv, weights, eps=1e-20, floor=1e-6, ids=None, skip_id=None, warps=4):
    if not a.is_cuda or a.ndim!=3 or a.dtype not in (torch.bfloat16,torch.float32):
        raise ValueError("expected a CUDA BF16/FP32 tensor [tokens,heads,width]")
    t,h,d=a.shape
    if not 0<d<=8192 or h<1 or kv.shape!=(t,(h+1)*d) or weights.shape!=(h,d):
        raise ValueError("shape mismatch")
    if weights.dtype!=torch.float32 or kv.dtype!=a.dtype or warps not in (2,4,8):
        raise ValueError("incorrect dtype or warp count")
    if ids is not None and (ids.shape!=(t,) or ids.dtype not in (torch.int64,torch.int32) or skip_id is None):
        raise ValueError("expected one integer id per sample and a skip_id")
    if any(z.device!=a.device or not z.is_contiguous() for z in (a,kv,weights,ids) if z is not None):
        raise ValueError("all inputs must be contiguous and on the same device")
    out=torch.empty_like(a)
    if t:
        with torch.cuda.device(a.device):
            _gate[(t*h,)](a,kv,weights,out,ids,skip_id,d,h,eps,floor,triton.next_power_of_2(d),
                          ids is not None,num_warps=warps,enable_fp_fusion=False)
    return out
