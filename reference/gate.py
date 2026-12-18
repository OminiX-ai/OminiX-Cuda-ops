"""Pure PyTorch CPU oracle. Inputs never share code with the Triton implementation."""
import torch


def reference(x, kv, q, k, ids=None):
    t,h,d=x.shape
    val=kv[:,h*d:].float().unsqueeze(1)
    key=kv[:,:h*d].float().reshape(t,h,d)
    a=x.float()
    dot=(a*(q.float()*k.float())*key).sum(-1)
    norm=(a.square().mean(-1)+1e-20).rsqrt()*(key.square().mean(-1)+1e-20).rsqrt()
    projected=dot*norm*(d**-0.5)
    scale=torch.copysign(projected.abs().clamp_min(1e-6).sqrt(),projected).sigmoid()
    result=(a+scale.unsqueeze(-1)*val).to(x.dtype)
    return result if ids is None else torch.where((ids==7)[:,None,None],x,result)
