import sys
import unittest
from pathlib import Path

import torch
root=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(root/'python'),str(root)]
from ominix_cuda import pack_weights,residual_gate
from reference.gate import reference


@unittest.skipUnless(torch.cuda.is_available(),'CUDA required')
class Gate(unittest.TestCase):
    def test_reference_and_stream(self):
        torch.manual_seed(1214)
        stream=torch.cuda.Stream()
        with torch.cuda.stream(stream):
            for t,d in [(0,127),(1,127),(3,129),(16,5120),(129,5120)]:
                for dtype in [torch.bfloat16,torch.float32]:
                    x,kv,q,k=[torch.randn(*s,dtype=dtype) for s in [(t,4,d),(t,5*d),(4,d),(4,d)]]
                    ids=torch.arange(t)%9
                    for mask in [None,ids]:
                        expected=reference(x,kv,q,k,mask)
                        y=residual_gate(x.cuda(),kv.cuda(),pack_weights(q.cuda(),k.cuda()),
                                        ids=None if mask is None else ids.cuda(),skip_id=7)
                        torch.testing.assert_close(y.cpu(),expected,atol=0.016 if dtype==torch.bfloat16 else 3e-5,rtol=0.008 if dtype==torch.bfloat16 else 1e-4)
                        if mask is not None:
                            self.assertTrue(torch.equal(y.cpu()[ids==7],x[ids==7]))

    def test_graph(self):
        x=torch.randn(4,4,5120,device='cuda')
        kv=torch.randn(4,5*5120,device='cuda')
        w=torch.randn(4,5120,device='cuda')
        s=torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            residual_gate(x,kv,w)
        torch.cuda.current_stream().wait_stream(s)
        g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            y=residual_gate(x,kv,w)
        x.fill_(0.125)
        g.replay()
        self.assertTrue(torch.equal(y,residual_gate(x,kv,w)))
        with self.assertRaises(ValueError):
            residual_gate(x,kv[:,:2],w)


if __name__=='__main__':
    unittest.main(verbosity=2)
