"""Exact Attention operator extracted from authenticated HARP M0 model.py."""
from torch import nn
from torch.nn import functional as F
class Attention(nn.Module):
    def __init__(self,width,heads):
        super().__init__()
        if width%heads: raise ValueError('head geometry')
        self.heads=heads; self.width=width
        self.q=nn.Linear(width,width,bias=False); self.k=nn.Linear(width,width,bias=False)
        self.v=nn.Linear(width,width,bias=False); self.o=nn.Linear(width,width,bias=False)
    def forward(self,q,kv,bias=None):
        def split(x): return x.reshape(x.shape[0],x.shape[1],self.heads,self.width//self.heads).transpose(1,2)
        y=F.scaled_dot_product_attention(split(self.q(q)),split(self.k(kv)),split(self.v(kv)),attn_mask=bias,dropout_p=0.)
        return self.o(y.transpose(1,2).reshape(q.shape[0],q.shape[1],self.width))

