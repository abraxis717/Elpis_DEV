"""R7A candidates: same associative backend, order-sensitive compression and optional nonlinear query head."""
import torch
from torch import nn
from torch.nn import functional as F
from associative import AssociativeHARP
from backend import need

class OrderHARP(AssociativeHARP):
    def __init__(self,capacity=32,ordered=True,nonlinear=False):
        super().__init__(capacity); self.ordered=ordered; self.nonlinear=nonlinear
        if ordered:
            self.byte_pos=nn.Parameter(torch.empty(8,32)); nn.init.normal_(self.byte_pos,mean=1.,std=.25)
        if nonlinear:
            self.query_hidden=nn.Sequential(nn.LayerNorm(128),nn.Linear(128,256),nn.SiLU(),nn.Linear(256,32,bias=False))
            nn.init.zeros_(self.query_hidden[-1].weight)
    def encode_page(self,ids,mask):
        if not self.ordered:return super().encode_page(ids,mask)
        x=self.embed(ids.long()).reshape(-1,4,8,32);m=mask.reshape(-1,4,8)
        t=(x*self.byte_pos*m[...,None]).sum(2)/m.sum(2,keepdim=True).clamp_min(1)
        return self._pool(t,m.any(2))
    def project_query(self,z):
        q=self.query_proj(z)
        if self.nonlinear:q=q+self.query_hidden(z)
        return F.normalize(q,dim=-1,eps=1e-8)

def make(cap,state,ordered,nonlinear=False):
    h=OrderHARP(cap,ordered,nonlinear).eval();h.load_state_dict(state,strict=True);return h

def migrate(state,ordered,nonlinear=False):
    h=OrderHARP(32,ordered,nonlinear);own=h.state_dict();need(set(state)<=set(own),'migration source keys');own.update(state);h.load_state_dict(own,strict=True);return h
