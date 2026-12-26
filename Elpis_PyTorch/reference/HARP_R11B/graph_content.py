"""Frozen CPU singleton operator graph; PyTorch only, no copied weights or new parameters."""
import torch, threading, time
from typing import List, Tuple
from torch.nn import functional as F
from hot_content import HotHARP
from path_content import make_variant
from backend import need

@torch.jit.script
def page_graph(ids:torch.Tensor,mask:torch.Tensor,weights:List[torch.Tensor])->torch.Tensor:
    # Identical operator ordering to OrderHARP.encode_page and HARP._pool.
    x=F.embedding(ids.long(),weights[0]).reshape(-1,4,8,32);m=mask.reshape(-1,4,8)
    t=(x*weights[1]*m[...,None]).sum(2)/m.sum(2,keepdim=True).clamp_min(1)
    live=m.any(2);z=t+weights[2];u=F.rms_norm(z,[32],weights[3])
    q=F.linear(u,weights[4]).reshape(-1,4,4,8).transpose(1,2)
    k=F.linear(u,weights[5]).reshape(-1,4,4,8).transpose(1,2)
    v=F.linear(u,weights[6]).reshape(-1,4,4,8).transpose(1,2)
    a=F.scaled_dot_product_attention(q,k,v,attn_mask=live[:,None,None,:],dropout_p=0.)
    z=z+F.linear(a.transpose(1,2).reshape(-1,4,32),weights[7])
    z=z+F.linear(F.silu(F.linear(F.rms_norm(z,[32],weights[3]),weights[8])),weights[9])
    return (z*live[...,None]).sum(1)/live.sum(1,keepdim=True).clamp_min(1)

@torch.jit.script
def assign_graph(key:torch.Tensor,codebook:torch.Tensor,offset:List[int])->torch.Tensor:
    # same multiply/sum as ContentHARP.assign; singleton contiguous children.
    idx=0
    for off in offset:
        lo=off+idx*4
        idx=idx*4+int((codebook[lo:lo+4]*key).sum(-1).argmax())
    return torch.tensor([idx],dtype=torch.long,device=key.device)

class GraphHARP(HotHARP):
    def bind_graph(self):
        need(not self.started and not hasattr(self,"_guard_modules"),"graph bind only before prefill")
        # Parameter references live in the original modules; no second registered model.
        self._guard_modules=tuple((m,tuple(m._modules.items()),tuple(m._parameters.items())) for m in self.modules())
        self._guard_params=tuple(self.parameters());self._guard_versions=tuple(p._version for p in self._guard_params)
        self._page_weights=[self.embed.weight,self.byte_pos,self.pos,self.page_norm.weight,self.page_att.q.weight,self.page_att.k.weight,self.page_att.v.weight,self.page_att.o.weight,self.page_ff[0].weight,self.page_ff[2].weight]
    def _live(self):
        need(threading.get_ident()==self.owner and not self.poison,'owner poisoned or wrong thread')
        if self.started:
            # Detect module/parameter replacement as well as ordinary in-place version changes.
            for m,children,params in self._guard_modules:
                need(len(m._modules)==len(children) and len(m._parameters)==len(params),'model structure changed')
                need(all(m._modules.get(k) is v for k,v in children) and all(m._parameters.get(k) is v for k,v in params),'model identity changed')
            need(self._guard_versions==tuple(p._version for p in self._guard_params),'weights changed; new explicit context required')
    def encode_page(self,ids,mask):
        if len(ids)==1 and not self.training and not torch.is_grad_enabled():return page_graph(ids,mask,self._page_weights)
        return super().encode_page(ids,mask)
    def assign(self,key):
        if len(key)==1 and not torch.is_grad_enabled():return assign_graph(key,self.codebook,self.offset)
        return super().assign(key)

def make_graph(cap,base,centers,depth=8):
    h=make_variant(GraphHARP,cap,base,centers,depth);h.bind_graph();return h
