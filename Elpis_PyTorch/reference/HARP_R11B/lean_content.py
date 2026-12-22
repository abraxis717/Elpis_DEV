"""R8G: preserve all frozen-parameter guard checks, reduce Python overhead."""
import threading
from typing import List
import torch
from torch.nn import functional as F
from fused_content import FusedHARP
from graph_content import page_graph
from path_content import make_variant
from backend import need
from reentry import View

@torch.jit.script
def evidence_graph(ids:torch.Tensor,weights:List[torch.Tensor],proj:torch.Tensor)->torch.Tensor:
    n=ids.size(1);m=(torch.arange(32,device=ids.device)[None,:]<n).expand(ids.size(0),-1)
    return F.linear(page_graph(F.pad(ids,(0,32-n)),m,weights),proj).tanh()

@torch.jit.script
def cue_graph(ids:torch.Tensor,weights:List[torch.Tensor])->torch.Tensor:
    n=ids.size(1);m=(torch.arange(32,device=ids.device)[None,:]<n).expand(ids.size(0),-1)
    return F.normalize(page_graph(F.pad(ids,(0,32-n)),m,weights),p=2.,dim=-1,eps=1e-8)

class LeanHARP(FusedHARP):
    def bind_graph(self):
        super().bind_graph();self.stats.update(lean_evidence_calls=0,lean_cue_calls=0,lean_appends=0)
    def _live(self):
        # Same checks at every invocation, no skipping nested guards.
        if threading.get_ident()!=self.owner or self.poison:raise ValueError('owner poisoned or wrong thread')
        if self.started:
            for m,children,params in self._guard_modules:
                mc,mp=m._modules,m._parameters
                if len(mc)!=len(children) or len(mp)!=len(params):raise ValueError('model structure changed')
                for k,v in children:
                    if mc.get(k) is not v:raise ValueError('model identity changed')
                for k,v in params:
                    if mp.get(k) is not v:raise ValueError('model identity changed')
            for p,v in zip(self._guard_params,self._guard_versions):
                if p._version!=v:raise ValueError('weights changed; new explicit context required')
    def encode_evidence(self,ids):
        if ids.ndim==2 and len(ids)==1 and 0<ids.shape[1]<=32 and not self.training and not torch.is_grad_enabled():
            self.stats['lean_evidence_calls']+=1
            return evidence_graph(ids,self._page_weights,self.code_proj.weight)
        return super().encode_evidence(ids)
    def cue_key(self,ids):
        if ids.ndim==2 and len(ids)==1 and 0<ids.shape[1]<=32 and not self.training and not torch.is_grad_enabled():
            self.stats['lean_cue_calls']+=1
            return cue_graph(ids,self._page_weights)
        return super().cue_key(ids)
    @torch.no_grad()
    def append_committed(self,x):
        self._live();self._bytes(x,True);need(self.started,'prefill boundary')
        old=self.v;start=old.watermark;end=start+1;floor=max(0,((end+31)//32-self.n)*32);i=(start//32)%self.n;p=start%self.capacity;lo=i*32;off=start%32
        self._pending_end=end
        try:
            self.raw[p]=x.reshape(-1)[0].to(torch.uint8);self.source[p]=-1
            if off<31:self.raw[p+1:lo+32]=0;self.source[p+1:lo+32]=0
            # Same page encoder and validity mask, with direct contiguous page slicing.
            mask=torch.arange(32,device=x.device)[None,:]<=off
            self.bank(0)[i]=self.encode_page(self.raw[lo:lo+32][None,:],mask)[0];self.valid(0)[i]=True;self.tags[i]=start//32
            self.stats['page_encodes']+=1;self._parents(torch.tensor([i],device=x.device,dtype=torch.long))
            while self.source_head<len(self.source_order):
                s=self.source_order[self.source_head]
                if self.sources[s][1]>floor:break
                del self.sources[s];self.source_head+=1
            self.v=View(old.epoch+1,end,floor,old.revision,end%32);self._version=tuple(p._version for p in self._guard_params);self.stats['committed_appends']+=1;self.stats['singleton_appends']+=1;self.stats['lean_appends']+=1;return self.v
        except BaseException:self.poison=True;raise
        finally:self._pending_end=None

def make_lean(cap,base,centers,depth=8):
    h=make_variant(LeanHARP,cap,base,centers,depth);h.bind_graph();return h
