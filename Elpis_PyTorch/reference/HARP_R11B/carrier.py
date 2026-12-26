"""Proposed R7B query carrier. Same HARP state, no independent retrieval store.
Only explicit observation capture can produce a carrier. Not installed in OODA.
"""
from dataclasses import dataclass
import time
import torch
from torch import nn
from torch.nn import functional as F
from order_model import OrderHARP
from backend import need,sha,digest
from reentry import Evidence,Result

@dataclass(frozen=True,eq=False)
class Carrier:
    serial:int
    revision:int
    epoch:int
    byte_count:int
    cue_digest:str
    key:torch.Tensor
    key_digest:str

class CarrierHARP(OrderHARP):
    radius=.10
    def __init__(self,capacity=32):
        super().__init__(capacity,ordered=True,nonlinear=False)
        self.task_delta=nn.Sequential(nn.LayerNorm(128),nn.Linear(128,64),nn.SiLU(),nn.Linear(64,32,bias=False))
        nn.init.zeros_(self.task_delta[-1].weight)
        self._carrier=None;self._capture_serial=0
    def cue_key(self,ids):
        n=ids.shape[1];m=(torch.arange(32,device=ids.device)[None,:]<n).expand(len(ids),-1)
        return F.normalize(self.encode_page(F.pad(ids,(0,32-n)),m),dim=-1,eps=1e-8)
    def fused_key(self,c,z):
        # Euclidean trust region before normalization. APRA may perturb but not replace the observation key.
        d=self.task_delta(z);d=d/d.norm(dim=-1,keepdim=True).clamp_min(1.)*self.radius
        return F.normalize(c+d,dim=-1,eps=1e-8)
    @torch.no_grad()
    def capture(self,x):
        self._live();need(self.started,'capture requires prefill');self._bytes(x);need(x.shape[1]<=32,'cue bound');k=self.cue_key(x).detach().clone().contiguous();need(torch.isfinite(k).all() and k.norm()>0,'cue key invalid')
        self._capture_serial+=1;self._carrier=Carrier(self._capture_serial,self.v.revision,self.v.epoch,x.shape[1],digest(x.to(torch.uint8)),k,digest(k));return self._carrier
    def carrier_valid(self,c):
        self._live();return type(c) is Carrier and c is self._carrier and c.revision==self.v.revision and c.epoch<=self.v.epoch and c.key.shape==(1,32) and c.key.dtype==torch.float32 and c.key.device==self.raw.device and digest(c.key)==c.key_digest
    @torch.no_grad()
    def query_carrier(self,q,c,mode='fused'):
        self._live();v=self.v;self.stats['queries']+=1;n=0;pages=0;clock=time.perf_counter()
        def result(status,e=None):return Result(status,q.serial,v,n,pages,1 if n else 0,e)
        if q.view!=v:return result('REVOKED')
        if not self.started:return result('MISS')
        if q.remaining_pages<1 or q.remaining_bytes<q.length or q.remaining_injection<512 or not 0<q.length<=32 or q.remaining_ms<=0:return result('BUDGET')
        if not self.carrier_valid(c):return result('REVOKED')
        z=q.query_state;need(z.shape==(1,128) and z.dtype==torch.float32 and z.device==self.raw.device and torch.isfinite(z).all(),'query geometry');need(mode in ('cue','fused'),'mode')
        key=(c.key if mode=='cue' else self.fused_key(c.key,z)).reshape(-1);idx=0
        for l in range(len(self.sizes)-2,-1,-1):
            child=torch.arange(idx*4,min(idx*4+4,self.sizes[l]),device=key.device);child=child[self.valid(l)[child]]
            if not len(child):return result('MISS')
            if n+len(child)>q.remaining_nodes or (time.perf_counter()-clock)*1000>=q.remaining_ms:return result('BUDGET')
            n+=len(child);self.stats['scored_nodes']+=len(child)
            if l:
                scores=(F.normalize(self.bank(l)[child].float(),dim=-1,eps=1e-8)@key).amax(-1);self.stats['prototype_scores']+=len(child)*4
            else:scores=F.normalize(self.bank(0)[child],dim=-1,eps=1e-8)@key;self.stats['prototype_scores']+=len(child)
            idx=int(child[scores.argmax()])
        if len(self.sizes)==1:
            if q.remaining_nodes<1:return result('BUDGET')
            n=1;self.stats['scored_nodes']+=1;self.stats['prototype_scores']+=1
        a=int(self.tags[idx])*32;b=min(a+32,v.watermark);pages=1;self.stats['read_pages']+=1;pair=self.read_exact(a,b)
        if pair is None:return result('EVICTED')
        data,ids=pair;sid=int(ids[-1]);j=len(data)-1
        while j>0 and int(ids[j-1])==sid:j-=1
        a=b-min(q.length,len(data)-j);payload=data[a-(b-len(data)):]
        code=self.encode_evidence(torch.tensor([list(payload)],device=key.device)).float().cpu().contiguous();e=Evidence(self._source(sid),v.revision,a,b,'generated' if sid==-1 else 'external',payload,sha(payload),code,digest(code))
        if (time.perf_counter()-clock)*1000>=q.remaining_ms:return result('BUDGET')
        return result('FOUND',e)

def make(cap,state):
    h=CarrierHARP(cap).eval();own=h.state_dict();need(set(state)<=set(own),'migration source keys');own.update(state);h.load_state_dict(own,strict=True);return h
