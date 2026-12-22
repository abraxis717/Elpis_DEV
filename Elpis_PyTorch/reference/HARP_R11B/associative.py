"""Experimental trainable HARP hierarchy: additive soft-prototype moments.
Page transformer and evidence encoder inherit R6A exactly. Internal nonlinear
attention is replaced, not accelerated equivalently. FP64 accumulation is runtime
state, not model weight precision. Serialized CPU owner, no external index.
"""
import time,torch
from torch import nn
from torch.nn import functional as F
from backend import HARP,need,sha,digest
from reentry import Evidence,Result

class AssociativeHARP(HARP):
    prototypes=4
    def __init__(self,capacity=10485760):
        super().__init__(capacity)
        sizes=[len(self.bank(i)) for i in range(len(self.level_names))]
        self.sizes=sizes;self.offsets=[0];total=0
        for s in sizes[1:]:self.offsets.append(total);total+=s
        for i in range(1,len(sizes)):
            delattr(self,f'level_{i}');delattr(self,f'valid_{i}')
        for k in ('tree_pos','tree_norm','tree_att','tree_ff'):delattr(self,k)
        self.router=nn.Parameter(torch.empty(4,32));nn.init.orthogonal_(self.router)
        self.register_buffer('moments',torch.zeros(total,4,32,dtype=torch.float64),persistent=False)
        self.register_buffer('parent_live',torch.zeros(total,dtype=torch.bool),persistent=False)
        self.register_buffer('divisors',torch.tensor([4**i for i in range(1,len(sizes))],dtype=torch.long),persistent=False)
        self.register_buffer('starts',torch.tensor(self.offsets[1:],dtype=torch.long),persistent=False)
        self.stats['prototype_scores']=0;self._prior=None
    def bank(self,i):
        if i==0:return super().bank(0)
        if not hasattr(self,'moments'):return super().bank(i)
        return self.moments[self.offsets[i]:self.offsets[i]+self.sizes[i]]
    def valid(self,i):
        if i==0:return super().valid(0)
        if not hasattr(self,'parent_live'):return super().valid(i)
        return self.parent_live[self.offsets[i]:self.offsets[i]+self.sizes[i]]
    def contributions(self,leaf):
        k=F.normalize(leaf,dim=-1,eps=1e-8)
        weights=((k[...,None,:]*F.normalize(self.router,dim=-1,eps=1e-8)).sum(-1)*10.).softmax(-1)
        return weights[...,None]*k[...,None,:]
    def migrate(self,weights):
        own=self.state_dict();keep={k:v for k,v in weights.items() if k in own}
        need(set(own)-set(keep)=={'router'},'migration keys')
        own.update(keep);self.load_state_dict(own,strict=True)
        return {'retained':sorted(keep),'removed':sorted(set(weights)-set(keep)),'new':['router']}
    @torch.no_grad()
    def _append(self,x,external,initial=False):
        self._prior=None
        # Capture the previous live leaf before a singleton physical page changes.
        # For bulk transactions the affected parent summaries are reconstructed.
        if self.started and isinstance(x,torch.Tensor) and x.numel()>0 and x.numel()<=32-self.v.watermark%32:
            i=(self.v.watermark//32)%self.n
            if bool(self.valid(0)[i]):self._prior=self.bank(0)[i].clone()
        try:return super()._append(x,external,initial)
        finally:self._prior=None
    def _parents(self,ids):
        if len(self.sizes)==1:return
        if self.started and ids.numel()==1:
            new=self.contributions(self.bank(0)[ids]).double()[0]
            old=self.contributions(self._prior[None]).double()[0] if self._prior is not None else torch.zeros_like(new)
            path=ids[0]//self.divisors+self.starts
            self.moments[path]=self.moments[path]+(new-old);self.parent_live[path]=True
            self.stats['parent_encodes']+=len(path);return
        for l in range(1,len(self.sizes)):
            ids=(ids//4).unique(sorted=True)
            for k in range(0,len(ids),4096):
                j=ids[k:k+4096];c=j[:,None]*4+torch.arange(4,device=j.device);safe=c.clamp_max(self.sizes[l-1]-1);m=(c<self.sizes[l-1])&self.valid(l-1)[safe]
                v=self.contributions(self.bank(0)[safe]).double() if l==1 else self.bank(l-1)[safe]
                self.bank(l)[j]=(v*m[...,None,None]).sum(1);self.valid(l)[j]=m.any(1)
            self.stats['parent_encodes']+=len(ids)
    @torch.no_grad()
    def query(self,q):
        self._live();v=self.v;self.stats['queries']+=1;n=0;pages=0;clock=time.perf_counter()
        def result(status,e=None):return Result(status,q.serial,v,n,pages,1 if n else 0,e)
        if q.view!=v:return result('REVOKED')
        if not self.started:return result('MISS')
        if q.remaining_pages<1 or q.remaining_bytes<q.length or q.remaining_injection<512 or not 0<q.length<=32 or q.remaining_ms<=0:return result('BUDGET')
        z=q.query_state;need(z.shape==(1,128) and z.dtype==torch.float32 and z.device==self.raw.device and torch.isfinite(z).all(),'query geometry');key=self.project_query(z).reshape(-1);idx=0
        for l in range(len(self.sizes)-2,-1,-1):
            c=torch.arange(idx*4,min(idx*4+4,self.sizes[l]),device=key.device);c=c[self.valid(l)[c]]
            if not len(c):return result('MISS')
            if n+len(c)>q.remaining_nodes or (time.perf_counter()-clock)*1000>=q.remaining_ms:return result('BUDGET')
            n+=len(c);self.stats['scored_nodes']+=len(c)
            if l:
                scores=(F.normalize(self.bank(l)[c].float(),dim=-1,eps=1e-8)@key).amax(-1);self.stats['prototype_scores']+=len(c)*4
            else:scores=F.normalize(self.bank(0)[c],dim=-1,eps=1e-8)@key;self.stats['prototype_scores']+=len(c)
            idx=int(c[scores.argmax()])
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
