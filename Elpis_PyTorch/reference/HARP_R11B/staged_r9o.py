"""R9O: staged sealed-page routing; explicit history scope, default union unchanged."""
import torch
from torch.nn import functional as F
from fast_r9m import page_fixed
from fused_content import FusedHARP
from tail_r9n import TailHARP
from backend import need
from reentry import Result,View
from path_content import make_variant

@torch.jit.script
def remove_sorted(p:torch.Tensor,n:int,j:int,slot:torch.Tensor,scalar:torch.Tensor,boundary:torch.Tensor)->None:
    if j<n-1:
        a=p[j+1:n].clone();p[j:n-1]=a;slot[a]=torch.arange(j,n-1,device=p.device)
        if j==0:boundary[a[0]]=0.
        else:boundary[a[0]]=(scalar[p[j-1]].double()+scalar[a[0]].double())*.5
    p[n-1]=-1

class StagedHARP(TailHARP):
    def bind_student(self,s):
        super().bind_student(s);self._route=None;self._staged_key=None
        self.stats.update(staged_prefix=0,staged_assign=0,staged_publish=0,staged_fallback=0,staged_remove=0,history_queries=0)
    def _reset_route(self):self._route=None;self._staged_key=None
    def _detach(self,i):
        self._reset_route();b=int(self.membership[i])
        if b>=0:
            p=self.post(b);n=int(self.counts[b]);j=int(self.slot[i]);need(0<=j<n and int(p[j])==i,'sorted membership corruption')
            remove_sorted(p,n,j,self.slot,self.scalar,self.boundary);self.membership[i]=-1;self.slot[i]=-1;self.counts[b]-=1;self._change_occ(b,-1);self.stats['posting_removes']+=1;self._shrink(b);self.stats['tail_detachments']+=1;self.stats['staged_remove']+=1
        self.valid(0)[i]=False;self.bank(0)[i].zero_();self.scalar[i]=0;self.boundary[i]=0
    @torch.no_grad()
    def _append(self,x,external,initial=False):
        self._reset_route();return super()._append(x,external,initial)
    def _publish(self,i,end):
        route=self._route
        if route is None or route[0]!=int(self.tags[i]) or (end-1)%32<24:
            self.stats['staged_fallback']+=1
            try:return super()._publish(i,end)
            finally:self._reset_route()
        _,dest,scalar=route;lo=i*32;off=(end-1)%32
        need(int(self.membership[i])==-1,'staged page still indexed')
        self.bank(0)[i]=page_fixed(self.raw[lo:lo+32][None,:],self._page_weights,*self._geom[off])[0]
        self.valid(0)[i]=True;self.scalar[i]=scalar
        self._insert(dest,torch.tensor([i],dtype=torch.long,device=self.raw.device));self._sort_bucket(dest)
        self.stats['page_encodes']+=1;self.stats['tail_publications']+=1;self.stats['staged_publish']+=1;self._reset_route()
    @torch.no_grad()
    def append_committed(self,x):
        # Stage work only after actual byte admission. Any stage error poisons owner.
        try:
            v=super().append_committed(x)
            if self.active is not None:
                i=self.active;tag=int(self.tags[i]);lo=i*32
                if v.tail==24:
                    self._staged_key=(tag,F.normalize(page_fixed(self.raw[lo:lo+32][None,:],self._page_weights,*self._geom[23]),p=2.,dim=-1,eps=1e-8));self.stats['prefix_encodes']+=1;self.stats['staged_prefix']+=1
                elif v.tail==25 and self._staged_key is not None:
                    a,k=self._staged_key;need(a==tag,'stale staged key');self._route=(tag,int(self.assign(k)[0]),float(k[0,self.coord]));self._staged_key=None;self.stats['assign_scores']+=self.depth*4;self.stats['staged_assign']+=1
            return v
        except BaseException:self.poison=True;raise
    @torch.no_grad()
    def query_carrier(self,q,c,mode='cue',beam_width=4):
        if mode!='history':return super().query_carrier(q,c,mode,beam_width)
        # Explicit sealed-history scope, never silently selected by HARP.
        self._live();self.stats['history_queries']+=1
        if beam_width!=1:return Result('BUDGET',q.serial,self.v,0,0,0,None)
        return FusedHARP.query_carrier(self,q,c,'cue',beam_width)

def make_staged(cap,base,c,s):
    h=make_variant(StagedHARP,cap,base,c,8);h.bind_student(s);return h
