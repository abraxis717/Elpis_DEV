"""Frozen student and fixed-shape CPU operator specialization. No alternate authority."""
import torch
from typing import List
from torch.nn import functional as F
from distill_r9l import StudentHARP, Student
from path_content import make_variant
from backend import need
from reentry import View

@torch.jit.script
def student_graph(ids:torch.Tensor,table:torch.Tensor,offset:torch.Tensor,w1:torch.Tensor,b1:torch.Tensor,w2:torch.Tensor,b2:torch.Tensor,proj:torch.Tensor)->torch.Tensor:
    x=F.embedding(ids.long()+offset,table).reshape(-1,2,8,32).sum(2)*.125
    return F.linear(F.linear(F.silu(F.linear(x.reshape(-1,64),w1,b1)),w2,b2),proj).tanh()

@torch.jit.script
def page_fixed(ids:torch.Tensor,w:List[torch.Tensor],mask:torch.Tensor,live:torch.Tensor,den:torch.Tensor,pool:torch.Tensor)->torch.Tensor:
    x=F.embedding(F.pad(ids,(0,32-ids.size(1))).long(),w[0]).reshape(-1,4,8,32)
    t=(x*w[1]*mask[...,None]).sum(2)/den
    z=t+w[2];u=F.rms_norm(z,[32],w[3])
    q=F.linear(u,w[4]).reshape(-1,4,4,8).transpose(1,2)
    k=F.linear(u,w[5]).reshape(-1,4,4,8).transpose(1,2)
    v=F.linear(u,w[6]).reshape(-1,4,4,8).transpose(1,2)
    a=F.scaled_dot_product_attention(q,k,v,attn_mask=live[:,None,None,:],dropout_p=0.)
    z=z+F.linear(a.transpose(1,2).reshape(-1,4,32),w[7])
    z=z+F.linear(F.silu(F.linear(F.rms_norm(z,[32],w[3]),w[8])),w[9])
    return (z*live[...,None]).sum(1)/pool

@torch.jit.script
def cue_fixed(ids:torch.Tensor,w:List[torch.Tensor],m:torch.Tensor,l:torch.Tensor,d:torch.Tensor,p:torch.Tensor)->torch.Tensor:
    return F.normalize(page_fixed(ids,w,m,l,d,p),p=2.,dim=-1,eps=1e-8)

@torch.jit.script
def sort_fixed(p:torch.Tensor,n:int,scalar:torch.Tensor,slot:torch.Tensor,boundary:torch.Tensor)->None:
    if n>1:
        a=p[:n].clone().sort().values
        a=a[torch.argsort(scalar[a],stable=True)]
        p[:n]=a;slot[a]=torch.arange(n,device=p.device)
        boundary[a[1:]]=(scalar[a[:-1]].double()+scalar[a[1:]].double())*.5
        boundary[a[0]]=0.
    elif n==1:boundary[p[0]]=0.

class FixedStudentHARP(StudentHARP):
    def bind_student(self,s):
        # Invariant geometry is registered and guarded; no hidden learned parameters.
        m=(torch.arange(32)[None,:]<torch.arange(1,33)[:,None]).reshape(32,1,4,8);l=m.any(3)
        for k,t in [('m',m),('l',l),('d',m.sum(3,keepdim=True).clamp_min(1)),('p',l.sum(2,keepdim=True).clamp_min(1))]:self.register_buffer(f'geom_{k}',t,persistent=False)
        self._geom_names=('geom_m','geom_l','geom_d','geom_p')
        self._geom_guard=tuple((self._buffers[k],self._buffers[k]._version) for k in self._geom_names)
        self._geom=tuple(tuple(self._buffers[k][n] for k in self._geom_names) for n in range(32))
        super().bind_student(s)
        self.stats.update(fixed_student=0,fixed_cue=0,fixed_append=0,fixed_sort=0)
    def _live(self):
        super()._live()
        # Check all fixed geometry at public boundary; keep references in registered buffers.
        for k,(t,v) in zip(self._geom_names,self._geom_guard):
            need(self._buffers.get(k) is t and t._version==v,'fixed geometry changed')
    def encode_evidence(self,ids):
        if self.student_enabled and ids.ndim==2 and ids.shape==(1,16) and not torch.is_grad_enabled():
            need(ids.dtype in (torch.long,torch.uint8) and bool(((ids>=0)&(ids<=255)).all()),'student byte domain')
            s=self.student;self.stats['student_encodes']+=1;self.stats['fixed_student']+=1
            return student_graph(ids,s.table,s.offset,s.fc1.weight,s.fc1.bias,s.fc2.weight,s.fc2.bias,self.code_proj.weight)
        return super().encode_evidence(ids)
    def cue_key(self,ids):
        if ids.ndim==2 and ids.shape==(1,24) and not self.training and not torch.is_grad_enabled():
            self.stats['fixed_cue']+=1;return cue_fixed(ids,self._page_weights,*self._geom[23])
        return super().cue_key(ids)
    def _sort_bucket(self,b):
        n=int(self.counts[b]);sort_fixed(self.post(b),n,self.scalar,self.slot,self.boundary);self.stats['terminal_sorts']+=int(n>1);self.stats['fixed_sort']+=1
    @torch.no_grad()
    def append_committed(self,x):
        self._live();self._bytes(x,True);need(self.started,'prefill boundary')
        old=self.v;start=old.watermark;end=start+1;floor=max(0,((end+31)//32-self.n)*32);i=(start//32)%self.n;p=start%self.capacity;lo=i*32;off=start%32
        self._pending_end=end
        try:
            self.raw[p]=x.reshape(-1)[0].to(torch.uint8);self.source[p]=-1
            if off<31:self.raw[p+1:lo+32]=0;self.source[p+1:lo+32]=0
            self.bank(0)[i]=page_fixed(self.raw[lo:lo+32][None,:],self._page_weights,*self._geom[off])[0];self.valid(0)[i]=True;self.tags[i]=start//32
            self.stats['page_encodes']+=1;self._parents(torch.tensor([i],device=x.device,dtype=torch.long))
            while self.source_head<len(self.source_order):
                s=self.source_order[self.source_head]
                if self.sources[s][1]>floor:break
                del self.sources[s];self.source_head+=1
            self.v=View(old.epoch+1,end,floor,old.revision,end%32);self._version=tuple(p._version for p in self._guard_params);self.stats['committed_appends']+=1;self.stats['singleton_appends']+=1;self.stats['lean_appends']+=1;self.stats['fixed_append']+=1;return self.v
        except BaseException:self.poison=True;raise
        finally:self._pending_end=None

def make_fixed(cap,base,c,s):
    h=make_variant(FixedStudentHARP,cap,base,c,8);h.bind_student(s);return h
