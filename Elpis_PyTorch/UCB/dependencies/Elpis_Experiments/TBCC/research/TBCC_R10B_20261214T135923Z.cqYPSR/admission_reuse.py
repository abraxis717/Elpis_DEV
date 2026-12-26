"""Bounded refresh policy, staged until owner admission. No target access or I/O."""
import numpy as np
import math
from reuse import Reuse
class AdmissionReuse(Reuse):
 def __init__(self):
  super().__init__('adaptive8');self.staged=False;self.new=False;self.finalized=0;self.rejected=0
 def start(self,x,t,revision=0):
  x=np.asarray(x,dtype=np.float32)
  assert x.shape==(512,) and np.isfinite(x).all() and isinstance(t,int) and t==self.tick+1 and not self.ready and not self.staged and isinstance(revision,int) and revision>=0 and (self.rev is None or revision>=self.rev)
  changed=self.rev is not None and revision!=self.rev
  if self.previous is not None and not changed:assert np.array_equal(self.previous[1:],x[:-1])
  if changed:
   self.q=None;self.origin=None;self.pending=[None]*6;self.loss.fill(0)
  if self.scale is None:self.scale=max(.1,float(np.std(x)))
  old=self.pending[t%6]
  if old is not None:
   assert old[0]==t and old[1]==revision
   mask=old[3];assert mask.shape==(5,) and mask.dtype==np.bool_ and np.isfinite(old[2]).all()
   self.loss[mask]=.8*self.loss[mask]+.2*np.abs(float(x[-1])-old[2][mask])/self.scale;self.matured+=1;self.pending[t%6]=None
  self.tick=t;self.rev=revision;self.previous=x.copy();self.ready=True
  self.new=changed or t%8==0
  if self.new:self.q=None;self.origin=None
  return self.new
 def complete(self,q):
  assert self.new and not self.staged and self.q is None
  super().complete(q)
 def predict(self):
  assert self.ready and not self.staged
  if self.q is not None:
   v,a,r=super().predict();self.pending[self.tick%6]+= (np.ones(5,dtype=bool),)
  else:
   x=self.previous.astype(np.float64);a0,b=x[-64:-1],x[-63:];ac=a0-a0.mean();den=float(ac@ac);rho=float(np.clip(ac@(b-b.mean())/den,-.99,.99)) if den>1e-12 else 0.
   ar=float(x[-1]);intercept=float(b.mean()-rho*a0.mean())
   for _ in range(6):ar=intercept+rho*ar
   lag=min(range(8,65),key=lambda j:float(np.mean(np.abs(x[-64:]-x[-64-j:-j]))));p=np.array([x[-1],ar,x[517-lag]],np.float64)
   w=np.exp(-8*(self.loss[2:]-self.loss[2:].min()));v=float(w@p/w.sum());a=-1;r=None
   assert np.isfinite(p).all() and math.isfinite(v) and self.pending[self.tick%6] is None
   self.pending[self.tick%6]=(self.tick+6,self.rev,np.r_[0.,0.,p],np.array([False,False,True,True,True]));self.ready=False
  self.staged=True;return v,a,r
 def finalize(self,admitted):
  assert self.staged and isinstance(admitted,bool)
  if not admitted:
   self.pending[self.tick%6]=None
   if self.new:self.q=None;self.origin=None
   self.rejected+=1
  self.staged=False;self.finalized+=1

def admission_fixtures():
 x=np.arange(560,dtype=np.float32);q=np.repeat(np.arange(16,dtype=np.float64)[:,None],3,1);p=AdmissionReuse();fallback=0;lineage=0
 for t in range(24):
  fresh=p.start(x[t:t+512],t,0);assert fresh==(t%8==0)
  if fresh:p.complete(q)
  v,a,r=p.predict()
  if t==0:p.finalize(False);assert p.q is None and p.pending[0] is None
  else:
   if t<8:assert a==-1 and r is None;fallback+=1
   else:assert a==t%8 and r==q[a+5,1];lineage+=1
   p.finalize(True)
 assert p.matured==17 and p.finalized==24 and p.rejected==1 and np.isfinite(p.loss).all()
 assert p.start(x[24:536]+2,24,1) and p.q is None and all(v is None for v in p.pending)
 p.complete(q);p.predict();p.finalize(False);assert p.q is None
 # Full no-cancellation reference equivalence against pinned R7M policy.
 rng=np.random.default_rng(98140999);y=rng.normal(size=544).astype(np.float32);a=Reuse('adaptive8');b=AdmissionReuse()
 for t in range(32):
  z=y[t:t+512];assert a.start(z,t)==b.start(z,t)
  if t%8==0:
   qq=np.sort(rng.normal(size=(16,3)),axis=1);a.complete(qq);b.complete(qq)
  assert a.predict()==b.predict() and np.array_equal(a.loss,b.loss);b.finalize(True)
 # Off-cadence correction cannot retain prior source, scores, pending targets.
 assert b.start(y[32:544]+1,32,1) and b.q is None and np.array_equal(b.loss,np.zeros(5))
 b.complete(q);b.predict();b.finalize(True)
 assert b.start(y[31:543]+2,33,2) and b.q is None and all(v is None for v in b.pending)
 b.complete(q);b.predict();b.finalize(True)
 return dict(fallback=fallback,lineage=lineage,rejected=p.rejected,revision_reset=2,matured=p.matured,reference_parity=32)
