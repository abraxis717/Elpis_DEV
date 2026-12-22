"""Bounded causal six-step policy. No target access, no persistent writes."""
import numpy as np
import math
class Reuse:
 def __init__(self,mode):
  assert mode in ('fresh1','adaptive1','raw8','adaptive8','local')
  self.mode=mode;self.tick=-1;self.rev=None;self.origin=None;self.q=None;self.previous=None;self.pending=[None]*6;self.loss=np.zeros(5 if mode!='local' else 3,np.float64);self.scale=None;self.ready=False;self.matured=0;self.refreshes=0;self.reuses=0
 def start(self,x,t,revision=0):
  x=np.asarray(x,dtype=np.float32)
  assert x.shape==(512,) and np.isfinite(x).all() and t==self.tick+1 and not self.ready and isinstance(revision,int) and revision>=0 and (self.rev is None or revision>=self.rev)
  changed=self.rev is not None and revision!=self.rev
  if self.previous is not None and not changed:assert np.array_equal(self.previous[1:],x[:-1])
  if changed:
   self.q=None;self.origin=None;self.pending=[None]*6;self.loss.fill(0)
  if self.scale is None:self.scale=max(.1,float(np.std(x)))
  old=self.pending[t%6]
  if old is not None:
   assert old[0]==t and old[1]==revision
   self.loss=.8*self.loss+.2*np.abs(float(x[-1])-old[2])/self.scale;self.matured+=1;self.pending[t%6]=None
  self.tick=t;self.rev=revision;self.previous=x.copy();self.ready=True
  return self.mode!='local' and (self.q is None or t-self.origin >= (1 if self.mode.endswith('1') else 8))
 def complete(self,q):
  assert self.ready and self.mode!='local' and (self.q is None or self.tick-self.origin >= (1 if self.mode.endswith('1') else 8))
  q=np.asarray(q,dtype=np.float64);assert q.shape==(16,3) and np.isfinite(q).all() and (np.diff(q,axis=1)>=0).all()
  self.q=q[:,1].copy();self.origin=self.tick;self.refreshes+=1
 def predict(self):
  assert self.ready;x=self.previous.astype(np.float64);t=self.tick
  a,b=x[-64:-1],x[-63:];ac=a-a.mean();den=float(ac@ac);rho=float(np.clip(ac@(b-b.mean())/den,-.99,.99)) if den>1e-12 else 0.
  ar=float(x[-1]);intercept=float(b.mean()-rho*a.mean())
  for _ in range(6):ar=intercept+rho*ar
  lag=min(range(8,65),key=lambda j:float(np.mean(np.abs(x[-64:]-x[-64-j:-j]))));local=np.array([x[-1],ar,x[517-lag]],np.float64)
  if self.mode=='local':p=local;age=-1;raw=None
  else:
   assert self.q is not None;age=t-self.origin;assert 0<=age< (1 if self.mode.endswith('1') else 8) and age+5<16
   raw=float(self.q[age+5]);shift=raw if age==0 else raw+float(x[-1]-self.q[age-1])*(max(0.,rho)**6)
   p=np.r_[raw,shift,local];self.reuses+=int(age>0)
  w=np.exp(-8*(self.loss-self.loss.min()));mix=float(w@p/w.sum());pred=float(raw if self.mode in ('fresh1','raw8') else mix)
  assert np.isfinite(p).all() and math.isfinite(pred) and self.pending[t%6] is None
  self.pending[t%6]=(t+6,self.rev,p.copy());self.ready=False
  return pred,age,raw

def fixtures():
 x=np.arange(532,dtype=np.float32);p=Reuse('adaptive8');q=np.repeat(np.arange(16,dtype=np.float64)[:,None],3,1)
 ages=[]
 for t in range(17):
  fresh=p.start(x[t:t+512],t,0)
  assert fresh==(t%8==0)
  if fresh:p.complete(q)
  v,a,r=p.predict();assert r==q[a+5,1];ages.append(a)
 assert p.matured==11 and p.refreshes==3 and p.reuses==14
 # Revision invalidation clears forecasts and old pending errors.
 assert p.start(x[17:529]+1,17,1);p.complete(q);assert p.predict()[1]==0 and sum(v is not None for v in p.pending)==1
 bad=0
 for call in (lambda:p.start(x[17:529],17,1),lambda:p.start(np.full(512,np.nan),18,1),lambda:p.start(x[18:530],18,0),lambda:p.start(x[18:530],18,1)):
  try:call()
  except AssertionError:bad+=1
 assert bad==4
 return dict(target_index_checks=len(ages),revision_reset=1,rejections=bad,matured_checks=11)
