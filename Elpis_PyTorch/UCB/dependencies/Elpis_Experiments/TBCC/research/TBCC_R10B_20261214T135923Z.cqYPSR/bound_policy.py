"""Native policy adapter; optional independent Python shadow is qualification-only."""
import ctypes as C, os, numpy as np
from pathlib import Path
from admission_reuse import AdmissionReuse as Reference
L=C.CDLL(str(Path(os.environ.get('TASK_LIB','libcomplement.so')).resolve()))
P=C.c_void_p;I=C.c_int64;D=C.c_double;N=C.c_int
for name,args,ret in [('bp_bytes',[],C.c_size_t),('bp_align',[],C.c_size_t),('bp_init',[P,C.c_size_t,P],N),('bp_arm',[P,P],N),('bp_start',[P,P],N),('bp_complete',[P,P],N),('bp_predict',[P,C.POINTER(D),C.POINTER(N),C.POINTER(D)],N),('bp_finish',[P,P,N],N),('bp_collect',[P,P],N),('bp_last',[P],N),('bp_view',[P,P,P,C.POINTER(D),P],N)]:
 f=getattr(L,name);f.argtypes=args;f.restype=ret
SIZE=L.bp_bytes();ALIGN=L.bp_align();assert 2696<SIZE<=4096 and ALIGN<=8 and SIZE%8==0
stats=dict(start=0,complete=0,predict=0,finalize=0,state_checks=0,max_prediction_error=0.,max_loss_error=0.,max_scale_error=0.,max_publication_delta=0)
def ptr(x):return x.ctypes.data
class BoundAdmissionReuse:
 def __init__(self,owner,shadow=True):
  self.mem=(C.c_uint64*(SIZE//8))();assert L.bp_init(self.mem,SIZE,owner);self.owner=owner;self.shadow=Reference() if shadow else None;self.sync()
 def sync(self):
  m=np.empty(12,np.int64);loss=np.empty(5,np.float64);q=np.empty(16,np.float64);scale=D();assert L.bp_view(self.mem,ptr(m),ptr(loss),C.byref(scale),ptr(q));self.tick,self.rev,origin,self.matured,self.refreshes,self.reuses,self.finalized,self.rejected,self.ready,self.staged,self.new,has=map(int,m);self.origin=origin if has else None;self.q=q if has else None;self.loss=loss;self.scale=scale.value;self.meta=m
  r=self.shadow
  if r is not None:
   assert (self.tick,self.rev,self.origin,self.matured,self.refreshes,self.reuses,self.finalized,self.rejected,bool(self.ready),bool(self.staged),bool(self.new))==(r.tick,r.rev if r.rev is not None else -1,r.origin,r.matured,r.refreshes,r.reuses,r.finalized,r.rejected,r.ready,r.staged,r.new)
   assert (self.q is None)==(r.q is None)
   if self.q is not None:assert np.array_equal(self.q,r.q)
   if r.scale is not None:
    e=abs(self.scale-r.scale);stats['max_scale_error']=max(stats['max_scale_error'],e);assert e<=2e-6*max(1.,abs(r.scale))
   e=float(np.max(np.abs(self.loss-r.loss)));stats['max_loss_error']=max(stats['max_loss_error'],e);assert e<=2e-5*max(1.,float(np.max(np.abs(r.loss))))
   stats['state_checks']+=1
 def start(self,x,t,key,revision=0):
  x=np.ascontiguousarray(x,dtype=np.float32);assert x.shape==(512,);v=L.bp_start(self.mem,C.byref(key));assert v in (0,1)
  if self.shadow is not None:assert bool(v)==self.shadow.start(x,t,revision)
  stats['start']+=1;self.sync();return bool(v)
 def complete(self,q):
  q=np.ascontiguousarray(q,dtype=np.float64);assert q.shape==(16,3);assert L.bp_complete(self.mem,ptr(q))
  if self.shadow is not None:self.shadow.complete(q)
  stats['complete']+=1;self.sync()
 def predict(self):
  v=D();a=N();raw=D();assert L.bp_predict(self.mem,C.byref(v),C.byref(a),C.byref(raw));ans=(v.value,a.value,raw.value if a.value>=0 else None)
  if self.shadow is not None:
   ref=self.shadow.predict();assert ans[1:]==ref[1:];e=abs(ans[0]-ref[0]);stats['max_prediction_error']=max(stats['max_prediction_error'],e);assert e<=2e-5*max(1.,abs(ref[0]));q=lambda p:int(np.rint(np.clip(p/3,-1,1)*4096));delta=abs(q(ans[0])-q(ref[0]));stats['max_publication_delta']=max(stats['max_publication_delta'],delta);assert delta<=1
  stats['predict']+=1;self.sync();return ans
 def arm(self):
  assert L.bp_arm(self.mem,self.owner)
 def publish(self,key,skip):
  assert L.bp_finish(self.mem,C.byref(key),int(skip))
 def collect(self):
  return L.bp_collect(self.mem,self.owner)
 def reconcile(self,actual_rc):
  # The native state has already finalized inside bp_collect. The return
  # code is used only to update the Python shadow and validate that result.
  assert actual_rc in (1,2,3) and L.bp_last(self.mem)==actual_rc
  if self.shadow is not None:self.shadow.finalize(actual_rc==1)
  stats['finalize']+=1;self.sync()
