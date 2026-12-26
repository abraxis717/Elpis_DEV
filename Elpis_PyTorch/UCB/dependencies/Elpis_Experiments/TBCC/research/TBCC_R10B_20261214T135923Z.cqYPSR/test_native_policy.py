import json,ctypes as C,numpy as np
from native_policy import *
def fixture():
 rng=np.random.default_rng(98200001);checks=0;bad=0;revisions=0;rejects=0;fallback=0;reuse=0;max_pending=0
 for lane in range(32):
  p=NativeAdmissionReuse();x=rng.normal(size=512+256).astype(np.float32);revision=0
  for t in range(256):
   if t in (33,117,199):revision+=1;revisions+=1
   z=np.ascontiguousarray(x[t:t+512]+revision*.125);q=np.sort(rng.normal(size=(16,3)),axis=1);fresh=p.start(z,t,revision)
   def unchanged(fn):
    nonlocal bad
    before=bytes(p.mem);assert fn()<=0 and bytes(p.mem)==before;bad+=1
   unchanged(lambda:L.tp_start(p.mem,ptr(z),t+1,revision));unchanged(lambda:L.tp_finalize(p.mem,1))
   if fresh:
    invalid=q.copy();invalid[0,0]=np.nan;unchanged(lambda:L.tp_complete(p.mem,ptr(invalid)))
    if (t+lane)%3!=0:p.complete(q);unchanged(lambda:L.tp_complete(p.mem,ptr(q)))
   else:unchanged(lambda:L.tp_complete(p.mem,ptr(q)))
   v,a,r=p.predict();fallback+=a<0;reuse+=a>0
   unchanged(lambda:L.tp_predict(p.mem,C.byref(D()),C.byref(N()),C.byref(D())))
   unchanged(lambda:L.tp_finalize(p.mem,2));admit=not fresh or (t+lane)%3==1;rejects+=not admit;p.finalize(admit);unchanged(lambda:L.tp_finalize(p.mem,1));checks+=1
   if not admit:assert p.q is None and p.origin is None
   if t<255:
    wrong=z.copy();wrong[0]+=10;unchanged(lambda:L.tp_start(p.mem,ptr(wrong),t+1,revision));unchanged(lambda:L.tp_start(p.mem,ptr(z),t+1,revision-1))
 return dict(ticks=checks,invalid_atomic=bad,revisions=revisions,rejected=rejects,fallback=fallback,reuse=reuse,state_bytes=SIZE,alignment=ALIGN,**stats)
if __name__=='__main__':print(json.dumps(fixture(),separators=(',',':')))
