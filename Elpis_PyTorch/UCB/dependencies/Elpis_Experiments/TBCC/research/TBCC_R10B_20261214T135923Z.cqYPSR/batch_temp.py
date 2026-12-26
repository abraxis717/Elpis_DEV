"""Bounded independent Chronos rows; group_ids=None selects singleton inference groups."""
import numpy as np
import torch
import time
import temp_loader as T

@torch.inference_mode()
def infer_batch(x):
 x=np.asarray(x,dtype=np.float32)
 assert x.ndim==2 and 1<=len(x)<=8 and x.shape[1]==512 and np.isfinite(x).all()
 if T.smoke:
  # Mechanical fixture: one synthetic invocation, no performance claim.
  time.sleep(.001)
  q=x[:,-1,None,None]+np.linspace(-1,1,103,dtype=np.float32)[None,:,None]
  q=np.repeat(q,16,axis=-1)
 else:
  q=T.model(context=torch.from_numpy(x.copy()),group_ids=None,text=None,num_output_patches=1).quantile_preds
  assert q.shape==(len(x),103,16)
  q=q.detach().numpy().copy()
 assert q.shape==(len(x),103,16) and np.isfinite(q).all() and (np.diff(q,axis=1)>=0).all()
 return q

def selected(q):
 return q[[10,51,92] if T.smoke else T.idx,:].T.astype(np.float64)

def check(a,b):
 assert a.shape==b.shape and np.allclose(a,b,rtol=1e-4,atol=1e-4),float(np.max(np.abs(a-b)))
 return float(np.max(np.abs(a-b)))

def isolation():
 x=np.stack([T.context(f,98109900+i)[:512] for i,f in enumerate(['periodic','modulated','ar','regime']*4)])
 ref=np.concatenate([infer_batch(z[None,:]) for z in x]);n=0;mx=0.;perm=0;isol=0;legacy=0
 if not T.smoke:
  for i in range(len(x)):
   assert np.array_equal(selected(ref[i]),T.infer(x[i]));legacy+=1
 for B in (2,4,8):
  for start in range(0,len(x),B):
   z=x[start:start+B];q=infer_batch(z);mx=max(mx,check(q,ref[start:start+B]));n+=q.size
   reverse=infer_batch(z[::-1].copy())[::-1];mx=max(mx,check(q,reverse));perm+=q.size
   changed=z.copy();changed[0]=-3*changed[0]+2;alt=infer_batch(changed);mx=max(mx,check(q[1:],alt[1:]));isol+=q[1:].size
   assert float(np.max(np.abs(q[0]-alt[0])))>1e-3
 return dict(singleton_comparisons=n,permutation_comparisons=perm,cross_context_comparisons=isol,max_abs_error=mx,legacy_singletons=legacy,actual_chronos=not T.smoke)
