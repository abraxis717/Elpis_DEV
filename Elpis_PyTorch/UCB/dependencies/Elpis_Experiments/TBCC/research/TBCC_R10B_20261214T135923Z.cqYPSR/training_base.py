import itertools, ctypes as C, hashlib, json, math, os, resource, sys, time
from pathlib import Path
import numpy as np
import torch
from backbone import Model as ParentModel
from torch.nn import functional as F
S=json.loads(Path('spec.json').read_text()); smoke='--smoke' in sys.argv
torch.set_num_threads(2);torch.set_num_interop_threads(1)
VARIANT=os.environ.get('VARIANT','scalar');assert VARIANT in S['variants']
class Model(ParentModel):
 def forward(self,b,z):
  f,g=super().features(z)
  code=torch.round((z[...,75]+1)*7.5).to(torch.int64)
  k=torch.arange(4,device=z.device)
  coords=(2*((code[...,None]>>(3-k))&1)-1).to(z.dtype)*z[...,77,None]
  h=self.norm(self.block(self.block(self.emb(b))))
  self.address_logits=4*h[:,-4:,:4]
  if VARIANT in ('learned','byte_only'):
   prob=torch.softmax(4*h[...,:4],dim=-1)
   coords=sum(prob[...,j,None]*torch.roll(coords,-j,dims=-1) for j in range(4))
  elif VARIANT=='explicit':
   order=b[:,33:37]-65
   idx=(order[...,None]+k)%4
   coords=torch.cat([coords[:,:-4],torch.gather(coords[:,-4:],-1,idx)],dim=1)
  f=torch.cat([f[...,:87],coords],-1)
  return self.readout(h+self.proj(f))
P=C.c_void_p;U=C.c_uint;Q=C.c_uint64;Z=C.c_size_t
L=None
policy=None
def bind(n,a,r=C.c_int):
 f=getattr(L,n);f.argtypes=a;f.restype=r;return f
ptr=lambda a:a.ctypes.data
def activate(p):
 global L,policy,size,align,init,episode,query,scores,context_state
 policy=p;L=C.CDLL(str(Path(os.environ.get('TASK_LIB', 'liborder1.so')).resolve()))
 size=bind('tri_bytes',[],Z)();align=bind('tri_align',[],Z)();init=bind('tri_init',[P,Z,P,Z,Q,U]);episode=bind('task_multi',[P,P,Q,U,U,P,P,P,P,P,P,P]);query=bind('task_query',[P,P,P]);scores=bind('tri_scores',[P,P,P])
 context_state=bind('context_state',[P,P,P]) if p=='context' else None
activate('context')
verify=bind('verify_relation',[P,U]);order_valid=bind('task_order_valid',[P])
names=['emb.weight','proj.weight','block.norm.weight','block.norm.bias','block.qkv.weight','block.qkv.bias','block.out.weight','block.out.bias','block.n2.weight','block.n2.bias','block.ff.0.weight','block.ff.0.bias','block.ff.2.weight','block.ff.2.bias','block.bias','norm.weight','norm.bias','readout.weight','readout.bias','w']
def flat(m):
 d=m.state_dict();assert set(names)==set(d);a=np.concatenate([d[k].numpy().ravel() for k in names]);assert a.shape==(20192,) and np.isfinite(a).all();return a
sha=lambda x:hashlib.sha256(x.tobytes()).hexdigest()
def oracle(p):
 s,t,h=map(int,p[:3]);edges=p[3:30].reshape(9,3);r=0
 for a in range(2):
  reach={(s,a)}
  for _ in range(h):reach={(int(v),b) for u,v,c in edges for i in range(2) for b in range(2) if (int(u),i) in reach and int(c)&(8>>(2*i+b))}
  for b in range(2):
   if (t,b) in reach:r|=8>>(2*a+b)
 return r
PERMS=list(itertools.permutations(range(4)))
NOVEL=PERMS[::4];SEEN=[p for p in PERMS if p not in NOVEL]
def worlds(seed,n,order_panel='seen'):
 order_rng=np.random.default_rng(seed+197)
 rng=np.random.default_rng(seed);out=[]
 for i in range(n):
  v=rng.permutation(32);h=int(rng.integers(2,4));s,t=map(int,v[:2]);edges=[];r=i%16
  split=int(rng.integers(16));parts=[r&split,r&(~split&15)]
  for k in range(2):
   path=[s,*map(int,v[2+k*(h-1):2+(k+1)*(h-1)]),t];parity=0
   for a,b in zip(path[:-2],path[1:-1]):
    swap=int(rng.integers(2));parity^=swap;edges.append((a,b,6 if swap else 9))
   c=parts[k];c=((c&3)<<2)|((c&12)>>2) if parity else c;edges.append((path[-2],t,c))
  for j in range(9-len(edges)):edges.append((int(v[10+j]),int(v[20+j]),int(rng.integers(16))))
  rng.shuffle(edges);p=np.array([s,t,h,*[x for edge in edges for x in edge],63,58],np.uint8);assert oracle(p)==r; pool=NOVEL if order_panel=='novel' or (order_panel=='mixed' and i>=n//2) else SEEN; order=np.asarray(pool[int(order_rng.integers(len(pool)))],np.uint8)+65;out.append((np.concatenate([p,order]),r))
 rng.shuffle(out);return out

def answer(p,r):return np.array([48+bool(r&(8>>int(k-65))) for k in p[32:36]],np.uint8)
class Session:
 def __init__(self,w,epoch):
  self.buf=C.create_string_buffer(size+align);self.p=(C.addressof(self.buf)+align-1)//align*align;assert init(self.p,size,ptr(w),len(w),epoch,0);self.i=0;self.verification_ns=0
 def margin(self):
  a=np.empty(8,np.float64);n=Q();assert scores(self.p,ptr(a),C.byref(n));
  if policy=='context':
   bank=np.empty((8,8),np.float64);counts=np.empty(8,np.uint64);assert context_state(self.p,ptr(bank),ptr(counts));return float(bank[4,0]-bank[4,4]-.005)
  return float(a[0]-a[4]-.005)
 def run(self,p,r,mode,obs):
  z=np.empty((4,79),np.float32);l=np.empty((4,8),np.float32);m=np.empty(4,np.uint32);b=np.empty(4,np.uint8);rr=C.c_uint8();a=C.c_int();self.i+=1;vns=Q();labels=answer(p,r)
  assert episode(self.p,ptr(p),self.i*10,mode,obs,ptr(labels) if obs else None,ptr(z),ptr(l),ptr(m),ptr(b),C.byref(rr),C.byref(a),C.byref(vns)),(self.i,mode,obs)
  self.verification_ns+=vns.value;assert rr.value==r and np.isin(m,[0,4]).all();return z,l,m,b,a.value

def inputs(data,z,masks,answers=None):
 p=torch.from_numpy(np.stack([v[0] for v in data])).long();a=torch.from_numpy(np.stack([answer(p,r) for p,r in data]) if answers is None else np.asarray(answers)).long();prev=torch.cat([torch.full((len(data),1),256),p,a[:,:3]],1);x=torch.zeros(len(data),40,79);x[:,-4:]=torch.from_numpy(np.stack(z));x[:,-4:,75:78]*=torch.as_tensor(masks,dtype=torch.float32)[...,None];return prev,x

def targets(data):return torch.from_numpy(((np.stack([answer(p,r) for p,r in data])[...,None]>>np.arange(8))&1).astype(np.float32))
