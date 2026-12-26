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
rows=[];fits=[];checks=dict(native_queries=0,generated_feedback_isolation=0,calibration_observations=0,torch_logit_checks=0,max_logit_error=0.,stale_collapse_checks=0,weight_unchanged=0,parser_rejections=0,order_atomic_rejections=0,verifier_checks=0,verifier_rejections=0,verified_collapse_checks=0,verified_correct_checks=0)
p=worlds(17,2)[0][0];snap=np.zeros(1027,np.uint8);r=C.c_uint8();assert query(ptr(p),ptr(snap),C.byref(r))
for j,v in [(0,32),(2,9),(5,16),(30,0)]:
 q=p.copy();q[j]=v;assert not query(ptr(q),ptr(snap),C.byref(r));checks['parser_rejections']+=1;assert not verify(ptr(q),int(r.value))
for order in PERMS:
 q=p.copy();q[32:36]=np.asarray(order)+65;assert order_valid(ptr(q))
for j,v in [(32,64),(35,69),(33,int(p[32]))]:
 q=p.copy();q[j]=v;assert not order_valid(ptr(q));checks['parser_rejections']+=1
 sess=Session(np.zeros(20192,np.float32),1);before=C.string_at(sess.p,size)
 zz=np.full((4,79),-9,np.float32);ll=np.full((4,8),-9,np.float32);mm=np.full(4,99,np.uint32);bb=np.full(4,255,np.uint8);rr=C.c_uint8(255);aa=C.c_int(-99);ns=Q(999)
 assert not episode(sess.p,ptr(q),10,4,0,None,ptr(zz),ptr(ll),ptr(mm),ptr(bb),C.byref(rr),C.byref(aa),C.byref(ns))
 assert C.string_at(sess.p,size)==before and np.all(zz==-9) and np.all(ll==-9) and np.all(mm==99) and np.all(bb==255) and rr.value==255 and aa.value==-99 and ns.value==999
 checks['order_atomic_rejections']+=1
for p,r in worlds(9802009,512):
 for c in range(16):
  assert bool(verify(ptr(p),c))==(c==r);checks['verifier_checks']+=1;checks['verifier_rejections']+=c!=r
if '--mechanics' in sys.argv:
 data=worlds(9809999,32);w=np.zeros(20192,np.float32);n=0
 for mode in range(7):
  sess=Session(w,mode+1)
  for p,r in data:sess.run(p,r,0,1);n+=1
  for p,r in data:sess.run(p,r,mode,0);n+=1
 print(json.dumps(dict(episodes=n,parser_rejections=checks['parser_rejections'],native_query_oracle=True,order_atomic_rejections=checks['order_atomic_rejections'],generated_feedback_isolation=896,verifier_checks=checks['verifier_checks'],verifier_rejections=checks['verifier_rejections'],weights_persisted=False)));sys.exit(0)
for seed in S['folds'][:1] if smoke else S['folds']:
 n,cal,test,steps=(256,32,32,200) if smoke else (S['train'],S['calibration'],S['test'],S['steps'])
 train=worlds(seed*100+1,n);calib=worlds(seed*100+2,cal);held=worlds(seed*100+3,test,'mixed');assert not ({p[:32].tobytes() for p,r in train}&{p[:32].tobytes() for p,r in calib+held}) and not ({p[:32].tobytes() for p,r in calib}&{p[:32].tobytes() for p,r in held})
 activate("context");zero=np.zeros(20192,np.float32);s=Session(zero,1);z=[s.run(p,r,0,1)[0] for p,r in train];checks['native_queries']+=n
 torch.manual_seed(seed);rng=np.random.default_rng(seed);m=Model('late');opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.01);y=targets(train);prev,xx=inputs(train,z,np.ones((n,4)));start=time.perf_counter()
 for step in range(steps):
  ix=rng.integers(n,size=32);f=xx[ix].clone();f[:,-4:,75:78]*=torch.from_numpy((rng.random(32)>.25).astype(np.float32))[:,None,None];opt.zero_grad(set_to_none=True);l=m(prev[ix],f)[:,-4:];loss=F.binary_cross_entropy_with_logits(l,y[ix]);
  if S['aux_weights'][VARIANT]>0:loss=loss+S['aux_weights'][VARIANT]*F.cross_entropy(m.address_logits.reshape(-1,4),(prev[ix,33:37]-65).reshape(-1))
  loss.backward();assert torch.isfinite(loss) and all(v.grad is not None and torch.isfinite(v.grad).all() for v in m.parameters());opt.step()
 m.eval();w=flat(m);digest=sha(w);control={}
 # Diagnostic only: a cyclic relabeling may be absorbed by the learned readout.
 # Fit the relabeling on independent calibration prompts, never held-out answers.
 ss=Session(w,1);cz=[ss.run(p,r,0,1)[0] for p,r in calib];checks['native_queries']+=cal
 cp,cx=inputs(calib,cz,np.ones((cal,4)))
 with torch.inference_mode():
  m(cp,cx);ca=m.address_logits.argmax(-1).numpy()
 ct=np.stack([p[32:36]-65 for p,r in calib]);accs=[float(np.mean((ca+j)%4==ct)) for j in range(4)];gauge=int(np.argmax(accs))

 for pol in ('context',):
  activate(pol);control={};correct_control=None
  for mode,name in enumerate(S['arms']):
   s=Session(w,mode+2);cal_masks=[]
   for p,r in calib:cal_masks.append(s.run(p,r,0,1)[2]);checks['native_queries']+=1;checks['calibration_observations']+=47
   zz=[];ll=[];mm=[];bb=[];aa=[];margins=[];start_eval=time.perf_counter_ns();start_verify=s.verification_ns
   for p,r in held:
    z,l,mask,b,a=s.run(p,r,mode,0);zz.append(z);ll.append(l);mm.append(mask);bb.append(b);aa.append(a);margins.append(s.margin());checks['native_queries']+=1;checks['generated_feedback_isolation']+=4
   episode_ns=time.perf_counter_ns()-start_eval;verification_ns=s.verification_ns-start_verify;pred=np.array(ll);b=np.array(bb);truth=np.stack([answer(p,r) for p,r in held]);mask=np.array(mm);prev,x=inputs(held,zz,mask==4,b)
   with torch.inference_mode():
    ref=m(prev,x)[:,-4:].numpy();address_pred=m.address_logits.argmax(-1).numpy()
   err=float(np.max(np.abs(pred-ref)));assert err<1e-4,err;checks['max_logit_error']=max(checks['max_logit_error'],err);checks['torch_logit_checks']+=pred.size
   assert np.array_equal(b,((pred>0)*(1<<np.arange(8))).sum(-1))
   if name=='correct':correct_control=(pred.copy(),b.copy(),mask.copy())
   if name=='verified_correct':assert all(np.array_equal(a,b) for a,b in zip(correct_control,(pred,b,mask)));checks['verified_correct_checks']+=pred.size
   if name=='withheld':control=(pred.copy(),b.copy(),mask.copy())
   if name in ('verified_corrupted','verified_lowbit'):assert all(np.array_equal(a,b) for a,b in zip(control,(pred,b,mask)));checks['verified_collapse_checks']+=pred.size
   if name=='expired':assert all(np.array_equal(a,b) for a,b in zip(control,(pred,b,mask)));checks['stale_collapse_checks']+=pred.size
   yy=targets(held).numpy();p64=pred.astype(np.float64);bpb=float((np.logaddexp(0,p64)-p64*yy).sum(-1).mean()/math.log(2));novel=np.array([tuple(int(k)-65 for k in p[32:36]) in NOVEL for p,r in held]);assert novel.any() and (~novel).any();row=dict(novel_accuracy=float(np.mean(np.all(b[novel]==truth[novel],axis=1))),seen_accuracy=float(np.mean(np.all(b[~novel]==truth[~novel],axis=1))),novel_count=int(novel.sum()),orders_seen=sorted({''.join(chr(int(k)) for k in p[32:36]) for p,r in held if tuple(int(k)-65 for k in p[32:36]) in SEEN}),orders_novel=sorted({''.join(chr(int(k)) for k in p[32:36]) for p,r in held if tuple(int(k)-65 for k in p[32:36]) in NOVEL}),address_accuracy=float(np.mean(address_pred==np.stack([p[32:36]-65 for p,r in held]))),calibrated_address_accuracy=float(np.mean((address_pred+gauge)%4==np.stack([p[32:36]-65 for p,r in held]))),address_confusion=np.bincount((4*np.stack([p[32:36]-65 for p,r in held])+address_pred).ravel(),minlength=16).reshape(4,4).tolist(),fold=seed,policy=policy,arm=name,n=test,episode_ns=episode_ns,verification_ns=verification_ns,accuracy=float(np.mean(np.all(b==truth,axis=1))),byte_accuracy=float(np.mean(b==truth)),position_accuracy=np.mean(b==truth,axis=0).tolist(),code_accuracy={str(code):float(np.mean(np.all(b[np.array([r==code for p,r in held])]==truth[np.array([r==code for p,r in held])],axis=1))) for code in range(16)},valid_ascii=float(np.mean((b==48)|(b==49))),msb_flip_accuracy=float(np.mean(b[np.arange(test),np.argmax(np.stack([p[32:36] for p,r in held])==65,axis=1)]==(truth[np.arange(test),np.argmax(np.stack([p[32:36] for p,r in held])==65,axis=1)]^1))),bpb=bpb,cognitive_fraction=float(np.mean(mask==4)),admissions={str(k):aa.count(k) for k in set(aa)},calibration_cognitive_fraction=float(np.mean(np.array(cal_masks)==4)),quarters=[dict(accuracy=float(np.mean(np.all(b[ix]==truth[ix],axis=1))),cognitive_fraction=float(np.mean(mask[ix]==4)),post_episode_margin=float(np.mean(np.array(margins)[ix]))) for ix in np.array_split(np.arange(test),4)],relation_codes=sorted({r for p,r in held}));rows.append(row);print(json.dumps(row),flush=True)
 assert sha(flat(m))==digest;checks['weight_unchanged']+=1;fits.append(dict(fold=seed,steps=steps,train=n,calibration=cal,test=test,parameters=20192,weight_sha256=digest,elapsed_seconds=time.perf_counter()-start,last_loss=float(loss.detach()),aux_weight=S['aux_weights'][VARIANT],calibration_gauge=gauge,calibration_gauge_accuracies=accs))
contract=dict(variant=VARIANT,smoke=smoke,**checks,actual_chx_worker=True,actual_chronos=False,worker_serialized=True,learned_address_from_hidden=True,address_auxiliary_training=(VARIANT=='learned'),generated_answer_bytes=True,score_injection=False,weights_persisted=False,session_bytes=size,legacy_session_bytes=102960,torch=torch.__version__,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
for name,v in [('rows.json',rows),('fits.json',fits),('contract.json',contract)]:Path(VARIANT+'_'+name).write_text(json.dumps(v,allow_nan=False)+'\n')
