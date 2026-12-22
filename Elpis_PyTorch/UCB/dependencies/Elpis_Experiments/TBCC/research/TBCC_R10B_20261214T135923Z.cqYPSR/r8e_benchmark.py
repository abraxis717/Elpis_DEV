"""Matched scheduler runs, frozen in-memory weights, no reference in timed native-only arms."""
from pathlib import Path
import hashlib,json
_raw=Path('bound_evaluate.py').read_bytes();_spec=json.loads(Path('spec.json').read_text());assert hashlib.sha256(_raw).hexdigest()==_spec['source_pins']['bound_evaluate.py']
_src=_raw.decode();_cut='\nfixture=fixtures();';assert _src.count(_cut)==1
from scheduler_batch import patch_scheduler
_prefix=_src.split(_cut)[0];_needle="exec(compile(_src,'native_bound_scheduler','exec'))";assert _prefix.count(_needle)==1
exec(compile(_prefix.replace(_needle,"exec(compile(patch_scheduler(_src),'native_bound_scheduler','exec'))"),'pinned_R8B_scheduler','exec'))
import bound_policy as BP
base_lib=B.L;simd_lib=base_lib;BATCH_MODE='byte'
bindings=[]
for ns in (globals(),B.__dict__):
 for name,fn in list(ns.items()):
  if isinstance(fn,C._CFuncPtr):bindings.append((ns,name,fn.__name__,fn.argtypes,fn.restype))
bp_functions=[(name,getattr(BP.L,name).argtypes,getattr(BP.L,name).restype) for name in ('bp_bytes','bp_align','bp_init','bp_arm','bp_start','bp_complete','bp_predict','bp_finish','bp_collect','bp_last','bp_view')]
def activate_arm(arm):
 lib=base_lib
 for ns,name,sym,args,ret in bindings:
  f=getattr(lib,sym);f.argtypes=args;f.restype=ret;ns[name]=f
 B.L=lib;BP.L=lib
 for name,args,ret in bp_functions:
  f=getattr(lib,name);f.argtypes=args;f.restype=ret
 assert lib.bp_bytes()==2816 and lib.bp_align()==8
SHADOW=True;timings={};counts={}
class ProfiledPolicy(BP.BoundAdmissionReuse):
 def __init__(self,owner):super().__init__(owner,shadow=SHADOW)
def timed(name):
 def wrapper(self,*a,**k):
  t=time.perf_counter_ns();v=getattr(BP.BoundAdmissionReuse,name)(self,*a,**k);timings[name]+=time.perf_counter_ns()-t;counts[name]+=1;return v
 return wrapper
for method in ('arm','start','complete','predict','publish','collect','reconcile'):setattr(ProfiledPolicy,method,timed(method))
AdmissionReuse=ProfiledPolicy
# Executed in the matched benchmark namespace, after loading pinned helpers.
arms=('byte','lane','multi')
eb=base_lib.eb_run;eb.argtypes=[P,Z,Z,P,P,P,P];eb.restype=C.c_int
def batch_arrays(owners):
 n=len(owners);ps=(P*n)(*owners);z=np.empty((n,4,79),np.float32);l=np.empty((n,4,8),np.float32);m=np.empty((n,4),np.uint32);b=np.empty((n,4),np.uint8)
 assert eb(ps,n,4*n,ptr(z),ptr(l),ptr(m),ptr(b))==1
 return z,l,m,b
def emit_ready(sessions,ready,metrics):
 groups=[ready] if BATCH_MODE=='multi' else [[a] for a in ready]
 for group in groups:
  t=time.perf_counter_ns();zs,ls,ms,bs=batch_arrays([sessions[k].p for k,a,other,r in group]);te=time.perf_counter_ns();dt=te-t
  metrics['owner_service_ns']+=dt;metrics['expressive_adapter_ns']+=dt;metrics['expressive_calls']+=1;metrics['expressive_batch_hist'][len(group)]+=1
  for j,(k,a,other,r) in enumerate(group):
   z,l,m,b=zs[j],ls[j],ms[j],bs[j];ev=a['admissions'][0]==1
   assert np.all(z[:,72]==ev) and np.all(z[:,77]==1) and np.all(z[:,71]==0) and np.all(z[:,76]==0) and np.all(z[:,75]==np.float32(((r*8192+7)//15-4096)/4096))
   assert np.all(z[:,70]==(np.float32(a['jobs'][0].result[0][0]/4096) if ev else 0)) and np.all((m&np.uint32(7^(6 if ev else 4)))==0)
   a['z'].extend(z);a['l'].extend(l);a['m'].extend(m);a['b'].extend(b);metrics['owner_bytes']+=4;metrics['generated_feedback_isolation']+=4;metrics['owner_bytes_other_pending']+=4*bool(other);metrics['generated_while_other_pending']+=4*bool(other);metrics['late_drains']+=int(not a['admissions'][0])
  stamp=time.perf_counter_ns()
  for k,a,other,r in group:a['emitted']=stamp;metrics['emission_latency_ns'].append(stamp-a['start'])
# Serialized negative-control fixture; no worker touches the inspected state.
def batch_fixture(weights,examples,worlds):
 ss=[Session(weights,800+i) for i in range(2)];z=np.full((2,4,79),17,np.float32);l=np.full((2,4,8),19,np.float32);m=np.full((2,4),23,np.uint32);b=np.full((2,4),29,np.uint8);checks=0
 def bad(owners,n,cap):
  nonlocal checks
  old=[C.string_at(s.p,size) for s in ss];out=[a.tobytes() for a in (z,l,m,b)];ps=(P*len(owners))(*owners)
  assert eb(ps,n,cap,ptr(z),ptr(l),ptr(m),ptr(b))==0
  assert old==[C.string_at(s.p,size) for s in ss] and out==[a.tobytes() for a in (z,l,m,b)];checks+=1
 bad([ss[0].p],1,4);bad([ss[0].p],0,4);bad([ss[0].p],9,36)
 for i,s in enumerate(ss):
  p,r=examples[i];x=worlds[i][0];begin(s,p,x);assert order_task(s.p,ptr(p));bad([s.p],1,4);snap=graph_snapshot(p);assert verify(ptr(p),r);sync_complete(s,2,snap,cog_payload(r),1);bad([s.p],1,4);sync_complete(s,1,x,temp_payload(0),1)
 bad([ss[0].p,ss[0].p],2,8);bad([ss[0].p,ss[1].p],2,7);bad([ss[0].p,None],2,8)
 before=[tick(s.p) for s in ss];batch_arrays([s.p for s in ss]);assert [tick(s.p) for s in ss]==[t+4 for t in before];bad([ss[0].p,ss[1].p],2,8)
 for s in ss:end(s)
 return dict(invalid_atomic=checks,valid_lanes=2,committed_bytes=8)

seed=S['folds'][0];n,cal,ticks,steps=(256,32,16,200) if small else (S['train'],S['calibration'],S['stream_ticks'],S['steps']);ticks=8 if mechanics else ticks
N=K*ticks;train=worlds(seed*100+1,n);calib=worlds(seed*100+2,cal);held=worlds(seed*100+3,N,'mixed')
if mechanics:cal=16;calib=calib[:cal]
assert not ({p[:32].tobytes() for p,r in train}&{p[:32].tobytes() for p,r in calib+held}) and not ({p[:32].tobytes() for p,r in calib}&{p[:32].tobytes() for p,r in held})
zero=np.zeros(20192,np.float32);torch.manual_seed(seed);rng=np.random.default_rng(seed);model=Model('late');opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.01)
if not mechanics:
 tw=[temporal_world(seed*10+0,i) for i in range(n)];tv=[fvalue(T.infer(x)) for x,_,_,_ in tw];labels=np.stack([encoded(p,r,t) for (p,r),(_,t,_,_) in zip(train,tw)]);s=Session(zero,1);z=[observed_episode(s,p,r,x,v,label,6) for (p,r),(x,t,_,_),v,label in zip(train,tw,tv,labels)];y=binary_targets(labels);prev,xx=prepare_input(train,z,np.full((n,4),6),labels)
 for step in range(steps):
  ix=rng.integers(n,size=32);f=xx[ix].clone();drop=rng.integers(0,4,size=32);f[:,-4:,70:73]*=torch.from_numpy(((drop&1)!=0).astype(np.float32))[:,None,None];f[:,-4:,75:78]*=torch.from_numpy(((drop&2)!=0).astype(np.float32))[:,None,None];opt.zero_grad(set_to_none=True);l=model(prev[ix],f)[:,-4:];loss=F.binary_cross_entropy_with_logits(l,y[ix])+.25*F.cross_entropy(model.address_logits.reshape(-1,4),(prev[ix,33:37]-65).reshape(-1));loss.backward();assert torch.isfinite(loss) and all(v.grad is not None and torch.isfinite(v.grad).all() for v in model.parameters());opt.step()
 del opt,s,z,xx,prev,y,tw,tv,labels
model.eval();weights=flat(model);digest=sha(weights);cw=[temporal_world(seed*10+1,i) for i in range(cal)];cv=[fvalue(T.infer(x)) for x,_,_,_ in cw];hw=streams(seed*10+2,ticks);truth=np.stack([encoded(p,r,t) for (p,r),(_,t,_,_) in zip(held,hw)]);expected_addr=np.stack([p[32:36]-65 for p,r in held])
batch_fixture_result=batch_fixture(weights,held,hw)
rows=[];refs={};checks=dict(logit_checks=0,max_logit_error=0.,matched_queries=0,exact_zero_checks=0,lineage_checks=0,maturation_checks=0,max_publication_delta=0)
reps=1 if small else S['repeats']
for rep in range(reps):
 for mode in S['arms']:
  for arm in arms[rep%3:]+arms[:rep%3]:
   activate_arm(arm);SHADOW=False;BATCH_MODE=arm;timings={k:0 for k in ('arm','start','complete','predict','publish','collect','reconcile')};counts=dict(timings)
   for k in native_stats:native_stats[k]=0
   result,m=schedule(weights,calib,cw,cv,held,hw,mode)
   assert counts['start']==counts['predict']==counts['reconcile']==counts['arm']==counts['publish']==N and counts['collect']>=N
   assert native_stats['state_checks']==0;assert sum(m['expressive_batch_hist'])==m['expressive_calls'];assert sum(i*v for i,v in enumerate(m['expressive_batch_hist']))==(4*N if arm=='byte' else N);assert m['expressive_calls']==4*N if arm=='byte' else m['expressive_calls']==N if arm=='lane' else m['expressive_calls']<=N
   assert sha(flat(model))==digest and sha(weights)==digest
   zz,pp,mm,bb,qq,vv,aa=zip(*result);pred=np.stack(pp);b=np.stack(bb);mask=np.stack(mm);features=np.stack(zz);pub=np.asarray(vv,dtype=np.int64);admit=np.asarray(aa);prev,x=prepare_input(held,zz,mask,b)
   with torch.inference_mode():ref=model(prev,x)[:,-4:].numpy();addr=model.address_logits.argmax(-1).numpy()
   err=float(np.max(np.abs(pred-ref)));assert err<1e-4;checks['max_logit_error']=max(checks['max_logit_error'],err);checks['logit_checks']+=pred.size
   assert np.array_equal(b,((pred>0)*(1<<np.arange(8))).sum(-1));origins=[None]*K;admitted=[set() for _ in range(K)]
   for i,(step,age,v,raw,matured,refresh,skipped,source) in enumerate(qq):
    lane=i%K;assert step==i//K and refresh==(step%8==0);assert matured==sum(t+6<=step for t in admitted[lane]);checks['maturation_checks']+=1
    if refresh:origins[lane]=None
    if aa[i]==1:
     admitted[lane].add(step)
     if refresh:assert not skipped and age==0 and source==step;origins[lane]=step
     if age>=0:assert source==origins[lane] and age==step-source and age<8;checks['lineage_checks']+=1
     else:assert source is None and origins[lane] is None
     assert vv[i]==int(np.rint(np.clip(v/3,-1,1)*4096))
    else:assert refresh
   assert m['refresh_attempts']==N//8 and m['forecast_rows']==(N//8 if mode=='reference' else 0) and m['skipped_rows']==(0 if mode=='reference' else N//8)
   assert m['admission_counts']==([N,0,0] if mode=='reference' else [N-N//8,0,N//8])
   pub=np.where(admit==1,pub,0)
   if mode not in refs:refs[mode]=(features.copy(),pred.copy(),mask.copy(),b.copy(),pub.copy(),admit.copy())
   f0,p0,m0,b0,v0,a0=refs[mode];assert np.array_equal(admit,a0)
   delta=int(np.max(np.abs(pub-v0)));checks['max_publication_delta']=max(checks['max_publication_delta'],delta);assert delta<=1
   agr=float(np.all(b==b0,axis=1).mean());magr=float((mask==m0).mean());checks['matched_queries']+=N
   if mode=='skip_zero':
    assert all(np.array_equal(a,c) for a,c in zip((features,pred,mask,b,pub,admit),refs[mode]));checks['exact_zero_checks']+=pred.size
   elif delta==0 and np.array_equal(b,b0) and np.array_equal(mask,m0):
    assert np.array_equal(features,f0);assert np.array_equal(pred,p0)
   valid=(b>=48)&(b<=51);graph=valid&((b&2)==(truth&2));acc=float(np.all(b==truth,axis=1).mean());worker_policy_ns=sum(timings[k] for k in ('start','complete','predict','publish','reconcile'))
   row=dict(rep=rep,mode=mode,arm=arm,n=N,accuracy=acc,graph_accuracy=float(graph.mean()),address_accuracy=float((addr==expected_addr).mean()),valid_ascii=float(valid.mean()),answer_agreement=agr,mask_agreement=magr,publication_delta=delta,matched_logit_max=float(np.max(np.abs(pred-p0))),shadow_state_checks=native_stats['state_checks'],policy_method_ns=dict(timings),policy_method_calls=dict(counts),worker_policy_ns=worker_policy_ns,**m)
   rows.append(row);print(json.dumps(row,separators=(',',':')),flush=True)
if not small:assert T.digest()==S['temp_weight_digest']
contract=dict(smoke=smoke,mechanics=mechanics,actual_chronos=not small,seed=seed,train=n,steps=0 if mechanics else steps,weight_sha256=digest,weights_persisted=False,model_digest=None if small else T.digest(),rows=len(rows),session_bytes=size+2816,session_capacity=K,batch_fixture=batch_fixture_result,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,**checks)
if mechanics:print(json.dumps(dict(contract=contract,rows=rows)));sys.exit()
for name,v in [('rows.json',rows),('contract.json',contract)]:Path(name).write_text(json.dumps(v,allow_nan=False)+'\n')
