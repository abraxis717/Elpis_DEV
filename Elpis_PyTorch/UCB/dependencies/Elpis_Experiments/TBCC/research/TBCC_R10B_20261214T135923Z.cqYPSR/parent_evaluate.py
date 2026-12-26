import os
os.environ['VARIANT']='learned';os.environ.setdefault('TASK_LIB','libcomplement.so')
import training_base as B
from training_base import *
import temp_loader as T
import threading
mechanics='--mechanics' in sys.argv;small=smoke or mechanics
assert sys.argv[1:] in ([],['--smoke'],['--mechanics'])
torch.use_deterministic_algorithms(True)
class Key(C.Structure):
 _fields_=[(k,Q) for k in ('epoch','id','origin','revision','ttl','byte_origin')]+[('domain',C.c_uint32)]
assert C.sizeof(Key)==56 and size==103472
start_task=bind('async_begin',[P,P,Q]);order_task=bind('async_order',[P,P]);byte_task=bind('async_byte',[P,P,P,P,P]);end_task=bind('async_end',[P]);port=bind('tri_port',[P,U],P);advance=bind('tri_advance',[P,U,Q]);invalidate=bind('tri_invalidate',[P,U]);collect=bind('tri_collect',[P,U]);issue=bind('tri_issue',[P,U,P,Z]);tick=bind('tri_tick',[P],Q);claim=bind('concurrent_worker_claim',[P,P,P,Z,P]);finish=bind('concurrent_worker_finish',[P,P,P]);cquery=bind('cognitive_query',[P,Z,P]);drained=bind('tri_drained',[P]);verify=bind('verify_relation',[P,U]);force=bind('joint_force',[P,U]);pending=bind('joint_pending',[P],U)
families=('periodic','modulated','ar','regime')
def context(seed,i):return T.context(families[i%4],seed*1000+i)[:512].copy()
def fvalue(q):return int(np.rint(np.clip(q[5,1]/3,-1,1)*4096))
def seasonal(x):
 lag=min(range(8,65),key=lambda j:float(np.mean(np.abs(x[-64:]-x[-64-j:-j]))));return float(x[517-lag])
def temp_payload(v):
 r=np.zeros(8,np.int16);r[1]=v;return r
def graph_snapshot(p):
 a=np.zeros(1027,np.uint8);a[:3]=p[:3]
 for u,v,c in p[3:30].reshape(9,3):a[3+32*int(u)+int(v)]=c
 return a
def cog_payload(code):
 r=np.zeros(8,np.int16);r[2]=(code*8192+7)//15-4096;r[3:7]=[4096 if code&(8>>k) else -4096 for k in range(4)];return r
class Worker:
 # One owner and one worker per independent mailbox; bounded fixture waits.
 def __init__(self,s,d):
  self.d=d;self.port=port(s.p,d);assert self.port;self.wake=threading.Event();self.release=threading.Event();self.done=threading.Event();self.stop=False;self.error=None;self.jobs=0;self.thread=threading.Thread(target=self.loop);self.thread.start()
 def loop(self):
  try:
   while self.wake.wait(30):
    self.wake.clear()
    if self.stop:return
    expected,packet,mode,origin=self.task;key=Key();n=Z();snap=np.empty(4096,np.uint8)
    assert claim(self.port,C.byref(key),ptr(snap),snap.size,C.byref(n)) and key.domain==self.d and key.origin==origin and key.ttl==7-self.d
    raw=snap[:n.value].tobytes();assert raw==expected
    t=time.perf_counter_ns()
    if self.d==1:
     assert n.value==2048;x=np.frombuffer(raw,dtype='<f4').copy();assert np.isfinite(x).all();q=T.infer(x);v=fvalue(q);res=temp_payload(v);valid=mode!='withheld';v=int(np.rint(np.clip((x[-1] if mode=='persistence' else seasonal(x))/3,-1,1)*4096)) if mode in ('persistence','seasonal') else v;res=temp_payload(v);extra=(v,sha(q))
    else:
     assert n.value==1027;rr=C.c_uint8();assert cquery(ptr(snap),n.value,C.byref(rr));code=rr.value^(8 if mode=='corrupt' else 0);valid=bool(verify(ptr(np.frombuffer(packet,dtype=np.uint8)),code)) and mode!='withheld';res=cog_payload(code);extra=(rr.value,valid)
    t1=time.perf_counter_ns();assert self.release.wait(15);assert finish(self.port,C.byref(key),ptr(res) if valid else None)
    self.result=(extra,t,t1,int(key.byte_origin));self.jobs+=1;self.done.set()
   raise RuntimeError('worker idle timeout')
  except BaseException as e:self.error=repr(e);self.done.set()
 def launch(self,snap,packet,mode,origin):
  assert not self.error and not self.wake.is_set();self.done.clear();self.release.clear();self.task=(snap.tobytes(),packet,mode,origin);self.wake.set()
 def publish(self):
  self.release.set();assert self.done.wait(20) and self.error is None,self.error;return self.result
 def close(self):
  self.stop=True;self.release.set();self.wake.set();self.thread.join(21);assert not self.thread.is_alive() and self.error is None,self.error

def sync_complete(s,d,snap,result,expected):
 key=Key();n=Z();buf=np.empty(4096,np.uint8);p=port(s.p,d);assert p and claim(p,C.byref(key),ptr(buf),len(buf),C.byref(n));assert key.domain==d and n.value==snap.nbytes and buf[:n.value].tobytes()==snap.tobytes();assert finish(p,C.byref(key),ptr(result) if result is not None else None);assert collect(s.p,d)==expected

def begin(s,p,x):
 s.i+=1;origin=s.i*10;assert advance(s.p,1,origin) and start_task(s.p,ptr(p),origin) and issue(s.p,1,ptr(x),x.nbytes);assert pending(s.p)==3;return origin

def getbyte(s):
 z=np.empty(79,np.float32);l=np.empty(8,np.float32);m=np.empty(1,np.uint32);b=np.empty(1,np.uint8);assert byte_task(s.p,ptr(z),ptr(l),ptr(m),ptr(b));return z,l,int(m[0]),int(b[0])

def end(s):
 assert invalidate(s.p,1) and end_task(s.p) and drained(s.p)

observe_answer=bind('complementary_observe',[P,U,P,P,P])
# Target is a future observation, not the forecast or the worker's result.
# Only history[:512] enters the TEMP request. Outcome is used solely for
# offline training, historical calibration and held-out scoring.
def temporal_world(seed,i):
 y=T.context(families[i%4],seed*1000+i);x=y[:512].copy();return x,int(y[517]>=0),float(y[517]),families[i%4]
def encoded(p,r,t):return (48+2*(answer(p,r)-48)+t).astype(np.uint8)
def binary_targets(labels):return torch.from_numpy(((np.asarray(labels)[...,None]>>np.arange(8))&1).astype(np.float32))
def prepare_input(data,z,mask,labels):
 prev,x=inputs(data,z,(mask&4)!=0,labels);x[:,-4:,70:73]*=torch.as_tensor((mask&2)!=0,dtype=torch.float32)[...,None];return prev,x

def observed_episode(s,p,r,x,v,label,mask):
 origin=begin(s,p,x);snap=graph_snapshot(p);assert order_task(s.p,ptr(p));assert verify(ptr(p),r)
 sync_complete(s,1,x,temp_payload(v) if mask&2 else None,1 if mask&2 else 3)
 sync_complete(s,2,snap,cog_payload(r) if mask&4 else None,1 if mask&4 else 3)
 z=np.empty((4,79),np.float32);l=np.empty((4,8),np.float32);m=np.empty(4,np.uint32)
 for j,b in enumerate(label):
  assert observe_answer(s.p,int(b),ptr(z[j]),ptr(l[j]),ptr(m[j:j+1]));assert z[j,72]==bool(mask&2) and z[j,77]==bool(mask&4)
 end(s);return z

def calibrate(s,data,worlds,forecast):
 for (p,r),(x,t,_,_),v in zip(data,worlds,forecast):
  for mask in (0,2,4,6):observed_episode(s,p,r,x,v,encoded(p,r,t),mask)
 bank=np.empty((8,8),np.float64);counts=np.empty(8,np.uint64);assert context_state(s.p,ptr(bank),ptr(counts));assert all(counts[k]==4*len(data) for k in (2,4,6));return bank,counts

def run_joint(s,ws,p,r,x,mode):
 origin=begin(s,p,x);snap=graph_snapshot(p);tc='withheld' if mode in ('local','cognitive_only') else mode if mode in ('persistence','seasonal') else 'normal';cc='withheld' if mode in ('local','temp_only') else 'corrupt' if mode=='corrupt_cognitive' else 'normal';packet=p[:32].tobytes()
 ws[0].launch(x,packet,tc,origin);ws[1].launch(snap,packet,cc,origin);assert order_task(s.p,ptr(p)) and pending(s.p)==3 and collect(s.p,1)==collect(s.p,2)==0
 (v,qhash),ts,te,tbo=ws[0].publish();assert tick(s.p)==tbo+4
 if mode=='expired_temp':assert advance(s.p,1,origin+6)
 ea=collect(s.p,1);assert ea==(3 if tc=='withheld' else 2 if mode=='expired_temp' else 1)
 (rr,valid),cs,ce,cbo=ws[1].publish();assert rr==r and tbo==cbo and valid==(cc=='normal');ca=collect(s.p,2);assert ca==(1 if valid else 3)
 zz=[];ll=[];mm=[];bb=[]
 for _ in range(4):
  z,l,m,b=getbyte(s);ev=ea==1;cv=ca==1;assert z[72]==ev and z[77]==cv and z[71]==0 and z[76]==0 and z[70]==(np.float32(v/4096) if ev else 0) and z[75]==(np.float32(((r*8192+7)//15-4096)/4096) if cv else 0);assert (m & ~((2 if ev else 0)|(4 if cv else 0)))==0
  zz.append(z);ll.append(l);mm.append(m);bb.append(b)
 end(s);return np.array(zz),np.array(ll),np.array(mm),np.array(bb),ea,ca,qhash,te-ts,ce-cs,max(0,min(te,ce)-max(ts,cs)),v

checks=dict(logit_checks=0,max_logit_error=0.,generated_feedback_isolation=0,worker_queries=[0,0],worker_threads=0,both_pending_prompt_bytes=0,both_present_answer_bytes=0,rejected_equivalence=0,forecast_exact_checks=0,immutable_weights=0,training_forecasts=0,calibration_forecasts=0,worker_overlap_ns=0,temp_inference_ns=0,chx_inference_ns=0)
rows=[];fits=[];forecast_rows=[]
for seed in S['folds'][:1] if small else S['folds']:
 n,cal,test,steps=(256,32,32,200) if small else (S['train'],S['calibration'],S['test'],S['steps']);train=worlds(seed*100+1,n);calib=worlds(seed*100+2,cal);held=worlds(seed*100+3,test,'mixed');assert not ({p[:32].tobytes() for p,r in train}&{p[:32].tobytes() for p,r in calib+held}) and not ({p[:32].tobytes() for p,r in calib}&{p[:32].tobytes() for p,r in held})
 if mechanics:test=16;held=held[:test];cal=16;calib=calib[:cal]
 zero=np.zeros(20192,np.float32);torch.manual_seed(seed);rng=np.random.default_rng(seed);model=Model('late');opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.01)
 if not mechanics:
  tw=[temporal_world(seed*10+0,i) for i in range(n)];tv=[fvalue(T.infer(x)) for x,_,_,_ in tw];checks['training_forecasts']+=n;labels=np.stack([encoded(p,r,t) for (p,r),(_,t,_,_) in zip(train,tw)]);s=Session(zero,1);z=[observed_episode(s,p,r,x,v,label,6) for (p,r),(x,t,_,_),v,label in zip(train,tw,tv,labels)];y=binary_targets(labels);prev,xx=prepare_input(train,z,np.full((n,4),6),labels)
  for step in range(steps):
   ix=rng.integers(n,size=32);f=xx[ix].clone();drop=rng.integers(0,4,size=32);f[:,-4:,70:73]*=torch.from_numpy(((drop&1)!=0).astype(np.float32))[:,None,None];f[:,-4:,75:78]*=torch.from_numpy(((drop&2)!=0).astype(np.float32))[:,None,None];opt.zero_grad(set_to_none=True);l=model(prev[ix],f)[:,-4:];loss=F.binary_cross_entropy_with_logits(l,y[ix])+.25*F.cross_entropy(model.address_logits.reshape(-1,4),(prev[ix,33:37]-65).reshape(-1));loss.backward();assert torch.isfinite(loss) and all(v.grad is not None and torch.isfinite(v.grad).all() for v in model.parameters());opt.step()
 model.eval();weights=flat(model);digest=sha(weights);controls={};cw=[temporal_world(seed*10+1,i) for i in range(cal)];cv=[fvalue(T.infer(x)) for x,_,_,_ in cw];hw=[temporal_world(seed*10+2,i) for i in range(test)];truth=np.stack([encoded(p,r,t) for (p,r),(_,t,_,_) in zip(held,hw)]);novel=np.array([tuple(int(k)-65 for k in p[32:36]) in NOVEL for p,r in held]);assert novel.any() and (~novel).any();checks['calibration_forecasts']+=cal;forecast_hashes=None;base_bank=None
 for mode in S['arms']:
  sess=Session(weights,2);bank,counts=calibrate(sess,calib,cw,cv)
  if base_bank is None:base_bank=(bank,counts)
  else:assert all(np.array_equal(a,b) for a,b in zip(base_bank,(bank,counts)))
  ws=[Worker(sess,d) for d in (1,2)];assert ws[0].port!=ws[1].port;zz=[];ll=[];mm=[];bb=[];aa=[];qq=[];vv=[];start=time.perf_counter_ns();t_ns=c_ns=overlap=0
  try:
   for (p,r),(x,_,_,_) in zip(held,hw):
    z,l,m,b,ea,ca,qhash,tn,cn,on,v=run_joint(sess,ws,p,r,x,mode);zz.append(z);ll.append(l);mm.append(m);bb.append(b);aa.append((ea,ca));qq.append(qhash);vv.append(v);t_ns+=tn;c_ns+=cn;overlap+=on
   assert all(w.jobs==test for w in ws) and drained(sess.p)
  finally:
   for w in ws:w.close()
  if forecast_hashes is None:forecast_hashes=qq
  else:assert forecast_hashes==qq;checks['forecast_exact_checks']+=test
  pred=np.array(ll);b=np.array(bb);mask=np.array(mm);prev,x=prepare_input(held,zz,mask,b)
  with torch.inference_mode():ref=model(prev,x)[:,-4:].numpy();addr=model.address_logits.argmax(-1).numpy()
  err=float(np.max(np.abs(pred-ref)));assert err<1e-4;checks['max_logit_error']=max(checks['max_logit_error'],err);checks['logit_checks']+=pred.size;checks['generated_feedback_isolation']+=test*4;checks['worker_queries'][0]+=test;checks['worker_queries'][1]+=test;checks['worker_threads']+=2;checks['both_pending_prompt_bytes']+=test*4;checks['both_present_answer_bytes']+=int(np.sum((np.array(zz)[:,:,72]>0)&(np.array(zz)[:,:,77]>0)));checks['worker_overlap_ns']+=overlap;checks['temp_inference_ns']+=t_ns;checks['chx_inference_ns']+=c_ns
  assert np.array_equal(b,((pred>0)*(1<<np.arange(8))).sum(-1));controls[mode]=(pred,b,mask)
  if mode in ('expired_temp','corrupt_cognitive'):
   control='cognitive_only' if mode=='expired_temp' else 'temp_only';assert all(np.array_equal(a,b0) for a,b0 in zip(controls[control],controls[mode]));checks['rejected_equivalence']+=pred.size
  yy=binary_targets(truth).numpy();p64=pred.astype(np.float64);valid=(b>=48)&(b<=51);graph=valid&((b&2)==(truth&2));future=valid&((b&1)==(truth&1));rows.append(dict(fold=seed,arm=mode,n=test,accuracy=float(np.mean(np.all(b==truth,axis=1))),byte_accuracy=float(np.mean(b==truth)),valid_ascii=float(valid.mean()),future_sign_accuracy=float(future[:,0].mean()),future_sign_all=float(future.mean()),graph_bit_accuracy=float(graph.mean()),graph_exact=float(np.all(graph,axis=1).mean()),novel_accuracy=float(np.mean(np.all(b[novel]==truth[novel],axis=1))),address_accuracy=float(np.mean(addr==np.stack([p[32:36]-65 for p,r in held]))),joint_selection=float(np.mean((mask&6)==6)),first_joint_selection=float(np.mean((mask[:,0]&6)==6)),cognitive_fraction=float(np.mean((mask&4)!=0)),temp_fraction=float(np.mean((mask&2)!=0)),position_accuracy=np.mean(b==truth,axis=0).tolist(),bpb=float((np.logaddexp(0,p64)-p64*yy).sum(-1).mean()/math.log(2)),admissions={f'{a},{c}':aa.count((a,c)) for a,c in set(aa)},elapsed_ns=time.perf_counter_ns()-start,temp_inference_ns=t_ns,chx_inference_ns=c_ns,worker_overlap_ns=overlap));print(json.dumps(rows[-1]),flush=True)
  if mode=='joint':
   for family in families:
    ix=[i for i,w in enumerate(hw) if w[3]==family];outcome=np.array([hw[i][1] for i in ix]);forecast=np.array([vv[i]>=0 for i in ix]);persist=np.array([hw[i][0][-1]>=0 for i in ix]);forecast_rows.append(dict(fold=seed,family=family,n=len(ix),chronos_sign_accuracy=float(np.mean(forecast==outcome)),persistence_sign_accuracy=float(np.mean(persist==outcome)),seasonal_sign_accuracy=float(np.mean(np.array([seasonal(hw[i][0])>=0 for i in ix])==outcome)),positive_fraction=float(outcome.mean())))
 assert sha(flat(model))==digest;checks['immutable_weights']+=1;fits.append(dict(fold=seed,train=n,calibration=cal,test=test,steps=steps if not mechanics else 0,parameters=20192,weight_sha256=digest,aux_weight=.25))
if not small:assert T.digest()==S['temp_weight_digest']
contract=dict(smoke=smoke,mechanics=mechanics,**checks,actual_chx_worker=True,actual_chronos=not small,model_digest=None if small else T.digest(),worker_retained_per_arm=True,controlled_boundary_schedule=True,weights_persisted=False,session_bytes=size,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,torch=torch.__version__,future_target_index=517,history_size=512)
if mechanics:print(json.dumps(contract));sys.exit()
for name,v in [('rows.json',rows),('fits.json',fits),('contract.json',contract),('forecast_rows.json',forecast_rows)]:Path(name).write_text(json.dumps(v,allow_nan=False)+'\n')
