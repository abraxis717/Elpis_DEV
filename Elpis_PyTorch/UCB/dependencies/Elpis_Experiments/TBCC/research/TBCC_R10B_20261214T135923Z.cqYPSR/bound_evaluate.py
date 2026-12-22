from pathlib import Path
import hashlib,json
_raw=Path('scheduler_deadline.py').read_bytes();_s=json.loads(Path('spec.json').read_text());assert hashlib.sha256(_raw).hexdigest()==_s['deadline_scheduler_sha']
_src=_raw.decode();old='origin=begin(s,p,x);snap=graph_snapshot(p);packet=p[:32].tobytes()';assert _src.count(old)==1
_src=_src.replace(old,'origin=begin_cont(s,p,x);snap=graph_snapshot(p);packet=p[:32].tobytes()')
old="budget=None if mode=='reference' else 0 if mode.endswith('_zero') else (0,25_000_000,100_000_000,100_000_000)[(i+i//4)%4]"
assert _src.count(old)==1
_src=_src.replace(old,"budget=None if mode=='reference' or (i//K)%8 else 0 if mode.endswith('_zero') else (0,25_000_000,100_000_000,100_000_000)[(i%K+(i//K)//8)%4]")
old="assert rc==((3 if a['jobs'][0].result[0][1] is None else 2) if d==1 and a['cancel'] else 1);a['admissions'][d-1]=rc"
assert _src.count(old)==1
_src=_src.replace(old,"assert rc==((3 if a['jobs'][0].skipped else 2) if d==1 and a['cancel'] else 1);a['jobs'][d-1].admitted=rc;a['admissions'][d-1]=rc")
old="event=threading.Event();pools=[Pool(d,event) for d in (1,2)]";assert _src.count(old)==1
_src=_src.replace(old,"for s in sessions:s.policy=AdmissionReuse(s.p)\n event=threading.Event();pools=[Pool(d,event) for d in (1,2)]")
old="issued=time.perf_counter_ns();a=dict(budget=budget";assert _src.count(old)==1
_src=_src.replace(old,"s.policy.arm();jobs[0].policy=s.policy;issued=time.perf_counter_ns();a=dict(budget=budget")
old="rc=collect(s.p,d);metrics['polls']+=1";assert _src.count(old)==1
_src=_src.replace(old,"rc=s.policy.collect() if d==1 else collect(s.p,d);metrics['polls']+=1")
exec(compile(_src,'native_bound_scheduler','exec'))
from reuse import fixtures
from admission_reuse import admission_fixtures
from bound_policy import BoundAdmissionReuse as AdmissionReuse,stats as native_stats,SIZE as native_bytes
def begin_cont(s,p,x):
 origin=getattr(s,'stream_origin',s.i*10)+1;s.stream_origin=origin
 assert advance(s.p,1,origin) and start_task(s.p,ptr(p),origin) and issue(s.p,1,ptr(x),x.nbytes);assert pending(s.p)==3;return origin
import batch_temp as BT
MODE=None
stats=None
class DeadlinePool(Pool):
 def loop(self):
  policies=[None]*K if self.d==1 else None
  origins=[None]*K;prior=[None]*K
  def reconcile(lane):
   j=prior[lane]
   if j is not None:
    assert j.admitted in (1,2,3)
    pol=policies[lane];pol.reconcile(j.admitted)
    if j.admitted!=1 and j.refresh:assert pol.q is None and pol.origin is None;stats['rejected_refreshes']+=1
    stats['finalized']+=1;prior[lane]=None
  try:
   while True:
    j=self.q.get(timeout=60)
    if j is None:
     if self.d==1:
      for lane in range(K):reconcile(lane)
     return
    jobs=[j]
    if self.d==1:
     until=time.perf_counter_ns()+S['batch_wait_ns']
     while len(jobs)<4:
      left=until-time.perf_counter_ns()
      if left<=0:break
      try:jj=self.q.get(timeout=left/1e9)
      except queue.Empty:break
      assert jj is not None;jobs.append(jj)
    claimed=[]
    for j in jobs:
     key=Key();n=Z();buf=np.empty(4096,np.uint8);assert claim(j.port,C.byref(key),ptr(buf),len(buf),C.byref(n));assert (key.epoch,key.domain,key.origin,key.ttl)==(j.epoch,self.d,j.origin,7-self.d);assert buf[:n.value].tobytes()==j.snapshot
     claimed.append((j,key,buf,n.value))
    if self.d==1:
     start=time.perf_counter_ns();live=[];assert len({j.epoch for j,k,b,n in claimed})==len(claimed)
     for j,key,buf,n in claimed:
      assert n==2048;lane=j.epoch-100;assert 0<=lane<K;reconcile(lane);pol=policies[lane]=j.policy;x=np.frombuffer(buf[:n],dtype='<f4');step=pol.tick+1
      if origins[lane] is not None:assert j.origin==origins[lane]+1
      origins[lane]=j.origin
      j.refresh=pol.start(x,step,key,0);j.skipped=j.refresh and MODE.startswith('skip') and j.canceled.is_set()
      stats['refresh_attempts']+=int(j.refresh);stats['skipped_rows']+=int(j.skipped)
      if j.refresh and not j.skipped:live.append((lane,x.copy()))
     if live:
      t=time.perf_counter_ns();qs=BT.infer_batch(np.stack([x for lane,x in live]));te=time.perf_counter_ns()
      stats['batch_hist'][len(live)]+=1;stats['batch_wall_ns']+=te-t;stats['batch_calls']+=1;stats['forecast_rows']+=len(live)
      for (lane,x),q in zip(live,qs):
       q=BT.selected(q);policies[lane].complete(q)
     for j,key,buf,n in claimed:
      lane=j.epoch-100;pol=policies[lane];pred,age,raw=pol.predict()
      if age>=0:assert pol.origin+age==pol.tick and age<8 and raw==float(pol.q[age+5])
      else:assert raw is None and pol.q is None and pol.origin is None
      v=int(np.rint(np.clip(pred/3,-1,1)*4096));res=temp_payload(v);extra=(pol.tick,age,pred,raw,pol.matured,j.refresh,j.skipped,pol.origin)
      j.result=((v,extra),start,time.perf_counter_ns());prior[lane]=j;pol.publish(key,j.skipped);self.jobs+=1
    else:
     assert len(claimed)==1;j,key,buf,n=claimed[0];t=time.perf_counter_ns();rr=C.c_uint8();assert n==1027 and cquery(ptr(buf),n,C.byref(rr));assert verify(ptr(np.frombuffer(j.packet,dtype=np.uint8)),rr.value);res=cog_payload(rr.value);j.result=(rr.value,t,time.perf_counter_ns());assert finish(j.port,C.byref(key),ptr(res));self.jobs+=1
    self.notify.set()
  except BaseException as e:self.error=repr(e);self.notify.set()
Pool=DeadlinePool
original_schedule=schedule
def schedule(weights,calib,cw,cv,held,hw,mode):
 global MODE,stats
 MODE=mode;stats=dict(batch_hist=[0]*5,batch_wall_ns=0,batch_calls=0,forecast_rows=0,refresh_attempts=0,skipped_rows=0,rejected_refreshes=0,finalized=0)
 result,m=original_schedule(weights,calib,cw,cv,held,hw,mode)
 assert sum(i*v for i,v in enumerate(stats['batch_hist']))==stats['forecast_rows'] and sum(stats['batch_hist'])==stats['batch_calls'] and stats['finalized']==len(held)
 m.update(stats,mean_batch=stats['forecast_rows']/max(1,stats['batch_calls']));return result,m

def streams(seed,steps):
 series=[T.context(families[k%4],seed*1000+k) for k in range(K)]
 return [(y[t:t+512].copy(),int(y[t+517]>=0),float(y[t+517]),families[k%4]) for t in range(steps) for k,y in enumerate(series)]
fixture=fixtures();admission_fixture=admission_fixtures();isolation=BT.isolation()
rows=[];fits=[];checks=dict(logit_checks=0,max_logit_error=0.,lineage_checks=0,matured_checks=0,zero_equivalence_checks=0,immutable_weights=0,training_forecasts=0,calibration_forecasts=0)
for seed in S['folds'][:1] if small else S['folds']:
 n,cal,ticks,steps=(256,32,16,200) if small else (S['train'],S['calibration'],S['stream_ticks'],S['steps']);ticks=8 if mechanics else ticks;test=K*ticks;train=worlds(seed*100+1,n);calib=worlds(seed*100+2,cal);held=worlds(seed*100+3,test,'mixed');assert not ({p[:32].tobytes() for p,r in train}&{p[:32].tobytes() for p,r in calib+held}) and not ({p[:32].tobytes() for p,r in calib}&{p[:32].tobytes() for p,r in held})
 if mechanics:cal=16;calib=calib[:cal]
 zero=np.zeros(20192,np.float32);torch.manual_seed(seed);rng=np.random.default_rng(seed);model=Model('late');opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.01)
 if not mechanics:
  tw=[temporal_world(seed*10+0,i) for i in range(n)];tv=[fvalue(T.infer(x)) for x,_,_,_ in tw];checks['training_forecasts']+=n;labels=np.stack([encoded(p,r,t) for (p,r),(_,t,_,_) in zip(train,tw)]);s=Session(zero,1);z=[observed_episode(s,p,r,x,v,label,6) for (p,r),(x,t,_,_),v,label in zip(train,tw,tv,labels)];y=binary_targets(labels);prev,xx=prepare_input(train,z,np.full((n,4),6),labels)
  for step in range(steps):
   ix=rng.integers(n,size=32);f=xx[ix].clone();drop=rng.integers(0,4,size=32);f[:,-4:,70:73]*=torch.from_numpy(((drop&1)!=0).astype(np.float32))[:,None,None];f[:,-4:,75:78]*=torch.from_numpy(((drop&2)!=0).astype(np.float32))[:,None,None];opt.zero_grad(set_to_none=True);l=model(prev[ix],f)[:,-4:];loss=F.binary_cross_entropy_with_logits(l,y[ix])+.25*F.cross_entropy(model.address_logits.reshape(-1,4),(prev[ix,33:37]-65).reshape(-1));loss.backward();assert torch.isfinite(loss) and all(v.grad is not None and torch.isfinite(v.grad).all() for v in model.parameters());opt.step()
 model.eval();weights=flat(model);digest=sha(weights);cw=[temporal_world(seed*10+1,i) for i in range(cal)];cv=[fvalue(T.infer(x)) for x,_,_,_ in cw];hw=streams(seed*10+2,ticks);target=np.array([v[2] for v in hw]);truth=np.stack([encoded(p,r,t) for (p,r),(_,t,_,_) in zip(held,hw)]);novel=np.array([tuple(int(k)-65 for k in p[32:36]) in NOVEL for p,r in held]);checks['calibration_forecasts']+=cal;reference=None;withheld_ref=None
 for mode in S['arms']:
  result,m=schedule(weights,calib,cw,cv,held,hw,mode);zz,pp,mm,bb,qq,vv,aa=zip(*result);pred=np.stack(pp);b=np.stack(bb);mask=np.stack(mm);prev,x=prepare_input(held,zz,mask,b)
  with torch.inference_mode():ref=model(prev,x)[:,-4:].numpy();addr=model.address_logits.argmax(-1).numpy()
  err=float(np.max(np.abs(pred-ref)));assert err<1e-4;checks['max_logit_error']=max(checks['max_logit_error'],err);checks['logit_checks']+=pred.size
  assert np.array_equal(b,((pred>0)*(1<<np.arange(8))).sum(-1));
  assert set(aa)<= {1,2,3};assert m['refresh_attempts']==test//8 and m['forecast_rows']+m['skipped_rows']==test//8
  pv=[];ages=[];admitted_origins=[None]*K;admitted_ticks=[set() for _ in range(K)];lineage=0;fallback=0
  for i,(step,age,v,raw,matured,refresh,skipped,source) in enumerate(qq):
   lane=i%K;assert step==i//K and refresh==(step%8==0)
   assert matured==sum(t+6<=step for t in admitted_ticks[lane]);checks['matured_checks']+=1
   if refresh:admitted_origins[lane]=None
   if aa[i]==1:
    admitted_ticks[lane].add(step)
    if refresh:assert not skipped and age==0 and source==step;admitted_origins[lane]=step
    if age>=0:assert source==admitted_origins[lane] and age==step-source and age<8;lineage+=1
    else:assert source is None and admitted_origins[lane] is None;fallback+=1
    assert vv[i]==int(np.rint(np.clip(v/3,-1,1)*4096));pv.append(v)
   else:
    assert refresh;pv.append(float('nan'))
   ages.append(age if aa[i]==1 else -2)
  assert m['rejected_refreshes']==sum(a!=1 for a in aa);assert lineage+fallback==sum(a==1 for a in aa)
  checks['lineage_checks']+=lineage;m.update(lineage_checks=lineage,fallback_publications=fallback,age_hist=[ages.count(a) for a in range(-2,8)])
  if mode=='eager_zero':withheld_ref=(np.stack(zz),pred.copy(),mask.copy(),b.copy())
  if mode=='skip_zero':
   for a,c0 in zip((np.stack(zz),pred,mask,b),withheld_ref):assert np.array_equal(a,c0)
   checks['zero_equivalence_checks']+=pred.size
  pv=np.array(pv);ages=np.array(ages);valid=(b>=48)&(b<=51);graph=valid&((b&2)==(truth&2));future=valid&((b&1)==(truth&1));p64=pred.astype(np.float64);yy=binary_targets(truth).numpy();exact=np.all(b==truth,axis=1);familypanels={}
  for f in families:
   ix=np.array([v[3]==f for v in hw]);familypanels[f]=dict(n=int(ix.sum()),forecast_n=int((ix & np.isfinite(pv)).sum()),accuracy=float(exact[ix].mean()),sign_accuracy=float(((pv[ix & np.isfinite(pv)]>=0)==(target[ix & np.isfinite(pv)]>=0)).mean()),mae=float(np.abs(pv[ix & np.isfinite(pv)]-target[ix & np.isfinite(pv)]).mean()))
  rows.append(dict(fold=seed,arm=mode,n=test,accuracy=float(exact.mean()),valid_ascii=float(valid.mean()),future_sign_accuracy=float(future[:,0].mean()),graph_bit_accuracy=float(graph.mean()),address_accuracy=float(np.mean(addr==np.stack([p[32:36]-65 for p,r in held]))),joint_selection=float(np.mean((mask&6)==6)),novel_accuracy=float(exact[novel].mean()),bpb=float((np.logaddexp(0,p64)-p64*yy).sum(-1).mean()/math.log(2)),forecast_sign_accuracy=float(((pv[np.isfinite(pv)]>=0)==(target[np.isfinite(pv)]>=0)).mean()),forecast_mae=float(np.abs(pv[np.isfinite(pv)]-target[np.isfinite(pv)]).mean()),family=familypanels,**m));print(json.dumps(rows[-1]),flush=True)
 assert sha(flat(model))==digest;checks['immutable_weights']+=1;fits.append(dict(fold=seed,train=n,calibration=cal,test=test,steps=steps if not mechanics else 0,parameters=20192,weight_sha256=digest,aux_weight=.25))
if not small:assert T.digest()==S['temp_weight_digest']
contract=dict(smoke=smoke,mechanics=mechanics,**checks,actual_chx_worker=True,actual_chronos=not small,model_digest=None if small else T.digest(),weights_persisted=False,session_bytes=size,session_capacity=K,session_total_bytes=K*size,worker_capacity=2,queue_capacity_per_worker=K,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,torch=torch.__version__,horizon=6,history_size=512,stream_ticks=ticks,policy_fixture=fixture,admission_fixture=admission_fixture,owner_polls_only=True,controlled_completion=False,batch_isolation=isolation,native_policy=dict(native_stats),native_policy_bytes=native_bytes,native_policy_shadow=True,native_collect_bound=True)
if mechanics:print(json.dumps(dict(contract=contract,rows=rows)));sys.exit()
for name,v in [('rows.json',rows),('fits.json',fits),('contract.json',contract)]:Path(name).write_text(json.dumps(v,allow_nan=False)+'\n')
