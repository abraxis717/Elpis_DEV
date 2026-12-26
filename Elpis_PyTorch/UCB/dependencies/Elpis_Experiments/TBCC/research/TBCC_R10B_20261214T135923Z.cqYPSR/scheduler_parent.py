# Reuse the pinned R7I helpers, not its evaluation loop.
from pathlib import Path
import hashlib,json
_parent=Path('parent_evaluate.py').read_bytes();_spec=json.loads(Path('spec.json').read_text());assert hashlib.sha256(_parent).hexdigest()==_spec['parent_eval_sha']
_src=_parent.decode();_cut='\nchecks=dict(';assert _src.count(_cut)==1;exec(compile(_src.split(_cut)[0],'pinned_R7I_helpers','exec'))
import queue
from dataclasses import dataclass
K=S['lanes'];assert K==8
@dataclass
class Job:
 port:int; epoch:int; origin:int; snapshot:bytes; packet:bytes; withheld:bool=False; result:object=None
class Pool:
 def __init__(self,d,notify):
  self.d=d;self.notify=notify;self.q=queue.Queue(K);self.error=None;self.jobs=0;self.thread=threading.Thread(target=self.loop);self.thread.start()
 def loop(self):
  try:
   while True:
    j=self.q.get(timeout=60)
    if j is None:return
    key=Key();n=Z();buf=np.empty(4096,np.uint8);assert claim(j.port,C.byref(key),ptr(buf),len(buf),C.byref(n));assert (key.epoch,key.domain,key.origin,key.ttl)==(j.epoch,self.d,j.origin,7-self.d);assert buf[:n.value].tobytes()==j.snapshot
    t=time.perf_counter_ns()
    if self.d==1:
     assert n.value==2048;x=np.frombuffer(j.snapshot,dtype='<f4').copy();q=T.infer(x);v=fvalue(q);res=temp_payload(v);extra=(v,sha(q))
    else:
     rr=C.c_uint8();assert n.value==1027 and cquery(ptr(buf),n.value,C.byref(rr));assert verify(ptr(np.frombuffer(j.packet,dtype=np.uint8)),rr.value);res=cog_payload(rr.value);extra=rr.value
    # Result metadata precedes release publication; only the owner collects.
    j.result=(extra,t,time.perf_counter_ns());assert finish(j.port,C.byref(key),None if j.withheld else ptr(res));self.jobs+=1;self.notify.set()
  except BaseException as e:self.error=repr(e);self.notify.set()
 def submit(self,j):
  assert self.error is None;self.q.put_nowait(j)
 def close(self):
  self.q.put_nowait(None);self.thread.join(25);assert not self.thread.is_alive() and self.error is None,self.error

def schedule(weights,calib,cw,cv,held,hw,mode):
 # Exactly K retained sessions, one live request per domain per session.
 # Results are bounded offline evidence arrays, not part of scheduler state.
 sessions=[Session(weights,100+i) for i in range(K)];banks=[calibrate(s,calib,cw,cv) for s in sessions];assert all(all(np.array_equal(a,b) for a,b in zip(banks[0],x)) for x in banks)
 event=threading.Event();pools=[Pool(d,event) for d in (1,2)];active=[None]*K;N=len(held);assert N%K==0;results=[None]*N;next_idx=0;done=0;cap=1 if mode=='narrow' else K;budget=None if mode in ('narrow','wide','withheld') else 0 if mode=='cancel_all' else int(S['deadline_ms']*1e6)
 metrics=dict(peak_active=0,peak_queue=[0,0],polls=0,idle_waits=0,idle_ns=0,owner_service_ns=0,owner_bytes=0,owner_bytes_other_pending=0,generated_while_other_pending=0,deadline_cancellations=0,late_drains=0,admission_counts=[0,0,0],generated_feedback_isolation=0,temp_inference_ns=0,chx_inference_ns=0,worker_overlap_ns=0,emission_latency_ns=[],recycle_latency_ns=[],temp_queue_wait_ns=[])
 start=time.perf_counter_ns();watch=start+120_000_000_000
 try:
  while done<N:
   assert time.perf_counter_ns()<watch and all(p.error is None for p in pools),[p.error for p in pools];event.clear();progress=False
   # Admission order deterministic; same per-lane history in every arm.
   while next_idx<N and sum(a is not None for a in active)<cap and active[next_idx%K] is None:
    i=next_idx;k=i%K;s=sessions[k];p,r=held[i];x=hw[i][0];t=time.perf_counter_ns();other=any(a is not None and pending(sessions[j].p) for j,a in enumerate(active) if j!=k);origin=begin(s,p,x);snap=graph_snapshot(p);packet=p[:32].tobytes();jobs=[Job(port(s.p,d),100+k,origin,y.tobytes(),packet,d==1 and mode=='withheld') for d,y in ((1,x),(2,snap))];assert all(j.port for j in jobs) and jobs[0].port!=jobs[1].port
    issued=time.perf_counter_ns();a=dict(i=i,origin=origin,jobs=jobs,admissions=[0,0],cancel=False,start=t,issued=issued,z=[],l=[],m=[],b=[],emitted=None);active[k]=a
    # Deadline 0 is a deterministic negative control. No wall clock is passed
    # to the logical TEMP clock; cancel by invalidating the request revision.
    if budget==0:assert invalidate(s.p,1);a['cancel']=True;metrics['deadline_cancellations']+=1
    for d,pool in enumerate(pools):pool.submit(jobs[d]);metrics['peak_queue'][d]=max(metrics['peak_queue'][d],pool.q.qsize())
    assert order_task(s.p,ptr(p));metrics['owner_service_ns']+=time.perf_counter_ns()-t;metrics['owner_bytes']+=36;metrics['owner_bytes_other_pending']+=36*bool(other);metrics['peak_active']=max(metrics['peak_active'],sum(q is not None for q in active));next_idx+=1;progress=True
   for k,a in enumerate(active):
    if a is None:continue
    s=sessions[k];i=a['i'];r=held[i][1]
    if budget is not None and not a['cancel'] and not a['admissions'][0] and time.perf_counter_ns()-a['issued']>=budget:
     assert invalidate(s.p,1);a['cancel']=True;metrics['deadline_cancellations']+=1;progress=True
    for d in (1,2):
     if a['admissions'][d-1]:continue
     rc=collect(s.p,d);metrics['polls']+=1;assert rc>=0
     if rc:
      assert rc==(2 if d==1 and a['cancel'] else 3 if d==1 and mode=='withheld' else 1);a['admissions'][d-1]=rc;assert a['jobs'][d-1].result is not None;progress=True
      if d==2:assert a['jobs'][1].result[0]==r
    # A ready answer requires a verified cognitive result and either an
    # admitted TEMP result or an explicit owner cancellation. Do not wait
    # for the canceled worker to drain before committing the answer.
    if len(a['b'])<4 and a['admissions'][1]==1 and (a['admissions'][0] in (1,3) or a['cancel']):
     other=any(q is not None and pending(sessions[j].p) for j,q in enumerate(active) if j!=k);t=time.perf_counter_ns();z,l,m,b=getbyte(s);metrics['owner_service_ns']+=time.perf_counter_ns()-t;ev=a['admissions'][0]==1;assert z[72]==ev and z[77]==1 and z[71]==z[76]==0 and z[75]==np.float32(((r*8192+7)//15-4096)/4096);assert z[70]==(np.float32(a['jobs'][0].result[0][0]/4096) if ev else 0);assert (m&~(6 if ev else 4))==0
     a['z'].append(z);a['l'].append(l);a['m'].append(m);a['b'].append(b);metrics['owner_bytes']+=1;metrics['generated_feedback_isolation']+=1;metrics['owner_bytes_other_pending']+=bool(other);metrics['generated_while_other_pending']+=bool(other);progress=True
     if len(a['b'])==4:a['emitted']=time.perf_counter_ns();metrics['emission_latency_ns'].append(a['emitted']-a['start']);metrics['late_drains']+=int(not a['admissions'][0])
    if len(a['b'])==4 and all(a['admissions']):
     assert drained(s.p);t=time.perf_counter_ns();end(s);metrics['owner_service_ns']+=time.perf_counter_ns()-t;metrics['owner_bytes']+=7;metrics['recycle_latency_ns'].append(time.perf_counter_ns()-a['start']);(v,qh),ts,te=a['jobs'][0].result;rr,cs,ce=a['jobs'][1].result;metrics['temp_inference_ns']+=te-ts;metrics['chx_inference_ns']+=ce-cs;metrics['worker_overlap_ns']+=max(0,min(te,ce)-max(ts,cs));metrics['temp_queue_wait_ns'].append(ts-a['issued']);metrics['admission_counts'][a['admissions'][0]-1]+=1
     results[i]=(np.asarray(a['z']),np.asarray(a['l']),np.asarray(a['m']),np.asarray(a['b']),qh,v,a['admissions'][0]);active[k]=None;done+=1;progress=True
   if not progress:
    t=time.perf_counter_ns();event.wait(.002);metrics['idle_ns']+=time.perf_counter_ns()-t;metrics['idle_waits']+=1
  assert all(drained(s.p) for s in sessions);assert all(r is not None for r in results)
 finally:
  for p in pools:p.close()
 assert all(p.jobs==N for p in pools);metrics['elapsed_ns']=time.perf_counter_ns()-start;metrics['worker_queries']=[p.jobs for p in pools];assert metrics['owner_bytes']==47*N and metrics['generated_feedback_isolation']==4*N and sum(metrics['admission_counts'])==N and metrics['peak_active']<=cap and max(metrics['peak_queue'])<=K
 for name in ('emission_latency_ns','recycle_latency_ns','temp_queue_wait_ns'):
  a=np.array(metrics.pop(name),np.float64);metrics[name+'_median']=float(np.median(a));metrics[name+'_p95']=float(np.quantile(a,.95));metrics[name+'_max']=float(a.max())
 return results,metrics

rows=[];fits=[];checks=dict(logit_checks=0,max_logit_error=0.,exact_schedule_checks=0,cancel_equivalence_checks=0,forecast_exact_checks=0,immutable_weights=0,training_forecasts=0,calibration_forecasts=0)
for seed in S['folds'][:1] if small else S['folds']:
 n,cal,test,steps=(256,32,32,200) if small else (S['train'],S['calibration'],S['test'],S['steps']);train=worlds(seed*100+1,n);calib=worlds(seed*100+2,cal);held=worlds(seed*100+3,test,'mixed');assert not ({p[:32].tobytes() for p,r in train}&{p[:32].tobytes() for p,r in calib+held}) and not ({p[:32].tobytes() for p,r in calib}&{p[:32].tobytes() for p,r in held})
 if mechanics:test=16;held=held[:test];cal=16;calib=calib[:cal]
 zero=np.zeros(20192,np.float32);torch.manual_seed(seed);rng=np.random.default_rng(seed);model=Model('late');opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.01)
 if not mechanics:
  tw=[temporal_world(seed*10+0,i) for i in range(n)];tv=[fvalue(T.infer(x)) for x,_,_,_ in tw];checks['training_forecasts']+=n;labels=np.stack([encoded(p,r,t) for (p,r),(_,t,_,_) in zip(train,tw)]);s=Session(zero,1);z=[observed_episode(s,p,r,x,v,label,6) for (p,r),(x,t,_,_),v,label in zip(train,tw,tv,labels)];y=binary_targets(labels);prev,xx=prepare_input(train,z,np.full((n,4),6),labels)
  for step in range(steps):
   ix=rng.integers(n,size=32);f=xx[ix].clone();drop=rng.integers(0,4,size=32);f[:,-4:,70:73]*=torch.from_numpy(((drop&1)!=0).astype(np.float32))[:,None,None];f[:,-4:,75:78]*=torch.from_numpy(((drop&2)!=0).astype(np.float32))[:,None,None];opt.zero_grad(set_to_none=True);l=model(prev[ix],f)[:,-4:];loss=F.binary_cross_entropy_with_logits(l,y[ix])+.25*F.cross_entropy(model.address_logits.reshape(-1,4),(prev[ix,33:37]-65).reshape(-1));loss.backward();assert torch.isfinite(loss) and all(v.grad is not None and torch.isfinite(v.grad).all() for v in model.parameters());opt.step()
 model.eval();weights=flat(model);digest=sha(weights);cw=[temporal_world(seed*10+1,i) for i in range(cal)];cv=[fvalue(T.infer(x)) for x,_,_,_ in cw];hw=[temporal_world(seed*10+2,i) for i in range(test)];truth=np.stack([encoded(p,r,t) for (p,r),(_,t,_,_) in zip(held,hw)]);novel=np.array([tuple(int(k)-65 for k in p[32:36]) in NOVEL for p,r in held]);checks['calibration_forecasts']+=cal;reference=None;withheld_ref=None
 for mode in S['arms']:
  result,m=schedule(weights,calib,cw,cv,held,hw,mode);zz,pp,mm,bb,qq,vv,aa=zip(*result);pred=np.stack(pp);b=np.stack(bb);mask=np.stack(mm);prev,x=prepare_input(held,zz,mask,b)
  with torch.inference_mode():ref=model(prev,x)[:,-4:].numpy();addr=model.address_logits.argmax(-1).numpy()
  err=float(np.max(np.abs(pred-ref)));assert err<1e-4;checks['max_logit_error']=max(checks['max_logit_error'],err);checks['logit_checks']+=pred.size
  assert np.array_equal(b,((pred>0)*(1<<np.arange(8))).sum(-1));
  if mode=='narrow':reference=(np.stack(zz),pred,mask,b,qq,vv)
  else:
   assert (qq,vv)==reference[4:];checks['forecast_exact_checks']+=test
   if mode=='wide':assert all(np.array_equal(a,b0) for a,b0 in zip(reference[:4],(np.stack(zz),pred,mask,b)));checks['exact_schedule_checks']+=pred.size
  if mode=='withheld':
   assert set(aa)=={3} and not np.any(mask&2);withheld_ref=(np.stack(zz),pred,mask,b)
  if mode=='cancel_all':
   assert set(aa)=={2} and not np.any(mask&2) and m['deadline_cancellations']==test;assert all(np.array_equal(a,b0) for a,b0 in zip(withheld_ref,(np.stack(zz),pred,mask,b)));checks['cancel_equivalence_checks']+=pred.size
  if mode in ('narrow','wide'):assert set(aa)=={1} and m['deadline_cancellations']==0
  valid=(b>=48)&(b<=51);graph=valid&((b&2)==(truth&2));future=valid&((b&1)==(truth&1));p64=pred.astype(np.float64);yy=binary_targets(truth).numpy();rows.append(dict(fold=seed,arm=mode,n=test,accuracy=float(np.mean(np.all(b==truth,axis=1))),valid_ascii=float(valid.mean()),future_sign_accuracy=float(future[:,0].mean()),graph_bit_accuracy=float(graph.mean()),address_accuracy=float(np.mean(addr==np.stack([p[32:36]-65 for p,r in held]))),joint_selection=float(np.mean((mask&6)==6)),temp_fraction=float(np.mean((mask&2)!=0)),novel_accuracy=float(np.mean(np.all(b[novel]==truth[novel],axis=1))) if novel.any() else None,bpb=float((np.logaddexp(0,p64)-p64*yy).sum(-1).mean()/math.log(2)),**m));print(json.dumps(rows[-1]),flush=True)
 assert sha(flat(model))==digest;checks['immutable_weights']+=1;fits.append(dict(fold=seed,train=n,calibration=cal,test=test,steps=steps if not mechanics else 0,parameters=20192,weight_sha256=digest,aux_weight=.25))
if not small:assert T.digest()==S['temp_weight_digest']
contract=dict(smoke=smoke,mechanics=mechanics,**checks,actual_chx_worker=True,actual_chronos=not small,model_digest=None if small else T.digest(),weights_persisted=False,session_bytes=size,session_capacity=K,session_total_bytes=K*size,worker_capacity=2,queue_capacity_per_worker=K,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,torch=torch.__version__,future_target_index=517,history_size=512,owner_polls_only=True,controlled_completion=False)
if mechanics:print(json.dumps(dict(contract=contract,rows=rows)));sys.exit()
for name,v in [('rows.json',rows),('fits.json',fits),('contract.json',contract)]:Path(name).write_text(json.dumps(v,allow_nan=False)+'\n')
