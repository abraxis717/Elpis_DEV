"""Bounded retained owner and token-clock bridge. No autonomous evidence generation."""
import ctypes as C, threading, queue, time, os, struct, random, math
from native import Session,Frame,coordinates,packet,need
from coexist import build_batch,mixed_forward
from live_slots import live_key,TOL
from timing import TimedCache, sync
import diagnostic as diag
from fresh import *
ROUNDS=9
TOKENS=4
SEED_STREAM=20461220
MAX_TOKEN_BYTES=128
MAX_WORLD_BYTES=16384

def worlds():
    rng=random.Random(SEED_STREAM);out=[]
    for i,f in enumerate(FAMILIES):
        # Independent exogenous sequence; no generated token is a TEMP observation.
        x=trajectory(rng,f); sign=rng.choice((-1,1));x=[sign*v for v in x]
        # Extend with bounded AR dynamics, declared before running the model.
        for j in range(ROUNDS-1):x.append(.94*x[-1]+rng.uniform(-.08,.08))
        raw=struct.pack('<%df'%len(x),*x)
        histories=[raw[4*j:4*(j+512)] for j in range(ROUNDS)]
        need(all(histories[j][4:]==histories[j+1][:-4] for j in range(ROUNDS-1)),'rolling history')
        out.append(dict(family=f,history=histories,future=[struct.unpack_from('<f',raw,4*(517+j))[0] for j in range(ROUNDS)],codes=[(i*4+j*5)%16 for j in range(ROUNDS)]))
    return out

class Lane:
    def __init__(self,s,d,cb):
        self.s=s;self.d=d;self.cb=cb;self.q=queue.Queue(1);self.done=threading.Event();self.active=False;self.result=None;self.error=None;self.count=0;self.start=0;self.end=0
        self.thread=threading.Thread(target=self.loop,name=f'tbcc-retained-{d}',daemon=False);self.thread.start()
    def loop(self):
        while self.q.get() is not None:
            self.start=time.monotonic_ns()
            try:self.result=self.s.work(self.d,self.cb)
            except BaseException as e:self.error=repr(e)
            finally:self.end=time.monotonic_ns();self.done.set()
    def submit(self):
        need(not self.active and self.q.empty(),'lane occupied');self.done.clear();self.result=None;self.error=None;self.active=True;self.count+=1;self.issued_ns=time.monotonic_ns();self.q.put_nowait(1)
    def collect(self):
        need(self.active and self.done.is_set() and self.error is None,'worker completion '+str(self.error));self.s.collect(self.d,1);self.active=False;return self.result
    def close(self):
        try:self.q.put(None,timeout=10)
        except queue.Full:os._exit(92)
        self.thread.join(10)
        if self.thread.is_alive():os._exit(92)


def natural_panel(model,chain,builder,tok,context,w,proj,api,ns,native_api,cb,device,answer_ids,rows=None):
    from lifecycle import decision
    rows=worlds() if rows is None else rows;need(1<=len(rows)<=4,'natural population cap');reports=[];counts=dict(worlds=0,issued=0,collected=0,forecast_refreshes=0,policy_reuses=0,prepared=0,committed_tokens=0,committed_generated_bytes=0,prompt_bytes=0,prompt_bytes_with_pending_work=0,scope_rejected=0,continuation_scope_denied=0,semantic_reads=0,revocation_rejected=0,pending_token_boundaries=0,completed_during_token=0,final_drain_waits=0,owner_boundary_polls=0,overload_rejected=0,full_argmax=0,workers_joined=0)
    for i,r in enumerate(rows):
        s=Session(native_api,73100+i);admitted={};owner=api.owner(74100+i);queries=[f'Registered proposition {r["family"]} A is true.',f'Registered proposition {r["family"]} B is true.'];tree=ns['TREES']['AND'];req=ns['render_request'](tree,queries,0);keys=ns['orthogonal_keys']([ns['address_key'](q,device) for q in queries],queries);dk=ns['derived_address'](keys,queries,device);bank=ns['TypedBank'](dk);c=torch.zeros(1,4,32,32,device=device);target=i%3+1;maskvals=((1,2),(2,2),(3,2))[target-1];mask=torch.tensor([maskvals],device=device,dtype=torch.long);ticket=bank.prepare('AND',mask);need(int(ticket[3][0])==target,'mask');owner.advance();owner.feed(req.encode(),visible=False);owner.issue(ns['binding_snapshot'](req,ticket[2],mask[0],c[0]));owner.finish(ns['typed_payload'](target),1);c,ok=bank.commit(c,ticket);need(ok,'bank commit');auth=ns['CarrierAuthority'](queries);a=auth.admit(bank,c,[owner],req,[owner.feed(req.encode())]);trace=[];last_origin={1:0,2:0};byte_log=bytearray();last_frame_tick=-1;rejected=None;cache=None;terminal=None;world_start=time.monotonic_ns();poll_ns=0;commit_ns=0;alloc_ns=0;dispose_ns=0;prompt_ns=0;worker_events=[];cleanup_ns=0
        lanes={d:Lane(s,d,cb) for d in (1,2)}
        def feed(raw):
            need(len(byte_log)+len(raw)<=MAX_WORLD_BYTES,'stream bound');s.feed(raw);byte_log.extend(raw)
        def collect_ready():
            need(s.prepared is None,'collect inside prepared interval')
            for d,l in lanes.items():
                if l.active and l.done.is_set():
                    res=l.collect();worker_events.append(dict(domain=d,origin=int(res.key.origin),service_ns=l.end-l.start,issue_ns=l.issued_ns,collect_ns=time.monotonic_ns(),fresh=int(res.fresh)));need(res.key.origin==last_origin[d] and res.key.domain==d and res.success,'collection lineage');admitted[d]=res;counts['collected']+=1
                    if d==1:counts['forecast_refreshes']+=int(res.fresh==1);counts['policy_reuses']+=int(res.fresh==0)
        def drain():
            deadline=time.monotonic()+5;collect_ready()
            if any(l.active for l in lanes.values()):counts['final_drain_waits']+=1
            while any(l.active for l in lanes.values()):
                need(time.monotonic()<deadline,'terminal cleanup deadline');time.sleep(.001);collect_ready()
        try:
            for j in range(ROUNDS):
                # One nonblocking owner poll at the scheduled observation boundary.
                poll_start=time.monotonic_ns();collect_ready();counts['owner_boundary_polls']+=1;poll_ns+=time.monotonic_ns()-poll_start
                busy=sorted(d for d,l in lanes.items() if l.active)
                if busy:
                    # No clock advancement, no issue, no generated byte after rejected arrival.
                    rejected=dict(arrival=j+1,active=busy,tick=int(native_api.spine_tick(s.s)),origins=last_origin.copy(),issued=sum(l.count for l in lanes.values()),collected=len(worker_events),prepared=s.prepared is not None,poll_ns=time.monotonic_ns()-poll_start)
                    counts['overload_rejected']+=1
                    break
                # Explicit external observation schedule; clock advances only at admitted boundary.
                if j:owner.advance()
                if j==4 and i%2==0:c=bank.invalidate(c,0);owner.invalidate()
                for d,payload in ((1,r['history'][j]),(2,packet(r['codes'][j]))):
                    need(not lanes[d].active,'previous work undrained');s.advance(d,j+1);last_origin[d]=j+1
                    if d==1:need(native_api.r10b_issue_temp(s.b,j+1,(C.c_float*512).from_buffer_copy(payload))==1,'rolling TEMP issue')
                    else:need(native_api.r10b_issue_cog(s.b,j+1,(C.c_uint8*32).from_buffer_copy(payload))==1,'CHX issue')
                    lanes[d].submit();counts['issued']+=1
                # The native task rotates; semantic request remains exactly registered.
                for mode,q in ((TASKS[j%3],QUESTIONS[j%3]),('semantic',ns['render_request'](tree,queries,j%2))):
                    prompt_start=time.monotonic_ns();legacy_visible=owner.live is not None and 0<=owner.clock-owner.live[0][2]<owner.live[0][4]
                    owner.feed(q.encode(),visible=legacy_visible)
                    valid=auth.read(a,bank,c,[owner],q)
                    if mode!='semantic':need(valid is None,'scope breach');counts['scope_rejected']+=1
                    elif (j>=4 and i%2==0) or j>=8:need(valid is None,'revoked carrier');counts['revocation_rejected']+=1
                    else:need(valid is not None and int(valid[0])==target,'authorized read');counts['semantic_reads']+=1
                    # Prompt bytes derive from exact pinned tokenizer, not generated state.
                    qp=tok.encode_question(q);rawq=b''.join(tok.base_tokenizer.decode_single_token_bytes(t) for t in qp);need(rawq==q.encode()+b'\n','prompt byte alignment');pending_before=any(l.active and not l.done.is_set() for l in lanes.values());feed(rawq);counts['prompt_bytes']+=len(rawq);counts['prompt_bytes_with_pending_work']+=len(rawq) if pending_before else 0
                    b=build_batch(builder,tok,context,q,device);n=int(b['seq_lengths'][0]);need(n+TOKENS<=context,'context bound');b={**b,'input_ids':b['input_ids'][:,:n],'attention_mask':b['attention_mask'][:,:n]}
                    sync(device);prompt_ns+=time.monotonic_ns()-prompt_start;at=time.monotonic_ns();cache=TimedCache('incremental',model,chain,w,proj,context);sync(device);alloc_ns+=time.monotonic_ns()-at
                    for k in range(TOKENS):
                        pt=time.monotonic_ns();collect_ready();poll_ns+=time.monotonic_ns()-pt;pending={d for d,l in lanes.items() if l.active and not l.done.is_set()};raw=s.prepare();f=Frame.from_buffer_copy(raw);v=coordinates(raw);tick=int(f.protocol.base.tick);need(tick==len(byte_log) and tick>last_frame_tick,'byte clock');last_frame_tick=tick;need(list(f.clock)[1:]==[j+1,j+1],'native domain clocks');counts['prepared']+=1
                        for d in (1,2):
                            present=bool(f.availability&(1<<d));need(present==(d in admitted),'publication visibility')
                            if present:need(bytes(f.lineage[d-1])==bytes(admitted[d].key) and list(f.protocol.base.pub[d].value)==list(admitted[d].result),'publication identity')
                        if pending:counts['pending_token_boundaries']+=1
                        # First answer token only, never carry semantic authority into arbitrary continuations.
                        sem=int(valid[0]) if k==0 and valid is not None else None
                        if k>0:counts['continuation_scope_denied']+=1
                        if sem is not None:need(auth.valid(a,bank,[owner],q),'semantic ticket changed at prepare')
                        key=live_key(f,sem,a)
                        logits,ev=cache.forward(b,v,sem,key)
                        meta=ev['meta'];got_token=ev['token']
                        done_mid=[d for d in pending if lanes[d].done.is_set()];counts['completed_during_token']+=len(done_mid)
                        ct=time.monotonic_ns();kind,token,data=decision(logits,tok,MAX_WORLD_BYTES-len(byte_log));need(s.prepared==raw and native_api.spine_tick(s.s)==tick,'prepared snapshot changed')
                        if kind=='emit':
                            need(token==got_token and tok.base_tokenizer.decode_bytes([token])==data,'full argmax or exact bytes');s.commit(data[0]);byte_log.append(data[0]);feed(data[1:]);counts['committed_tokens']+=1;counts['committed_generated_bytes']+=len(data);counts['full_argmax']+=1
                        else:
                            terminal=dict(kind=kind,token=token,tick=tick,prepared=s.prepared is not None,round=j,mode=mode,token_index=k)
                        commit_ns+=time.monotonic_ns()-ct
                        trace.append(dict(timing=ev,prefix=b['input_ids'][0].tolist(),round=j,mode=mode,token_index=k,prompt_hex=rawq.hex() if k==0 else '',token=token,kind=kind,bytes_hex=data.hex(),tick=tick,frame_sha256=sha(raw),keys=[int(z.id) for z in f.lineage],origins=[int(z.origin) for z in f.lineage],domain_clocks=list(f.clock)[1:],coords=v,authority=list(key),frame_hex=raw.hex(),semantic_clock=owner.clock,semantic_revision=owner.debug()[4],pending=sorted(pending),completed_during=done_mid,semantic=sem,first_answer_correct=(token==answer_ids[(target-1) if mode=='semantic' else (int(r['future'][j]>0),int(bool(r['codes'][j]&8)),int(r['future'][j]>0 and bool(r['codes'][j]&8)))[j%3]]) if kind=='emit' and k==0 and (mode!='semantic' or sem is not None) else None))
                        if terminal is not None:break
                        # Actual autoregressive continuation on the same prefix; no cache or hidden persistence claim.
                        b['input_ids']=torch.cat((b['input_ids'],torch.tensor([[token]],device=device)),dim=1);b['attention_mask']=torch.ones_like(b['input_ids']);b['seq_lengths']=b['seq_lengths']+1;b['answer_position']=b['answer_position']+1
                    ct=time.monotonic_ns();cache.close();sync(device);dispose_ns+=time.monotonic_ns()-ct;need(cache.cleared(),'prompt disposal');trace[-1]['cache_disposed']=True;cache=None
                    if terminal is not None:break
                if terminal is not None:break
            sync(device);inference_ns=time.monotonic_ns()-world_start;cleanup_start=time.monotonic_ns()
            if rejected is None and terminal is None:
                drain();s.done();need(all(l.count==ROUNDS for l in lanes.values()) and len(trace)==ROUNDS*2*TOKENS,'retained stream geometry')
            need(native_api.spine_tick(s.s)==len(byte_log),'final tick')
        finally:
            if cache is not None:cache.close()
            for l in lanes.values():l.close();counts['workers_joined']+=1
            owner.close()
        cleanup_ns=time.monotonic_ns()-cleanup_start
        for l in lanes.values():
            if l.active:need(l.done.is_set() and l.error is None and l.result.success,'uncollected worker failed')
        if rejected is not None:
            rejected.update(final_tick=int(native_api.spine_tick(s.s)),uncollected=sorted(d for d,l in lanes.items() if l.active));need(rejected['tick']==rejected['final_tick']==len(byte_log),'overload changed byte clock')
        if terminal is not None:
            terminal.update(final_tick=int(native_api.spine_tick(s.s)),uncollected=sorted(d for d,l in lanes.items() if l.active));need(terminal['prepared'] and terminal['tick']==terminal['final_tick']==len(byte_log),'terminal changed byte clock')
        reports.append(dict(family=r['family'],epoch=s.epoch,semantic_target=target,semantic_ticket=a,bytes=len(byte_log),byte_sha256=sha(byte_log),trace=trace,final_origins=last_origin.copy(),worker_jobs=[l.count for l in lanes.values()],worker_events=worker_events,uncollected_events=[dict(domain=d,origin=int(l.result.key.origin),service_ns=l.end-l.start,issue_to_finish_ns=l.end-l.issued_ns,fresh=int(l.result.fresh)) for d,l in lanes.items() if l.active],rejected=rejected,terminal=terminal,timing=dict(inference_ns=inference_ns,cleanup_ns=cleanup_ns,poll_ns=poll_ns,commit_ns=commit_ns,allocation_ns=alloc_ns,disposal_ns=dispose_ns,prompt_ns=prompt_ns)));counts['worlds']+=1
    return dict(counts=counts,rows=reports)
