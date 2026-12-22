"""Bounded retained owner and token-clock bridge. No autonomous evidence generation."""
import ctypes as C, threading, queue, time, os, struct, random, math
from native import Session,Frame,coordinates,packet,need
from coexist import build_batch,mixed_forward
from live_slots import live_key,TOL
from parity import Pair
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
        need(not self.active and self.q.empty(),'lane occupied');self.done.clear();self.result=None;self.error=None;self.active=True;self.count+=1;self.q.put_nowait(1)
    def collect(self):
        need(self.active and self.done.is_set() and self.error is None,'worker completion '+str(self.error));self.s.collect(self.d,1);self.active=False;return self.result
    def close(self):
        try:self.q.put(None,timeout=10)
        except queue.Full:os._exit(92)
        self.thread.join(10)
        if self.thread.is_alive():os._exit(92)


def choose(logits,tok):
    need(bool(torch.isfinite(logits).all()),'nonfinite logits');full=int(logits.argmax());vals,ids=logits[0].topk(min(32,logits.shape[-1]))
    for t in ids.tolist():
        if t==tok.eos_token_id or t>=tok.base_vocab_size:continue
        try:b=tok.base_tokenizer.decode_single_token_bytes(t)
        except KeyError:continue
        if 0<len(b)<=MAX_TOKEN_BYTES:return t,b,full==t
    raise RuntimeError('no bounded ordinary token in top 32; fail-stop')


def stream_panel(model,chain,builder,tok,context,w,proj,api,ns,native_api,cb,device,answer_ids,rows=None,overload=False):
    from lifecycle import decision
    rows=worlds() if rows is None else rows;reports=[];counts=dict(worlds=0,issued=0,collected=0,forecast_refreshes=0,policy_reuses=0,prepared=0,committed_tokens=0,committed_generated_bytes=0,prompt_bytes=0,prompt_bytes_with_pending_work=0,scope_rejected=0,continuation_scope_denied=0,semantic_reads=0,revocation_rejected=0,pending_token_boundaries=0,completed_during_token=0,final_drain_waits=0,owner_boundary_polls=0,overload_rejected=0,full_argmax=0,workers_joined=0)
    for i,r in enumerate(rows):
        s=Session(native_api,71100+i+(100 if overload else 0));admitted={};owner=api.owner(72100+i+(100 if overload else 0));queries=[f'Registered proposition {r["family"]} A is true.',f'Registered proposition {r["family"]} B is true.'];tree=ns['TREES']['AND'];req=ns['render_request'](tree,queries,0);keys=ns['orthogonal_keys']([ns['address_key'](q,device) for q in queries],queries);dk=ns['derived_address'](keys,queries,device);bank=ns['TypedBank'](dk);c=torch.zeros(1,4,32,32,device=device);target=i%3+1;maskvals=((1,2),(2,2),(3,2))[target-1];mask=torch.tensor([maskvals],device=device,dtype=torch.long);ticket=bank.prepare('AND',mask);need(int(ticket[3][0])==target,'mask');owner.advance();owner.feed(req.encode(),visible=False);owner.issue(ns['binding_snapshot'](req,ticket[2],mask[0],c[0]));owner.finish(ns['typed_payload'](target),1);c,ok=bank.commit(c,ticket);need(ok,'bank commit');auth=ns['CarrierAuthority'](queries);a=auth.admit(bank,c,[owner],req,[owner.feed(req.encode())]);trace=[];last_origin={1:0,2:0};byte_log=bytearray();last_frame_tick=-1;gate=threading.Event();entered=threading.Event();rejected=None;cache=None;controlled_world=(not overload and i==0)
        # Delay only the TEMP callback in the deliberate overload arm. No owner-side wait.
        @type(cb)
        def held_callback(ctx,x,q):
            entered.set()
            if not gate.wait(10):return 0
            return cb(ctx,x,q)
        lanes={d:Lane(s,d,held_callback if (overload or controlled_world) and d==1 else cb) for d in (1,2)}
        def feed(raw):
            need(len(byte_log)+len(raw)<=MAX_WORLD_BYTES,'stream bound');s.feed(raw);byte_log.extend(raw)
        def collect_ready():
            need(s.prepared is None,'collect inside prepared interval')
            for d,l in lanes.items():
                if l.active and l.done.is_set():
                    res=l.collect();need(res.key.origin==last_origin[d] and res.key.domain==d and res.success,'collection lineage');admitted[d]=res;counts['collected']+=1
                    if d==1:counts['forecast_refreshes']+=int(res.fresh==1);counts['policy_reuses']+=int(res.fresh==0)
        def drain():
            deadline=time.monotonic()+5;collect_ready()
            if any(l.active for l in lanes.values()):counts['final_drain_waits']+=1
            while any(l.active for l in lanes.values()):
                need(time.monotonic()<deadline,'terminal cleanup deadline');time.sleep(.001);collect_ready()
        try:
            for j in range(ROUNDS):
                # One nonblocking owner poll at the scheduled observation boundary.
                poll_start=time.monotonic_ns();collect_ready();counts['owner_boundary_polls']+=1
                busy=sorted(d for d,l in lanes.items() if l.active)
                if busy:
                    need(overload and j==1 and 1 in busy and entered.is_set() and not gate.is_set() and not lanes[1].done.is_set(),f'unexpected observation admission overload; fail-stop epoch={s.epoch} arrival={j+1} active={busy} tick={native_api.spine_tick(s.s)}')
                    # No clock advancement, no issue, no generated byte after rejected arrival.
                    rejected=dict(arrival=j+1,active=busy,tick=int(native_api.spine_tick(s.s)),origins=last_origin.copy(),issued=counts['issued'],collected=counts['collected'],callback_entered=entered.is_set(),prepared=s.prepared is not None,poll_ns=time.monotonic_ns()-poll_start)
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
                    legacy_visible=owner.live is not None and 0<=owner.clock-owner.live[0][2]<owner.live[0][4]
                    owner.feed(q.encode(),visible=legacy_visible)
                    valid=auth.read(a,bank,c,[owner],q)
                    if mode!='semantic':need(valid is None,'scope breach');counts['scope_rejected']+=1
                    elif (j>=4 and i%2==0) or j>=8:need(valid is None,'revoked carrier');counts['revocation_rejected']+=1
                    else:need(valid is not None and int(valid[0])==target,'authorized read');counts['semantic_reads']+=1
                    # Prompt bytes derive from exact pinned tokenizer, not generated state.
                    qp=tok.encode_question(q);rawq=b''.join(tok.base_tokenizer.decode_single_token_bytes(t) for t in qp);need(rawq==q.encode()+b'\n','prompt byte alignment');pending_before=any(l.active and not l.done.is_set() for l in lanes.values());feed(rawq);counts['prompt_bytes']+=len(rawq);counts['prompt_bytes_with_pending_work']+=len(rawq) if pending_before else 0
                    b=build_batch(builder,tok,context,q,device);n=int(b['seq_lengths'][0]);need(n+TOKENS<=context,'context bound');b={**b,'input_ids':b['input_ids'][:,:n],'attention_mask':b['attention_mask'][:,:n]}
                    cache=Pair(model,chain,w,proj,context)
                    for k in range(TOKENS):
                        collect_ready();pending={d for d,l in lanes.items() if l.active and not l.done.is_set()};raw=s.prepare();f=Frame.from_buffer_copy(raw);v=coordinates(raw);tick=int(f.protocol.base.tick);need(tick==len(byte_log) and tick>last_frame_tick,'byte clock');last_frame_tick=tick;need(list(f.clock)[1:]==[j+1,j+1],'native domain clocks');counts['prepared']+=1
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
                        meta=ev['slot'];err=ev['slot_original_error'];ref_token=ev['reference_argmax'];got_token=ev['cached_argmax']
                        if b['input_ids'].is_cuda:torch.cuda.synchronize(device)
                        # Exactly one controlled release: actual worker completes under prepared snapshot.
                        # This is diagnostic synchronization, not the normal scheduler or timed throughput.
                        controlled_release=controlled_world and j==0 and mode==TASKS[0] and k==0
                        if controlled_release:
                            need(1 in pending and not gate.is_set() and not f.lineage[0].id,'controlled late TEMP setup')
                            gate.set();need(lanes[1].done.wait(5) and lanes[1].error is None,'controlled TEMP completion deadline')
                            need(s.prepared==raw and native_api.spine_tick(s.s)==tick,'controlled completion changed snapshot')
                        done_mid=[d for d in pending if lanes[d].done.is_set()];counts['completed_during_token']+=len(done_mid)
                        kind,token,data=decision(logits,tok,MAX_WORLD_BYTES-len(byte_log));need(kind=='emit' and token==ref_token,f'ordinary parity panel fail-stop: {kind}, token={token}, tick={tick}');full=True;need(s.prepared==raw and native_api.spine_tick(s.s)==tick,'prepared snapshot changed');need(len(byte_log)+len(data)<=MAX_WORLD_BYTES,'generated byte cap');s.commit(data[0]);byte_log.append(data[0]);feed(data[1:]);counts['committed_tokens']+=1;counts['committed_generated_bytes']+=len(data);counts['full_argmax']+=int(full)
                        trace.append(dict(kv=ev,round=j,mode=mode,token_index=k,prompt_hex=rawq.hex() if k==0 else '',token=token,bytes_hex=data.hex(),tick=tick,frame_sha256=sha(raw),keys=[int(z.id) for z in f.lineage],origins=[int(z.origin) for z in f.lineage],domain_clocks=list(f.clock)[1:],coords=v,cache=meta,error=err,reference_argmax=ref_token,cached_argmax=got_token,authority=list(key),frame_hex=raw.hex(),semantic_clock=owner.clock,semantic_revision=owner.debug()[4],controlled_release=controlled_release,pending=sorted(pending),completed_during=done_mid,semantic=sem,full_argmax=full,first_answer_correct=(token==answer_ids[(target-1) if mode=='semantic' else (int(r['future'][j]>0),int(bool(r['codes'][j]&8)),int(r['future'][j]>0 and bool(r['codes'][j]&8)))[j%3]]) if k==0 and (mode!='semantic' or sem is not None) else None))
                        # Actual autoregressive continuation on the same prefix; no cache or hidden persistence claim.
                        b['input_ids']=torch.cat((b['input_ids'],torch.tensor([[token]],device=device)),dim=1);b['attention_mask']=torch.ones_like(b['input_ids']);b['seq_lengths']=b['seq_lengths']+1;b['answer_position']=b['answer_position']+1
                    cache.close();need(cache.cleared(),'prompt disposal');trace[-1]['cache_disposed']=True;cache=None
            if overload:
                need(rejected is not None and len(trace)==2*TOKENS and all(l.count==1 for l in lanes.values()),'overload sample geometry')
                need(not any(t['keys'][0] for t in trace),'held TEMP leaked into neural frame')
            else:
                # Only terminal cleanup may wait; no inference is performed after it.
                drain();s.done();need(all(l.count==ROUNDS for l in lanes.values()) and len(trace)==ROUNDS*2*TOKENS,'retained stream geometry')
            need(native_api.spine_tick(s.s)==len(byte_log),'final tick')
        finally:
            if cache is not None:cache.close()
            gate.set()
            for l in lanes.values():l.close();counts['workers_joined']+=1
            owner.close()
        if overload:
            need(lanes[1].done.is_set() and lanes[1].error is None and lanes[1].result.success and lanes[1].active and native_api.r10b_drained(s.b)==0,'fail-stop retains uncollected result until disposal')
            rejected.update(worker_completed_after_release=True,uncollected=True,final_tick=int(native_api.spine_tick(s.s)))
            need(rejected['tick']==rejected['final_tick']==len(byte_log),'overload changed byte clock')
        reports.append(dict(family=r['family'],epoch=s.epoch,semantic_target=target,semantic_ticket=a,bytes=len(byte_log),byte_sha256=sha(byte_log),trace=trace,final_origins=last_origin.copy(),worker_jobs=[l.count for l in lanes.values()],rejected=rejected));counts['worlds']+=1
    return counts,reports
