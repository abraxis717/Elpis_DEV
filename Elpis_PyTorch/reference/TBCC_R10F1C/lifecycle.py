"""Terminal-only zero-byte stop protocol over the frozen spine (no abort/reset)."""
import ctypes as C, threading
from stream import Lane, worlds, MAX_TOKEN_BYTES, MAX_WORLD_BYTES
from native import Session, Frame, coordinates, packet, need
from coexist import build_batch, mixed_forward
import diagnostic as diag
from fresh import torch,sha
from live_slots import live_key
from parity import Pair
ARMS=('budget','eos_first','eos_after','special','byte_budget','nonfinite','pending_eos')

class TerminalOwner:
    def __init__(self,s,limit):
        self.s=s;self.limit=limit;self.ledger=bytearray();self.reason=None
    def live(self):need(self.reason is None,'terminal owner')
    def feed(self,data):
        self.live();need(len(self.ledger)+len(data)<=self.limit,'prompt cap');self.s.feed(data);self.ledger.extend(data)
    def prepare(self):self.live();return self.s.prepare()
    def commit(self,data):
        self.live();need(1<=len(data)<=MAX_TOKEN_BYTES and len(self.ledger)+len(data)<=self.limit,'token cap');self.s.commit(data[0]);self.ledger.append(data[0]);self.feed(data[1:])
    def stop(self,reason):self.live();self.reason=reason

def decision(logits,tok,remaining):
    if not bool(torch.isfinite(logits).all()):return 'nonfinite',None,b''
    t=int(logits.argmax());
    if t==tok.eos_token_id:return 'eos',t,b''
    if not 0<=t<tok.base_vocab_size:return 'special',t,b''
    try:data=tok.base_tokenizer.decode_single_token_bytes(t)
    except (KeyError,ValueError):return 'invalid_token',t,b''
    if not 1<=len(data)<=MAX_TOKEN_BYTES:return 'invalid_token',t,b''
    if len(data)>remaining:return 'byte_budget',t,b''
    return 'emit',t,data

def panel(model,chain,builder,tok,context,w,proj,api,ns,native_api,cb,device,answer_ids):
    r=worlds()[0];out=[]
    for i,arm in enumerate(ARMS):
        pending=arm=='pending_eos';s=Session(native_api,71300+i);owner=api.owner(72300+i);release=threading.Event();entered=threading.Event()
        @type(cb)
        def held(ctx,x,q):
            entered.set()
            if not release.wait(10):return 0
            return cb(ctx,x,q)
        lane=Lane(s,1,held) if pending else None
        q=diag.QUESTIONS[i%3];legacy_reads=0;rows=[];collected=[];blocked=0;cache=None
        try:
            # Register a genuine typed semantic carrier; the unrelated native queries must reject it.
            queries=['Registered lifecycle proposition A is true.','Registered lifecycle proposition B is true.'];tree=ns['TREES']['AND'];req=ns['render_request'](tree,queries,0);keys=ns['orthogonal_keys']([ns['address_key'](z,device) for z in queries],queries);dk=ns['derived_address'](keys,queries,device);bank=ns['TypedBank'](dk);c=torch.zeros(1,4,32,32,device=device);mask=torch.tensor([[2,2]],device=device,dtype=torch.long);ticket=bank.prepare('AND',mask);owner.advance();owner.feed(req.encode(),visible=False);owner.issue(ns['binding_snapshot'](req,ticket[2],mask[0],c[0]));owner.finish(ns['typed_payload'](2),1);c,ok=bank.commit(c,ticket);need(ok,'bank');auth=ns['CarrierAuthority'](queries);a=auth.admit(bank,c,[owner],req,[owner.feed(req.encode())]);need(auth.read(a,bank,c,[owner],q) is None,'native scope')
            # EOS-after arm uses the registered semantic prompt and exact first-token scope.
            if arm=='eos_after':q=req;v=auth.read(a,bank,c,[owner],q);need(v is not None and int(v[0])==2,'semantic scope');legacy_reads=1
            for d,p in ((1,r['history'][0]),(2,packet(r['codes'][0]))):
                s.advance(d,1);s.issue(d,p)
                if d==1 and pending:lane.submit();need(entered.wait(5),'controlled pending callback')
                else:
                    res=s.work(d,cb);need(res.success and res.key.domain==d and res.key.origin==1,'worker lineage');s.collect(d,1);collected.append(d)
            qp=tok.encode_question(q);prompt=b''.join(tok.base_tokenizer.decode_single_token_bytes(t) for t in qp);need(prompt==q.encode()+b'\n','prompt bytes')
            o=TerminalOwner(s,len(prompt) if arm=='byte_budget' else MAX_WORLD_BYTES);o.feed(prompt)
            b=build_batch(builder,tok,context,q,device);n=int(b['seq_lengths'][0]);need(n+3<=context,'context');b={**b,'input_ids':b['input_ids'][:,:n],'attention_mask':b['attention_mask'][:,:n]}
            cache=Pair(model,chain,w,proj,context)
            count=3 if arm=='budget' else 2 if arm=='eos_after' else 1
            for k in range(count):
                raw=o.prepare();f=Frame.from_buffer_copy(raw);coords=coordinates(raw);tick=int(native_api.spine_tick(s.s));need(tick==len(o.ledger) and f.protocol.base.tick==tick and list(f.clock)[1:]==[1,1],'prepared clock');need((f.availability&6)==(4 if pending else 6),'admission')
                sem=2 if arm=='eos_after' and k==0 else None
                if sem is not None:need(auth.valid(a,bank,[owner],q) and int(auth.read(a,bank,c,[owner],q)[0])==sem,'terminal semantic authority')
                key=live_key(f,sem,a);logits,ev=cache.forward(b,coords,sem,key)
                need(bool(torch.isfinite(logits).all()),'actual model nonfinite');actual=int(logits.argmax());chosen=logits;override=None
                if arm in ('eos_first','pending_eos') or (arm=='eos_after' and k==1):override='eos';t=tok.eos_token_id
                elif arm=='special':override='special';t=tok.latent_token_id
                elif arm=='nonfinite':override='nonfinite'
                elif arm=='byte_budget':override='ordinary_for_budget';t=answer_ids[0]
                if override=='nonfinite':chosen=logits.clone();chosen[0,0]=float('nan')
                elif override is not None:
                    need(0<=t<logits.shape[-1],'override token range');chosen=torch.zeros_like(logits);chosen[0,t]=1.
                kind,token,data=decision(chosen,tok,o.limit-len(o.ledger));need(s.prepared==raw and int(native_api.spine_tick(s.s))==tick,'snapshot')
                if kind=='emit':
                    need(override is None and token==actual,'ordinary selection must be actual');o.commit(data)
                    b['input_ids']=torch.cat((b['input_ids'],torch.tensor([[token]],device=device)),dim=1);b['attention_mask']=torch.ones_like(b['input_ids']);b['seq_lengths']=b['seq_lengths']+1;b['answer_position']=b['answer_position']+1
                else:o.stop(kind)
                rows.append(dict(kv=ev,frame_hex=raw.hex(),authority=list(key),coords=coords,semantic_clock=owner.clock,semantic_revision=owner.debug()[4],index=k,tick=tick,after_tick=int(native_api.spine_tick(s.s)),frame_sha256=sha(raw),availability=int(f.availability),keys=[int(z.id) for z in f.lineage],actual_argmax=actual,override=override,selected=token,kind=kind,bytes_hex=data.hex(),semantic=sem,prepared_after=s.prepared is not None))
                if o.reason is not None:break
            if o.reason is None:o.stop('token_budget')
            cache.close();need(cache.cleared(),'terminal cache disposal');cache_disposed=True
            expected={'budget':'token_budget','eos_first':'eos','eos_after':'eos','special':'special','byte_budget':'byte_budget','nonfinite':'nonfinite','pending_eos':'eos'}[arm];need(o.reason==expected and len(rows)==count,'terminal case '+arm)
            terminal_tick=int(native_api.spine_tick(s.s));terminal_prepared=s.prepared
            need((terminal_prepared is None)==(arm=='budget'),'prepared terminal state')
            # Production wrapper is terminal; no attempts to reopen via the owner API.
            for call in (lambda:o.feed(b'x'),o.prepare,lambda:o.commit(b'x'),lambda:o.stop('again')):
                try:call()
                except RuntimeError as e:need(str(e)=='terminal owner','wrong terminal error');blocked+=1
                else:raise RuntimeError('terminal reuse accepted')
            if pending:
                need(entered.is_set() and not lane.done.is_set() and not rows[-1]['keys'][0],'pending visibility');release.set();lane.close();need(lane.done.is_set() and lane.error is None and lane.result.success and lane.active,'late result');need(native_api.r10b_drained(s.b)==0,'late completion drained')
            if terminal_prepared is not None:
                # Probe actual native rejection (no dummy byte or valid commit).
                scratch=Frame();need(native_api.spine_prepare(s.s,terminal_tick,C.byref(scratch))==0,'native reopen');need(native_api.r10b_advance(s.b,1,2)==0,'native advance while prepared');need(native_api.r10b_collect(s.b,1)==0,'native collect while prepared')
            else:s.done()
            need(s.prepared==terminal_prepared and int(native_api.spine_tick(s.s))==terminal_tick==len(o.ledger),'terminal clock');out.append(dict(cache_disposed=cache_disposed,semantic_ticket=a,arm=arm,epoch=s.epoch,reason=o.reason,limit=o.limit,prompt_hex=prompt.hex(),rows=rows,bytes=len(o.ledger),byte_sha256=sha(o.ledger),terminal_tick=terminal_tick,terminal_prepared=terminal_prepared is not None,wrapper_rejections=blocked,native_rejections=0 if arm=='budget' else 3,collected=collected,pending_worker_joined=pending,late_uncollected=pending,semantic_reads=legacy_reads))
        finally:
            if cache is not None:cache.close()
            release.set()
            if lane is not None and lane.thread.is_alive():lane.close()
            owner.close()
    return out
