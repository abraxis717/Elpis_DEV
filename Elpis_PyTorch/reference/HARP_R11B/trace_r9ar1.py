"""Controlled actual R5C1 scheduler trace; not autonomous Observe-policy qualification."""
import collections, hashlib, json, time, traceback, resource, sys, importlib.util
from pathlib import Path
import torch
from reentry import ReentrySession, Limits
from bulk_content import BulkHARP, make_bulk
from retained import RetainedHARP, make_retained
from panel_backend import need, quant
from elpis_ooda.checkpoint import state_sha
from train_r6c import corpus

# Identical state-equality predicate formerly imported from R6A panel_ooda.
def same(a,b):
    return a.position==b.position and torch.equal(a._h,b._h) and all(torch.equal(x,y) for x,y in zip(a._s.cells,b._s.cells)) and all(torch.equal(x,y) for x,y in zip(a._s.tails,b._s.tails))

def sha(x): return hashlib.sha256(x).hexdigest()
def bytes_tensor(x): return torch.tensor([list(x)],dtype=torch.long)
def ms(f):
    t=time.perf_counter_ns();r=f();return r,(time.perf_counter_ns()-t)/1000

def qstats(a):return quant(a) if a else None
class TraceMixin:
    # One explicit owner-selected carrier, not a second ingress port. Request.target ignored.
    def capture_owned(self, cue):
        if getattr(self,'owner_cue',None)==cue and self.carrier_valid(self.owner_carrier):return False
        self.owner_carrier=self.capture(bytes_tensor(cue));self.owner_cue=cue;return True
    def query(self,q):
        self.trace_query=None;self.trace_validation=None
        need(self.carrier_valid(self.owner_carrier),'owner carrier unavailable')
        before=self.stats.get('retention_hits',0);miss=self.stats.get('retention_misses',0)
        r,t=ms(lambda:self.query_carrier(q,self.owner_carrier,mode='cue',beam_width=1));e=r.evidence
        need(r.nodes<=q.remaining_nodes and r.pages<=q.remaining_pages and r.beam<=1,'query budget')
        self.trace_query={'serial':q.serial,'position':q.byte_position,'status':r.status,'nodes':r.nodes,'pages':r.pages,'beam':r.beam,'query_us':t,'key_sha256':self.owner_carrier.key_digest,'cue_sha256':self.owner_carrier.cue_digest,'latent_sha256':sha(q.query_state.contiguous().numpy().tobytes()),'hit':self.stats.get('retention_hits',0)-before,'miss':self.stats.get('retention_misses',0)-miss,'evidence':None if e is None else {'source':e.source,'revision':e.revision,'start':e.start,'end':e.end,'kind':e.kind,'payload_sha256':e.digest,'code_sha256':e.code_digest}}
        return r
    def validate(self,v,e):
        ok,t=ms(lambda:super(TraceMixin,self).validate(v,e));self.trace_validation={'valid':ok,'us':t};return ok

class TraceBulk(TraceMixin,BulkHARP):pass
class TraceRetained(TraceMixin,RetainedHARP):pass

def make_trace(cls,cap,base,centers):
    from path_content import make_variant
    h=make_variant(cls,cap,base,centers,8);h.bind_graph();return h

@torch.no_grad()
def run(core,native,api,base,c,x,checkpoint,profile,policy,epoch,steps=128,period=4):
    # Fixed schedule intentionally controlled; no claim that APRA selects when or what to Observe.
    cap=x.numel();need(cap%32==0 and cap>=256 and steps<cap//2,'trace capacity');need(policy in ('fixed_control','rolling_greedy','rolling_sample'),'policy')
    a=make_trace(TraceBulk,cap,base,c);b=make_trace(TraceRetained,cap,base,c);lim=Limits(capacity=cap,page=32,tail=31)
    s=ReentrySession(core,native,api,epoch,profile=profile,backend=a,limits=lim);t=ReentrySession(core,native,api,epoch+1,profile=profile,backend=b,limits=lim)
    sessions={'bulk':s,'retained':t};hs={'bulk':a,'retained':b};ledger=bytearray(x[0].tolist());initial=bytes(ledger);fixed=initial[cap//2:cap//2+24];g=torch.Generator().manual_seed(61217901);before=state_sha(core);rows=[];generated=bytearray();prep={'bulk':[],'retained':[]};commit={'bulk':[],'retained':[]};obs={'bulk':[],'retained':[]};caplat={'bulk':[],'retained':[]};prefill={};seen=set();revisit=[];last={};all_same=0;latwins=0;maxdelta=0.;closed=False
    try:
        for name in sessions:
            _,us=ms(lambda:sessions[name].admit(0,x));prefill[name]=us
        need(same(s,t) and a.snapshot()==b.snapshot(),'initial state parity')
        for i in range(steps):
            order=('bulk','retained') if i%2==0 else ('retained','bulk');tickets={};logits={}
            for name in order:
                (ticket,l),us=ms(sessions[name].prepare);tickets[name]=ticket;logits[name]=l;prep[name].append(us)
            need(torch.equal(logits['bulk'],logits['retained']),'prepare logits parity')
            if i%period==0:
                cue=fixed if policy=='fixed_control' else bytes(ledger[-24:]);need(len(cue)==24,'causal cue length');pair={}
                for name in (('bulk','retained') if (i//period)%2==0 else ('retained','bulk')):
                    h=hs[name];ss=sessions[name];v=h.snapshot();oldframe=ss.frame;oldstate=ss._s.cells[0].clone();h.trace_query=None;h.trace_validation=None
                    captured,cu=ms(lambda:h.capture_owned(cue));caplat[name].append(cu)
                    (status,ticket,new),us=ms(lambda:ss.observe(tickets[name],-999,16));obs[name].append(us);tickets[name]=ticket
                    need(h.snapshot()==v and ss.frame==oldframe and ss.position==v.watermark and torch.equal(ss._s.cells[0],oldstate),'observe scratch boundary')
                    q=h.trace_query;need(q is not None,'no actual query');e=q['evidence'];val=h.trace_validation
                    if e is not None:
                        need(v.floor<=e['start']<e['end']<=v.watermark and sha(bytes(ledger[e['start']:e['end']]))==e['payload_sha256'],'external payload oracle')
                    if status=='FOUND':
                        need(new is not None and val is not None and val['valid'],'independent validation');maxdelta=max(maxdelta,float((new-logits[name]).abs().max()));logits[name]=new
                    pair[name]={'observe_status':status,'captured':captured,'capture_us':cu,'observe_us':us,'query':q,'validation':val}
                pa,pb=pair['bulk'],pair['retained'];qa,qb=pa['query'],pb['query'];need(pa['observe_status']==pb['observe_status'] and pa['captured']==pb['captured'],'observe parity');need(all(qa[k]==qb[k] for k in ('serial','position','status','nodes','pages','beam','key_sha256','cue_sha256','latent_sha256','evidence')),'response parity');need((pa['validation'] is None)==(pb['validation'] is None) and (pa['validation'] is None or pa['validation']['valid']==pb['validation']['valid']),'validation parity');need(torch.equal(logits['bulk'],logits['retained']),'continued logits parity');all_same+=1;latwins+=int(pb['observe_us']+pb['capture_us']<pa['observe_us']+pa['capture_us'])
                e=qa['evidence'];identity=None if e is None else tuple(e[k] for k in ('source','revision','start','end','payload_sha256'))
                if identity is not None:
                    if identity in last:revisit.append(i-last[identity])
                    last[identity]=i;seen.add(identity)
                rows.append({'step':i,'cue_sha256':sha(cue),'cue_origin':'explicit_external_window' if policy=='fixed_control' else 'last_24_committed_or_observed_bytes','pair':pair})
            l=logits['bulk'];v=torch.multinomial(l.softmax(-1),1,generator=g) if policy=='rolling_sample' else l.argmax(-1,keepdim=True);byte=int(v[0,0]);ledger.append(byte);generated.append(byte)
            for name in order:
                _,us=ms(lambda:sessions[name].commit(tickets[name],v));commit[name].append(us);h=hs[name];need(h.read_exact(len(ledger)-1,len(ledger))[0]==bytes([byte]),'committed visibility')
            need(same(s,t) and a.snapshot()==b.snapshot() and s.position==len(ledger)==api.spine_tick(s._ns.s)==api.spine_tick(t._ns.s),'postcommit parity/clocks')
        for name in sessions:sessions[name].seal_action()
        need(a.snapshot()==b.snapshot() and a.snapshot().tail==0 and state_sha(core)==before,'seal/frozen core');need(s.events==t.events and s.outcomes==t.outcomes,'scheduler accounting');need(s.events['full_prefill']==1 and s.events['committed_appends']==steps and s.events['queries']==len(rows) and s.observed==t.observed==cap and s.events['external_events']==1,'loop accounting');need(all(getattr(h,'poison',False)==False for h in hs.values()),'poisoned backend')
        aa=a.audit();bb=b.audit();need(aa==bb,'final context audit');need(torch.equal(a.raw,b.raw) and torch.equal(a.source,b.source) and torch.equal(a.bank(0),b.bank(0)) and torch.equal(a.membership,b.membership),'final tensor parity')
        for name in sessions:sessions[name].close()
        closed=True
        stats={name:{'prefill_us':prefill[name],'prepare':qstats(prep[name]),'commit':qstats(commit[name]),'observe':qstats(obs[name]),'capture':qstats(caplat[name]),'observe_plus_capture':qstats([x+y for x,y in zip(obs[name],caplat[name])]),'query':qstats([r['pair'][name]['query']['query_us'] for r in rows]),'validation':qstats([r['pair'][name]['validation']['us'] for r in rows if r['pair'][name]['validation'] is not None])} for name in sessions}
        return {'checkpoint':checkpoint,'profile':profile,'policy':policy,'capacity_bytes':cap,'initial_populated_bytes':cap,'initial_sha256':sha(initial),'commits':steps,'requested':len(rows),'response_parity':all_same,'admissions':s.events['observe_admissions'],'outcomes':s.outcomes,'generated_sha256':sha(bytes(generated)),'generated_distinct_bytes':len(set(generated)),'distinct_cues':len({r['cue_sha256'] for r in rows}),'distinct_evidence':len(seen),'evidence_revisits':len(revisit),'revisit_distance_bytes':None if not revisit else {k.replace('_us',''):v for k,v in qstats(revisit).items()},'hits':b.stats['retention_hits'],'misses':b.stats['retention_misses'],'retired':b.stats['retention_retired'],'entries':len(b._entries),'paired_observe_wins':latwins,'max_logit_delta':maxdelta,'model_state_sha256':before,'events':s.events,'latency':stats,'final_view':vars(a.snapshot()),'final_audit':aa,'rows':rows}
    finally:
        if not closed:
            for ss in sessions.values():
                try:ss.close()
                except Exception:pass

def main():
    w,weight,data=map(Path,sys.argv[1:]);r={'completed':False,'arms':[]};p=w/'panel.json'
    def save():p.write_text(json.dumps(r,sort_keys=True,indent=2,allow_nan=False)+'\n')
    try:
        torch.set_num_threads(1);torch.set_num_interop_threads(1)
        from elpis_ooda import load_core
        root=Path('/mnt/primesauce');O=root/'Elpis_PyTorch/OODA';N=root/'Elpis_Experiments/TBCC/research/TBCC_R10C2_20261214T144349Z.qU9icz/native.py';T=root/'Elpis_Experiments/TBCC/research/TBCC_R10B_20261214T135923Z.cqYPSR';spec=importlib.util.spec_from_file_location('r9_native',N);native=importlib.util.module_from_spec(spec);sys.modules[spec.name]=native;spec.loader.exec_module(native);api=native.API(T)
        st=torch.load(weight,map_location='cpu',weights_only=True);base={k:v for k,v in st.items() if k!='codebook'};c=st['codebook'];need(c.shape==(87380,32),'codebook')
        docs=corpus(data);keys=sorted(docs,key=lambda k:sha(('R9A trace corpus:'+k).encode()));raw=b''.join(docs[k]+b'\n' for k in keys[:32]);need(len(raw)>=4096,'trace corpus');x=bytes_tensor(raw[:4096]);r['corpus_scope']='deterministic SciFact text stream; no target insertion or semantic holdout claim'
        for i,(name,profile) in enumerate((('r4c_one_only','one'),('r4a_unified','one'),('r4a_unified','fixed'))):
            core=load_core(O,name)
            for j,policy in enumerate(('fixed_control','rolling_greedy','rolling_sample')):
                r['arms'].append(run(core,native,api,base,c,x,name,profile,policy,91000+2*(3*i+j)));save()
        r['completed']=True
    except Exception as e:r.update(blocker=str(e),trace=traceback.format_exc()[-3000:])
    r.update(torch=torch.__version__,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);save()
if __name__=='__main__':main()
