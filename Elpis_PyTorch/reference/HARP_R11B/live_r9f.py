"""Frozen R9D adapters through actual R5C1 scheduler; fresh documents, controlled cue."""
import collections, json, sys, time, resource, traceback, importlib.util
from pathlib import Path
import torch
from trace_r9ar1 import TraceBulk, make_trace, same, sha, bytes_tensor, ms
from reentry import ReentrySession, Limits
from panel_backend import need, quant
from elpis_ooda.checkpoint import state_sha
from align_r9d import Align, partition, rows_ids
from train_r6c import corpus
from live_r9e import fresh_archive as r9e_archive

MODES=('raw_matched','aligned_matched','aligned_decoy','shuffled_trained_matched','amplitude_matched')
CONTROLS=('base','zero_hop','raw_matched','aligned_decoy','shuffled_trained_matched')
PROFILES=(('r4c_one_only','one'),('r4a_unified','one'),('r4a_unified','fixed'))
CORE_HASHES=('2e7724d8e16e9732b2df8bc27498be3e9ecd09156bbacfe42ab24df3a6131986','93fd2bc880a8bd7febe36c1f768f60e72c95bbc9ae11d8aec03d25a7b22dbe49','93fd2bc880a8bd7febe36c1f768f60e72c95bbc9ae11d8aec03d25a7b22dbe49')

def split_hash(rows):return sha(json.dumps(rows_ids(rows),separators=(',',':')).encode())
def fresh_archive(docs, prior):
    prev,old=partition(docs);_,_,e=r9e_archive(docs)
    need(e['fresh_sha256']=='433caec3a10b822ea5b613dc8ed1d92112cedf20e9d5b09624fe4c372d09d87d' and json.loads(json.dumps(e))==prior,'R9E split lineage')
    used={r[0] for r in prev+old}|{r[0] for r in e['rows']};need(len(used)==2176,'exclusion geometry')
    prefix={r[2][:24] for r in prev+old}|{docs[k][o:o+24] for k,o,_ in e['rows']}
    return select_fresh(docs,used,prefix)

def select_fresh(docs,used,prefix):
    prefix=set(prefix);suffix=set();rows=[]
    for k in sorted(docs,key=lambda k:sha(f'R9F:{k}'.encode())):
        raw=docs[k]
        if k in used or len(raw)<32:continue
        off=int(sha(f'R9F:offset:{k}'.encode())[:16],16)%(len(raw)-31);v=raw[off:off+32]
        if v[:24] in prefix or v[24:] in suffix:continue
        prefix.add(v[:24]);suffix.add(v[24:]);rows.append((k,off,v))
        if len(rows)==512:break
    need(len(rows)==512,'fresh document count');raw=b''.join(r[2] for r in rows)
    pairs=[(32*(256+i),32*(320+i)) for i in range(64)]
    need(all(raw.count(raw[p:p+24])==1 and raw.count(raw[d:d+24])==1 and raw[p+24:p+32]!=raw[d+24:d+32] for p,d in pairs),'unique designated cue/suffix')
    return raw,pairs,{'fresh_docs':len(rows),'excluded_docs':len(used),'document_disjoint':not bool(used & {r[0] for r in rows}),'fresh_sha256':split_hash(rows),'targets_sha256':split_hash(rows[256:320]),'decoys_sha256':split_hash(rows[320:384]),'rows':rows_ids(rows)}

class AmplitudeOnly:
    # Uses learned map ONLY for scalar RMS target; preserves raw coordinate signs,
    # never uses mapped direction. Clipping is the same bound as Align.
    def __init__(self,matched):self.matched=matched;self.errors=[];self.scales=[]
    def __call__(self,c):
        target=float(self.matched(c).square().mean().sqrt());lo=0.;hi=1.
        def scaled(k):return (c*k).clamp(-1.,1.)
        while float(scaled(hi).square().mean().sqrt())<target and hi<65536:hi*=2
        for _ in range(24):
            mid=(lo+hi)/2
            if float(scaled(mid).square().mean().sqrt())<target:lo=mid
            else:hi=mid
        v=scaled((lo+hi)/2);err=abs(float(v.square().mean().sqrt())-target)
        need(err<=2e-6 and bool((v*c>=0).all()),'amplitude control RMS/sign parity');self.errors.append(err);self.scales.append((lo+hi)/2);return v

class AlignedSession(ReentrySession):
    # Scheduler validates raw HARP evidence and reads scratch before this hook.
    # Transform only the private continuation input; do not alter Evidence or scratch.
    def _continue_latent(self,c):
        q=self.backend.trace_query;need(q is not None and q['evidence'] is not None,'missing evidence lineage')
        need(sha(c.contiguous().numpy().tobytes())==q['evidence']['code_sha256'],'raw scratch digest')
        self.alignment_calls+=1
        v=c if self.alignment is None else self.alignment(c)
        need(v.shape==(1,128) and v.dtype==torch.float32 and bool(torch.isfinite(v).all()) and float(v.abs().max())<=1.,'aligned bounds')
        self.last_alignment={'raw_sha256':sha(c.contiguous().numpy().tobytes()),'aligned_sha256':sha(v.contiguous().numpy().tobytes()),'rms':float(v.square().mean().sqrt())}
        return super()._continue_latent(v)

def prediction(l,y):
    need(l.shape==(1,256) and torch.isfinite(l).all(),'finite logits');return {'nll':-float(l.double().log_softmax(-1)[0,y]),'top1':int(int(l.argmax(-1))==y)}

def summarize(rows):
    modes=('base','zero_hop')+MODES
    a={k:{'mean_nll':sum(r[k]['nll'] for r in rows)/len(rows),'top1':sum(r[k]['top1'] for r in rows)} for k in modes}
    blocks=collections.defaultdict(list)
    for r in rows:blocks[r['case']].append(r)
    gains={k:a[k]['mean_nll']-a['aligned_matched']['mean_nll'] for k in CONTROLS+('amplitude_matched',)};wins={k:sum(sum(r[k]['nll']-r['aligned_matched']['nll'] for r in rr)>0 for rr in blocks.values()) for k in gains}
    relevant={k:sum(r[k+'_target'] for r in rows) for k in MODES};eligible=sum(all(r[k+'_target'] for k in MODES) for r in rows)
    return {'n':len(rows),'blocks':len(blocks),'scores':a,'gains_nats':gains,'block_wins':wins,'designated':relevant,'eligible_n':eligible,'gates':{'relevance':eligible>=.9*len(rows),'gain':all(gains[k]>=.01 for k in CONTROLS),'block_majority':all(wins[k]>len(blocks)/2 for k in CONTROLS),'amplitude_control':gains['amplitude_matched']>=.01 and wins['amplitude_matched']>len(blocks)/2}}

@torch.no_grad()
def run(core,native,api,base,c,raw,pairs,checkpoint,profile,epoch,matched,shuffled):
    cap=len(raw);need(cap%32==0 and cap>=256 and 32*len(pairs)+32<cap//2,'live reservation');x=bytes_tensor(raw);lim=Limits(capacity=cap,page=32,tail=31)
    hs={k:make_trace(TraceBulk,cap,base,c) for k in MODES};ss={k:AlignedSession(core,native,api,epoch+i,profile=profile,backend=hs[k],limits=lim) for i,k in enumerate(MODES)}
    amp=AmplitudeOnly(matched)
    for k,s in ss.items():s.alignment=None if k=='raw_matched' else shuffled if k=='shuffled_trained_matched' else amp if k=='amplitude_matched' else matched;s.alignment_calls=0
    maps=[state_sha(matched),state_sha(shuffled)];before=state_sha(core);ledger=bytearray(raw);rows=[];times={k:[] for k in MODES};closed=False
    def parity():return all(same(ss[MODES[0]],s) for s in ss.values())
    def step(y,case=None,j=None,p=None,d=None,cue=None):
        offset=len(ledger)%len(MODES);order=MODES[offset:]+MODES[:offset];tickets={};logits={}
        for k in order:tickets[k],logits[k]=ss[k].prepare()
        need(parity() and all(torch.equal(logits[MODES[0]],l) for l in logits.values()),'predecision parity')
        if case is not None:
            row={'case':case,'suffix_offset':j,'target_byte':y,'position':len(ledger),'target_page':p,'decoy_page':d,'base':prediction(logits[MODES[0]],y)}
            s=ss[MODES[0]];z=s._latent.clone();row['zero_hop']=prediction(core.read(ReentrySession._continue_latent(s,torch.zeros_like(z))),y);need(torch.equal(z,s._latent),'zero-hop mutated latent')
            for k in order:
                h=hs[k];s=ss[k];view=h.snapshot();oldframe=s.frame;need(view.floor<=p and view.floor<=d,'original evidence evicted');qcue=raw[d:d+24] if k=='aligned_decoy' else cue;_,ct=ms(lambda:h.capture_owned(qcue));h.trace_query=None;h.trace_validation=None;s.last_alignment=None
                (status,t,l),ot=ms(lambda:s.observe(tickets[k],-999,16));times[k].append(ct+ot);tickets[k]=t
                need(s.frame==oldframe and h.snapshot()==view and s.position==len(ledger) and parity(),'scratch boundary')
                q=h.trace_query;need(q is not None,'missing query');e=q['evidence'];row[k+'_status']=status;row[k+'_evidence']=e;row[k+'_nodes']=q['nodes'];row[k+'_alignment']=s.last_alignment
                if e is not None:need(view.floor<=e['start']<e['end']<=view.watermark and sha(bytes(ledger[e['start']:e['end']]))==e['payload_sha256'],'live payload oracle')
                if status=='FOUND':need(l is not None and h.trace_validation is not None and h.trace_validation['valid'] and s.last_alignment is not None,'valid admission');logits[k]=l
                else:need(l is None and s.last_alignment is None,'rejected continuation')
                target=d if k=='aligned_decoy' else p;row[k+'_target']=bool(status=='FOUND' and e and e['start']==target+16 and e['end']==target+32 and e['kind']=='external');row[k]=prediction(logits[k],y)
            for k in ('aligned_matched','shuffled_trained_matched','amplitude_matched'):
                need(all(row[k+s]==row['raw_matched'+s] for s in ('_status','_evidence','_nodes')),'raw evidence parity across matched arms')
            rows.append(row)
        b=torch.tensor([[y]],dtype=torch.long);ledger.append(y)
        for k in order:
            ss[k].commit(tickets[k],b);need(hs[k].read_exact(len(ledger)-1,len(ledger))[0]==bytes([y]),'commit visibility')
        need(parity() and all(h.snapshot()==hs[MODES[0]].snapshot() for h in hs.values()) and all(s.position==len(ledger)==api.spine_tick(s._ns.s) for s in ss.values()),'commit state/clock parity')
    try:
        for s in ss.values():s.admit(0,x)
        need(parity(),'initial parity')
        for i,(p,d) in enumerate(pairs):
            while len(ledger)%32!=1:step(10)
            for y in raw[p:p+24]:step(y)
            cue=bytes(ledger[-24:]);need(cue==raw[p:p+24],'causal cue')
            for j,y in enumerate(raw[p+24:p+32]):step(y,i,j,p,d,cue)
        for s in ss.values():s.seal_action()
        need(state_sha(core)==before and maps==[state_sha(matched),state_sha(shuffled)] and parity(),'frozen weights/state parity')
        a=hs[MODES[0]];audit=a.audit()
        for k,h in hs.items():need(h.audit()==audit and all(torch.equal(getattr(a,f),getattr(h,f)) for f in ('raw','source','membership')) and torch.equal(a.bank(0),h.bank(0)),'final audit parity')
        for k,s in ss.items():
            need(s.events['full_prefill']==1 and s.events['external_events']==1 and s.events['committed_appends']==len(ledger)-cap and s.events['queries']==len(rows) and s.alignment_calls==s.events['observe_admissions'],'scheduler counts');s.close()
        closed=True
        return {'checkpoint':checkpoint,'profile':profile,'capacity':cap,'initial_sha256':sha(raw),'forced_commits':len(ledger)-cap,'forced_stream_sha256':sha(bytes(ledger[cap:])),'model_state_sha256':before,'adapter_states':maps,'summary':summarize(rows),'observe_plus_capture':{k:quant(v) for k,v in times.items()},'alignment_calls':{k:s.alignment_calls for k,s in ss.items()},'events':{k:s.events for k,s in ss.items()},'amplitude':{'calls':len(amp.errors),'max_rms_error':max(amp.errors,default=0.),'scale_min':min(amp.scales,default=0.),'scale_max':max(amp.scales,default=0.)},'rows':rows}
    finally:
        if not closed:
            for s in ss.values():
                try:s.close()
                except Exception:pass

def main():
    w,weight,data,parent,transfer=map(Path,sys.argv[1:]);r={'completed':False,'arms':[]};p=w/'panel.json'
    def save():p.write_text(json.dumps(r,sort_keys=True,indent=2,allow_nan=False)+'\n')
    try:
        torch.set_num_threads(1);torch.set_num_interop_threads(1)
        from elpis_ooda import load_core
        root=Path('/mnt/primesauce');O=root/'Elpis_PyTorch/OODA';N=root/'Elpis_Experiments/TBCC/research/TBCC_R10C2_20261214T144349Z.qU9icz/native.py';T=root/'Elpis_Experiments/TBCC/research/TBCC_R10B_20261214T135923Z.cqYPSR';spec=importlib.util.spec_from_file_location('r9_native',N);native=importlib.util.module_from_spec(spec);sys.modules[spec.name]=native;spec.loader.exec_module(native);api=native.API(T)
        st=torch.load(weight,map_location='cpu',weights_only=True);base={k:v for k,v in st.items() if k!='codebook'};c=st['codebook'];need(c.shape==(87380,32),'codebook')
        raw,pairs,r['split']=fresh_archive(corpus(data),json.loads((transfer/'panel.json').read_text())['split']);prior=json.loads((parent/'panel.json').read_text())
        for i,(name,profile) in enumerate(PROFILES):
            core=load_core(O,name);need(state_sha(core)==CORE_HASHES[i],'core lineage');a=prior['profiles'][i];need((a['checkpoint'],a['profile'])==(name,profile),'adapter profile');maps=[]
            for kind,key in [('matched','adapter_state_sha256'),('shuffled','shuffled_adapter_state_sha256')]:
                f=parent/f'{name}_{profile}_{kind}.pt';need(sha(f.read_bytes())==a[kind+'_checkpoint_sha256'],'adapter file lineage');m=Align();m.load_state_dict(torch.load(f,map_location='cpu',weights_only=True),strict=True);m.eval().requires_grad_(False);need(state_sha(m)==a[key],'adapter state lineage');maps.append(m)
            r['arms'].append(run(core,native,api,base,c,raw,pairs,name,profile,94000+5*i,*maps));save()
        r['completed']=True
    except Exception as e:r.update(blocker=str(e),trace=traceback.format_exc()[-3000:])
    r.update(torch=torch.__version__,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);save()
if __name__=='__main__':main()
