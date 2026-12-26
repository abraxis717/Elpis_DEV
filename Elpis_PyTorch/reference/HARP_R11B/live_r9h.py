"""R9H: single-owner scale transfer with bounded real ingress admission.
No clock rebasing, state seeding, prepopulated backend substitution, or raw replay.
"""
import collections, hashlib, importlib.util, json, resource, sys, time, traceback
from pathlib import Path
import torch
from live_r9g import AlignedSession, anchored, prediction, fresh_archive, CORE_HASHES, Align
from trace_r9ar1 import TraceBulk, make_trace, sha, ms
from reentry import ReentrySession, Limits
from panel_backend import need, quant, req
from elpis_ooda.checkpoint import state_sha
from train_r6c import corpus

CAP=10*1024*1024
PREFLIGHT=65536
# Conservative admission estimate; outer launcher imposes an independent timeout.
PROJECTION_LIMIT_S=600.
CHECKPOINT='r4a_unified'; PROFILE='one'

def tensor(raw):return torch.frombuffer(bytearray(raw),dtype=torch.uint8).long().reshape(1,-1)

def scaled_archive(docs,small,pairs,split,capacity=CAP):
    need(capacity%32==0 and len(small)%32==0 and capacity>=len(small)*2,'scale geometry')
    # Preserve the already authenticated R9G target/decoy geometry. This is a scale
    # transfer, not a new held-out utility set. No ranking-dependent selection.
    used={str(r[0]) for r in split['rows']};need(len(used)==len(split['rows']),'unique source IDs')
    keys=sorted((k for k in docs if k not in used),key=lambda k:sha(f'R9H:filler:{k}'.encode()))
    offset=(capacity//2)//32*32;space=capacity-len(small);need(offset+len(small)<=capacity,'packed region')
    natural=b'\n'.join(docs[k] for k in keys)[:space]
    filler=natural+hashlib.shake_256(b'ELPIS_HARP_R9H_FIXED_FILLER_V1').digest(space-len(natural))
    raw=filler[:offset]+small+filler[offset:];need(len(raw)==capacity,'full archive size')
    pairs=[(offset+p,offset+d) for p,d in pairs]
    # No duplicate scrubbing or filtering: ambiguity is reported and counted.
    counts=[raw.count(raw[p:p+24]) for p,d in pairs];dc=[raw.count(raw[d:d+24]) for p,d in pairs]
    need(all(n>=1 for n in counts+dc),'missing designated cue')
    return raw,pairs,dict(capacity_bytes=capacity,archive_sha256=sha(raw),packed_offset=offset,packed_bytes=len(small),natural_distractor_bytes=len(natural),deterministic_filler_bytes=space-len(natural),target_prefix_unique=sum(n==1 for n in counts),decoy_prefix_unique=sum(n==1 for n in dc),blocks=len(pairs),prior_split_sha256=split['fresh_sha256'],target_prefix_counts=counts,decoy_prefix_counts=dc,scope='R9G reused controlled documents, relocated into full archive; other SciFact documents and deterministic filler; no fresh generalization claim')

def components(core,h,z,c):
    # The same two bounded APRA calls and same FP32 expression as R9G.
    from types import SimpleNamespace
    v=SimpleNamespace(core=core,_h=h,_latent=z)
    ordinary=ReentrySession._continue_latent(v,c)
    zero=ReentrySession._continue_latent(v,torch.zeros_like(c))
    d=ordinary-zero
    rms=lambda x:x.square().mean(-1,keepdim=True).clamp_min(1e-20).sqrt()
    result=z+d*(.125/(rms(d)/rms(z))).clamp(max=1.)
    need(bool(torch.isfinite(result).all()),'anchored finite')
    return ordinary,zero,result

class ScaleSession(AlignedSession):
    def _continue_latent(self,c):
        q=self.backend.trace_query;need(q is not None and q['evidence'] is not None,'missing evidence lineage')
        need(sha(c.contiguous().numpy().tobytes())==q['evidence']['code_sha256'],'raw scratch digest')
        self.alignment_calls+=1;v=self.alignment(c)
        need(v.shape==(1,128) and v.dtype==torch.float32 and bool(torch.isfinite(v).all()) and float(v.abs().max())<=1.,'aligned bounds')
        self.last_alignment={'raw_sha256':sha(c.contiguous().numpy().tobytes()),'aligned_sha256':sha(v.contiguous().numpy().tobytes()),'rms':float(v.square().mean().sqrt())}
        need(self.anchored and self._start()['hops']+2<=self.limits.hops,'anchored hop reservation');self._record_hops(1);self.anchor_calls+=1
        ordinary,zero,result=components(self.core,self._h,self._latent,v)
        self.counterfactual=(ordinary,zero)
        return result

def session(core,native,api,base,c,cap,epoch,alignment):
    h=make_trace(TraceBulk,cap,base,c);s=ScaleSession(core,native,api,epoch,profile=PROFILE,backend=h,limits=Limits(capacity=cap,page=32,tail=31))
    s.alignment=alignment;s.anchored=True;s.anchor_calls=0;s.alignment_calls=0;s.counterfactual=None
    return h,s

def schedule(raw,pairs):
    pos=len(raw)
    for i,(p,d) in enumerate(pairs):
        while pos%32!=1:yield 10,None;pos+=1
        for y in raw[p:p+24]:yield y,None;pos+=1
        for j,y in enumerate(raw[p+24:p+32]):yield y,(i,j,p,d);pos+=1

def metrics(rows):
    modes=('base','zero_hop','aligned_matched','anchored_matched')
    need(rows,'empty score panel');scores={k:{'mean_nll':sum(r[k]['nll'] for r in rows)/len(rows),'top1':sum(r[k]['top1'] for r in rows)} for k in modes}
    blocks=collections.defaultdict(list)
    for r in rows:blocks[r['case']].append(r)
    gains={k:scores[k]['mean_nll']-scores['anchored_matched']['mean_nll'] for k in modes[:-1]};wins={k:sum(sum(r[k]['nll']-r['anchored_matched']['nll'] for r in rr)>0 for rr in blocks.values()) for k in gains}
    designated=sum(r['designated'] for r in rows)
    gates={'relevance':designated>=.9*len(rows),'baseline_gain':gains['base']>=.01 and wins['base']>len(blocks)/2,'zero_gain':gains['zero_hop']>=.01 and wins['zero_hop']>len(blocks)/2,'anchor_increment':gains['aligned_matched']>0 and wins['aligned_matched']>len(blocks)/2}
    return dict(n=len(rows),blocks=len(blocks),designated=designated,scores=scores,gains_nats=gains,block_wins=wins,gates=gates)

@torch.no_grad()
def preflight(core,native,api,base,c,raw,alignment,epoch=96000):
    cap=len(raw);h,s=session(core,native,api,base,c,cap,epoch,alignment)
    try:
        x=tensor(raw);_,us=ms(lambda:s.admit(0,x));need(s.position==cap==h.snapshot().watermark==api.spine_tick(s._ns.s),'preflight clocks');need(s.events['full_prefill']==1 and s.events['external_events']==1,'single ingress')
        hs=s.times['prefill'][0]/1000.;elapsed=us/1e6
        return dict(bytes=cap,full_admit_s=elapsed,harp_prefill_s=hs,projection_s=elapsed*CAP/cap,conservative_projection_s=2*elapsed*CAP/cap,projection_limit_s=PROJECTION_LIMIT_S,full_live_admitted=2*elapsed*CAP/cap<=PROJECTION_LIMIT_S,clock=cap)
    finally:s.close()

@torch.no_grad()
def live(core,native,api,base,c,raw,pairs,alignment,epoch=96001):
    cap=len(raw);h,s=session(core,native,api,base,c,cap,epoch,alignment);ledger=bytearray(raw);rows=[];obs=[];query=[];validate=[];commit=[];closed=False;before=state_sha(core);maps=state_sha(alignment)
    try:
        x=tensor(raw);_,us=ms(lambda:s.admit(0,x));admit_s=us/1e6;del x
        need(s.position==cap==h.snapshot().watermark==api.spine_tick(s._ns.s),'initial clock parity');need(h.snapshot().floor==0,'initial floor');initial=h.audit();need(initial['live_pages']==cap//32,'full initial live pages')
        for y,case in schedule(raw,pairs):
            ticket,l=s.prepare();z=s._latent.clone()
            if case is not None:
                i,j,p,d=case;v=h.snapshot();frame=s.frame;state=s._s.cells[0].clone();need(v.floor<=p and p+32<=v.watermark,'target lifetime');need(bytes(ledger[-(24+j):])==raw[p:p+24+j],'causal history');cue=bytes(ledger[-(24+j):-j] if j else ledger[-24:]);need(cue==raw[p:p+24],'cue lineage')
                _,ct=ms(lambda:h.capture_owned(cue));h.trace_query=None;h.trace_validation=None;s.counterfactual=None;s.last_alignment=None
                (status,ticket,new),ot=ms(lambda:s.observe(ticket,-999,16));obs.append(ct+ot);q=h.trace_query;need(q is not None,'missing query trace');query.append(q['query_us']);e=q['evidence']
                need(s.frame==frame and h.snapshot()==v and torch.equal(state,s._s.cells[0]) and s.position==len(ledger),'scratch boundary')
                if e is not None:need(v.floor<=e['start']<e['end']<=v.watermark and sha(bytes(ledger[e['start']:e['end']]))==e['payload_sha256'],'live payload oracle')
                if status=='FOUND':
                    need(new is not None and h.trace_validation and h.trace_validation['valid'] and s.counterfactual is not None,'valid admission');validate.append(h.trace_validation['us']);ordinary,zero=s.counterfactual;ordinary_l=core.read(ordinary);zero_l=core.read(zero);anchored_l=new
                else:
                    need(new is None and s.counterfactual is None,'rejected continuation');ordinary_l=zero_l=anchored_l=l
                rows.append(dict(case=i,suffix_offset=j,target_byte=y,target_page=p,status=status,evidence=e,nodes=q['nodes'],designated=bool(status=='FOUND' and e and e['start']==p+16 and e['end']==p+32 and e['kind']=='external'),base=prediction(l,y),zero_hop=prediction(zero_l,y),aligned_matched=prediction(ordinary_l,y),anchored_matched=prediction(anchored_l,y)))
            _,cu=ms(lambda:s.commit(ticket,torch.tensor([[y]],dtype=torch.long)));commit.append(cu);ledger.append(y)
            need(s.position==len(ledger)==api.spine_tick(s._ns.s)==h.snapshot().watermark and h.read_exact(len(ledger)-1,len(ledger))[0]==bytes([y]),'commit clock/visibility')
        s.seal_action();final=h.audit();need(final['live_pages']==cap//32 and h.snapshot().tail==0,'final audit');need(before==state_sha(core) and maps==state_sha(alignment),'frozen weights');need(s.events['full_prefill']==1 and s.events['external_events']==1 and s.events['queries']==len(rows) and s.events['committed_appends']==len(ledger)-cap and s.anchor_calls==s.alignment_calls==s.events['observe_admissions'] and s.events['apra_hops']==len(ledger)-cap+2*s.anchor_calls and s.max_hops<=3,'hop/admission accounting')
        s.close();closed=True
        return dict(scope='one actual full-capacity scheduler owner; same prepared latent counterfactual readouts from the two charged APRA calls; no full decoy-control replay',checkpoint=CHECKPOINT,profile=PROFILE,capacity_bytes=cap,admit_s=admit_s,harp_prefill_s=s.times['prefill'][0]/1000.,tensor_bytes=h.tensor_bytes(),initial_audit=initial,final_audit=final,final_view=vars(h.snapshot()),forced_commits=len(ledger)-cap,forced_stream_sha256=sha(bytes(ledger[cap:])),model_state_sha256=before,adapter_state_sha256=maps,summary=metrics(rows),events=s.events,max_hops=s.max_hops,anchor_calls=s.anchor_calls,observe_plus_capture=quant(obs),query=quant(query),validate=quant(validate) if validate else None,commit=quant(commit),rows=rows)
    finally:
        if not closed:
            try:s.close()
            except Exception:pass

@torch.no_grad()
def harp_only(base,c,raw,pairs):
    cap=len(raw);h=make_trace(TraceBulk,cap,base,c);x=tensor(raw);_,us=ms(lambda:h.full_prefill(x));del x;initial=h.audit();need(initial['live_pages']==cap//32,'full live pages');ledger=bytearray(raw);rows=[];ql=[];vl=[];ap=[];z=torch.zeros((1,128));serial=0
    for y,case in schedule(raw,pairs):
        if case is not None:
            i,j,p,d=case;need(bytes(ledger[-(24+j):])==raw[p:p+24+j],'causal history');h.capture_owned(raw[p:p+24]);serial+=1;v=h.snapshot();r,t=ms(lambda:h.query(req(h,z,serial=serial,target=-999,length=16)));ql.append(t);e=r.evidence;valid=False
            if e is not None:
                valid,t=ms(lambda:h.validate(v,e));vl.append(t);need(valid and e.payload==bytes(ledger[e.start:e.end]),'independent payload/validation')
            need(h.snapshot()==v and r.nodes<=40,'query bounds');rows.append(dict(case=i,suffix_offset=j,status=r.status,nodes=r.nodes,designated=bool(valid and r.status=='FOUND' and e.start==p+16 and e.end==p+32 and e.kind=='external')))
        v,t=ms(lambda:h.append_committed(torch.tensor([[y]],dtype=torch.long)));ap.append(t);ledger.append(y);need(v.watermark==len(ledger) and h.read_exact(len(ledger)-1,len(ledger))[0]==bytes([y]),'append visibility')
    h.seal();final=h.audit();need(final['live_pages']==cap//32,'final live pages');return dict(scope='HARP-only full context; zero request latent is a fixture, no OODA state or native clock',capacity_bytes=cap,prefill_s=us/1e6,tensor_bytes=h.tensor_bytes(),initial_audit=initial,final_audit=final,forced_commits=len(ledger)-cap,forced_stream_sha256=sha(bytes(ledger[cap:])),n=len(rows),designated=sum(r['designated'] for r in rows),max_nodes=max(r['nodes'] for r in rows),query=quant(ql),validate=quant(vl) if vl else None,append=quant(ap),rows=rows)

def main():
    w,weight,data,parent,transfer,amplitude,anchor=map(Path,sys.argv[1:]);r={'completed':False};p=w/'panel.json'
    def save():p.write_text(json.dumps(r,sort_keys=True,indent=2,allow_nan=False)+'\n')
    try:
        torch.set_num_threads(1);torch.set_num_interop_threads(1)
        from elpis_ooda import load_core
        root=Path('/mnt/primesauce');O=root/'Elpis_PyTorch/OODA';N=root/'Elpis_Experiments/TBCC/research/TBCC_R10C2_20261214T144349Z.qU9icz/native.py';T=root/'Elpis_Experiments/TBCC/research/TBCC_R10B_20261214T135923Z.cqYPSR';spec=importlib.util.spec_from_file_location('r9_native',N);native=importlib.util.module_from_spec(spec);sys.modules[spec.name]=native;spec.loader.exec_module(native);api=native.API(T)
        st=torch.load(weight,map_location='cpu',weights_only=True);base={k:v for k,v in st.items() if k!='codebook'};c=st['codebook'];need(c.shape==(87380,32),'codebook')
        docs=corpus(data);small,pairs,split=fresh_archive(docs,json.loads((transfer/'panel.json').read_text())['split'],json.loads((amplitude/'panel.json').read_text())['split']);historical=json.loads((anchor/'panel.json').read_text());need(json.loads(json.dumps(split))==historical['split'] and split['fresh_sha256']=='6b7044ea714053f35bd61c2f15322d5ff4052f7c2f05ea8685547415d1cd70e7','R9G split lineage');raw,pairs,r['archive']=scaled_archive(docs,small,pairs,split);need(len(pairs)==64 and len(raw)==CAP,'full scale geometry');save()
        core=load_core(O,CHECKPOINT);need(state_sha(core)==CORE_HASHES[1],'core lineage');prior=json.loads((parent/'panel.json').read_text());a=prior['profiles'][1];need((a['checkpoint'],a['profile'])==(CHECKPOINT,PROFILE),'adapter profile');f=parent/f'{CHECKPOINT}_{PROFILE}_matched.pt';need(sha(f.read_bytes())==a['matched_checkpoint_sha256'],'adapter lineage');m=Align();m.load_state_dict(torch.load(f,map_location='cpu',weights_only=True),strict=True);m.eval().requires_grad_(False);need(state_sha(m)==a['adapter_state_sha256'],'adapter state lineage')
        r['preflight']=preflight(core,native,api,base,c,raw[:PREFLIGHT],m);save()
        if r['preflight']['full_live_admitted']:
            r['mode']='full_live';save();r['live']=live(core,native,api,base,c,raw,pairs,m)
        else:
            r['mode']='harp_only';save();r['harp_only']=harp_only(base,c,raw,pairs)
        r['completed']=True
    except Exception as e:r.update(blocker=str(e),trace=traceback.format_exc()[-3000:])
    r.update(torch=torch.__version__,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);save()
if __name__=='__main__':main()
