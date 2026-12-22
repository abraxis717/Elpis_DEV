"""Resident query, explicit cue carry and committed-byte timings. No scheduler claims."""
import json,resource,sys,time,traceback,gc
from pathlib import Path
from dataclasses import replace
import torch
from backend import digest
from residual_r10a import (need,sha,trace,stats,ids,split_hash,make_bulk,
    load_core,state_sha,Align,corpus,anchored,scores,req)
from distill_r9l import Student,make_student
from scale_r10e import build,CAP
from staged_r9o import make_staged
from task_r10c import row,us
from shared_r11a import SharedAccess,Intent,ROLES
from resident_r11b import ResidentAccess

ARMS=('bulk_reference','bulk_resident','staged_resident')
N=128
STEPS=256

def statusrow(r,i,p):
    return row(r,i,int(p))

def identity(r):
    e=r.evidence
    return (r.status,r.view,r.nodes,r.pages,r.beam,None if e is None else
           (e.source,e.revision,e.start,e.end,e.kind,e.payload,e.digest,e.code_digest))

@torch.no_grad()
def faults(h,p,archive,z,serial):
    """Actual tensor authority controls after the timed panel."""
    n=0
    def issue():
        nonlocal n
        l=p.open(900000+n,0);n+=1
        need(p.publish(l,archive[0][2][:24]),'fault cue')
        ii=tuple(Intent(k,l,24,24,'native',req(h,z,serial=serial+n*10+j,target=-999,length=16,nodes=40,pages=2)) for j,k in enumerate(ROLES[:2]))
        t=p.issue(ii);need(all(r.status=='FOUND' for r in t.replies),'fault fixture needs evidence')
        return l,ii,t
    controls={}
    l,ii,t=issue()
    controls['wrong_consumer']=not p.admit(t,0,ii[1],t.replies[0])
    controls['forged_reply']=not p.admit(t,0,ii[0],replace(t.replies[0]))
    t.replies[0].result.evidence.code[0,0]+=1
    controls['mutated_tensor']=not p.admit(t,0,ii[0],t.replies[0])
    controls['isolated_other']=p.admit(t,1,ii[1],t.replies[1])
    controls['replay']=not p.admit(t,1,ii[1],t.replies[1])
    need(p.finish(t) and p.close(l),'fault cleanup')
    l,ii,t=issue()
    need(p.close(l),'closed lane')
    controls['closed_scope']=not p.admit(t,0,ii[0],t.replies[0]);need(p.finish(t),'fault finish')
    l,ii,t=issue()
    # Idempotent version bump leaves bytes unchanged: view alone cannot detect it.
    h.raw[0]=h.raw[0]
    controls['raw_version']=not p.admit(t,0,ii[0],t.replies[0])
    need(p.finish(t) and p.close(l),'fault cleanup')
    l,ii,t=issue()
    h.append_committed(torch.tensor([[65]],device=h.raw.device))
    controls['old_view']=not p.admit(t,0,ii[0],t.replies[0])
    new=p.advance_committed(l)
    controls['old_ticket_after_rebase']=not p.admit(t,0,ii[0],t.replies[0])
    need(p.close(new),'fault cleanup')
    h.seal();p.sync()
    l,ii,t=issue()
    h.append_external(torch.tensor([[1]],device=h.raw.device))
    controls['external_revision']=not p.admit(t,0,ii[0],t.replies[0])
    try:p.advance_committed(l)
    except ValueError:controls['external_rebase_rejected']=True
    else:controls['external_rebase_rejected']=False
    need(all(controls.values()),'actual receipt fault rejection')
    return controls

@torch.no_grad()
def arm(mode,base,c,s,raw,pos,archive,old):
    staged=mode=='staged_resident';resident=mode!='bulk_reference'
    h=make_staged(CAP,base,c,s) if staged else make_student(CAP,base,c,s)
    # Both use the same frozen student code authority, never the selected teacher's ABI.
    h.student_enabled=True;before=state_sha(h);t=time.perf_counter_ns()
    v0=h.full_prefill(torch.frombuffer(bytearray(raw),dtype=torch.uint8).long().reshape(1,-1).to(h.raw.device))
    publication=us(t);need(v0.watermark==CAP and v0.tail==0,'full archive')
    cap=lambda cue:h.capture(torch.tensor([list(cue)],dtype=torch.long,device=h.raw.device))
    p=ResidentAccess(h,cap,digest) if resident else SharedAccess(h,cap)
    z=torch.zeros(1,128,device=h.raw.device)
    serial=0;lat={k:[] for k in ('fresh','warm','group','append','byte_read','byte_step','byte_retained','byte_fresh')}
    rows=[];dynamic=[];codes=[];audits=0;retained_count=0;rejected_previous=0;fanout=0
    def run(l,roles=ROLES[:1]):
        nonlocal serial
        ii=[]
        for k in roles:
            serial+=1
            q=req(h,z,serial=serial,target=-999,length=16,nodes=40,pages=2)
            ii.append(Intent(k,l,24,24,'native',q))
        if resident:
            t=p.issue(ii);rr=t.replies
            for j,(i,r) in enumerate(zip(ii,rr)):
                if r.status=='FOUND':need(p.admit(t,j,i,r),'receipt admission')
                else:need(r.result is not None and r.result.evidence is None,'no rejected evidence')
            need(p.finish(t),'receipt finish')
        else:
            rr=p.read_many(ii)
            for i,r in zip(ii,rr):
                need(r.result is not None,'reference read result')
                if r.status=='FOUND':need(h.validate(r.result.view,r.result.evidence),'reference independent admission')
                else:need(r.result.evidence is None,'no rejected evidence')
        need(all(r.result is not None and r.result.serial==i.request.serial and r.basis==24 and r.status==r.result.status and r.result.nodes<=40 and r.result.pages<=2 for i,r in zip(ii,rr)),'read bounds and identity')
        return rr
    def audit(rr):
        nonlocal audits
        for r in rr:
            if r.status=='FOUND':
                need(h.validate(r.result.view,r.result.evidence),'out-of-band original validator')
                audits+=1
    # Disjoint readiness warmup is reported separately from timed hot paths.
    for i in range(16):
        l=p.open(10000+i,0);need(p.publish(l,archive[N+i][2][:24]),'warm cue');run(l);p.close(l)
    print('STAGE',mode,'resident',publication,flush=True)
    for i in range(N):
        t=time.perf_counter_ns();l=p.open(i,0);need(p.publish(l,archive[i][2][:24]),'cue');fresh=run(l);lat['fresh'].append(us(t));audit(fresh)
        if i%2==0:
            t=time.perf_counter_ns();group=run(l,ROLES);lat['group'].append(us(t))
            t=time.perf_counter_ns();warm=run(l);lat['warm'].append(us(t))
        else:
            t=time.perf_counter_ns();warm=run(l);lat['warm'].append(us(t))
            t=time.perf_counter_ns();group=run(l,ROLES);lat['group'].append(us(t))
        audit(group);audit(warm)
        r=fresh[0].result;need(all(identity(q.result)==identity(r) for q in warm+group),'same-view read parity')
        if r.status=='FOUND':
            need(len({q.result.evidence.code.data_ptr() for q in group})==4,'isolated fanout')
            fanout+=1
        rr=statusrow(r,i,pos[i]);rows.append(rr)
        if not staged:
            ref=old['rows']['native_group'][i]
            need(all(rr[k]==ref[k] for k in ('status','slot','payload_sha256','code_sha256','designated','nodes','pages')),'R11A native row lineage')
        codes.append(r.evidence.code[0] if r.evidence is not None else torch.zeros(128))
        p.close(l)
    # Per-byte worst-case explicit query demand. Each cue remains required for
    # eight consecutive generated bytes; no fresh conditioning is requested.
    lane=None
    for j in range(STEPS):
        i=(j//8)%N;cue=archive[i][2][:24];byte=65+j%26
        x=torch.tensor([[byte]],device=h.raw.device);v=h.snapshot();old_lane=lane
        t=time.perf_counter_ns();v2=h.append_committed(x);a=us(t);lat['append'].append(a)
        r0=time.perf_counter_ns();retained=False
        if resident and j%8 and lane is not None:
            c0=p.carriers_retained;lane=p.advance_committed(lane)
            retained=p.carriers_retained>c0
        else:
            p.sync();lane=p.open(20000+j//8,0);need(p.publish(lane,cue),'new explicit cue')
        rr=run(lane);dt=us(r0);total=us(t)
        lat['byte_read'].append(dt);lat['byte_step'].append(total)
        lat['byte_retained' if retained else 'byte_fresh'].append(dt);retained_count+=int(retained)
        need(v2.watermark==v.watermark+1 and v2.revision==v.revision and h.read_exact(v2.watermark-1,v2.watermark)[0]==bytes([byte]),'immediate raw byte visibility')
        # Prior read authority must not be usable even if an observation survives.
        if old_lane is not None:
            need(old_lane not in p.lanes,'old lane still live');rejected_previous+=1
        audit(rr);r=rr[0].result
        dynamic.append(statusrow(r,i,pos[i]))
    if lane is not None:need(p.close(lane),'final lane')
    audit_final=h.audit();v=h.snapshot()
    ledger={k:digest(getattr(h,k)) for k in ('raw','source','tags')}
    need(state_sha(h)==before and state_sha(h.student)=='b7d19a089f23b5f30ed4ab1edf1f982fa66f4fb9c16f6167456e25b1677474ca','fixed model and student')
    need(v.watermark==CAP+STEPS and v.tail==0 and v.floor==STEPS,'byte clock and retirement')
    timed_counts=dict(p.counts);advances=getattr(p,'advances',0)
    controls=faults(h,p,archive,z,serial+1000000) if resident else {}
    def summarize(rs):return {'n':len(rs),'designated':sum(r['designated'] for r in rs),'found':sum(r['status']=='FOUND' for r in rs),'max_nodes':max(r['nodes'] for r in rs),'max_pages':max(r['pages'] for r in rs)}
    report=dict(mode=mode,publication_us=publication,static=summarize(rows),dynamic=summarize(dynamic),
        static_rows=rows,dynamic_rows=dynamic,lat_raw=lat,lat={k:stats(a) for k,a in lat.items() if a},
        final_view=vars(v),ledger=ledger,final_audit=audit_final,pins_state=before,
        independent_validations=audits,controls=controls,fanout=fanout,
        append_phases={str(k):stats(lat['append'][k::32]) for k in (0,23,24,31)},
        old_lane_rejected=rejected_previous,retained_count=retained_count,
        advances=advances,counts=timed_counts)
    del h,p
    return report,torch.stack(codes)

@torch.no_grad()
def execute(core,base,c,adapter,archive,s,docs,old):
    raw,pos,geometry=build(docs,archive,CAP)
    need(geometry['archive_sha256']=='0e2ba02c3159b838d8091b6cc725ee482a6d14b13f1f5a95c4b319473b2a70ad','archive')
    core_hash=state_sha(core);align_hash=state_sha(adapter)
    x=ids(archive[:N]);_,feat,calls,_=trace(core,x,1,True)
    result={};hh,zz,baseline=feat;y=x[:,24:];base_u=scores(baseline,y)
    for mode in ARMS:
        a,codes=arm(mode,base,c,s,raw,pos,archive,old)
        valid=torch.tensor([r['status']=='FOUND' for r in a['static_rows']])
        u=adapter(codes)[:,None,:].expand(-1,8,-1)
        logits=core.read(anchored(core,hh.reshape(-1,128),zz.reshape(-1,128),u.reshape(-1,128))).reshape(N,8,256)
        u=scores(torch.where(valid[:,None,None],logits,baseline),y)
        a['utility']=dict(n=u['n'],nll=u['mean_nll'],gain_nats=base_u['mean_nll']-u['mean_nll'],top1=u['top1'])
        result[mode]=a;gc.collect()
    need(state_sha(core)==core_hash and state_sha(adapter)==align_hash,'core authority')
    return dict(arms=result,geometry=geometry,trace_prepares=calls,core_state_sha256=core_hash,adapter_state_sha256=align_hash,base_nll=base_u['mean_nll'])

def main():
    w,weight,data,align,root,parent,student_path,prior=map(Path,sys.argv[1:]);r={'completed':False};t=time.perf_counter()
    try:
        torch.set_num_threads(1);torch.set_num_interop_threads(1)
        st=torch.load(weight,map_location='cpu',weights_only=True);base={k:v for k,v in st.items() if k!='codebook'};c=st['codebook']
        need(c.shape==(87380,32),'codebook')
        core=load_core(root,'r4a_unified')
        adapter=Align().eval().requires_grad_(False);adapter.load_state_dict(torch.load(align,map_location='cpu',weights_only=True))
        docs=corpus(data);sp=json.loads((parent/'split.json').read_text());ar=[]
        for k,o,p in sp['archive']:
            raw=docs[k][o:o+32];need(len(raw)==32 and sha(raw)==p,'archive document lineage');ar.append((k,o,raw))
        need(len(ar)==512 and split_hash(ar)=='499a78a2210705862a0aa7f356f16fc46e372f97da76dc3eab58414523d9bd47' and split_hash(ar[:128])=='3227a98ee0e69150fc25e6f87300dc8a7b675981056fd34698862ce39a04f980','split lineage')
        s=Student(make_bulk(32,base,c));s.load_state_dict(torch.load(student_path,map_location='cpu',weights_only=True));s.eval().requires_grad_(False)
        need(state_sha(s)=='b7d19a089f23b5f30ed4ab1edf1f982fa66f4fb9c16f6167456e25b1677474ca','student authority')
        r.update(execute(core,base,c,adapter,ar,s,docs,json.loads((prior/'panel.json').read_text())));r['completed']=True
    except BaseException as e:r.update(blocker=str(e),trace=traceback.format_exc()[-3000:])
    r.update(torch=torch.__version__,cuda_initialized=torch.cuda.is_initialized(),peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,total_wall_s=time.perf_counter()-t)
    (w/'panel.json').write_text(json.dumps(r,sort_keys=True,indent=2,allow_nan=False)+'\n')
    return 0 if r['completed'] else 1
if __name__=='__main__':sys.exit(main())
