"""R10E: full-cue fingerprint addressing on the frozen R10D scale fixture.
No alternate runtime, model mutation, scheduler simulation or new learned authority.
"""
import collections, hashlib, json, resource, sys, time, traceback, cProfile, pstats, io
from pathlib import Path
import torch
from residual_r10a import (SEED,need,sha,trace,stats,ids,split_hash,buffer_sha,
    make_bulk,load_core,state_sha,Align,corpus,anchored,scores,req)
from distill_r9l import Student,make_student
from task_r10c import row,us
from fingerprint_r10e import TaskTable,MAX_GROUP,fingerprint,stress
CAP=10*1024*1024

def build(docs,archive,cap):
    ar=ids(archive);order=torch.randperm(len(ar),generator=torch.Generator().manual_seed(SEED));pos=torch.argsort(order)
    small=ar[order].to(torch.uint8).numpy().tobytes();need(cap>=2*len(small) and cap%32==0,'capacity')
    used={r[0] for r in archive};keys=sorted((k for k in docs if k not in used),key=lambda k:sha(f'R10D:filler:{k}'.encode()))
    space=cap-len(small);natural=b'\n'.join(docs[k] for k in keys)[:space]
    filler=natural+hashlib.shake_256(b'ELPIS_HARP_R10D_FILLER_V1').digest(space-len(natural));off=(cap//2)//32*32
    raw=filler[:off]+small+filler[off:];need(len(raw)==cap,'archive length')
    return raw,pos+off//32,{'packed_offset':off,'small_sha256':sha(small),'natural_bytes':len(natural),'filler_bytes':space-len(natural),'archive_sha256':sha(raw)}

@torch.no_grad()
def execute(core,base,c,adapter,archive,student,docs,old=None,cap=CAP,n=128,previous=None):
    raw,pos,geometry=build(docs,archive,cap);print('STAGE archive built',cap,flush=True);x=ids(archive[:n]);before_core=state_sha(core);before_align=state_sha(adapter)
    _,feat,calls,_=trace(core,x,1,True);print('STAGE core trace complete',calls,flush=True)
    t=time.perf_counter_ns();h=make_student(cap,base,c,student);construct=us(t);h.student_enabled=True;before=state_sha(h)
    # Admission boundary includes input materialization, original HARP publication,
    # auxiliary table creation, and disjoint-cue readiness warmup.
    t=time.perf_counter_ns();xt=torch.frombuffer(bytearray(raw),dtype=torch.uint8).long().reshape(1,-1);material=us(t)
    p=time.perf_counter_ns();v=h.full_prefill(xt);prefill=us(p);del xt
    p=time.perf_counter_ns();tab=TaskTable(h);table=us(p);z=torch.zeros(1,128)
    def read(cue,serial):
        q=req(h,z,serial=serial,target=-999,length=16,nodes=40,pages=1);return tab.read(q,cue)
    warm=[];warm_status=collections.Counter();p=time.perf_counter_ns()
    for i in range(16):
        a=time.perf_counter_ns();r=read(archive[n+i%min(16,len(archive)-n)][2][:24],i+1);warm.append(us(a));warm_status[r.status]+=1
    warm_total=us(p);publication=us(t);print('STAGE publication complete',publication,flush=True)
    # Independent host ledger, never used to choose the query result. Exact fixed-page
    # counts (not arbitrary substring counts), including all distractors.
    cues={a[2][:24] for a in archive[:n]};keys={fingerprint(a) for a in cues};groups=collections.Counter();full=collections.Counter()
    for j in range(0,len(raw),32):
        k=fingerprint(raw[j:j+24])
        if k in keys:
            groups[k]+=1;prefix=raw[j:j+24]
            if prefix in cues:full[prefix]+=1
    a0=time.perf_counter_ns();audit=h.audit();buf=buffer_sha(h);audit_before_us=us(a0);print('STAGE initial audit complete',audit_before_us,flush=True);rows={k:[] for k in ('literal_student','literal_student_decoy')};lat={k:[] for k in rows};codes={k:[] for k in rows};faults=0;cross=0;oracle=0;lineage=0;expected_found=0
    from dataclasses import replace
    from backend import digest
    for i in range(n):
        modes=tuple(rows) if i%2==0 else tuple(reversed(rows))
        for mode in modes:
            ix=(i+1)%n if mode.endswith('decoy') else i
            a=time.perf_counter_ns();cue=bytes(x[ix,:24].tolist());r=read(cue,17+2*i+int(mode.endswith('decoy')));lat[mode].append(us(a))
            rr=row(r,i,int(pos[i]));rows[mode].append(rr);e=r.evidence
            expected='BUDGET' if groups[fingerprint(cue)]>MAX_GROUP else ('FOUND' if full[cue]==1 else 'MISS')
            # Deadline not exercised with 1000ms diagnostic budget; assert exact bounded oracle.
            need(r.status==expected,'oracle status '+str((i,mode,expected,r.status)));oracle+=1
            if expected=='FOUND':
                expected_found+=1;need(e is not None and (e.end-1)//32==int(pos[ix]) and e.payload==archive[ix][2][-16:] and e.payload==raw[e.start:e.end] and h.validate(v,e),'raw/provenance/evidence parity');cross+=1;codes[mode].append(e.code[0])
                if old is not None:
                    ref=old['rows'][mode][i];need(ref['status']=='FOUND' and ref['slot']+geometry['packed_offset']//32==rr['slot'] and all(ref[k]==rr[k] for k in ('payload_sha256','code_sha256','designated')),'R10C evidence lineage');lineage+=1
                if i<4:
                    f=e.code.clone();f[0,0]+=1.;need(not h.validate(v,replace(e,code=f,code_digest=digest(f))) and not h.validate(v,replace(e,revision=e.revision+1)),'fault rejection');faults+=2
            else:need(e is None,'unexpected payload');codes[mode].append(torch.zeros(128))
    # Separate instrumented call on an already-tested cue; no latency selection from profile.
    pr=cProfile.Profile();pr.enable();read(archive[0][2][:24],10000);pr.disable();sio=io.StringIO();pstats.Stats(pr,stream=sio).sort_stats('cumulative').print_stats(18)
    a0=time.perf_counter_ns();need(h.snapshot()==v and h.audit()==audit and buffer_sha(h)==buf and state_sha(h)==before,'immutable state');audit_after_us=us(a0);print('STAGE final audit complete',audit_after_us,flush=True)
    need(state_sha(core)==before_core and state_sha(adapter)==before_align,'core/align integrity')
    controls=stress(base,c)
    hh,zz,baseline=feat;y=x[:,24:];utility={'base':scores(baseline,y)};arms={}
    for mode in rows:
        valid=torch.tensor([r['status']=='FOUND' for r in rows[mode]]);a=adapter(torch.stack(codes[mode]))[:,None,:].expand(-1,8,-1)
        logits=core.read(anchored(core,hh.reshape(-1,128),zz.reshape(-1,128),a.reshape(-1,128))).reshape(n,8,256)
        u=scores(torch.where(valid[:,None,None],logits,baseline),y);utility[mode]=u;arms[mode]={'n':n,'designated':sum(r['designated'] for r in rows[mode]),'found':int(valid.sum()),'max_nodes':max(r['nodes'] for r in rows[mode]),'max_pages':max(r['pages'] for r in rows[mode]),'gain_nats':utility['base']['mean_nll']-u['mean_nll'],'nll':u['mean_nll'],'top1':u['top1'],'lat':stats(lat[mode]),'status':dict(collections.Counter(r['status'] for r in rows[mode]))}
    st=arms['literal_student'];dec=arms['literal_student_decoy'];u=utility
    wins={k:sum(a>b for a,b in zip(u[k]['block_nll'],u['literal_student']['block_nll'])) for k in ('base','literal_student_decoy')}
    ref_nll=old['arms']['literal_student']['nll'] if old is not None else st['nll']
    if old is not None:need(abs(u['base']['mean_nll']-old['utility']['base']['mean_nll'])<1e-8,'base utility lineage')
    g={'oracle_exact':oracle==2*n and cross==expected_found,'bounded_work':all(a['max_nodes']<=40 and a['max_pages']<=1 for a in arms.values()),'integrity_controls':controls==12,'r10c_found_lineage':old is not None and lineage==expected_found,'literal_coverage_90pct':st['designated']>=.9*n,'student_utility_base':st['gain_nats']>=.01 and wins['base']>n/2,'student_utility_decoy':dec['nll']-st['nll']>=.01 and wins['literal_student_decoy']>n/2,'student_noninferior':st['nll']<=ref_nll+.003,'complete_publication_under_1s':publication<1e6,'complete_readout_under_1ms':all(a['lat']['max_us']<1000 for a in arms.values())}
    retained=rescued=prior_found=0
    if previous is not None:
        need(previous['geometry']==geometry,'R10D geometry lineage')
        for mode in rows:
            for before_row,after_row in zip(previous['rows'][mode],rows[mode]):
                if before_row['status']=='FOUND':
                    prior_found+=1
                    retained+=int(all(before_row[k]==after_row[k] for k in ('status','slot','payload_sha256','code_sha256','designated')))
                elif before_row['status']=='BUDGET' and after_row['status']=='FOUND':rescued+=1
        need(prior_found==202,'R10D prior found accounting')
    g.update(r10d_found_lineage=previous is not None and retained==prior_found,full_cue_coverage_exact=st['designated']==n and dec['found']==n)
    return dict(retained=retained,rescued=rescued,prior_found=prior_found,gates=g,arms=arms,utility=utility,rows=rows,lat_raw=lat,geometry=geometry,capacity_bytes=cap,publication={'construct_us':construct,'input_us':material,'hierarchy_us':prefill,'table_us':table,'warmup_us':warm_total,'warmup':stats(warm),'warm_status':dict(warm_status),'complete_us':publication,'table_bytes':tab.bytes},audit_before_us=audit_before_us,audit_after_us=audit_after_us,oracle=oracle,cross=cross,lineage=lineage,expected_found=expected_found,controls=controls,faults=faults,wins=wins,groups={'unique_exact':sum(full[k]==1 for k in cues),'overflow':sum(groups[fingerprint(k)]>MAX_GROUP for k in cues),'max_group':max(groups.values()),'max_full':max(full.values())},trace_prepares=calls,core_state_sha256=before_core,adapter_state_sha256=before_align,student_state_sha256=state_sha(h.student),profile=sio.getvalue(),scope='full-cue fingerprint static transfer; R10C evidence lineage; no mutable or scheduler qualification')

def main():
    w,weight,data,align,root,parent,student_path,prior,previous=map(Path,sys.argv[1:]);r={'completed':False};t=time.perf_counter()
    try:
        torch.set_num_threads(1);torch.set_num_interop_threads(1);st=torch.load(weight,map_location='cpu',weights_only=True);base={k:v for k,v in st.items() if k!='codebook'};c=st['codebook'];need(c.shape==(87380,32),'codebook')
        core=load_core(root,'r4a_unified');adapter=Align().eval().requires_grad_(False);adapter.load_state_dict(torch.load(align,map_location='cpu',weights_only=True));docs=corpus(data);sp=json.loads((parent/'split.json').read_text());ar=[]
        for k,o,p in sp['archive']:
            raw=docs[k][o:o+32];need(len(raw)==32 and sha(raw)==p,'archive document lineage');ar.append((k,o,raw))
        need(len(ar)==512 and split_hash(ar)=='499a78a2210705862a0aa7f356f16fc46e372f97da76dc3eab58414523d9bd47' and split_hash(ar[:128])=='3227a98ee0e69150fc25e6f87300dc8a7b675981056fd34698862ce39a04f980','split lineage')
        s=Student(make_bulk(32,base,c));s.load_state_dict(torch.load(student_path,map_location='cpu',weights_only=True));s.eval().requires_grad_(False);need(state_sha(s)=='b7d19a089f23b5f30ed4ab1edf1f982fa66f4fb9c16f6167456e25b1677474ca','student authority')
        r.update(execute(core,base,c,adapter,ar,s,docs,json.loads((prior/'panel.json').read_text()),previous=json.loads((previous/'panel.json').read_text())));need(r['geometry']['small_sha256']=='1d29bf41bd756b1ce216ff0ea1bb57531c27635e1a8933753eade78313bc95d5','parent archive parity');r['completed']=True
    except BaseException as e:r.update(blocker=str(e),trace=traceback.format_exc()[-3000:])
    r.update(torch=torch.__version__,cuda_initialized=torch.cuda.is_initialized(),peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,total_wall_s=time.perf_counter()-t);(w/'panel.json').write_text(json.dumps(r,sort_keys=True,indent=2,allow_nan=False)+'\n');return 0 if r['completed'] else 1
if __name__=='__main__':sys.exit(main())
