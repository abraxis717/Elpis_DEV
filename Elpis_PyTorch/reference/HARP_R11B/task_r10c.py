"""Static-view model-owned ordered N-gram auxiliary path. Not semantic routing or production ABI."""
import json,resource,sys,time,traceback
from dataclasses import replace
from pathlib import Path
import torch
from residual_r10a import (SEED,need,sha,digest,trace,stats,ids,split_hash,buffer_sha,
    make_bulk,load_core,state_sha,Align,corpus,anchored,scores,req)
from distill_r9l import Student,make_student
from reentry import Evidence,Result

MAX_GROUP=4

def us(t):return (time.perf_counter_ns()-t)/1000

class TaskTable:
    """Owner-serialized, static full pages only. Table is owned by h's buffers.
    Index 8-gram at positions 16..23; exact verification uses all 24 bytes.
    No unbounded collision search; no read on incomplete/ambiguous cue.
    """
    @torch.no_grad()
    def __init__(self,h):
        self.h=h;self.v=h.snapshot();need(self.v.floor==0 and self.v.watermark==h.capacity and self.v.tail==0,'static full archive')
        p=h.raw.reshape(-1,32)[:,:24].contiguous();k=p[:,16:24].contiguous().view(torch.int64).reshape(-1)
        order=torch.argsort(k,stable=True)
        for name,t in [('task_key',k[order].contiguous()),('task_prefix',p[order].contiguous()),('task_slot',order.contiguous())]:h.register_buffer(name,t,persistent=False)
        self.names=('task_key','task_prefix','task_slot','raw','source','tags')
        self.guard=tuple((name,h._buffers[name],h._buffers[name]._version) for name in self.names)
        self.n=len(order);self.bytes=sum(h._buffers[k].numel()*h._buffers[k].element_size() for k in self.names[:3]);self.max_group=MAX_GROUP
    def live(self):
        h=self.h;h._live()
        return h.v==self.v and all(h._buffers.get(k) is t and t._version==v for k,t,v in self.guard)
    @torch.no_grad()
    def read(self,q,cue):
        h=self.h;t=time.perf_counter_ns();n=pages=0
        def result(status,e=None):return Result(status,q.serial,h.v,n,pages,1 if pages else 0,e)
        if not self.live() or q.view!=self.v or q.byte_position!=self.v.watermark:return result('REVOKED')
        if type(cue) is not bytes or len(cue)!=24:return result('MISS')
        # Reserve worst-case search and collision verification work before executing.
        bound=self.n.bit_length()+2*MAX_GROUP+1
        if q.remaining_nodes<bound or q.remaining_pages<1 or q.remaining_bytes<16 or q.remaining_injection<512 or q.length!=16 or q.remaining_ms<=0:return result('BUDGET')
        key=int.from_bytes(cue[16:24],sys.byteorder,signed=True)
        j=int(torch.searchsorted(h.task_key,key));n=self.n.bit_length()
        hi=min(j+MAX_GROUP+1,self.n);ks=h.task_key[j:hi];n+=len(ks)
        count=int((ks==key).sum())
        if count==0:return result('MISS')
        if count>MAX_GROUP:return result('BUDGET') # no scanning oversized group
        # All full prefix comparisons counted, metadata not additional raw page reads.
        u=torch.frombuffer(bytearray(cue),dtype=torch.uint8);match=(h.task_prefix[j:j+count]==u).all(1);n+=count
        if int(match.sum())!=1:return result('MISS') # ambiguous or absent, never arbitrary choice
        slot=int(h.task_slot[j+int(match.to(torch.int64).argmax())]);a=slot*32;end=a+32;pages=1
        pair=h.read_exact(a,end)
        if pair is None:return result('EVICTED')
        data,origin=pair;sid=int(origin[-1])
        if data[:24]!=cue or sid<=0 or not bool((origin==sid).all()):return result('REVOKED')
        payload=data[-16:];code=h.encode_evidence(torch.tensor([list(payload)],dtype=torch.long)).float().cpu().contiguous()
        e=Evidence(h._source(sid),q.view.revision,end-16,end,'external',payload,sha(payload),code,digest(code))
        # Independent actual HARP validator, under this owner's frozen evidence authority.
        if not h.validate(q.view,e) or not self.live():return result('REVOKED')
        return result('BUDGET') if us(t)>=q.remaining_ms*1000 else result('FOUND',e)

def row(r,i,pos):
    e=r.evidence
    return {'case':i,'status':r.status,'slot':-1 if e is None else (e.end-1)//32,'nodes':r.nodes,'pages':r.pages,'designated':e is not None and (e.end-1)//32==pos,'payload_sha256':None if e is None else e.digest,'code_sha256':None if e is None else e.code_digest}

@torch.no_grad()
def execute(core,base,centers,adapter,archive,student,n):
    x=ids(archive[:n]);ar=ids(archive);order=torch.randperm(len(ar),generator=torch.Generator().manual_seed(SEED));pos=torch.argsort(order)[:n];raw=ar[order].contiguous()
    before_core=state_sha(core);before_align=state_sha(adapter);_,feat,calls,_=trace(core,x,1,True)
    h=make_bulk(raw.numel(),base,centers);s=make_student(raw.numel(),base,centers,student);owners={'teacher':h,'student':s};s.student_enabled=True
    state={k:state_sha(o) for k,o in owners.items()};pub={};views={};tables={}
    for k,o in owners.items():
        t=time.perf_counter_ns();views[k]=o.full_prefill(raw.reshape(1,-1));p=us(t);tables[k]=TaskTable(o);pub[k]={'hierarchy_us':p,'complete_with_table_us':us(t),'table_bytes':tables[k].bytes}
    audit={k:o.audit() for k,o in owners.items()};buf={k:buffer_sha(o) for k,o in owners.items()}
    modes=('hierarchy_teacher','literal_teacher','literal_student','literal_student_decoy');rows={k:[] for k in modes};lat={k:[] for k in modes};codes={k:[] for k in modes};faults=0;cross=0;authority_rejections=0;authority_checks=0
    z=torch.zeros(1,128)
    for i in range(n):
        for m in modes[i%4:]+modes[:i%4]:
            owner=s if m.startswith('literal_student') else h;idx=(i+1)%n if m.endswith('decoy') else i
            t=time.perf_counter_ns();q=req(owner,z,serial=i+1,target=-999,length=16,nodes=40,pages=1)
            cue=bytes(x[idx,:24].tolist())
            if m=='hierarchy_teacher':
                c=owner.capture(x[idx:idx+1,:24]);r=owner.query_carrier(q,c,'cue',beam_width=1);need(r.evidence is None or owner.validate(q.view,r.evidence),'reference validation')
            else:r=tables['student' if owner is s else 'teacher'].read(q,cue)
            lat[m].append(us(t));rr=row(r,i,int(pos[i]));rows[m].append(rr);e=r.evidence
            if e is not None:
                need(e.payload==bytes(raw[rr['slot'],-16:].tolist()) and owner.validate(q.view,e),'independent raw ledger/validation');codes[m].append(e.code[0]);cross+=1
                if m in ('literal_teacher','literal_student'):
                    authority_checks+=1;other=s if owner is h else h
                    authority_rejections+=int(not other.validate(other.snapshot(),e))
                if i<4 and m.startswith('literal'):
                    forged=e.code.clone();forged[0,0]+=1.;need(not owner.validate(q.view,replace(e,code=forged,code_digest=digest(forged))) and not owner.validate(q.view,replace(e,revision=e.revision+1)),'fault rejection');faults+=2
            else:codes[m].append(torch.zeros(128))
    for k,o in owners.items():need(o.snapshot()==views[k] and o.audit()==audit[k] and buffer_sha(o)==buf[k] and state_sha(o)==state[k],'immutable archive/model')
    need(state_sha(core)==before_core and state_sha(adapter)==before_align,'core/align integrity')
    hh,zz,baseline=feat;y=x[:,24:];utility={'base':scores(baseline,y)};arms={}
    for m in modes:
        valid=torch.tensor([r['status']=='FOUND' for r in rows[m]]);a=adapter(torch.stack(codes[m]))[:,None,:].expand(-1,8,-1)
        logits=core.read(anchored(core,hh.reshape(-1,128),zz.reshape(-1,128),a.reshape(-1,128))).reshape(n,8,256)
        u=scores(torch.where(valid[:,None,None],logits,baseline),y);utility[m]=u
        arms[m]={'n':n,'designated':sum(r['designated'] for r in rows[m]),'found':int(valid.sum()),'max_nodes':max(r['nodes'] for r in rows[m]),'max_pages':max(r['pages'] for r in rows[m]),'gain_nats':utility['base']['mean_nll']-u['mean_nll'],'nll':u['mean_nll'],'top1':u['top1'],'lat':stats(lat[m])}
    fields=('status','slot','pages','payload_sha256','code_sha256','case','designated');parity=sum(all(a[k]==b[k] for k in fields) for a,b in zip(rows['hierarchy_teacher'],rows['literal_teacher']))
    # Explicit bounded negative controls on a separate owner with duplicate/overflow groups.
    controls=stress(base,centers)
    st=arms['literal_student'];ref=arms['hierarchy_teacher'];lt=arms['literal_teacher'];dec=arms['literal_student_decoy'];u=utility
    wins={k:sum(a>b for a,b in zip(u[k]['block_nll'],u['literal_student']['block_nll'])) for k in ('base','literal_student_decoy','hierarchy_teacher')}
    g={'teacher_identity':parity==n,'bounded_controls':controls==10 and faults>=min(4,n)*6,'bounded_work':all(a['max_nodes']<=40 and a['max_pages']<=1 for a in arms.values()),'authority_separation':authority_checks==2*n and authority_rejections==authority_checks,'student_recall':st['designated']>=.9*ref['designated'] and ref['designated']>=.9*n,'student_utility_base':st['gain_nats']>=.01 and wins['base']>n/2,'student_utility_decoy':dec['nll']-st['nll']>=.01 and wins['literal_student_decoy']>n/2,'student_noninferior':st['nll']<=ref['nll']+.003,'teacher_readout_under_1ms':lt['lat']['max_us']<1000,'student_readout_under_1ms':st['lat']['max_us']<1000 and dec['lat']['max_us']<1000,'student_median_gain':st['lat']['p50_us']<=.9*ref['lat']['p50_us']}
    return {'gates':g,'arms':arms,'utility':utility,'rows':rows,'lat_raw':lat,'capacity_bytes':raw.numel(),'archive_sha256':sha(raw.to(torch.uint8).numpy().tobytes()),'publication':pub,'parity':parity,'faults':faults,'stress':controls,'independent_revalidations':cross,'authority_checks':authority_checks,'authority_rejections':authority_rejections,'trace_prepares':calls,'teacher_state_sha256':state['teacher'],'core_state_sha256':before_core,'adapter_state_sha256':before_align,'student_state_sha256':state_sha(s.student),'wins':wins,'scope':'static full archive, explicit complete literal cue, auxiliary path; no integrated fallback, dynamic updates, native OODA scheduler, residual writer or actual concurrency'}

@torch.no_grad()
def stress(base,centers):
    # One duplicate full cue, five different cues sharing an 8-gram, one unique page.
    a=b'A'*24+b'x'*8;b=[bytes([i])*16+b'Z'*8+b'y'*8 for i in range(1,6)];c=b'Q'*24+b'w'*8
    raw=a+a+b''.join(b)+c;h=make_bulk(len(raw),base,centers);v=h.full_prefill(torch.tensor([list(raw)],dtype=torch.long));tab=TaskTable(h);q=req(h,torch.zeros(1,128),target=-999,length=16,nodes=40,pages=1)
    need(tab.read(q,a[:24]).status=='MISS','duplicate');need(tab.read(q,b[0][:24]).status=='BUDGET','overflow');need(tab.read(q,b'N'*24).status=='MISS','absent');need(tab.read(q,c[:23]).status=='MISS','partial');need(tab.read(replace(q,remaining_nodes=0),c[:24]).status=='BUDGET','node budget');need(tab.read(replace(q,remaining_pages=0),c[:24]).status=='BUDGET','page budget');need(tab.read(replace(q,view=replace(v,revision=v.revision+1)),c[:24]).status=='REVOKED','stale view');need(tab.read(q,c[:24]).status=='FOUND','unique')
    h.task_prefix[0,0]^=1;need(tab.read(q,c[:24]).status=='REVOKED','table mutation')
    # Use another real owner to confirm archive mutation invalidates the static table.
    h2=make_bulk(len(raw),base,centers);h2.full_prefill(torch.tensor([list(raw)],dtype=torch.long));tab2=TaskTable(h2);h2.append_committed(torch.tensor([[65]],dtype=torch.long));q2=req(h2,torch.zeros(1,128),target=-999,length=16,nodes=40,pages=1);need(tab2.read(q2,c[:24]).status=='REVOKED','archive append invalidation')
    return 10

def main():
    w,weight,data,align,root,parent,student_path=map(Path,sys.argv[1:]);r={'completed':False};t=time.perf_counter()
    try:
        torch.set_num_threads(1);torch.set_num_interop_threads(1);st=torch.load(weight,map_location='cpu',weights_only=True);base={k:v for k,v in st.items() if k!='codebook'};c=st['codebook'];need(c.shape==(87380,32),'codebook')
        core=load_core(root,'r4a_unified');adapter=Align().eval().requires_grad_(False);adapter.load_state_dict(torch.load(align,map_location='cpu',weights_only=True));docs=corpus(data);sp=json.loads((parent/'split.json').read_text());ar=[]
        for k,o,p in sp['archive']:
            raw=docs[k][o:o+32];need(len(raw)==32 and sha(raw)==p,'archive document lineage');ar.append((k,o,raw))
        need(len(ar)==512 and split_hash(ar)=='499a78a2210705862a0aa7f356f16fc46e372f97da76dc3eab58414523d9bd47' and split_hash(ar[:128])=='3227a98ee0e69150fc25e6f87300dc8a7b675981056fd34698862ce39a04f980','split lineage')
        s=Student(make_bulk(32,base,c));s.load_state_dict(torch.load(student_path,map_location='cpu',weights_only=True));s.eval().requires_grad_(False);need(state_sha(s)=='b7d19a089f23b5f30ed4ab1edf1f982fa66f4fb9c16f6167456e25b1677474ca','student authority')
        r.update(execute(core,base,c,adapter,ar,s,128));need(r['archive_sha256']=='1d29bf41bd756b1ce216ff0ea1bb57531c27635e1a8933753eade78313bc95d5','parent archive parity');r['completed']=True
    except BaseException as e:r.update(blocker=str(e),trace=traceback.format_exc()[-3000:])
    r.update(torch=torch.__version__,cuda_initialized=torch.cuda.is_initialized(),peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,total_wall_s=time.perf_counter()-t);(w/'panel.json').write_text(json.dumps(r,sort_keys=True,indent=2,allow_nan=False)+'\n');return 0 if r['completed'] else 1
if __name__=='__main__':sys.exit(main())
