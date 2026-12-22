"""R9L: lightweight evidence-only student, no change to addressing or canonical weights.
New arithmetic authority is experimental; independent neural recomputation remains mandatory.
"""
import collections, json, resource, sys, time, traceback
from dataclasses import replace
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from backend import need, sha, digest
from bulk_content import BulkHARP, make_bulk
from path_content import make_variant
from panel_backend import req, quant
from align_r9d import Align, partition, features, scores, rows_ids
from live_r9g import anchored, fresh_archive, CORE_HASHES
from live_r9e import fresh_archive as fresh_e
from live_r9f import fresh_archive as fresh_f
from live_r9h import scaled_archive, schedule, tensor, CAP
from train_r6c import corpus
from elpis_ooda import load_core
from elpis_ooda.checkpoint import state_sha
SEED=61217912

class Student(nn.Module):
    def __init__(self,teacher):
        super().__init__()
        # Exactly the teacher's frozen byte-position products. No fitted lookup index.
        table=(teacher.embed.weight.detach()[None,:,:]*teacher.byte_pos.detach()[:,None,:]).reshape(2048,32).contiguous()
        self.register_buffer('table',table);self.register_buffer('offset',torch.arange(8).repeat(2)*256)
        self.fc1=nn.Linear(64,128);self.fc2=nn.Linear(128,32)
    def forward(self,ids,projection):
        x=F.embedding(ids.long()+self.offset,self.table).reshape(-1,2,8,32).sum(2)*.125
        return F.linear(self.fc2(F.silu(self.fc1(x.reshape(-1,64)))),projection).tanh()

class StudentHARP(BulkHARP):
    # The selector is a diagnostic-only switch. It is never changed between
    # evidence construction and validation within a candidate transaction.
    def bind_student(self,student):
        need(not self.started,'bind before context publication');self.student=student.eval().requires_grad_(False)
        expected=(self.embed.weight.detach()[None,:,:]*self.byte_pos.detach()[:,None,:]).reshape(2048,32)
        need(torch.equal(self.student.table,expected) and torch.equal(self.student.offset,torch.arange(8).repeat(2)*256),'teacher feature table authority')
        self._student_guard=tuple((k,t,t._version) for k,t in self.student._buffers.items());self.student_enabled=False
        self.stats['student_encodes']=0;self.bind_graph()
    def _live(self):
        super()._live()
        for k,t,v in self._student_guard:need(self.student._buffers.get(k) is t and t._version==v,'student buffer changed')
    def encode_evidence(self,ids):
        if self.student_enabled and ids.ndim==2 and ids.shape[1]==16 and not torch.is_grad_enabled():
            need(ids.dtype in (torch.long,torch.uint8) and bool(((ids>=0)&(ids<=255)).all()),'student byte domain')
            self.stats['student_encodes']+=1
            return self.student(ids,self.code_proj.weight)
        return super().encode_evidence(ids)

def make_student(cap,base,c,s):
    h=make_variant(StudentHARP,cap,base,c,8);h.bind_student(s);return h

def measure(f):
    t=time.perf_counter_ns();v=f();return v,(time.perf_counter_ns()-t)/1000.

def stats(xs):
    return {**quant(xs),'n':len(xs),'ge_1ms':sum(x>=1000 for x in xs)}

def sample_windows(docs,rows,count,label):
    vals=[];meta=[]
    for k,o,p in rows:
        b=docs[k];vals.append(list(p[16:]));meta.append((k,o+16,sha(p[16:])))
        for j in range(1,count):
            at=int(sha(f'R9L:{label}:{k}:{j}'.encode())[:16],16)%(len(b)-15);v=b[at:at+16]
            vals.append(list(v));meta.append((k,at,sha(v)))
    return torch.tensor(vals,dtype=torch.long),sha(json.dumps(meta,separators=(',',':')).encode())

def select_test(docs,used,n=128):
    rows=[];prefix=set();suffix=set()
    for k in sorted(docs,key=lambda k:sha(f'R9L:TEST:{k}'.encode())):
        b=docs[k]
        if k in used or len(b)<32:continue
        o=int(sha(f'R9L:TEST:offset:{k}'.encode())[:16],16)%(len(b)-31);p=b[o:o+32]
        if p[:24] in prefix or p[24:] in suffix:continue
        rows.append((k,o,p));prefix.add(p[:24]);suffix.add(p[24:])
        if len(rows)==n:break
    need(len(rows)==n,'fresh test document count');return rows

@torch.no_grad()
def teacher_codes(h,x,singleton=False):
    return torch.cat([h.encode_evidence(p) for p in x.split(1 if singleton else 256)])

def fit(h,adapter,train,val,steps=1600):
    torch.manual_seed(SEED);g=torch.Generator().manual_seed(SEED);s=Student(h);opt=torch.optim.AdamW(s.parameters(),lr=.002,weight_decay=.001)
    # Distillation targets computed once from frozen original teacher. Validation is
    # singleton authority, not test; batch-vs-singleton target drift is measured.
    ty=teacher_codes(h,train);vy=teacher_codes(h,val,True);vb=teacher_codes(h,val)
    with torch.no_grad():ta=adapter(ty);va=adapter(vy)
    scale=float(ty.square().mean().clamp_min(1e-8));ascale=float(ta.square().mean().clamp_min(1e-8));proj=h.code_proj.weight
    def objective(pred,target,aligned):return (pred-target).square().mean()/scale+(adapter(pred)-aligned).square().mean()/ascale
    best=float('inf');best_state=None;history=[];best_step=0
    for step in range(steps+1):
        if step%100==0 or step==steps:
            with torch.no_grad():
                vp=torch.cat([s(p,proj) for p in val.split(1)]);loss=float(objective(vp,vy,va));need(torch.isfinite(vp).all(),'validation finite')
            history.append({'step':step,'loss':loss})
            if loss<best:best=loss;best_step=step;best_state={k:v.detach().clone() for k,v in s.state_dict().items()}
        if step==steps:break
        ix=torch.randint(len(train),(min(256,len(train)),),generator=g);loss=objective(s(train[ix],proj),ty[ix],ta[ix]);need(torch.isfinite(loss),'training finite');opt.zero_grad(set_to_none=True);loss.backward();need(all(p.grad is not None and torch.isfinite(p.grad).all() for p in s.parameters()),'gradient finite');opt.step()
    s.load_state_dict(best_state);s.eval().requires_grad_(False)
    return s,{'best_step':best_step,'validation_loss':best,'history':history,'parameters':sum(p.numel() for p in s.parameters()),'table_bytes':s.table.numel()*s.table.element_size(),'teacher_batch_singleton_max_abs':float((vb-vy).abs().max()),'teacher_batch_singleton_exact_rows':int((vb==vy).all(1).sum())}

@torch.no_grad()
def geometry(h,s,adapter,x):
    a=teacher_codes(h,x,True);b=torch.cat([s(p,h.code_proj.weight) for p in x.split(1)])
    def m(a,b):return {'rms_error':float((a-b).square().mean().sqrt()),'relative_rms':float((a-b).square().mean().sqrt()/a.square().mean().sqrt().clamp_min(1e-8)),'cosine_mean':float(F.cosine_similarity(a,b).mean()),'max_abs':float((a-b).abs().max())}
    return a,b,{'n':len(x),'raw':m(a,b),'aligned':m(adapter(a),adapter(b))}

@torch.no_grad()
def utility(h,s,adapter,core,rows):
    x=torch.tensor([list(r[2]) for r in rows],dtype=torch.long);y=x[:,24:];a,b,geom=geometry(h,s,adapter,x[:,16:]);hh,zz,baseline=features(core,'one',x)
    # A deterministic cyclic derangement with different continuation suffixes.
    ix=None
    for shift in range(1,len(x)):
        v=torch.arange(len(x)).roll(shift)
        if not bool((y==y[v]).all(1).any()):ix=v;break
    need(ix is not None,'decoy derangement')
    def read(c):
        out=[]
        for i in range(0,len(x),32):
            e=adapter(c[i:i+32])[:,None,:].expand(-1,8,-1).reshape(-1,128)
            z=zz[i:i+32].reshape(-1,128);v=hh[i:i+32].reshape(-1,128);out.append(core.read(anchored(core,v,z,e)).reshape(-1,8,256))
        return torch.cat(out)
    arms={'base':baseline,'teacher_matched':read(a),'teacher_decoy':read(a[ix]),'student_matched':read(b),'student_decoy':read(b[ix])};sc={k:scores(v,y) for k,v in arms.items()};st=sc['student_matched'];comparisons={k:{'gain_nats':v['mean_nll']-st['mean_nll'],'block_wins':sum(a>b for a,b in zip(v['block_nll'],st['block_nll']))} for k,v in sc.items() if k!='student_matched'}
    gates={'student_baseline_gain':comparisons['base']['gain_nats']>=.01 and comparisons['base']['block_wins']>len(x)/2,'student_decoy_gain':comparisons['student_decoy']['gain_nats']>=.01 and comparisons['student_decoy']['block_wins']>len(x)/2,'student_teacher_noninferior':comparisons['teacher_matched']['gain_nats']>=-.003}
    return {'scope':'oracle payload, isolated frozen canonical APRA anchored continuation; no live scheduler','geometry':geom,'scores':{k:{j:z for j,z in v.items() if j!='block_nll'} for k,v in sc.items()},'comparisons':comparisons,'gates':gates,'block_nll':{k:v['block_nll'] for k,v in sc.items()}}

def identity(e):
    return None if e is None else (e.source,e.revision,e.start,e.end,e.kind,e.payload,e.digest)

@torch.no_grad()
def readout(base,c,s,raw,pairs,historical=None):
    h,alloc=measure(lambda:make_student(len(raw),base,c,s));need(not h.started,'initial state')
    # Warm original and candidate singleton graphs before timing. No bank exists.
    for mode in (False,True):
        h.student_enabled=mode
        for _ in range(12):h.cue_key(torch.zeros(1,24,dtype=torch.long));h.encode_evidence(torch.zeros(1,16,dtype=torch.long))
    h.student_enabled=False;_,prefill=measure(lambda:h.full_prefill(tensor(raw)));audit0=h.audit();before=state_sha(h);ledger=bytearray(raw);z=torch.zeros(1,128);lat={k:collections.defaultdict(list) for k in ('teacher','student')};rows=[];app=[];serial=0;carrier=None;last=None;faults=0;cross=0
    for y,case in schedule(raw,pairs):
        if case is not None:
            i,j,p,d=case;cue=bytes(ledger[-(24+j):-j] if j else ledger[-24:]);need(cue==raw[p:p+24],'causal cue');serial+=1;rr={};fresh=last!=cue
            for name in (('teacher','student') if serial%2 else ('student','teacher')):
                h.student_enabled=name=='student';v=h.snapshot();wall=time.perf_counter_ns()
                if fresh:carrier,ct=measure(lambda:h.capture(torch.tensor([list(cue)],dtype=torch.long)))
                else:
                    ok,ct=measure(lambda:h.carrier_valid(carrier));need(ok,'stale reused carrier')
                q=req(h,z,serial=serial,target=-999,length=16)
                r,qt=measure(lambda:h.query_carrier(q,carrier,mode='cue',beam_width=1));e=r.evidence
                ok,vt=measure(lambda:e is not None and h.validate(v,e));wt=(time.perf_counter_ns()-wall)/1000.
                need(ok and r.status=='FOUND' and r.nodes<=40 and r.pages==1 and h.snapshot()==v,'response/validation')
                need(e.payload==bytes(ledger[e.start:e.end]) and e.digest==sha(e.payload) and e.code_digest==digest(e.code),'independent raw/digest oracle')
                for k,us in [('capture',ct),('query',qt),('validate',vt),('wall',wt),('wall_new' if fresh else 'wall_reuse',wt)]:lat[name][k].append(us)
                rr[name]=(r,e, e.start==p+16 and e.end==p+32 and e.kind=='external')
                if name=='student':
                    # Reject rehashed forged code, payload, and revision, with candidate
                    # encoder independently recomputed. Old teacher acceptance is reported separately.
                    if serial%64==1:
                        bad=e.code.clone();bad[0,0]+=1.;need(not h.validate(v,replace(e,code=bad,code_digest=digest(bad))),'forged code');need(not h.validate(v,replace(e,payload=b'!'*len(e.payload))),'forged payload');need(not h.validate(v,replace(e,revision=e.revision+1)),'forged revision');faults+=3
                    h.student_enabled=False;cross+=int(h.validate(v,e));h.student_enabled=True
            last=cue;a,e,designated=rr['teacher'];b,f,other=rr['student'];need(identity(e)==identity(f) and a.nodes==b.nodes and a.pages==b.pages and designated==other,'address/work drift')
            if historical is not None:
                saved=historical[serial-1];ev={'source':e.source,'revision':e.revision,'start':e.start,'end':e.end,'kind':e.kind,'payload_sha256':e.digest,'code_sha256':e.code_digest};need(all(saved[k]==val for k,val in {'case':i,'suffix_offset':j,'status':a.status,'evidence':ev,'nodes':a.nodes,'designated':designated}.items()),'historical teacher mismatch')
            rows.append({'case':i,'suffix_offset':j,'designated':designated,'nodes':a.nodes,'teacher_code':e.code_digest,'student_code':f.code_digest,'code_exact':torch.equal(e.code,f.code),'code_max_abs':float((e.code-f.code).abs().max())})
        h.student_enabled=False;v,us=measure(lambda:h.append_committed(torch.tensor([[y]],dtype=torch.long)));app.append(us);need(v.watermark==len(ledger)+1 and h.read_exact(len(ledger),len(ledger)+1)[0]==bytes([y]),'committed visibility');ledger.append(y)
    h.seal();audit1=h.audit();need(state_sha(h)==before,'weights changed');need(serial==len(rows),'query accounting')
    l={k:{a:stats(v) for a,v in r.items()} for k,r in lat.items()};n=len(rows);rel=sum(r['designated'] for r in rows)
    return {'capacity_bytes':len(raw),'prefill_s':prefill/1e6,'allocation_s':alloc/1e6,'tensor_bytes':h.tensor_bytes(),'n':n,'commits':len(ledger)-len(raw),'forced_stream_sha256':sha(bytes(ledger[len(raw):])),'designated':rel,'address_work_parity':n,'candidate_validated':n,'original_validator_accepts':cross,'fault_checks':faults,'code_exact':sum(r['code_exact'] for r in rows),'code_max_abs':max(r['code_max_abs'] for r in rows),'student_encodes':h.stats['student_encodes'],'initial_audit':audit0,'final_audit':audit1,'latency':l,'append':stats(app),'gates':{'relevance':rel==n,'candidate_validation':faults==3*((n+63)//64),'wall_p99_under_1ms':l['student']['wall']['p99_us']<1000,'wall_max_under_1ms':l['student']['wall']['max_us']<1000,'fresh_wall_p99_under_1ms':l['student']['wall_new']['p99_us']<1000,'append_p99_under_1ms':stats(app)['p99_us']<1000,'median_readout_gain':l['student']['wall']['p50_us']<=.8*l['teacher']['wall']['p50_us']},'rows':rows}

def main():
    w,weight,data,parent,transfer,amplitude,anchor,scale,prior=map(Path,sys.argv[1:]);r={'completed':False};t=time.perf_counter();p=w/'panel.json'
    def save():p.write_text(json.dumps(r,sort_keys=True,indent=2,allow_nan=False)+'\n')
    try:
        torch.set_num_threads(1);torch.set_num_interop_threads(1);st=torch.load(weight,map_location='cpu',weights_only=True);base={k:v for k,v in st.items() if k!='codebook'};c=st['codebook'];need(c.shape==(87380,32),'codebook')
        h=make_bulk(32,base,c,8);teacher_state=state_sha(h);docs=corpus(data);prev,old=partition(docs);_,_,e=fresh_e(docs);ep=json.loads((transfer/'panel.json').read_text())['split'];fp=json.loads((amplitude/'panel.json').read_text())['split'];_,_,f=fresh_f(docs,ep);small,pairs,split=fresh_archive(docs,ep,fp);hist=json.loads((anchor/'panel.json').read_text());need(json.loads(json.dumps(split))==hist['split'],'anchor split')
        used={k for k,_,_ in prev+old}|{v[0] for q in (e,f,split) for v in q['rows']};need(len(used)==3200,'historical exclusion geometry');test=select_test(docs,used,128);need(not {k for k,_,_ in test}&used,'test exclusion')
        tx,th=sample_windows(docs,prev[:1024],8,'TRAIN');vx,vh=sample_windows(docs,prev[1024:1152],4,'VALID');r['split']={'train_docs':1024,'validation_docs':128,'test_docs':128,'historical_docs_excluded_from_test':len(used),'train_windows':len(tx),'validation_windows':len(vx),'train_sha256':th,'validation_sha256':vh,'test_sha256':sha(json.dumps(rows_ids(test),separators=(',',':')).encode())};save()
        a=Align().eval().requires_grad_(False);a.load_state_dict(torch.load(parent/'r4a_unified_one_matched.pt',map_location='cpu',weights_only=True));a_state=state_sha(a);need(a_state=='22c22fea2ff48cfffb39531b967a55cc7d23764021d151097777d2f9f377a166','adapter state');s,r['training']=fit(h,a,tx,vx);student_state=state_sha(s);torch.save(s.state_dict(),w/'student.pt');r['student_sha256']=sha((w/'student.pt').read_bytes());r['student_state_sha256']=student_state;save()
        core=load_core(Path('/mnt/primesauce/Elpis_PyTorch/OODA'),'r4a_unified');need(state_sha(core)==CORE_HASHES[1],'core state');r['utility']=utility(h,s,a,core,test);need(state_sha(core)==CORE_HASHES[1] and state_sha(a)==a_state and state_sha(h)==teacher_state,'frozen weights');save()
        raw,pairs,r['archive']=scaled_archive(docs,small,pairs,split);need(r['archive']==json.loads((scale/'panel.json').read_text())['archive'],'archive lineage');historical=json.loads((prior/'panel.json').read_text())['live'];r['readout']=readout(base,c,s,raw,pairs,historical['rows']);need(r['readout']['n']==512 and r['readout']['commits']==2049 and r['readout']['forced_stream_sha256']==historical['forced_stream_sha256'],'workload lineage');need(state_sha(s)==student_state,'student changed after fitting');r['completed']=True
    except BaseException as e:r.update(blocker=str(e),trace=traceback.format_exc()[-3000:])
    r.update(torch=torch.__version__,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,wall_s=time.perf_counter()-t);save()
if __name__=='__main__':main()
