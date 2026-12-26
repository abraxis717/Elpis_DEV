"""R10A isolated causal residual-writer identifiability. No production query ABI.
Actual frozen Core Session prepares and commits; learned state is disposable.
Original HARP hierarchy and teacher validation remain untouched.
"""
import hashlib,json,math,resource,sys,time,traceback
from dataclasses import replace
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from backend import digest,sha,need
from bulk_content import make_bulk
from carrier import CarrierHARP
from fused_content import descend,terminal_select
from reentry import Evidence
from panel_backend import req,quant
from elpis_ooda import Session,load_core
from elpis_ooda.checkpoint import state_sha
from align_r9d import Align,partition,rows_ids,scores
from live_r9e import fresh_archive as fresh_e
from live_r9f import fresh_archive as fresh_f
from live_r9g import fresh_archive,anchored,CORE_HASHES
from distill_r9l import select_test
from train_r6c import corpus
SEED=61217930

def split_hash(rows):return sha(json.dumps(rows_ids(rows),separators=(',',':')).encode())
def save(path,v):path.write_text(json.dumps(v,indent=2,sort_keys=True,allow_nan=False)+'\n')
def elapsed(t):return (time.perf_counter_ns()-t)/1000

def buffer_sha(h):
    a=hashlib.sha256()
    for k,v in h.named_buffers():
        a.update(k.encode()+b"\0"+str(v.dtype).encode()+b"\0"+str(tuple(v.shape)).encode()+b"\0");a.update(v.detach().cpu().contiguous().numpy().tobytes())
    return a.hexdigest()

def stats(xs):return {**quant(xs),'n':len(xs),'ge_1ms':sum(x>=1000 for x in xs),'sum_us':sum(xs)}

def data_split(docs,e_root,f_root,g_root,l_root,b_root):
    prev,old=partition(docs);_,_,e=fresh_e(docs);ep=json.loads((e_root/'panel.json').read_text())['split'];fp=json.loads((f_root/'panel.json').read_text())['split'];_,_,f=fresh_f(docs,ep);_,_,g=fresh_archive(docs,ep,fp)
    need(json.loads(json.dumps(g))==json.loads((g_root/'panel.json').read_text())['split'],'anchor split')
    used={r[0] for r in prev+old}|{v[0] for q in (e,f,g) for v in q['rows']};need(len(used)==3200,'historical exclusion geometry')
    student_test=select_test(docs,used,128);need(split_hash(student_test)=='7464b41fb20fee10cbe56f1500ec9d9d007121475a7e59af912a7812e594ca11','R9L heldout lineage')
    need(json.loads((l_root/'panel.json').read_text())['split']['test_sha256']==split_hash(student_test),'student split manifest')
    b=json.loads((b_root/'split.json').read_text());need(set(b)=={'train','r6c_test_excluded','r6d_test_excluded','r7a_test_excluded','r7b_test_excluded','r8a_test_excluded','fresh_test'},'address split schema')
    held={str(r['doc_id']) for k,v in b.items() if k!='train' for r in v};used|={r[0] for r in student_test}|{str(r['doc_id']) for v in b.values() for r in v}
    # Reuse known R9D train/validation only, never their test or any earlier address heldout.
    train=[r for r in prev[:1024] if r[0] not in held][:512];val=[r for r in prev[1024:1152] if r[0] not in held][:96]
    need(len(train)==512 and len(val)==96,'insufficient train/validation after address holdout exclusion')
    fresh=[];prefix={r[2][:24] for r in train+val};suffix=set()
    for k in sorted(docs,key=lambda k:sha(f'R10A:{k}'.encode())):
        raw=docs[k]
        if k in used or len(raw)<32:continue
        off=int(sha(f'R10A:offset:{k}'.encode())[:16],16)%(len(raw)-31);p=raw[off:off+32]
        if p[:24] in prefix or p[24:] in suffix:continue
        fresh.append((k,off,p));prefix.add(p[:24]);suffix.add(p[24:])
        if len(fresh)==512:break
    need(len(fresh)==512,'insufficient genuinely fresh archive documents')
    need(len({r[0] for r in train+val+fresh})==1120 and not ({r[0] for r in fresh}&used),'split overlap')
    return train,val,fresh,{'historical_excluded_from_test':len(used),'address_heldouts_excluded_from_training':len(held),'train_sha256':split_hash(train),'val_sha256':split_hash(val),'archive_split_sha256':split_hash(fresh),'test_sha256':split_hash(fresh[:128]),'train':rows_ids(train),'validation':rows_ids(val),'archive':rows_ids(fresh)}

def ids(rows):return torch.tensor([list(r[2]) for r in rows],dtype=torch.long)

@torch.no_grad()
def trace(core,x,batch,with_suffix=False,writer=None):
    """APRA hook sees the actual first-hop output; no extra APRA forward."""
    histories=[];hh=[];zz=[];ll=[];calls=0;captured=[];online=[]
    need(writer is None or (batch==1 and with_suffix),"online diagnostic requires singleton test")
    def hook(_module,_args,output):captured.append(output.detach());return None
    handle=core.backbone.apra.register_forward_hook(hook)
    try:
        for p in x.split(batch):
            s=Session(core,batch=len(p),profile='one');s.admit(0,p[:,:1]);xs=[];hs=[];zs=[];ls=[]
            if writer is not None:
                t=time.perf_counter_ns();m=torch.zeros((1,64),dtype=torch.float32);reset=elapsed(t);us=[];key_us=[]
            for i in range(32 if with_suffix else 24):
                captured.clear();ticket,logits=s.prepare();need(len(captured)==1 and s.position==i+1,'actual prepare/clock');calls+=len(p)
                h=s._h.detach();d=.5*captured[0];z=h+d
                if i==23 or (with_suffix and i>=23):need(torch.equal(core.read(z),logits),'actual residual/readout parity')
                if i<24:
                    if writer is not None:
                        t=time.perf_counter_ns();m=writer.update(torch.cat((h,.5*captured[0]),-1),m);us.append(elapsed(t))
                        if i in (22,23):
                            t=time.perf_counter_ns();key=writer.key(m);key_us.append(elapsed(t))
                            if i==22:prior=key
                    xs.append(torch.cat((h,d),-1).clone())
                if with_suffix and 23<=i<=30:hs.append(h.clone());zs.append(z.clone());ls.append(logits.clone())
                if i+1<(32 if with_suffix else 24):s.commit(ticket,p[:,i+1:i+2]);need(s.position==i+2,'commit parity')
                else:s.discard(ticket)
            histories.append(torch.stack(xs,1))
            if writer is not None:online.append({"key":key,"early":prior,"updates":us,"key_us":key_us,"reset_us":reset,"total_us":reset+sum(us)+sum(key_us)})
            if with_suffix:hh.append(torch.stack(hs,1));zz.append(torch.stack(zs,1));ll.append(torch.stack(ls,1))
    finally:handle.remove()
    return torch.cat(histories), (torch.cat(hh),torch.cat(zz),torch.cat(ll)) if with_suffix else None,calls,online

class Writer(nn.Module):
    def __init__(self,mean,std):
        super().__init__();self.register_buffer('mean',mean.clone());self.register_buffer('std',std.clone());self.input=nn.Linear(256,64);self.read=nn.Linear(64,32,bias=False);self.decay_logits=nn.Parameter(torch.linspace(-2,3,64))
    def drive(self,x):return self.input((x-self.mean)/self.std).tanh()
    def update(self,x,m):
        a=self.decay_logits.sigmoid();return a*m+(1-a)*self.drive(x)
    def key(self,m):return F.normalize(self.read(m),dim=-1,eps=1e-8)
    def forward(self,x,recurrent=True):
        if not recurrent:return self.key(self.drive(x[:,-1]))
        m=x.new_zeros((len(x),64))
        for i in range(x.shape[1]):m=self.update(x[:,i],m)
        return self.key(m)

@torch.no_grad()
def key_targets(teacher,x):return torch.cat([teacher.cue_key(p[:,:24]) for p in x.split(1)])

def loss_fn(q,k):
    return F.cross_entropy(24*(q@k.T),torch.arange(len(q)))+(1-(q*k).sum(-1)).mean()

def fit(x,k,v,vk,steps,recurrent):
    torch.manual_seed(SEED);mean=x.mean((0,1));std=x.std((0,1),unbiased=False).clamp_min(1e-5);m=Writer(mean,std);g=torch.Generator().manual_seed(SEED);opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.01);best=None;hist=[];t=time.perf_counter()
    for step in range(steps+1):
        if step%50==0 or step==steps:
            with torch.no_grad():val=float(loss_fn(m(v,recurrent),vk))
            need(math.isfinite(val),'validation finite');hist.append([step,val])
            if best is None or val<best[0]:best=(val,step,{n:a.detach().clone() for n,a in m.state_dict().items()})
        if step==steps:break
        ix=torch.randperm(len(x),generator=g)[:min(64,len(x))];q=m(x[ix],recurrent);loss=loss_fn(q,k[ix]);need(torch.isfinite(loss),'training finite');opt.zero_grad(set_to_none=True);loss.backward();need(all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters()),'gradient finite');torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
    m.load_state_dict(best[2]);m.eval().requires_grad_(False)
    return m,{'steps':steps,'best_step':best[1],'val_loss':best[0],'validation_trace':hist,'parameters':sum(p.numel() for p in m.parameters()),'state_sha256':state_sha(m),'fit_s':time.perf_counter()-t}

@torch.no_grad()
def route(h,key):
    """Actual frozen R8F route primitives; no new Carrier or scheduler ABI."""
    h._live();v=h.snapshot();need(key.shape==(1,32) and key.dtype==torch.float32 and bool(torch.isfinite(key).all()) and float(key.norm())>0,'key geometry')
    k=key.reshape(-1);status,b,n,beam=descend(k,h.codebook,h.occupancy,h.offset,40)
    if status:return {'status':'MISS' if status==1 else 'BUDGET','nodes':n,'slot':-1,'bucket':b,'pages':0},None
    p,probes,slot=terminal_select(k,h.post(b),int(h.counts[b]),h.boundary,h.bank(0),40-n);n+=probes+len(p);need(n<=40 and beam==1,'bounded route')
    if slot<0:return {'status':'BUDGET','nodes':n,'slot':-1,'bucket':b,'pages':0},None
    a=int(h.tags[slot])*32;end=a+32;pair=h.read_exact(a,end);need(pair is not None,'live page');raw,origin=pair;sid=int(origin[-1]);need(bool((origin==sid).all()) and sid>0,'static homogeneous source')
    payload=raw[-16:];code=h.encode_evidence(torch.tensor([list(payload)],dtype=torch.long)).float().cpu().contiguous();e=Evidence(h._source(sid),v.revision,end-16,end,'external',payload,sha(payload),code,digest(code));need(h.validate(v,e) and h.snapshot()==v,'independent evidence validation')
    return {'status':'FOUND','nodes':n,'slot':slot,'bucket':b,'pages':1,'payload_sha256':e.digest,'code_sha256':e.code_digest},e

@torch.no_grad()
def test_panel(core,h,adapter,temporal,terminal,x,archive,history,feat,online):
    n=len(x);need(n>=2 and len(archive)>=n,'panel geometry');g=torch.Generator().manual_seed(SEED);order=torch.randperm(len(archive),generator=g);pos=torch.argsort(order)[:n];raw=archive[order].contiguous();before=state_sha(h);t=time.perf_counter_ns();v=h.full_prefill(raw.reshape(1,-1));publication=elapsed(t);need(v.watermark==raw.numel() and v.floor==0,'publication');audit=h.audit();initial_raw=digest(h.raw);initial_sources=digest(h.source);initial_tags=digest(h.tags);buffers_before=buffer_sha(h)
    # Test all arms against same fixed raw archive. Target address is scoring only.
    modes=('cue','terminal','temporal','swap_history','reverse_history','early23','decoy')
    rows={k:[] for k in modes};timing={k:[] for k in modes};codes={k:[] for k in modes};updates=[];whole=[];key_times=[];cue_times=[];early_stable=0;oracle_parity=0;faults=0
    # Offline exhaustive diagnostics ONLY, never used to select a delivered address.
    prefix_keys=key_targets(h,raw);leaf_keys=F.normalize(h.bank(0),dim=-1,eps=1e-8)
    rankrows={k:[] for k in modes}
    # Training and offline oracle encoding already initialized the operators.
    # This is a warm-process diagnostic; every sampled route is retained.
    for i in range(n):
        seq=history[i:i+1];stim=online[i];key=stim['key'];prior=stim['early'];updates.extend(stim['updates']);whole.append(stim['total_us']);key_times.append(stim['key_us'][-1])
        need(torch.equal(key,temporal(seq)) and torch.equal(prior,temporal(seq[:,:23])),'live/replay writer parity')
        t=time.perf_counter_ns();c=h.capture(x[i:i+1,:24]);cue_times.append(elapsed(t))
        swapped=torch.cat((history[(i+1)%n:(i+1)%n+1,:23],seq[:,23:]),1);reverse=torch.cat((seq[:,:23].flip(1),seq[:,23:]),1)
        qkeys={'cue':c.key,'temporal':key,'terminal':terminal(seq,False),'swap_history':temporal(swapped),'reverse_history':temporal(reverse),'early23':prior,'decoy':h.cue_key(x[(i+1)%n:(i+1)%n+1,:24])}
        # Alternate order to distribute cache effects. Timing route+construct+validate only.
        for mode in modes[i%len(modes):]+modes[:i%len(modes)]:
            t=time.perf_counter_ns();r,e=route(h,qkeys[mode]);timing[mode].append(elapsed(t));r['designated']=r['slot']==int(pos[i]);r['target_slot']=int(pos[i]);r['case']=i
            if e is not None:need(e.payload==bytes(raw[r['slot'],-16:].tolist()),'external raw ledger');codes[mode].append(e.code[0]);
            else:codes[mode].append(torch.zeros(128))
            rows[mode].append(r)
            if mode=='cue':
                q=req(h,torch.zeros(1,128),serial=i+1,target=-999,length=16,nodes=40,pages=1);actual=h.query_carrier(q,c,'cue',beam_width=1);need(actual.status==r['status'] and actual.nodes==r['nodes'] and actual.pages==r['pages'],'actual cue route parity')
                if e is not None:
                    need(actual.evidence.start==e.start and actual.evidence.end==e.end and actual.evidence.code_digest==e.code_digest and actual.evidence.digest==e.digest and h.validate(v,actual.evidence),'actual cue evidence parity')
                    if i<8:
                        forged=e.code.clone();forged[0,0]+=1.;need(not h.validate(v,replace(e,code=forged,code_digest=digest(forged))),'forged code rejected');need(not h.validate(v,replace(e,revision=e.revision+1)),'revision rejected');faults+=2
                oracle_parity+=1
        for mode in modes:
            slot=int(pos[i]);qkey=qkeys[mode].reshape(-1);ranks=[]
            for bank in (prefix_keys,leaf_keys):
                ss=bank@qkey;target=ss[slot];ranks.append(int(((ss>target)|((ss==target)&(torch.arange(len(ss))<slot))).sum())+1)
            rankrows[mode].append({'prefix_rank':ranks[0],'leaf_rank':ranks[1],'target_bucket':int(h.membership[slot]),'bucket_hit':rows[mode][-1]['bucket']==int(h.membership[slot])})
        early_stable+=int(rows['early23'][-1]['slot']==rows['temporal'][-1]['slot'] and rows['temporal'][-1]['slot']>=0)
    need(h.snapshot()==v and state_sha(h)==before and digest(h.raw)==initial_raw and digest(h.source)==initial_sources and digest(h.tags)==initial_tags and buffer_sha(h)==buffers_before and h.audit()==audit,'read-only archive invariant')
    hh,zz,base=feat;y=x[:,24:];utility={'base':scores(base,y)};scope={}
    for k in modes:
        e=torch.stack(codes[k]);valid=torch.tensor([r['status']=='FOUND' for r in rows[k]]);aligned=adapter(e)[:,None,:].expand(-1,8,-1);logits=core.read(anchored(core,hh.reshape(-1,128),zz.reshape(-1,128),aligned.reshape(-1,128))).reshape(n,8,256);logits=torch.where(valid[:,None,None],logits,base);utility[k]=scores(logits,y)
        scope[k]={'n':n,'found':int(valid.sum()),'designated':sum(r['designated'] for r in rows[k]),'max_nodes':max(r['nodes'] for r in rows[k]),'max_pages':max(r['pages'] for r in rows[k]),'prefix_hit1':sum(r['prefix_rank']==1 for r in rankrows[k]),'prefix_hit8':sum(r['prefix_rank']<=8 for r in rankrows[k]),'leaf_hit1':sum(r['leaf_rank']==1 for r in rankrows[k]),'bucket_hit':sum(r['bucket_hit'] for r in rankrows[k]),'route_construct_validate':stats(timing[k])}
    gain={k:utility[k]['mean_nll']-utility['temporal']['mean_nll'] for k in ('base','decoy','terminal','swap_history','cue')};wins={k:sum(a>b for a,b in zip(utility[k]['block_nll'],utility['temporal']['block_nll'])) for k in gain}
    # Early stability is diagnostic, not permission to reuse a stale ticket.
    return {'archive_sha256':sha(raw.to(torch.uint8).numpy().tobytes()),'capacity_bytes':raw.numel(),'publication_us':publication,'audit':audit,'oracle_parity':oracle_parity,'archive_buffer_sha256':buffers_before,'faults':faults,'early_stable':early_stable,'arms':scope,'rows':rows,'offline_ranks':rankrows,'timings_raw':{'routes':timing,'updates':updates,'key':key_times,'cue_capture':cue_times,'stimulation':[{k:v for k,v in a.items() if k not in ('key','early')} for a in online]},'utility':utility,'gain':gain,'wins':wins,'update':stats(updates),'key':stats(key_times),'whole_stimulation':stats(whole),'cue_capture':stats(cue_times),'scope':'warm-process static read-only archive; singleton writer updates at actual Core prepare boundaries; isolated real Core residuals and actual strict HARP route/evidence ops; no production carrier, owner scheduling or TBCC; same retrieved code reused only in eight isolated anchored counterfactuals'}

@torch.no_grad()
def independent_causality(core,x):
    a,_,_,_=trace(core,x[:2],1);y=x[:2].clone();y[:,24:]=(y[:,24:]+1)%256;b,_,_,_=trace(core,y,1);need(torch.equal(a,b),'future suffix leakage');return len(a)

def execute(core,base,centers,adapter,train,val,archive,steps,workspace):
    t=time.perf_counter();teacher=make_bulk(32,base,centers);before=state_sha(teacher);core_before=state_sha(core);adapter_before=state_sha(adapter);x=ids(train);v=ids(val);ar=ids(archive);n=min(128,len(archive)//2);test=ar[:n]
    tr,_,tc,_=trace(core,x,16);vr,_,vc,_=trace(core,v,16)
    with torch.no_grad():k=key_targets(teacher,x);vk=key_targets(teacher,v)
    temporal,tm=fit(tr,k,vr,vk,steps,True);terminal,tt=fit(tr,k,vr,vk,steps,False)
    for name,m in [('temporal',temporal),('terminal',terminal)]:torch.save(m.state_dict(),workspace/(name+'.pt'))
    te,feat,ec,online=trace(core,test,1,True,writer=temporal);causal=independent_causality(core,test)
    h=make_bulk(ar.numel(),base,centers);p=test_panel(core,h,adapter,temporal,terminal,test,ar,te,feat,online);need(state_sha(teacher)==before and state_sha(core)==core_before and state_sha(adapter)==adapter_before and state_sha(temporal)==tm['state_sha256'] and state_sha(terminal)==tt['state_sha256'],'frozen state integrity')
    a=p['arms'];g={'causal_prefix_invariant':causal==2,'actual_cue_parity':p['oracle_parity']==n,'independent_evidence_and_faults':p['faults']>=min(8,n)*2,'writer_beats_terminal_10pp':a['temporal']['designated']-a['terminal']['designated']>=math.ceil(.1*n),'writer_beats_swapped_10pp':a['temporal']['designated']-a['swap_history']['designated']>=math.ceil(.1*n),'writer_recall_90pct_cue':a['temporal']['designated']>=.9*a['cue']['designated'] and a['cue']['designated']>=.9*n,'writer_utility_vs_base':p['gain']['base']>=.01 and p['wins']['base']>n/2,'writer_utility_vs_decoy':p['gain']['decoy']>=.01 and p['wins']['decoy']>n/2,'writer_utility_noninferior_cue':p['gain']['cue']>=-.003,'amortized_stimulation_cost_le_capture':p['whole_stimulation']['sum_us']<=p['cue_capture']['sum_us'],'isolated_route_tail_under_1ms':a['temporal']['route_construct_validate']['max_us']<1000}
    return {'panel':p,'gates':g,'train':{'temporal':tm,'terminal':tt},'trace_prepares':{'train':tc,'val':vc,'test':ec,'causal_control':causal*48},'test_n':n,'teacher_state_sha256':before,'core_state_sha256':core_before,'adapter_state_sha256':adapter_before,'wall_s':time.perf_counter()-t}

def main():
    w,weight,data,e,f,g,l,b,align,root=map(Path,sys.argv[1:]);r={'completed':False};t=time.perf_counter()
    try:
        torch.set_num_threads(1);torch.set_num_interop_threads(1);st=torch.load(weight,map_location='cpu',weights_only=True);base={k:v for k,v in st.items() if k!='codebook'};c=st['codebook'];need(c.shape==(87380,32),'codebook')
        core=load_core(root,'r4a_unified');need(state_sha(core)==CORE_HASHES[1],'core state');adapter=Align().eval().requires_grad_(False);adapter.load_state_dict(torch.load(align,map_location='cpu',weights_only=True));need(state_sha(adapter)=='22c22fea2ff48cfffb39531b967a55cc7d23764021d151097777d2f9f377a166','adapter state')
        tr,va,ar,sp=data_split(corpus(data),e,f,g,l,b);save(w/'split.json',sp);r.update(execute(core,base,c,adapter,tr,va,ar,400,w));r['split']={k:v for k,v in sp.items() if k not in ('train','validation','archive')};need(r['teacher_state_sha256']=='7d8939be0755df5f648f050e80f71862e520731a8feaae8c57636d576be96fe9','teacher state');r['completed']=True
    except BaseException as exc:r.update(blocker=str(exc),trace=traceback.format_exc()[-3000:])
    r.update(torch=torch.__version__,cuda_initialized=torch.cuda.is_initialized(),peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,total_wall_s=time.perf_counter()-t);save(w/'panel.json',r)
    return 0 if r['completed'] else 1
if __name__=='__main__':sys.exit(main())
