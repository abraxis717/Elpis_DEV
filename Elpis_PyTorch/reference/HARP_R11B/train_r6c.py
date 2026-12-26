"""Frozen OODA latent -> supervised HARP routing. No training on evaluation docs.
One initialized R6B candidate, one fixed training policy, no test selection.
"""
import hashlib,json,math,random,time,zipfile
from pathlib import Path
import torch
from torch.nn import functional as F
from associative import AssociativeHARP
from panel_backend import req,quant,timed,need
from reentry import ReentrySession
from elpis_ooda import Session

SEED=6121607
TRAIN=1024; TEST=128; STEPS=240; GROUP=256; Q=32

def sha(x):return hashlib.sha256(x).hexdigest()
def corpus(path):
    with zipfile.ZipFile(path) as z:
        names=[n for n in z.namelist() if n.rsplit('/',1)[-1]=='corpus.jsonl'];need(len(names)==1,'corpus')
        rows={}
        for line in z.read(names[0]).splitlines():
            v=json.loads(line);k=str(v['_id']);need(k not in rows,'duplicate doc');rows[k]=(str(v.get('title',''))+'\n'+str(v['text'])).encode()
    return rows

def partition(rows,ntrain=TRAIN,ntest=TEST):
    keys=sorted(rows,key=lambda k:sha(f'{SEED}:{k}'.encode())); used=set(); data=[];rest=[]
    for k in keys:
        b=rows[k]
        if len(b)<80 or len(data)>=ntrain+ntest:rest.append(k);continue
        off=int(sha(f'{SEED}:offset:{k}'.encode())[:16],16)%(len(b)-80+1)
        p,c,y=b[off:off+32],b[off+32:off+56],b[off+56:off+72]
        if p in used:rest.append(k);continue
        used.add(p);data.append((k,off,p,c,y))
    need(len(data)==ntrain+ntest,'insufficient unique documents');return data[:ntrain],data[ntrain:],rest

def tensor(data,idx):return torch.tensor([list(r[idx]) for r in data],dtype=torch.long)

@torch.no_grad()
def latents(core,profile,data):
    z=[];hs=[]
    for j in range(0,len(data),16):
        x=tensor(data[j:j+16],3);s=Session(core,batch=len(x),profile=profile);s.admit(0,x)
        # Execute actual R5C1 initial latent function, on actual canonical Session state.
        a=ReentrySession._initial_latent(s);t,l=s.prepare();need(torch.equal(core.read(a),l),'R5C latent/readout parity');s.discard(t);z.append(a);hs.append(s._h.clone())
    return torch.cat(z),torch.cat(hs)

def make(cap,state):
    h=AssociativeHARP(cap).eval();h.load_state_dict(state,strict=True);return h

def objective(h,ids,z,targets):
    leaf=h.encode_page(ids,torch.ones_like(ids,dtype=torch.bool));key=h.project_query(z);scores=key@F.normalize(leaf,dim=-1).T
    leaf_loss=F.cross_entropy(scores*16,targets)
    moments=h.contributions(leaf);losses=[];idx=targets
    while len(moments)>4:
        moments=moments.reshape(-1,4,4,32).sum(1);idx=idx//4
        score=(torch.einsum('qd,npd->qnp',key,F.normalize(moments,dim=-1,eps=1e-8))).amax(-1)
        # Global region contrast plus path-local credit, no teacher insertion at inference.
        global_loss=F.cross_entropy(score*16,idx)
        parent=idx//4;cols=parent[:,None]*4+torch.arange(4);local_loss=F.cross_entropy(score.gather(1,cols)*16,idx%4)
        losses.append((global_loss+local_loss)*.5)
    return leaf_loss+torch.stack(losses).mean(),leaf_loss

def fit(state,train,z,steps=STEPS,group=GROUP,qcount=Q):
    torch.manual_seed(SEED);h=make(32,state).train();h.code_proj.requires_grad_(False);opt=torch.optim.AdamW([p for p in h.parameters() if p.requires_grad],lr=3e-4,weight_decay=.01);ids=tensor(train,2);g=torch.Generator().manual_seed(SEED);hist=[];seen=set();start=time.perf_counter()
    prior={k:v.detach().clone() for k,v in h.named_parameters()}
    for i in range(steps):
        pool=torch.randperm(len(ids),generator=g)[:group];sel=torch.randperm(group,generator=g)[:qcount];loss,ll=objective(h,ids[pool],z[pool[sel]],sel);need(torch.isfinite(loss),'training nonfinite');opt.zero_grad(set_to_none=True);loss.backward();need(all(p.grad is None or torch.isfinite(p.grad).all() for p in h.parameters()),'gradient finite');seen.update(k for k,p in h.named_parameters() if p.grad is not None and bool(p.grad.abs().max()>0));torch.nn.utils.clip_grad_norm_(h.parameters(),1.);opt.step();hist.append([float(loss.detach()),float(ll.detach())])
    after={k:v.detach().clone() for k,v in h.state_dict().items()};updated=[k for k,p in h.named_parameters() if not torch.equal(p,prior[k])];need('code_proj.weight' not in updated,'code projector mutated');return after,{'steps':steps,'group':group,'queries_per_step':qcount,'train_documents':len(train),'loss_first':hist[0],'loss_last':hist[-1],'loss_first20_mean':sum(v[0] for v in hist[:20])/min(20,len(hist)),'loss_last20_mean':sum(v[0] for v in hist[-20:])/min(20,len(hist)),'gradients':sorted(seen),'updated':updated,'elapsed_s':time.perf_counter()-start,'scope':'supervised preceding-page retrieval; code projection frozen, page encoder changes; no joint OODA training','loss_trace':hist}

def build_archive(rows,rest,test,cap):
    g=torch.Generator().manual_seed(SEED+1);n=cap//32;need(n>=len(test),'capacity');raw=torch.randint(256,(cap,),generator=g,dtype=torch.uint8)
    # Use independent documents as natural distractors, then deterministic random filler.
    natural=b''.join(rows[k]+b'\n' for k in rest);natural=natural[:cap];natural=natural[:len(natural)//32*32];raw[:len(natural)]=torch.frombuffer(bytearray(natural),dtype=torch.uint8)
    # Permute pages so positive targets have no location advantage; retain exact page content.
    raw=raw.reshape(n,32)[torch.randperm(n,generator=g)].contiguous();positions=torch.randperm(n,generator=g)[:len(test)];raw[positions]=tensor(test,2).to(torch.uint8)
    # Check uniqueness of exact positives across actual full archive, not just target set.
    for j,p in enumerate(positions):need(int((raw==raw[p]).all(1).sum())==1,'duplicate target page '+str(j))
    return raw.reshape(1,-1).long(),positions,{'capacity_bytes':cap,'natural_distractor_bytes_before_overwrite':len(natural),'target_pages':len(test),'archive_sha256':sha(raw.numpy().tobytes()),'positions':positions.tolist()}

@torch.no_grad()
def assess(state,x,positions,zs,test,append=64):
    h=make(x.numel(),state);h.requires_grad_(False);v,pre=timed(lambda:h.full_prefill(x));need(v.watermark==x.numel() and bool(h.valid(0).all()),'populated');keys=F.normalize(h.bank(0),dim=-1);arms={}
    for label,z in zs.items():
        ranks=[];best=[]
        for j in range(0,len(z),16):
            scores=h.project_query(z[j:j+16])@keys.T;pos=positions[j:j+16];target=scores.gather(1,pos[:,None]);ranks.append(((scores>target)|((scores==target)&(torch.arange(len(keys))[None,:]<pos[:,None]))).sum(1)+1);best.append(scores.argmax(1))
        ranks=torch.cat(ranks);best=torch.cat(best);del scores
        result=[];lat=[];val=[];nodes=[];exact=0;found=0;hits=0;leafhits=0;donorhits=0;path=[]
        for i in range(len(test)):
            q=req(h,z[i:i+1],serial=i+1,target=-999,length=16);r,us=timed(lambda:h.query(q));lat.append(us);nodes.append(r.nodes);need(r.status=='FOUND','query failure '+r.status);e=r.evidence;ok,us=timed(lambda:h.validate(v,e));val.append(us);need(ok and e.payload==bytes(x[0,e.start:e.end].tolist()),'payload/validity');exact+=1;selected=e.start//32;hits+=int(selected==int(positions[i]));leafhits+=int(selected==int(best[i]));result.append(selected)
            # Matched shuffled-latent negative control, not used for training or selection.
            q2=req(h,z[(i+1)%len(test):(i+1)%len(test)+1],serial=10000+i,target=-999,length=16);r2=h.query(q2);need(r2.status=='FOUND','donor query');donorhits+=int(r2.evidence.start//32==int(positions[i]))
            if i<4:need(h.query(req(h,z[i:i+1],serial=20000+i,target=999999,length=16)).evidence.start==e.start,'script target leak')
        arms[label]={'target_hit1':hits/len(test),'shuffled_query_hit1':donorhits/len(test),'exhaustive_target_hit1':float((best==positions).float().mean()),'exhaustive_target_hit8':float((ranks<=8).float().mean()),'exhaustive_target_rank_p50':float(ranks.float().median()),'hierarchy_leaf_top1_agreement':leafhits/len(test),'max_nodes':max(nodes),'exact_payloads':exact,'query':quant(lat),'validate':quant(val),'selected':result,'target_ranks':ranks.tolist()}
    ap=[];g=torch.Generator().manual_seed(SEED+2)
    for i in range(append):
        b=torch.randint(256,(1,1),generator=g);prev=h.stats['page_encodes'];v,us=timed(lambda:h.append_committed(b));ap.append(us);need(h.stats['page_encodes']==prev+1 and h.read_exact(v.watermark-1,v.watermark)[0]==bytes([int(b)]),'tail')
    return {'prefill_s':pre/1e6,'tensor_bytes':h.tensor_bytes(),'arms':arms,'append':quant(ap),'stats':h.stats,'capacity_bytes':x.numel(),'scope':'held-out preceding-page address diagnostic, actual OODA initial APRA latents; frozen checkpoint, mixed natural/random distractors; no semantic or predictive utility claim'}
