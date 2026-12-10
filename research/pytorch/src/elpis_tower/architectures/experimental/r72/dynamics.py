"""R70A bounded language dynamics/capacity witness; no runtime modifications.
All reference-prefix forcing and sampling are diagnostic, never production logic.
"""
import math, hashlib, json
import torch
from torch.nn import functional as F
from . import language_task as L
from . import conditional as P
from .composition_task import need

CAP=224
PREFIXES=(0,8,32,'full_minus_one','full')
OFFSETS=(0,8,16,32,64,96,128)

def prefill(m,row,prefix=b''):
    inp=torch.tensor([[256,*L.wire(row['prompt']).encode(),*prefix]])
    s=m.new_state(1)
    for c in inp.split(m.g.chunk,1):z=m.encode(c,s)
    need(s.position==inp.shape[1],'real byte position')
    return z[:,-1],s

def step(m,s,k):
    pos=s.position;z=m.encode(torch.tensor([[k]]),s)[:,-1]
    need(s.position==pos+1,'decode position');return z

def js(a,b):
    x=a.double().log_softmax(-1);y=b.double().log_softmax(-1)
    q=torch.logaddexp(x,y)-math.log(2)
    return max(0.,float(.5*((x.exp()*(x-q)).sum()+(y.exp()*(y-q)).sum()))/math.log(2))

def dist(a,b):
    x=torch.cat([v.flatten().double() for v in a]);y=torch.cat([v.flatten().double() for v in b]);return float((x-y).norm()/(.5*(x.norm()+y.norm())+1e-12))

@torch.no_grad()
def rollout(m,row,cap=CAP,prefix=0,temperature=0.,seed=0,donor=None):
    gold=row['reference'].encode();n= min(prefix,len(gold)) if isinstance(prefix,int) else len(gold)-int(prefix=='full_minus_one')
    need(0<=n<=len(gold)<=cap,'reference/prefix extent');z,s=prefill(m,donor or row,gold[:n]);out=bytearray();eos=False;invalid=False;limit=False
    rng=torch.Generator().manual_seed(seed);eos_probs=[];ent=[]
    for _ in range(cap-n+1):
        logits=m.readout(z)[0];pr=logits.softmax(-1);need(bool(torch.isfinite(pr).all()),'nonfinite predictive distribution')
        eos_probs.append(float(pr[257]));ent.append(float(-(pr*pr.clamp_min(1e-30).log2()).sum()))
        k=int(logits.argmax()) if temperature==0 else int(torch.multinomial((logits/temperature).softmax(-1),1,generator=rng))
        if k==257:eos=True;break
        if not 0<=k<256:invalid=True;break
        if n+len(out)==cap:limit=True;break
        out.append(k);z=step(m,s,k)
    b=bytes(out);full=gold[:n]+b;grams=[b[i:i+8] for i in range(max(0,len(b)-7))]
    try:full.decode('utf-8','strict');utf8=True
    except UnicodeError:utf8=False
    overlap=0
    for a,c in zip(b,gold[n:]):
        if a!=c:break
        overlap+=1
    return {'prefix_bytes':n,'free_bytes':len(b),'eos':eos,'invalid':invalid,'cap':limit,'exact':eos and full==gold,'utf8':utf8,'repeat8':1-len(set(grams))/len(grams) if grams else None,'first_free_correct':overlap>0 if n<len(gold) else eos and not b,'correct_free_prefix_bytes':overlap,'first_eos_prob':eos_probs[0],'max_eos_prob':max(eos_probs),'mean_entropy_bits':sum(ent)/len(ent),'output_sha':hashlib.sha256(full).hexdigest(),'preview':full[:72].decode('utf-8','replace')}

def aggregate(rows):
    need(bool(rows),'empty rollout aggregate');n=len(rows);rep=[x['repeat8'] for x in rows if x['repeat8'] is not None]
    return {'cases':n,**{k:sum(x[k] for x in rows) for k in ('eos','invalid','cap','exact','utf8','first_free_correct')},'mean_free_bytes':sum(x['free_bytes'] for x in rows)/n,'mean_correct_free_prefix_bytes':sum(x['correct_free_prefix_bytes'] for x in rows)/n,'mean_repeat8':sum(rep)/len(rep) if rep else None,'repeat8_eligible':len(rep),'distinct_outputs':len(set(x['output_sha'] for x in rows)),'mean_first_eos_prob':sum(x['first_eos_prob'] for x in rows)/n,'mean_max_eos_prob':sum(x['max_eos_prob'] for x in rows)/n,'mean_entropy_bits':sum(x['mean_entropy_bits'] for x in rows)/n,'previews':[x['preview'] for x in rows[:2]]}

@torch.no_grad()
def teacher(m,rows):
    n=correct=eos_top1=0;loss=0.;rank_sum=eos_p=0.;rank_max=0;all_answer=0
    for row in rows:
        gold=list(row['reference'].encode());z,s=prefill(m,row);h=[z]
        # Single-byte teacher forcing, same recurrent update geometry as autonomous decoding.
        for k in gold:h.append(step(m,s,k))
        log=m.readout(torch.stack(h,1))[0];target=torch.tensor([*gold,257]);v=log.argmax(-1).eq(target)
        n+=len(gold);correct+=int(v[:-1].sum());all_answer+=int(v.all());eos_top1+=int(v[-1]);loss+=float(F.cross_entropy(log[:-1],target[:-1],reduction='sum'))
        rank=1+int((log[-1]>log[-1,257]).sum());rank_sum+=rank;rank_max=max(rank_max,rank);eos_p+=float(log[-1].softmax(-1)[257])
    return {'cases':len(rows),'response_bytes':n,'response_top1':correct,'response_bpb':loss/n/math.log(2),'all_teacher_positions_correct_including_eos':all_answer,'eos_top1':eos_top1,'mean_eos_rank':rank_sum/len(rows),'max_eos_rank':rank_max,'mean_eos_probability':eos_p/len(rows)}

@torch.no_grad()
def trace(m,rows,cap=128):
    """Keep the input continuation identical in each prompt pair. Only prompt differs."""
    pairs=P.pairs(rows,True);out={mode:{str(t):{'cases':0,'js_bits':0.,'cell_distance':0.,'tail_distance':0.,'top1_disagree':0} for t in OFFSETS} for mode in ('REFERENCE','SELF')}
    for i,j in pairs:
        for a,b in ((i,j),(j,i)):
            for mode in out:
                z,s=prefill(m,rows[a]);w,v=prefill(m,rows[b]);need(s.position==v.position,'matched prompt positions');gold=rows[a]['reference'].encode()
                for t in range(cap+1):
                    x=m.readout(z)[0];y=m.readout(w)[0]
                    if t in OFFSETS:
                        q=out[mode][str(t)];q['cases']+=1;q['js_bits']+=js(x,y);q['cell_distance']+=dist(s.cells,v.cells);q['tail_distance']+=dist(s.tails,v.tails);q['top1_disagree']+=int(x.argmax()!=y.argmax())
                    if t==cap or (mode=='REFERENCE' and t==len(gold)):break
                    k=gold[t] if mode=='REFERENCE' else int(x.argmax())
                    if not 0<=k<256:break
                    z=step(m,s,k);w=step(m,v,k)
    for mode in out.values():
        for q in mode.values():
            for k in ('js_bits','cell_distance','tail_distance'):q[k]=q[k]/q['cases'] if q['cases'] else None
    return {'pairs':len(pairs),'measurements':out}

@torch.no_grad()
def evaluate(m,rows,seed,cap=CAP,full=True):
    m.eval();out={'teacher':teacher(m,rows)}
    panel=rows[:16]
    out['greedy_prefix']={str(p):aggregate([rollout(m,r,cap,p) for r in panel]) for p in (PREFIXES if full else (0,'full'))}
    if full:
        out['sampling']={str(temp):aggregate([rollout(m,r,cap,0,temp,seed+1009*i+rep) for i,r in enumerate(panel) for rep in range(2)]) for temp in (.8,1.)}
        out['prompt_trace']=trace(m,rows)
    return out

def select(train,n_pairs=8):
    pairs=P.pairs(train,True)
    pairs.sort(key=lambda ij:(max(len(train[i]['reference'].encode()) for i in ij),sum(len(train[i]['reference'].encode()) for i in ij),ij))
    need(len(pairs)>=n_pairs,'insufficient exact-length train pairs for capacity witness')
    ids=[i for ij in pairs[:n_pairs] for i in ij];need(len(set(ids))==2*n_pairs,'capacity witness duplicate')
    return ids,[train[i] for i in ids]

def fit(A,m,train,test,seed,data,emit,steps=256,n_pairs=8):
    ids,rows=select(train,n_pairs);need(len(rows)%4==0,'capacity batch geometry')
    need(not ({L.norm(x['prompt']) for x in rows}&{L.norm(x['prompt']) for x in test}),'capacity train/test prompt overlap');need(not ({L.norm(x['reference']) for x in rows}&{L.norm(x['reference']) for x in test}),'capacity train/test response overlap')
    gen=torch.Generator().manual_seed(seed+700101);spec=[]
    while len(spec)<steps:spec.extend(torch.randperm(len(rows),generator=gen).reshape(-1,4).tolist())
    spec=spec[:steps];out={'ids_sha':L.digest(ids),'population_sha':L.digest(rows),'order_sha':L.digest(spec),'cases':len(rows),'unique_response_bytes':sum(len(x['reference'].encode()) for x in rows),'updates':0,'exposures':0,'response_byte_exposures':0,'objective':'response+EOS CE; ordinary teacher forcing; no negative prompts or synthetic replay','initial':evaluate(m,rows,seed,full=False),'initial_attribution':P.attribution(m,rows),'snapshots':{}}
    opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.01)
    for j,ii in enumerate(spec,1):
        m.train();opt.zero_grad(set_to_none=True);batch=[rows[i] for i in ii];x,y,pm,am,em=L.pack(batch);log,s=L.forward(m,x)
        loss=F.cross_entropy(log[am|em],y[am|em]);need(bool(torch.isfinite(loss)),'capacity loss');loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
        data['optimizer_updates']+=1;data['capacity_updates']+=1;out['updates']+=1;out['exposures']+=len(ii);out['response_byte_exposures']+=int(am.sum())
        if j==1 or j%32==0 or j==steps:emit('CAPACITY_TRAIN',{'seed':seed,'update':j,'loss':float(loss.detach())})
        if j in (64,128,256) or j==steps:
            m.eval();out['snapshots'][str(j)]={'last_batch_loss':float(loss.detach()),'teacher':teacher(m,rows),'greedy':aggregate([rollout(m,r) for r in rows])}
    need(out['updates']==steps and out['exposures']==4*steps,'capacity census')
    out['final_attribution']=P.attribution(m,rows);out['heldout_after']=evaluate(m,test,seed,full=False)
    return out
