"""Bounded, offline calibration of a six-coordinate ingress; no weights saved."""
import math,random,hashlib,struct
import torch
from torch.nn import functional as F
TASKS=('temp','chx','joint')
QUESTIONS=("Will the temporal observation six steps ahead be greater than zero?", "In the supplied relation, is state zero reachable from state zero?", "Are both the temporal observation six steps ahead positive and state zero reachable from state zero?")
FAMILIES=('periodic','modulated','ar','regime')
ARMS=('none','fixed','learned','temp_only','chx_only','shuffled')
SEED=20261214
EPOCHS=8
BATCH=8

def need(ok,msg):
    if not ok: raise RuntimeError(msg)

def sha(x):return hashlib.sha256(x).hexdigest()

def trajectory(rng,family):
    # Generate the full world before revealing its first 512 samples. No model output used.
    for _ in range(32):
        a=rng.uniform(.25,.85); p=rng.uniform(0,2*math.pi); w=rng.uniform(.045,.20); m=rng.uniform(-.45,.45)
        if family=='periodic': x=[m+a*math.sin(w*i+p) for i in range(518)]
        elif family=='modulated': x=[m+a*(.7+.3*math.sin(i*.013+p))*math.sin(w*i+p+.00007*i*i) for i in range(518)]
        elif family=='ar':
            x=[rng.uniform(-.5,.5)];rho=rng.uniform(.84,.98)
            for i in range(1,518): x.append(m+rho*(x[-1]-m)+rng.uniform(-.12,.12))
        else:
            boundary=rng.randint(465,505); offset=rng.uniform(-.7,.7)
            x=[m+a*math.sin(w*i+p)+(offset if i>=boundary else 0.) for i in range(518)]
        if abs(x[517])>=.06:
            # Mirror pairs enforce exact label balance. This is a designed synthetic sample.
            return [v*(1 if x[517]>0 else -1) for v in x]
    raise RuntimeError('bounded world generation exhausted')

def population(split):
    need(split in ('train','test'),'split')
    rng=random.Random(SEED+(0 if split=='train' else 100003));rows=[]
    for fi,family in enumerate(FAMILIES):
        codes=[2*fi,2*fi+1,8+2*fi,9+2*fi];cp=codes[:];cn=codes[:];rng.shuffle(cp);rng.shuffle(cn)
        for j in range(4):
            base=trajectory(rng,family)
            for sign,code in ((1,cp[j]),(-1,cn[j])):
                x=[sign*v for v in base];raw=struct.pack('<512f',*x[:512]);future=x[517]
                y=int(future>0);b=int(bool(code&8))
                rows.append(dict(split=split,family=family,case=f'{split}:{family}:{j}:{sign}',history=raw,history_sha256=sha(raw),future=future,code=code,labels=(y,b,y&b),persistence=int(x[511]>0)))
    rng.shuffle(rows)
    need(len(rows)==32 and len({r['history_sha256'] for r in rows})==32,'distinct histories')
    need([sum(r['labels'][j] for r in rows) for j in range(3)]==[16,16,8],'label balance')
    for f in FAMILIES:need([sum(r['labels'][j] for r in rows if r['family']==f) for j in range(3)]==[4,4,2],'family balance')
    need({r['code'] for r in rows}==set(range(16)),'relation coverage')
    return rows

def walsh(device):
    return torch.tensor([[(-1. if ((i & (k+1)).bit_count() & 1) else 1.) for i in range(768)] for k in range(6)],device=device,dtype=torch.float32)

def forward(model,chain,batch,coords,W):
    # Same stage-2 prior-token handoff as R10C2; no final-logit intervention.
    lp=batch['latent_positions']; ap=batch['answer_position']; n=int(batch['seq_lengths'].max()); ids=batch['input_ids'][:,:n];mask=batch['attention_mask'][:,:n]
    idx=torch.arange(ids.shape[0],device=ids.device);need(lp.shape==(ids.shape[0],4),'latent geometry')
    d=coords@W/(6**.5);rms=d.square().mean(-1,keepdim=True).clamp_min(1e-12).sqrt();d=d/rms.clamp_min(1.)
    original=chain._forward_blocks; calls=0
    def edit(m,x,am):
        nonlocal calls
        h=original(m,x,am);j=calls;calls+=1
        if j==2:
            pos=lp[:,j]-1;z=h[idx,pos,:];v=.125*z.float().square().mean(-1,keepdim=True).clamp_min(1e-12).sqrt()*d
            h=h.clone();h[idx,pos,:]=z+v.to(z.dtype)
        return h
    chain._forward_blocks=edit
    try:out=chain.v5_chain_forward(model,ids,latent_positions=lp,attention_mask=mask,k_steps=4)
    finally:chain._forward_blocks=original
    need(calls==5,'handoff count');return out.final_logits[idx,ap,:]

def metrics(labels,preds,losses,full,rows):
    n=len(labels);need(n and len(preds)==n and len(losses)==n and len(full)==n,'metric shape')
    tp=sum(y==1 and p==1 for y,p in zip(labels,preds));tn=sum(y==0 and p==0 for y,p in zip(labels,preds));pos=sum(labels);neg=n-pos
    return dict(n=n,correct=tp+tn,accuracy=(tp+tn)/n,balanced_accuracy=.5*(tp/pos+tn/neg),positive=pos,tp=tp,tn=tn,restricted_nll=sum(losses)/n,full_vocab_correct=sum(full),family_correct={f:sum(y==p for y,p,r in zip(labels,preds,rows) if r['family']==f) for f in FAMILIES})

def oracle(rows,kind):
    out={}
    for j,t in enumerate(TASKS):
        y=[r['labels'][j] for r in rows];p=[]
        for r in rows:
            a=int(r['coords'][0][1]>0) if kind=='native' else r['persistence'];b=int(bool(r['code']&8));p.append((a,b,a&b)[j])
        tp=sum(a==b==1 for a,b in zip(y,p));tn=sum(a==b==0 for a,b in zip(y,p));out[t]=dict(n=len(y),correct=tp+tn,balanced_accuracy=.5*(tp/sum(y)+tn/(len(y)-sum(y))))
    return out

def evaluate(model,chain,builder,tok,context,rows,W,arm,token_ids,device):
    # Shuffled coordinates are explicit offline diagnostic substitutions, never native publications.
    rng=random.Random(SEED+9901);donors=list(range(len(rows)));rng.shuffle(donors)
    # A cyclic permutation in shuffled order is a guaranteed derangement.
    perm={donors[i]:donors[(i+1)%len(donors)] for i in range(len(donors))}
    result={};predictions={}
    with torch.no_grad():
        for j,t in enumerate(TASKS):
            labels=[];preds=[];losses=[];full=[]
            for start in range(0,len(rows),BATCH):
                ids=list(range(start,min(len(rows),start+BATCH)));rr=[rows[i] for i in ids];c=[]
                for i,r in zip(ids,rr):
                    v=list(rows[perm[i]]['coords'][j] if arm=='shuffled' else r['coords'][j])
                    if arm=='none':v=[0.]*6
                    if arm=='temp_only':v[2:]=[0.]*4
                    if arm=='chx_only':v[:2]=[0.]*2
                    c.append(v)
                b=builder(tok,[dict(question=QUESTIONS[j],answer=None,task='_demo') for _ in rr],max_total_len=context,inference=True,device=device)
                yy=torch.tensor([r['labels'][j] for r in rr],device=device);logits=forward(model,chain,b,torch.tensor(c,device=device),W);two=logits[:,list(token_ids)].float();need(bool(torch.isfinite(two).all()),'nonfinite evaluation');pp=two.argmax(-1)
                labels+=yy.tolist();preds+=pp.tolist();losses+=F.cross_entropy(two,yy,reduction='none').tolist();full+=(logits.argmax(-1)==torch.tensor(token_ids,device=device)[yy]).tolist()
            result[t]=metrics(labels,preds,losses,full,rows);predictions[t]=preds
    return result,predictions

def calibrate(model,chain,builder,tok,context,train,token_ids,device):
    w=torch.nn.Parameter(walsh(device));opt=torch.optim.Adam([w],lr=.03);rng=random.Random(SEED+5);items=[(i,j) for i in range(len(train)) for j in range(3)];history=[];steps=0
    for ep in range(EPOCHS):
        rng.shuffle(items);ls=0.
        for start in range(0,len(items),BATCH):
            sub=items[start:start+BATCH];b=builder(tok,[dict(question=QUESTIONS[j],answer=None,task='_demo') for i,j in sub],max_total_len=context,inference=True,device=device)
            c=torch.tensor([train[i]['coords'][j] for i,j in sub],device=device);y=torch.tensor([train[i]['labels'][j] for i,j in sub],device=device)
            opt.zero_grad(set_to_none=True);l=forward(model,chain,b,c,w)[:,list(token_ids)].float();loss=F.cross_entropy(l,y);need(bool(torch.isfinite(loss)),'nonfinite loss');loss.backward();need(w.grad is not None and bool(torch.isfinite(w.grad).all()),'projection gradient');torch.nn.utils.clip_grad_norm_([w],1.);opt.step()
            with torch.no_grad():w.clamp_(-2.,2.)
            need(bool(torch.isfinite(w).all()),'nonfinite projection');ls+=float(loss.detach())*len(sub);steps+=1
        history.append(ls/len(items))
    need(steps==96 and w.numel()==4608 and all(p.grad is None for p in model.parameters()),'training scope');return w.detach(),history,steps

def science_gates(m):
    a=m['learned'];n=m['none'];s=m['shuffled'];f=m['fixed'];t=m['temp_only'];c=m['chx_only'];g={}
    for k in TASKS:
        g[k+'_balanced_accuracy']=a[k]['balanced_accuracy']>=.75
        g[k+'_gain_over_none']=a[k]['balanced_accuracy']-n[k]['balanced_accuracy']>=.125
        g[k+'_gain_over_shuffled']=a[k]['balanced_accuracy']-s[k]['balanced_accuracy']>=.125
    g['joint_gain_over_each_lane']=a['joint']['balanced_accuracy']-max(t['joint']['balanced_accuracy'],c['joint']['balanced_accuracy'])>=.10
    g['calibration_gain_over_fixed']=sum(a[k]['balanced_accuracy']-f[k]['balanced_accuracy'] for k in TASKS)/3>=.05
    return g
