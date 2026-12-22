"""Frozen checkpoint, captured-coordinate diagnostic; no new native calls or persisted weights."""
from original_science import *
def forward(model,chain,batch,coords,W,gain):
    # Same stage-2 prior-token handoff as R10C2; no final-logit intervention.
    lp=batch['latent_positions']; ap=batch['answer_position']; n=int(batch['seq_lengths'].max()); ids=batch['input_ids'][:,:n];mask=batch['attention_mask'][:,:n]
    idx=torch.arange(ids.shape[0],device=ids.device);need(lp.shape==(ids.shape[0],4),'latent geometry')
    d=coords@W/(6**.5);rms=d.square().mean(-1,keepdim=True).clamp_min(1e-12).sqrt();d=d/rms.clamp_min(1.)
    original=chain._forward_blocks; calls=0
    def edit(m,x,am):
        nonlocal calls
        h=original(m,x,am);j=calls;calls+=1
        if j==2:
            pos=lp[:,j]-1;z=h[idx,pos,:];v=gain*z.float().square().mean(-1,keepdim=True).clamp_min(1e-12).sqrt()*d
            h=h.clone();h[idx,pos,:]=z+v.to(z.dtype)
        return h
    chain._forward_blocks=edit
    try:out=chain.v5_chain_forward(model,ids,latent_positions=lp,attention_mask=mask,k_steps=4)
    finally:chain._forward_blocks=original
    need(calls==5,'handoff count');return out.final_logits[idx,ap,:]


def train_curve(model,chain,builder,tok,context,train,token_ids,device,gain,epochs=32):
    w=torch.nn.Parameter(walsh(device));opt=torch.optim.Adam([w],lr=.03);rng=random.Random(SEED+5)
    items=[(i,j) for i in range(len(train)) for j in range(3)];history=[];snap={};steps=0;stats=[]
    for ep in range(epochs):
        rng.shuffle(items);ls=0.;gn=0.;sat=0.;num=0
        for start in range(0,len(items),BATCH):
            sub=items[start:start+BATCH];b=builder(tok,[dict(question=QUESTIONS[j],answer=None,task='_demo') for i,j in sub],max_total_len=context,inference=True,device=device)
            c=torch.tensor([train[i]['coords'][j] for i,j in sub],device=device);y=torch.tensor([train[i]['labels'][j] for i,j in sub],device=device)
            opt.zero_grad(set_to_none=True);l=forward(model,chain,b,c,w,gain)[:,list(token_ids)].float();loss=F.cross_entropy(l,y);need(bool(torch.isfinite(loss)),'loss');loss.backward();need(w.grad is not None and bool(torch.isfinite(w.grad).all()),'grad')
            gn+=float(torch.nn.utils.clip_grad_norm_([w],1.));opt.step()
            with torch.no_grad():
                w.clamp_(-2.,2.);d=c@w/(6**.5);sat+=int((d.square().mean(-1)>1.).sum());num+=len(sub)
            need(bool(torch.isfinite(w).all()),'weights finite');ls+=float(loss.detach())*len(sub);steps+=1
        history.append(ls/len(items));stats.append(dict(grad_norm_mean=gn/(len(items)//BATCH),rms_cap_fraction=sat/num,entry_clip_fraction=float((w.detach().abs()>=2.).float().mean())))
        if ep+1 in (8,16,32,epochs):snap[ep+1]=w.detach().clone()
    need(steps==epochs*12 and w.numel()==4608 and all(p.grad is None for p in model.parameters()),'training scope')
    return snap,history,stats,steps

def score(model,chain,builder,tok,context,rows,W,gain,arm,token_ids,device):
    rng=random.Random(SEED+9901);donors=list(range(len(rows)));rng.shuffle(donors);perm={donors[i]:donors[(i+1)%len(donors)] for i in range(len(donors))};result={}
    with torch.no_grad():
        for j,t in enumerate(TASKS):
            margins=[];labels=[];losses=[];full=[]
            for start in range(0,len(rows),BATCH):
                ids=list(range(start,min(len(rows),start+BATCH)));rr=[rows[i] for i in ids];c=[]
                for i,r in zip(ids,rr):
                    v=list(rows[perm[i]]['coords'][j] if arm=='shuffled' else r['coords'][j])
                    if arm=='none':v=[0.]*6
                    if arm=='temp_only':v[2:]=[0.]*4
                    if arm=='chx_only':v[:2]=[0.]*2
                    if arm=='routed' and j==0:v[2:]=[0.]*4
                    if arm=='routed' and j==1:v[:2]=[0.]*2
                    c.append(v)
                b=builder(tok,[dict(question=QUESTIONS[j],answer=None,task='_demo') for _ in rr],max_total_len=context,inference=True,device=device)
                yy=torch.tensor([r['labels'][j] for r in rr],device=device);logits=forward(model,chain,b,torch.tensor(c,device=device),W,gain);two=logits[:,list(token_ids)].float();need(bool(torch.isfinite(two).all()),'eval finite')
                labels+=yy.tolist();margins+=(two[:,1]-two[:,0]).tolist();losses+=F.cross_entropy(two,yy,reduction='none').tolist();full+=(logits.argmax(-1)==torch.tensor(token_ids,device=device)[yy]).tolist()
            result[t]=dict(labels=labels,margins=margins,losses=losses,full=full)
    return result

def summarize(q,rows,threshold=0.):
    y=q['labels'];m=q['margins'];p=[int(x>threshold) for x in m];pos=[x for x,g in zip(m,y) if g];neg=[x for x,g in zip(m,y) if not g];need(pos and neg and all(math.isfinite(x) for x in m),'score shape')
    r=metrics(y,p,q['losses'],q['full'],rows);r.update(auc=sum((a>b)+.5*(a==b) for a in pos for b in neg)/(len(pos)*len(neg)),positive_margin_mean=sum(pos)/len(pos),negative_margin_mean=sum(neg)/len(neg),margin_min=min(m),margin_max=max(m),threshold=threshold,predicted_positive=sum(p));return r

def train_threshold(q,rows):
    v=sorted(set(q['margins']));c=[0.,v[0]-1.,v[-1]+1.]+[(a+b)/2 for a,b in zip(v,v[1:])];return max(c,key=lambda t:(summarize(q,rows,t)['balanced_accuracy'],-abs(t),-t))

def comparison(model,chain,builder,tok,context,train,test,token_ids,device):
    reports={};raw={};fixed=walsh(device)
    # No held-out scores used to select optimization or thresholds. All arms fixed before running.
    candidates={}
    for gain in (.125,.25):
        snap,loss,stats,steps=train_curve(model,chain,builder,tok,context,train,token_ids,device,gain)
        reports[str(gain)]=dict(loss=loss,stats=stats,steps=steps)
        for ep in (8,16,32):candidates[f'g{gain}_e{ep}']=(snap[ep],gain)
    def evaluate_pair(name,w,gain,arm):
        tr=score(model,chain,builder,tok,context,train,w,gain,arm,token_ids,device)
        te=score(model,chain,builder,tok,context,test,w,gain,arm,token_ids,device)
        raw[name]=dict(train=tr,test=te)
        return {t:dict(train=summarize(tr[t],train),test=summarize(te[t],test),train_threshold_test=summarize(te[t],test,train_threshold(tr[t],train))) for t in TASKS}
    out={name:evaluate_pair(name,fixed,.125,name) for name in ('none','fixed')}
    for name,(w,gain) in candidates.items():
        out[name]=evaluate_pair(name,w,gain,'learned')
        if name.endswith('_e32'):
            for arm in ('temp_only','chx_only','shuffled'):
                k=name+'_'+arm;out[k]=evaluate_pair(k,w,gain,arm)
    return out,reports,raw
