"""R72E: inference-only record-count extrapolation, no model changes.
Externally staged record and question boundaries. Counterfactual quartet controls.
"""
import random,hashlib
import torch
from torch.nn import functional as F
from . import binding as B
from . import record_binding as E
from . import payload_binding as P
from . import language_task as L
from . import header as H
from . import prompt_substrate as S
from elpis_tower.components.hqr.core.attention import retrieve_message
from .composition_task import need


def population(fresh):
    out={n:[] for n in (2,4,8)}
    for i in range(0,len(fresh),4):
        quartet=fresh[i:i+4]; rng=random.Random(720501+i)
        facts,_=E.records(quartet[0]); names=[s.split(' ')[0] for s in facts];colors=[s.split(' ')[3] for s in facts]
        dn=[x for x in B.NAMES if x not in names];dc=[x for x in B.COLORS if x not in colors];rng.shuffle(dn);rng.shuffle(dc)
        # Shared distractor identities and values across the entire matched quartet.
        distractors=[f'{a} has a {b} card.' for a,b in zip(dn,dc)]
        order=list(range(8));rng.shuffle(order)
        for n in out:
            perm=[x for x in order if x<n] if n>2 else [0,1]
            for r in quartet:
                base,_=E.records(r);allfacts=base+distractors[:n-2]; f=[allfacts[j] for j in perm]
                question=r['prompt'].split(' What color is ',1)[1]
                prompt=' '.join(f)+' What color is '+question
                route=perm.index(r['route']);ix=len(L.wire(prompt).encode())-len("'s card?\nAssistant: ".encode())
                need(len(L.wire(prompt).encode())<=256 and len(f)==n,'record scaling bound')
                need(f[route].startswith(question.split("'s card?")[0]+' ') and (' '+r['reference']+' ') in f[route],'route authority')
                out[n].append(dict(r,prompt=prompt,route=route,facts=f,anchor_ix=ix,base_prompt=r['prompt'],base_facts=base,base_route=r['route']))
    for n,rr in out.items():
        need(len({r['prompt'] for r in rr})==len(rr),'duplicate prompts')
        for i in range(0,len(rr),4):
            a,b,c,d=rr[i:i+4];need(a['facts']==b['facts'] and c['facts']==d['facts'],'query isolation');need(a['route']==c['route'] and b['route']==d['route'],'swap route isolation')
    return out


def prepare(m,batch,iv):
    ps=[r['base_prompt'] if iv=='BANK_ONLY' else r['prompt'] for r in batch]
    fs=[r['base_facts'] if iv=='PROMPT_ONLY' else r['facts'] for r in batch]
    ix=[len(L.wire(p).encode())-len("'s card?\nAssistant: ".encode()) for p in ps]
    x=torch.tensor([[256,*L.wire(p).encode()] for p in ps]);h,s=H.hidden(m,x)
    a=h[torch.arange(len(batch)),torch.tensor(ix)]
    n=len(fs[0]);bank=S.enroll(m,[torch.tensor(list(f.encode()),dtype=torch.long) for ff in fs for f in ff]);need(bank[0].shape[1]==1 and bool(bank[-1].all()),'record page geometry');bank=tuple(t.reshape(len(batch),n,*t.shape[2:]) for t in bank)
    lab=torch.tensor([r['base_route'] if iv=='PROMPT_ONLY' else r['route'] for r in batch]);return h,s,a,bank,lab

@torch.no_grad()
def assess(m,rows,iv='FULL',cap=12):
    m.eval();exact=[];opposite=route_correct=eos=first=0;outputs=set();mass=0.;entropy=0.;margin=0.
    for i in range(0,len(rows),4):
        batch=rows[i:i+4];h,s,a,bank,lab=prepare(m,batch,iv)
        if iv=='SWAP_BANK':bank=tuple(t[[2,3,0,1]] for t in bank)
        if iv=='SWAP_ANCHOR':a=a[[1,0,3,2]]
        score=E.scores(m,a,bank);weights=score.softmax(-1);route_correct+=int((score.argmax(-1)==lab).sum());mass+=float(weights.gather(1,lab[:,None]).sum());entropy+=float((-(weights*weights.clamp_min(1e-30).log2()).sum(-1)).sum());margin+=float((score.gather(1,lab[:,None]).squeeze(1)-score.masked_fill(F.one_hot(lab,score.shape[-1]).bool(),-torch.inf).amax(-1)).sum())
        if iv=='ORACLE':weights=F.one_hot(lab,score.shape[-1]).to(score.dtype)
        d,k,v,live=bank;q=m.read_q(a);alpha=(torch.einsum('br,bnkr->bnk',q,k)*m.rank**-.5).softmax(-1);msg=torch.einsum('bn,bnr->br',weights,retrieve_message(alpha,v));ctx=m.to_z(msg)[:,None,:]
        if iv=='ZERO_BANK':ctx=torch.zeros_like(ctx)
        z=h[:,-1:];outs=[bytearray() for _ in batch];done=[False]*4;ended=[False]*4
        for step in range(cap+1):
            ks=m.readout(z+ctx)[:,-1].argmax(-1).tolist();feed=[]
            for j,k in enumerate(ks):
                if not done[j]:
                    if k==257:ended[j]=True;done[j]=True
                    elif not 0<=k<256 or step==cap:done[j]=True
                    else:outs[j].append(k)
                feed.append(k if not done[j] else 0)
            if all(done):break
            z=m.encode(torch.tensor(feed)[:,None],s)
        for r,o,e in zip(batch,outs,ended):
            b=bytes(o);target=r['reference'].encode();exact.append(e and b==target);opposite+=int(e and b==r['other'].encode());eos+=int(e);first+=int(b[:1]==target[:1]);outputs.add(b)
    n=len(rows);return {'cases':n,'exact':sum(exact),'opposite_exact':opposite,'first_byte':first,'eos':eos,'route_correct':route_correct,'quartets':sum(all(exact[i:i+4]) for i in range(0,n,4)),'distinct_outputs':len(outputs),'mean_target_mass':mass/n,'mean_entropy_bits':entropy/n,'mean_target_margin':margin/n}


def run(A,m,opt,p,cp,training,panels,fresh_panels,R,D,V,C,rows,oldtest,newtest,seed,data,rec,emit,cycles=64,train_groups=64,test_groups=32,cap=224,strict=False):
    pop,desc=E.population(train_groups,test_groups);data['binding_population']=desc
    fresh,fd=P.fresh_population(pop,test_groups);data['fresh_binding_population']=fd
    orig=P.schedule(A,p,cp,rows,pop,seed,cycles,0);new=P.schedule(A,p,cp,rows,pop,seed,cycles,720400)
    out={'base_sha':V.digest_model(m),'replay_schedule':orig[-1],'continuation_schedule':new[-1]};rec['binding']=out
    if strict:
        ref=A.R72A_REF[str(seed)];need(out['base_sha']==ref['base_sha'] and all(orig[-1][k]==ref[k] for k in orig[-1]),'R72C exact schedule authority');need(desc==A.R72C_POP,'R72C population authority');need(fd==A.R72D_FRESH,'R72D fresh authority');need(new[-1]==A.R72D_REF[str(seed)]['schedule'],'R72D continuation schedule')
    out['replay']=P.train_arm(A,m,opt,p,training,R,D,V,rows,pop,seed,data,emit,'ROUTE',orig,cycles,'route_replay')
    if strict:need(out['replay']['final_sha']==A.R72C_ROUTE_REF[str(seed)],'R72C ROUTE weight digest mismatch')
    out['selected']=P.train_arm(A,m,opt,p,training,R,D,V,rows,pop,seed,data,emit,'REPLAY',new,cycles,'payload')
    if strict:need(out['selected']['final_sha']==A.R72D_REF[str(seed)]['weight'],'R72D REPLAY weight digest mismatch')
    out['selected_verified']=bool(strict);base=E.assess(m,fresh);out['baseline_fresh']=base
    if strict:need(base['exact']==A.R72D_REF[str(seed)]['exact'],'R72D fresh exact regression')
    cohorts=population(fresh);data['scale_population']={str(n):{'cases':len(rr),'sha256':L.digest(rr),'max_prompt_bytes':max(len(L.wire(r['prompt']).encode()) for r in rr)} for n,rr in cohorts.items()}
    out['scale']={}
    for n,rr in cohorts.items():
        panel=out['scale'][str(n)]={}
        for iv in ('FULL','ORACLE','SWAP_BANK','SWAP_ANCHOR','ZERO_BANK')+(('BANK_ONLY','PROMPT_ONLY') if n>2 else ()):
            panel[iv]=assess(m,rr,iv);emit('RECORD_SCALE',{'seed':seed,'records':n,'intervention':iv,**panel[iv]})
        if n==2:need(all(panel['FULL'][k]==base[v] for k,v in [('exact','exact'),('eos','eos'),('route_correct','route_correct'),('first_byte','first_byte')]),'two-record parity')
    need(V.digest_model(m)==out['selected']['final_sha'],'evaluation mutated weights')
