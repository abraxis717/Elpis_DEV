"""R72F: zero-new-learning linguistic geometry witness. All boundaries staged.
Labels are used solely for diagnostic scoring and oracle routing, never FULL.
"""
import itertools, random, re
import torch
from torch.nn import functional as F
from . import binding as B
from . import record_binding as E
from . import payload_binding as P
from . import record_scale as X
from . import language_task as L
from . import header as H
from . import prompt_substrate as S
from .composition_task import need
from elpis_tower.components.hqr.core.attention import retrieve_message

# Same-width lexical panel uses colloquial possession (got); interpret separately.
FACTS={'base':'{n} has a {c} card.', 'lexical':'{n} got a {c} card.',
       'length':'{n} owns a {c} card.', 'order':"{n}'s card is {c}."}
QUERIES={'base':('What color is ',"'s card?"),
         'prefix':('Which color is ',"'s card?"),
         'suffix':('What color is ',"'s card, exactly?"),
         'order':('Tell me the color of ',"'s card.")}
PANELS={'BASE':('base','base'), 'FACT_LEXICAL':('lexical','base'),
        'FACT_LENGTH':('length','base'), 'FACT_ORDER':('order','base'),
        'QUERY_PREFIX':('base','prefix'), 'QUERY_SUFFIX':('base','suffix'),
        'QUERY_ORDER':('base','order'), 'BOTH':('length','prefix')}
IVS=('FULL','ORACLE','SWAP_BANK','SWAP_ANCHOR','ZERO_BANK','BASE_BANK','BASE_ANCHOR','BASE_BOTH')
GATES={'exact':.90,'route_correct':.95,'quartets':.80,'eos':.95,'bank_reverse':.90,'anchor_reverse':.90}

def group_key(rr):
    return frozenset(tuple(e) for r in rr for e in r['edges'])

def fresh_groups(pop,fresh,n):
    used={group_key(rr[i:i+4]) for rr in [*pop.values(),fresh] for i in range(0,len(rr),4)}
    pool=list(itertools.product(itertools.combinations(B.NAMES,2),itertools.combinations(B.COLORS,2)))
    random.Random(720601).shuffle(pool)
    pool=[g for g in pool if frozenset(itertools.product(*g)) not in used]
    unseen=set(itertools.product(B.NAMES,B.COLORS));out=[]
    for i in range(n):
        j=max(range(len(pool)),key=lambda j:len(unseen&set(itertools.product(*pool[j])))) if unseen else 0
        names,colors=pool.pop(j);unseen-=set(itertools.product(names,colors));rev=bool(i%2)
        out.extend(dict(r,route=(k%2)^int(rev)) for k,r in enumerate(B.group_rows((*names,*colors,rev),'base')))
    need(not any(group_key(out[i:i+4]) in used for i in range(0,len(out),4)),'fresh combination overlap')
    need(n!=32 or not unseen,'fresh edge coverage')
    return out

def audit(r,ft,qt):
    # Independently parse only in population admission, never model inference.
    raw=L.wire(r['prompt']).encode();facts=r['facts'];spans=r['spans'];ix=r['anchor_ix']
    need(len(raw)<=256 and len(facts)==len(spans)==2,'prompt bound')
    pats={'base':r"(\w+) has a (\w+) card\.", 'lexical':r"(\w+) got a (\w+) card\.",
          'length':r"(\w+) owns a (\w+) card\.", 'order':r"(\w+)'s card is (\w+)\."}
    edges=[];cursor=len(b'User: ')
    for f,(lo,hi) in zip(facts,spans):
        need(lo==cursor and raw[lo:hi]==f.encode() and 3<=hi-lo<=32,'record span authority')
        match=re.fullmatch(pats[ft],f);need(match is not None,'fact grammar');edges.append(match.groups());cursor=hi+1
    pre,suf=QUERIES[qt];q=r['prompt'][cursor-len(b'User: '):]
    match=re.fullmatch(re.escape(pre)+r'(\w+)'+re.escape(suf),q);need(match is not None,'question grammar')
    name=match.group(1);end=cursor+len(pre.encode())+len(name.encode())
    need(ix==end and raw[ix-len(name):ix]==name.encode(),'BOS/name-end authority')
    need(set(edges)=={tuple(e) for e in r['edges']} and edges[r['route']]==(name,r['reference']) and edges[1-r['route']][1]==r['other'],'semantic/route authority')

def population(pop,fresh,n=32):
    src=fresh_groups(pop,fresh,n);out={}
    for panel,(ft,qt) in PANELS.items():
        rr=[]
        for r in src:
            fs,_=E.records(r);edges=[(f.split()[0],f.split()[3]) for f in fs];name=edges[r['route']][0]
            facts=[FACTS[ft].format(n=a,c=b) for a,b in edges];pre,suf=QUERIES[qt]
            prompt=' '.join(facts)+' '+pre+name+suf
            cursor=len(b'User: ');spans=[]
            for f in facts:
                end=cursor+len(f.encode());spans.append((cursor,end));cursor=end+1
            row=dict(r,prompt=prompt,facts=facts,spans=spans,anchor_ix=cursor+len(pre.encode())+len(name.encode()))
            audit(row,ft,qt);rr.append(row)
        need(len({r['prompt'] for r in rr})==len(rr),'duplicate panel prompt')
        for i in range(0,len(rr),4):
            a,b,c,d=rr[i:i+4];need(a['facts']==b['facts'] and c['facts']==d['facts'],'query isolation');need(a['route']==c['route'] and b['route']==d['route'] and a['route']!=b['route'],'quartet route');need(a['reference']==d['reference'] and b['reference']==c['reference'] and a['reference']!=b['reference'],'quartet reversal');need(len({len(L.wire(r['prompt']).encode()) for r in (a,b,c,d)})==1,'quartet extent')
        out[panel]=rr
    for k,rr in out.items():
        need(all((r['edges'],r['reference'],r['route'])==(b['edges'],b['reference'],b['route']) for r,b in zip(rr,out['BASE'])),'matched semantics')
    need(all(r['prompt']==b['prompt'] and r['anchor_ix']==E.records(b)[1] for r,b in zip(out['BASE'],src)),'base parity')
    need(all(r['facts']==b['facts'] and r['anchor_ix']==b['anchor_ix'] and L.wire(r['prompt']).encode()[:r['anchor_ix']]==L.wire(b['prompt']).encode()[:b['anchor_ix']] for r,b in zip(out['QUERY_SUFFIX'],out['BASE'])),'suffix-only anchor prefix isolation')
    need(all(r['facts']==b['facts'] for k in ('QUERY_PREFIX','QUERY_ORDER','QUERY_SUFFIX') for r,b in zip(out[k],out['BASE'])),'query-only bank isolation')
    return out

def describe(cohorts):
    return {k:{'cases':len(rr),'groups':len(rr)//4,'sha256':L.digest(rr),'edges':len({tuple(e) for r in rr for e in r['edges']}),'max_prompt_bytes':max(len(L.wire(r['prompt']).encode()) for r in rr),'max_record_bytes':max(len(f.encode()) for r in rr for f in r['facts'])} for k,rr in cohorts.items()}

def prepare(m,batch):
    x=torch.tensor([[256,*L.wire(r['prompt']).encode()] for r in batch]);h,s=H.hidden(m,x)
    a=h[torch.arange(len(batch)),torch.tensor([r['anchor_ix'] for r in batch])]
    bank=S.enroll(m,[torch.tensor(list(f.encode()),dtype=torch.long) for r in batch for f in r['facts']]);need(bank[0].shape[1]==1 and bool(bank[-1].all()),'one-page records');bank=tuple(t.reshape(len(batch),2,*t.shape[2:]) for t in bank)
    return h,s,a,bank

def context(m,a,bank,oracle=None):
    score=E.scores(m,a,bank);weights=score.softmax(-1)
    if oracle is not None:
        need(not torch.is_grad_enabled(),'oracle inference only');weights=F.one_hot(oracle,2).to(score.dtype)
    _,k,v,_=bank;q=m.read_q(a);alpha=(torch.einsum('br,bnkr->bnk',q,k)*m.rank**-.5).softmax(-1)
    return m.to_z(torch.einsum('bn,bnr->br',weights,retrieve_message(alpha,v)))[:,None,:],score

def nll(m,batch,ctx,key):
    # Independent state for teacher forcing; no labels in prompt/evidence.
    p=torch.tensor([[256,*L.wire(r['prompt']).encode()] for r in batch]);h,s=H.hidden(m,p)
    targets=torch.tensor([[*r[key].encode(),257] for r in batch]);z=torch.cat((h[:,-1:],H.hidden(m,targets[:,:-1],s)[0]),1)
    logits=m.readout(z+ctx);return F.cross_entropy(logits.flatten(0,1),targets.flatten(),reduction='none').reshape_as(targets).mean(1)

@torch.no_grad()
def assess(m,rows,base,iv='FULL',cap=12):
    need(iv in IVS and len(rows)==len(base) and len(rows)%4==0,'evaluation geometry');m.eval();exact=[];opposite=[];pref=[];first=eos=route=0;mass=entropy=margin=gain=loss=0.;outputs=set();fail=[]
    for off in range(0,len(rows),4):
        batch=rows[off:off+4];h,s,a,bank=prepare(m,batch);lab=torch.tensor([r['route'] for r in batch]);route_target=lab
        if iv=='SWAP_BANK':bank=tuple(t[[2,3,0,1]] for t in bank)
        elif iv=='SWAP_ANCHOR':a=a[[1,0,3,2]];route_target=1-lab
        elif iv in ('BASE_BANK','BASE_ANCHOR','BASE_BOTH'):
            _,_,ba,bb=prepare(m,base[off:off+4]);a=ba if iv in ('BASE_ANCHOR','BASE_BOTH') else a;bank=bb if iv in ('BASE_BANK','BASE_BOTH') else bank
        ctx,score=context(m,a,bank,lab if iv=='ORACLE' else None)
        w=score.softmax(-1);route+=int((score.argmax(-1)==route_target).sum());mass+=float(w.gather(1,route_target[:,None]).sum());entropy+=float((-(w*w.clamp_min(1e-30).log2()).sum(-1)).sum());margin+=float((score.gather(1,route_target[:,None])-score.gather(1,(1-route_target)[:,None])).sum())
        if iv=='ZERO_BANK':ctx=torch.zeros_like(ctx)
        if iv in ('FULL','ORACLE','BASE_BANK','BASE_ANCHOR','BASE_BOTH'):
            na=nll(m,batch,ctx,'reference');nb=nll(m,batch,ctx,'other');pref.extend((na<nb).tolist());gain+=float((nb-na).sum());loss+=float(na.sum())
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
        for j,(r,o,e) in enumerate(zip(batch,outs,ended)):
            b=bytes(o);target=r['reference'].encode();ex=e and b==target;op=e and b==r['other'].encode();exact.append(ex);opposite.append(op);eos+=int(e);first+=int(b[:1]==target[:1]);outputs.add(b)
            if iv=='FULL' and not ex and len(fail)<4:fail.append({'case':off+j,'route_correct':bool(score[j].argmax()==lab[j]),'mass':float(w[j,lab[j]]),'eos':e})
    n=len(rows)
    def pairs(xs):return {'query_pairs':sum(xs[i] and xs[i+1] for i in range(0,n,2)),'evidence_pairs':sum(xs[i+j] and xs[i+j+2] for i in range(0,n,4) for j in (0,1)),'quartets':sum(all(xs[i:i+4]) for i in range(0,n,4))}
    result={'cases':n,'exact':sum(exact),'opposite_exact':sum(opposite),'first_byte':first,'eos':eos,'route_correct':route,'quartets':pairs(exact)['quartets'],'exact_pairs':pairs(exact),'opposite_pairs':pairs(opposite),'distinct_outputs':len(outputs),'mean_target_mass':mass/n,'mean_entropy_bits':entropy/n,'mean_target_margin':margin/n}
    if pref:result.update(preferred=sum(pref),preference_pairs=pairs(pref),mean_answer_eos_nll=loss/n,mean_wrong_minus_correct_nll=gain/n)
    if iv=='FULL':result['bounded_failures']=fail
    return result

def qualify(panel):
    f=panel['FULL'];n=f['cases'];rates={k:f[k]/(n//4 if k=='quartets' else n) for k in ('exact','route_correct','quartets','eos')};rates.update(bank_reverse=panel['SWAP_BANK']['opposite_exact']/n,anchor_reverse=panel['SWAP_ANCHOR']['opposite_exact']/n)
    return {'rates':rates,'pass':all(rates[k]>=v for k,v in GATES.items())}

def run(A,m,opt,p,cp,training,panels,fresh_panels,R,D,V,C,rows,oldtest,newtest,seed,data,rec,emit,cycles=64,train_groups=64,test_groups=32,cap=224,strict=False):
    # Exact selected R72E reconstruction, without rerunning its scale panels.
    pop,desc=E.population(train_groups,test_groups);data['binding_population']=desc
    fresh,fd=P.fresh_population(pop,test_groups);data['fresh_binding_population']=fd
    cohorts=population(pop,fresh,test_groups);pd=describe(cohorts);data['transfer_population']=pd
    if strict:need(pd==POP_AUTH,'R72F population authority')
    orig=P.schedule(A,p,cp,rows,pop,seed,cycles,0);new=P.schedule(A,p,cp,rows,pop,seed,cycles,720400)
    out={'base_sha':V.digest_model(m),'replay_schedule':orig[-1],'continuation_schedule':new[-1]};rec['binding']=out
    if strict:
        ref=A.R72A_REF[str(seed)];need(out['base_sha']==ref['base_sha'] and all(orig[-1][k]==ref[k] for k in orig[-1]),'R72C exact schedule authority');need(desc==A.R72C_POP,'R72C population authority');need(fd==A.R72D_FRESH,'R72D fresh authority');need(new[-1]==A.R72D_REF[str(seed)]['schedule'],'R72D continuation schedule')
    out['replay']=P.train_arm(A,m,opt,p,training,R,D,V,rows,pop,seed,data,emit,'ROUTE',orig,cycles,'route_replay')
    if strict:need(out['replay']['final_sha']==A.R72C_ROUTE_REF[str(seed)],'R72C ROUTE weight digest mismatch')
    out['selected']=P.train_arm(A,m,opt,p,training,R,D,V,rows,pop,seed,data,emit,'REPLAY',new,cycles,'payload')
    if strict:need(out['selected']['final_sha']==A.R72D_REF[str(seed)]['weight'],'R72D REPLAY weight digest mismatch')
    out['selected_verified']=bool(strict);base=E.assess(m,fresh);out['baseline_fresh']=base
    if strict:
        expected={'650101':128,'650102':127}[str(seed)]
        need(all(base[k]==expected for k in ('exact','route_correct','first_byte')) and base['eos']==128,'R72E exact fresh baseline regression')
    # New evaluator must reproduce inherited FULL on identical geometry.
    old=[]
    for r in fresh:
        fs,ix=E.records(r);old.append(dict(r,facts=fs,anchor_ix=ix))
    parity=assess(m,old,old);out['baseline_evaluator']=parity
    for k in ('exact','eos','route_correct','first_byte','preferred'):need(parity[k]==base[k],'baseline evaluator parity '+k)
    need(abs(parity['mean_answer_eos_nll']-base['mean_answer_eos_nll'])<2e-5,'baseline NLL parity')
    updates=data['optimizer_updates'];out['transfer']={};out['qualification']={}
    for k,rr in cohorts.items():
        panel=out['transfer'][k]={}
        for iv in IVS[:5]+(IVS[5:] if k!='BASE' else ()):
            panel[iv]=assess(m,rr,cohorts['BASE'],iv);emit('LINGUISTIC_TRANSFER',{'seed':seed,'panel':k,'intervention':iv,**panel[iv]})
        out['qualification'][k]=qualify(panel)
    out['baseline_pass']=out['qualification']['BASE']['pass'];out['transfer_pass']=out['baseline_pass'] and all(q['pass'] for q in out['qualification'].values());out['transfer_disposition']='PASS_BOUNDED_STAGED_TRANSFER' if out['transfer_pass'] else ('NONQUAL_TRANSFER' if out['baseline_pass'] else 'NONQUAL_FRESH_BASELINE');out['new_learning_updates']=data['optimizer_updates']-updates
    need(out['new_learning_updates']==0 and V.digest_model(m)==out['selected']['final_sha'],'evaluation mutated weights or update census')

POP_AUTH={'BASE': {'cases': 128, 'groups': 32, 'sha256': 'b25166e64c32a9843196e5130303212c5ad0a8a918b80343857b2b5fb8176c02', 'edges': 64, 'max_prompt_bytes': 88, 'max_record_bytes': 21}, 'FACT_LEXICAL': {'cases': 128, 'groups': 32, 'sha256': 'ea97424ae6321c78213dacf5eb063bfc5e6d0370fb3ca61447537e299d361b32', 'edges': 64, 'max_prompt_bytes': 88, 'max_record_bytes': 21}, 'FACT_LENGTH': {'cases': 128, 'groups': 32, 'sha256': 'dfaeffd9a67c5a05c01a3c3c1f1691d5ea0a49f9b57441dfb5cbfc3de7f133cd', 'edges': 64, 'max_prompt_bytes': 90, 'max_record_bytes': 22}, 'FACT_ORDER': {'cases': 128, 'groups': 32, 'sha256': '0d742176ccb90d1ff3e2461569646d07abc20c2fd16937a2be9e92cd48bae5d0', 'edges': 64, 'max_prompt_bytes': 86, 'max_record_bytes': 20}, 'QUERY_PREFIX': {'cases': 128, 'groups': 32, 'sha256': 'f34baa514c87eb38d3e93f0b131729892e47a70c3789a59d652b381499c2de48', 'edges': 64, 'max_prompt_bytes': 89, 'max_record_bytes': 21}, 'QUERY_SUFFIX': {'cases': 128, 'groups': 32, 'sha256': '397903aee9445dd2a23fbc17fcc7f35418ae6e731d3a616295bd2c7504e9011a', 'edges': 64, 'max_prompt_bytes': 97, 'max_record_bytes': 21}, 'QUERY_ORDER': {'cases': 128, 'groups': 32, 'sha256': '0f7a97cb9d1b303def9e0db10d382396c0e313b8d0cc958c42b8521f0009c3a8', 'edges': 64, 'max_prompt_bytes': 95, 'max_record_bytes': 21}, 'BOTH': {'cases': 128, 'groups': 32, 'sha256': '668e195495ee26b669d81302f2bc0301fdf46b93b3a996ac88af080e92cb802e', 'edges': 64, 'max_prompt_bytes': 91, 'max_record_bytes': 22}}
