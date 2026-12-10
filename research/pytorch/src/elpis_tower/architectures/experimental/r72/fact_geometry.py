"""R72G matched training on original factual combinations; all state volatile."""
import copy,re,time,collections
import torch
from torch.nn import functional as F
from . import binding as B
from . import record_binding as E
from . import payload_binding as P
from . import linguistic_transfer as T
from . import record_scale as RS
from . import language_task as L
from . import header as H
from . import prompt_substrate as S
from . import curriculum as J
from . import dynamics as Y
from .composition_task import need

FORMS=('base','lexical','length','order')
NOVEL={'novel_shift':('{n} holds a {c} card.',r'(\w+) holds a (\w+) card\.'),
       'novel_order':('The card of {n} is {c}.',r'The card of (\w+) is (\w+)\.')}
ARMS=('REPLAY','GEOMETRY')

def render(rows,ft):
    out=[]
    for r in rows:
        fs,_=E.records(r);edges=[(f.split()[0],f.split()[3]) for f in fs];name=edges[r['route']][0]
        template=T.FACTS[ft] if ft in FORMS else NOVEL[ft][0]
        facts=[template.format(n=a,c=b) for a,b in edges];pre,suf=T.QUERIES['base'];prompt=' '.join(facts)+' '+pre+name+suf
        cursor=len(b'User: ');spans=[]
        for f in facts:
            end=cursor+len(f.encode());spans.append((cursor,end));cursor=end+1
        row=dict(r,prompt=prompt,facts=facts,spans=spans,anchor_ix=cursor+len(pre)+len(name))
        if ft in FORMS:T.audit(row,ft,'base')
        else:
            raw=L.wire(prompt).encode();decoded=[];pos=len(b'User: ')
            for f,(lo,hi) in zip(facts,spans):
                match=re.fullmatch(NOVEL[ft][1],f);need(match is not None and lo==pos and raw[lo:hi]==f.encode() and 3<=hi-lo<=32,'novel record geometry');decoded.append(match.groups());pos=hi+1
            match=re.fullmatch(r"What color is (\w+)'s card\?",prompt[pos-len(b'User: '):]);need(match is not None,'novel query grammar');q=match.group(1);ix=pos+len(pre)+len(q)
            need(ix==row['anchor_ix'] and raw[ix-len(q):ix]==q.encode() and len(raw)<=256,'novel anchor authority')
            need(set(decoded)=={tuple(e) for e in row['edges']} and decoded[row['route']]==(q,row['reference']) and decoded[1-row['route']][1]==row['other'],'novel semantic authority')
        out.append(row)
    need(len({r['prompt'] for r in out})==len(out),'duplicate rendering')
    for i in range(0,len(out),4):
        a,b,c,d=out[i:i+4];need(a['facts']==b['facts'] and c['facts']==d['facts'] and a['route']==c['route'] and b['route']==d['route'] and a['route']!=b['route'] and a['reference']==d['reference'] and b['reference']==c['reference'] and a['reference']!=b['reference'],'quartet authority')
    return out

def populations(pop,fresh,n):
    old=T.population(pop,fresh,n);train={k:render(pop['train'],k) for k in FORMS}
    new=T.fresh_groups({**pop,'r72f':old['BASE']},fresh,n)
    test={k:render(new,k) for k in (*FORMS,*NOVEL)}
    used={T.group_key(rr[i:i+4]) for rr in [*pop.values(),fresh,old['BASE']] for i in range(0,len(rr),4)}
    need(not any(T.group_key(new[i:i+4]) in used for i in range(0,len(new),4)),'new combination leakage')
    need(not ({r['prompt'] for rr in train.values() for r in rr}&{r['prompt'] for rr in test.values() for r in rr}),'training prompt leakage')
    return train,old,test,{'training':T.describe(train),'r72f':T.describe(old),'fresh':T.describe(test)}

def objective(m,rr):
    x,y,pm,am,em=L.pack(rr);h,s=H.hidden(m,x)
    a=h[torch.arange(len(rr)),torch.tensor([r['anchor_ix'] for r in rr])]
    bank=S.enroll(m,[torch.tensor(list(f.encode()),dtype=torch.long) for r in rr for f in r['facts']]);need(bank[0].shape[1]==1 and bool(bank[-1].all()),'one-page records')
    bank=tuple(t.reshape(len(rr),2,*t.shape[2:]) for t in bank)
    ctx,score=T.context(m,a,bank);z=torch.where((am|em)[...,None],m.readout(h+ctx),m.readout(h))
    losses=F.cross_entropy(z.flatten(0,1),y.flatten(),ignore_index=258,reduction='none').reshape_as(y);ans=losses[am|em].mean();rl=F.cross_entropy(score,E.labels(rr))
    return ans+rl,int(pm.sum()),int(am.sum()),int(em.sum()),float(ans.detach()),float(rl.detach())

def schedule(A,p,cp,rows,pop,seed,cycles):
    common,order,bind,desc=P.schedule(A,p,cp,rows,pop,seed,cycles,720700)
    k=len(pop['train']);flat=[b for cycle in bind for b in cycle];need(len(flat)==k and cycles==k//4,'four complete binding exposures required')
    # Four independent permutations, one per wording, interleaved by cycle. Same IDs/order in both arms.
    work=[]
    for j in range(cycles):
        work.append([(FORMS[t],flat[t*cycles+j]) for t in [(j+i)%4 for i in range(4)]])
    for ft in FORMS:need(sorted(i for cycle in work for f,b in cycle if f==ft for i in b)==list(range(k)),'exact form coverage')
    return common,order,work,{**desc,'interleaved_binding_sha':L.digest(work),'form_exposures':{f:k for f in FORMS}}

def train_arm(A,m,opt,p,training,R,D,V,rows,train,seed,data,emit,arm,sched,cycles):
    common,order,work,_=sched
    for pg in opt.param_groups:pg['lr']=.0005
    counts=dict.fromkeys(('resume','continuity','revision','wording','language','binding'),0);forms=collections.Counter();ts=time.monotonic();last={};prompt=response=eos=0
    for j in range(cycles):
        jobs=[(t,ids,h,None) for t,(ids,h) in common[j] if t!='extra_resume'];jobs += [('language',ids,(),None) for ids in order[j][:4]];jobs += [('binding',ids,(),f if arm=='GEOMETRY' else 'base') for f,ids in work[j]]
        for t,ids,h,ft in jobs:
            m.train();opt.zero_grad(set_to_none=True)
            if t=='resume':loss=R.objective(torch,m,p[t]['train'],ids,*h,True)
            elif t=='continuity':loss=D.objective(torch,m,p[t]['train'],ids,True)
            elif t=='revision':loss=V.objective(torch,m,p[t]['train'],ids,*h,'SCALAR')
            elif t=='enroll':loss=A.transfer_loss(torch,m,training[j%len(training)],ids,D);t='wording'
            else:
                if t=='binding':
                    loss,np,na,ne,al,rl=objective(m,[train[ft][i] for i in ids]);forms[ft]+=len(ids)
                else:loss,np,na,ne=J.objective(m,[rows[i] for i in ids],'BALANCED')
                prompt+=np;response+=na;eos+=ne
            need(bool(torch.isfinite(loss)),'nonfinite geometry loss');loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step();counts[t]+=1;data['optimizer_updates']+=1;data['new_learning_updates']+=1;last[t]=float(loss.detach())
        if j==0 or (j+1)%8==0 or j+1==cycles:emit('FACT_GEOMETRY_TRAIN',{'seed':seed,'arm':arm,'cycle':j+1,'counts':counts,'last_loss':last})
    need(counts==dict(resume=cycles,continuity=cycles,revision=cycles,wording=cycles,language=4*cycles,binding=4*cycles) and eos==32*cycles,'geometry exposure census')
    need(dict(forms)==({f:4*cycles for f in FORMS} if arm=='GEOMETRY' else {'base':16*cycles}),'form exposure census')
    return {'counts':counts,'forms':dict(forms),'positive_prompt_bytes':prompt,'positive_response_bytes':response,'eos_targets':eos,'last_loss':last,'seconds':time.monotonic()-ts,'final_sha':V.digest_model(m)}

def evaluate(m,cohorts,base,emit,seed,arm,stage):
    out={}
    for k,rr in cohorts.items():
        panel={}
        for iv in ('FULL','ORACLE','SWAP_BANK','SWAP_ANCHOR','ZERO_BANK'):
            v=T.assess(m,rr,base,iv)
            fields=('cases','exact','opposite_exact','first_byte','eos','route_correct','quartets')
            if iv=='FULL':fields+=('mean_target_mass','mean_target_margin','mean_entropy_bits','preferred','mean_answer_eos_nll')
            panel[iv]={x:round(v[x],6) if isinstance(v[x],float) else v[x] for x in fields}
        out[k]={'metrics':panel,'qualification':T.qualify(panel)};emit('FACT_GEOMETRY_EVAL',{'seed':seed,'arm':arm,'stage':stage,'panel':k,'full':panel['FULL'],'qualification':out[k]['qualification']})
    return out

def run(A,m,opt,p,cp,training,panels,fresh_panels,R,D,V,C,rows,oldtest,newtest,seed,data,rec,emit,cycles=64,train_groups=64,test_groups=32,cap=224,strict=False):
    pop,desc=E.population(train_groups,test_groups);fresh,fd=P.fresh_population(pop,test_groups);train,old,test,pd=populations(pop,fresh,test_groups);data['binding_population']=desc;data['fresh_binding_population']=fd;data['geometry_transfer_population']=pd
    if strict:need(pd==POP_AUTH and pd['r72f']==T.POP_AUTH,'geometry population authority')
    orig=P.schedule(A,p,cp,rows,pop,seed,cycles,0);new=P.schedule(A,p,cp,rows,pop,seed,cycles,720400);sched=schedule(A,p,cp,rows,pop,seed,cycles)
    out={'base_sha':V.digest_model(m),'replay_schedule':orig[-1],'continuation_schedule':new[-1],'geometry_schedule':sched[-1],'arms':{}};rec['binding']=out
    if strict:
        ref=A.R72A_REF[str(seed)];need(out['base_sha']==ref['base_sha'] and all(orig[-1][k]==ref[k] for k in orig[-1]),'R72C exact schedule authority');need(desc==A.R72C_POP and fd==A.R72D_FRESH and new[-1]==A.R72D_REF[str(seed)]['schedule'],'historical population/schedule authority')
    out['replay']=P.train_arm(A,m,opt,p,training,R,D,V,rows,pop,seed,data,emit,'ROUTE',orig,cycles,'route_replay')
    if strict:need(out['replay']['final_sha']==A.R72C_ROUTE_REF[str(seed)],'R72C ROUTE digest mismatch')
    out['selected']=P.train_arm(A,m,opt,p,training,R,D,V,rows,pop,seed,data,emit,'REPLAY',new,cycles,'payload')
    if strict:need(out['selected']['final_sha']==A.R72D_REF[str(seed)]['weight'],'R72D REPLAY digest mismatch')
    out['selected_verified']=bool(strict);base=E.assess(m,fresh);out['baseline_fresh']={k:base[k] for k in ('exact','route_correct','first_byte','eos','cases')}
    if strict:need(all(base[k]==(128 if seed==650101 else 127) for k in ('exact','route_correct','first_byte')) and base['eos']==128,'R72F baseline mismatch')
    # No historical training or evaluation branches are replayed beyond the selected path.
    weights=copy.deepcopy(m.state_dict());optim=copy.deepcopy(opt.state_dict());start=data['new_learning_updates'];scale=RS.population(fresh)
    for arm in ARMS:
        m.load_state_dict(weights);opt.load_state_dict(copy.deepcopy(optim));need(V.digest_model(m)==out['selected']['final_sha'],'fork mismatch')
        a=train_arm(A,m,opt,p,training,R,D,V,rows,train,seed,data,emit,arm,sched,cycles);out['arms'][arm]=a
        a['r72f']=evaluate(m,old,old['BASE'],emit,seed,arm,'R72F');a['fresh']=evaluate(m,test,test['base'],emit,seed,arm,'FRESH')
        a['independent']=A.independent(torch,m,p,R,D,V,causal=True)
        a['composition']={k:C.evaluate(torch,m,panels[k],R,D,'full')['exact'] for k in ('long','fresh_long','fresh_wording')}
        a['causal']={iv:{'exact':v['exact'],'opposite_exact':v['opposite_exact']} for iv,v in ((iv,C.evaluate(torch,m,panels['fresh_long'],R,D,iv)) for iv in ('swap_cell','no_first_commit','no_carry'))}
        a['scale']={str(n):{iv:RS.assess(m,scale[n],iv) for iv in ('FULL','SWAP_BANK','ORACLE')} for n in (2,4,8)}
        a['natural']={k:Y.teacher(m,v) for k,v in [('historical',oldtest),('fresh',newtest)]}
        need(V.digest_model(m)==a['final_sha'],'evaluation mutated weights')
        # Novel templates are an independent extrapolation witness, not a required adaptation gate.
        a['adaptation_pass']=all(v['qualification']['pass'] for v in a['r72f'].values()) and all(a['fresh'][f]['qualification']['pass'] for f in FORMS)
        a['novel_pass']=all(a['fresh'][f]['qualification']['pass'] for f in NOVEL)
        a['retention_pass']=all(a['independent'][k]>=.95*len(p['resume']['heldout']['active']) for k in ('resume','continuity','revision','revision_decision')) and all(v>=.95*len(panels[k]['active']) for k,v in a['composition'].items()) and all(q['FULL']['exact']>=.90*q['FULL']['cases'] and q['SWAP_BANK']['opposite_exact']>=.90*q['FULL']['cases'] for q in a['scale'].values()) and a['causal']['swap_cell']['opposite_exact']>=.90*len(panels['fresh_long']['active'])
        emit('FACT_GEOMETRY_RESULT',{'seed':seed,'arm':arm,'adaptation_pass':a['adaptation_pass'],'novel_pass':a['novel_pass'],'retention_pass':a['retention_pass']})
    out['new_learning_updates']=data['new_learning_updates']-start;need(out['new_learning_updates']==24*cycles,'new update census')

POP_AUTH={'training': {'base': {'cases': 256, 'groups': 64, 'sha256': 'e1ca058a2391ac711af224ba4778bd24c8724e0574a5e8d0f6ee0e22b4a6a386', 'edges': 64, 'max_prompt_bytes': 88, 'max_record_bytes': 21}, 'lexical': {'cases': 256, 'groups': 64, 'sha256': 'b63f1fc07f5ea758a85314f36894d72e05f1fe848368d54b40be2e36cf730761', 'edges': 64, 'max_prompt_bytes': 88, 'max_record_bytes': 21}, 'length': {'cases': 256, 'groups': 64, 'sha256': 'b5fba481bfbf061fe42f4fca8b2afb2937461751112d3ada2d3d08589223d25e', 'edges': 64, 'max_prompt_bytes': 90, 'max_record_bytes': 22}, 'order': {'cases': 256, 'groups': 64, 'sha256': 'c0c8fbc51ca8251c8e4b219b50ba696d5c661e00c48ab9a813d408c1562ad1c0', 'edges': 64, 'max_prompt_bytes': 86, 'max_record_bytes': 20}}, 'r72f': {'BASE': {'cases': 128, 'groups': 32, 'sha256': 'b25166e64c32a9843196e5130303212c5ad0a8a918b80343857b2b5fb8176c02', 'edges': 64, 'max_prompt_bytes': 88, 'max_record_bytes': 21}, 'FACT_LEXICAL': {'cases': 128, 'groups': 32, 'sha256': 'ea97424ae6321c78213dacf5eb063bfc5e6d0370fb3ca61447537e299d361b32', 'edges': 64, 'max_prompt_bytes': 88, 'max_record_bytes': 21}, 'FACT_LENGTH': {'cases': 128, 'groups': 32, 'sha256': 'dfaeffd9a67c5a05c01a3c3c1f1691d5ea0a49f9b57441dfb5cbfc3de7f133cd', 'edges': 64, 'max_prompt_bytes': 90, 'max_record_bytes': 22}, 'FACT_ORDER': {'cases': 128, 'groups': 32, 'sha256': '0d742176ccb90d1ff3e2461569646d07abc20c2fd16937a2be9e92cd48bae5d0', 'edges': 64, 'max_prompt_bytes': 86, 'max_record_bytes': 20}, 'QUERY_PREFIX': {'cases': 128, 'groups': 32, 'sha256': 'f34baa514c87eb38d3e93f0b131729892e47a70c3789a59d652b381499c2de48', 'edges': 64, 'max_prompt_bytes': 89, 'max_record_bytes': 21}, 'QUERY_SUFFIX': {'cases': 128, 'groups': 32, 'sha256': '397903aee9445dd2a23fbc17fcc7f35418ae6e731d3a616295bd2c7504e9011a', 'edges': 64, 'max_prompt_bytes': 97, 'max_record_bytes': 21}, 'QUERY_ORDER': {'cases': 128, 'groups': 32, 'sha256': '0f7a97cb9d1b303def9e0db10d382396c0e313b8d0cc958c42b8521f0009c3a8', 'edges': 64, 'max_prompt_bytes': 95, 'max_record_bytes': 21}, 'BOTH': {'cases': 128, 'groups': 32, 'sha256': '668e195495ee26b669d81302f2bc0301fdf46b93b3a996ac88af080e92cb802e', 'edges': 64, 'max_prompt_bytes': 91, 'max_record_bytes': 22}}, 'fresh': {'base': {'cases': 128, 'groups': 32, 'sha256': '2f1f254afa400eea95c20737787a89d46e0d634e409bc572738e029a8555da54', 'edges': 64, 'max_prompt_bytes': 88, 'max_record_bytes': 21}, 'lexical': {'cases': 128, 'groups': 32, 'sha256': 'c85d9b4d48cb6d33f88ee4cac6b7a91472b5e132a7c3c5c53ec4eaf2b021e60b', 'edges': 64, 'max_prompt_bytes': 88, 'max_record_bytes': 21}, 'length': {'cases': 128, 'groups': 32, 'sha256': 'eb687e2299b86649bd20c310a101a4dcc70b8c7e4dc101fc2e5f2350c8def476', 'edges': 64, 'max_prompt_bytes': 90, 'max_record_bytes': 22}, 'order': {'cases': 128, 'groups': 32, 'sha256': '5cfa134c29b875c0e4c4b87a91a266e6607a91c83c917acfa0bb0d4f3f3bd3cf', 'edges': 64, 'max_prompt_bytes': 86, 'max_record_bytes': 20}, 'novel_shift': {'cases': 128, 'groups': 32, 'sha256': '7962803288fe12453fb776a1a899a541590a3ee5ea5393e5309b7dea791775b7', 'edges': 64, 'max_prompt_bytes': 92, 'max_record_bytes': 23}, 'novel_order': {'cases': 128, 'groups': 32, 'sha256': '9edeb62dccc3fe6a44c5f37fc0c7bee59e573c9b6b225aba61cceecc950edab5', 'edges': 64, 'max_prompt_bytes': 96, 'max_record_bytes': 25}}}
