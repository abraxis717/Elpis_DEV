"""R72D: continuation of authenticated ROUTE; first-decision credit.
No new parameter, parser or oracle in candidate inference.
"""
import copy,itertools,random,time
import torch
from torch.nn import functional as F
from . import record_binding as E
from . import binding as B
from . import language_task as L
from . import curriculum as J
from . import dynamics as Y
from . import conditional as P
from .composition_task import need

ARMS=('REPLAY','FIRST_BYTE')

def fresh_population(pop,n):
    def key(rr):
        edges={tuple(e) for r in rr for e in r['edges']}
        return frozenset(edges)
    used={key(rr[i:i+4]) for rr in pop.values() for i in range(0,len(rr),4)}
    groups=list(itertools.product(itertools.combinations(B.NAMES,2),itertools.combinations(B.COLORS,2)))
    random.Random(720401).shuffle(groups)
    groups=[g for g in groups if frozenset(itertools.product(*g)) not in used]
    unseen=set(itertools.product(B.NAMES,B.COLORS));out=[]
    for i in range(n):
        j=max(range(len(groups)),key=lambda j:len(unseen&set(itertools.product(*groups[j])))) if unseen else 0
        names,colors=groups.pop(j);reverse=bool(i%2);unseen-=set(itertools.product(names,colors))
        for k,r in enumerate(B.group_rows((*names,*colors,reverse),'base')):
            out.append(dict(r,route=(k%2)^int(reverse)))
    need(not any(key(out[i:i+4]) in used for i in range(0,len(out),4)),'fresh combination overlap')
    need(n!=32 or not unseen,'fresh full relationship support')
    for r in out:
        f,_=E.records(r);target=r['prompt'].split(' What color is ')[1].split("'s card?")[0]
        need(f[r['route']].startswith(target+' ') and (' '+r['reference']+' ') in f[r['route']],'fresh route label')
    return out,{'cases':len(out),'groups':n,'sha256':L.digest(out),'edges':len(set(itertools.product(B.NAMES,B.COLORS))-unseen)}

def objective(m,rows,arm):
    if arm in ('ROUTE','REPLAY'):
        return (*E.objective(m,rows,'ROUTE'),None)
    need(arm=='FIRST_BYTE','unknown objective')
    z,y,pm,am,em,route=E.forward(m,rows)
    loss=F.cross_entropy(z.flatten(0,1),y.flatten(),ignore_index=258,reduction='none').reshape_as(y)
    first=am & (am.long().cumsum(1)==1)
    need(int(first.sum())==len(rows),'first byte mask')
    ans=loss[am|em].mean(); fb=loss[first].mean();rl=F.cross_entropy(route,E.labels(rows))
    return .5*ans+.5*fb+rl,int(pm.sum()),int(am.sum()),int(em.sum()),float(ans.detach()),float(rl.detach()),float(fb.detach())

def schedule(A,p,cp,rows,pop,seed,cycles,offset):
    n=len(rows);k=len(pop['train']);need(n%32==0 and cycles*32%n==0 and cycles*16%k==0,'exposure census')
    gen=torch.Generator().manual_seed(seed+720201+offset)
    order=torch.cat([torch.randperm(n,generator=gen) for _ in range(cycles*32//n)]).reshape(cycles,8,4).tolist()
    gen=torch.Generator().manual_seed(seed+720202+offset)
    bind=torch.cat([torch.randperm(k,generator=gen) for _ in range(cycles*16//k)]).reshape(cycles,4,4).tolist()
    common,cs=A.adaptation_schedule(torch,p,cp,seed+720203+offset,cycles)
    return common,order,bind,{'common_order_sha':cs,'natural_order_sha':L.digest(order),'binding_order_sha':L.digest(bind)}

def train_arm(A,m,opt,p,training,R,D,V,rows,pop,seed,data,emit,arm,sched,cycles,stage):
    common,order,bind,_=sched
    for pg in opt.param_groups:pg['lr']=.0005
    counts=dict.fromkeys(('resume','continuity','revision','wording','language','binding'),0)
    a={'counts':counts,'positive_prompt_bytes':0,'positive_response_bytes':0,'eos_targets':0,'last_loss':{}};ts=time.monotonic()
    for j in range(cycles):
        work=[(t,ids,h) for t,(ids,h) in common[j] if t!='extra_resume'];work += [('language',ids,()) for ids in order[j][:4]];work += [('binding',ids,()) for ids in bind[j]]
        for t,ids,h in work:
            m.train();opt.zero_grad(set_to_none=True)
            if t=='resume':loss=R.objective(torch,m,p[t]['train'],ids,*h,True)
            elif t=='continuity':loss=D.objective(torch,m,p[t]['train'],ids,True)
            elif t=='revision':loss=V.objective(torch,m,p[t]['train'],ids,*h,'SCALAR')
            elif t=='enroll':loss=A.transfer_loss(torch,m,training[j%len(training)],ids,D);t='wording'
            else:
                rr=[(pop['train'] if t=='binding' else rows)[i] for i in ids]
                loss,np,na,ne,answer_loss,route_loss,first_loss=objective(m,rr,arm) if t=='binding' else (*J.objective(m,rr,'BALANCED'),0.,0.,None)
                a['positive_prompt_bytes']+=np;a['positive_response_bytes']+=na;a['eos_targets']+=ne
            need(bool(torch.isfinite(loss)),'nonfinite binding loss');loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step();counts[t]+=1;data['optimizer_updates']+=1;data['binding_updates']+=1;data[stage+'_updates']+=1;a['last_loss'][t]=float(loss.detach())
            if t=='binding':a['last_answer_loss']=answer_loss;a['last_route_loss']=route_loss;a['last_first_loss']=first_loss
        if j==0 or (j+1)%8==0 or j+1==cycles:emit('PAYLOAD_TRAIN',{'seed':seed,'arm':arm,'stage':stage,'cycle':j+1,'counts':counts,'last_loss':a['last_loss']})
    need(counts==dict(resume=cycles,continuity=cycles,revision=cycles,wording=cycles,language=4*cycles,binding=4*cycles),'binding update census');need(a['eos_targets']==32*cycles,'binding exposure census')
    a['train_seconds']=time.monotonic()-ts;a['final_sha']=V.digest_model(m);return a

def run(A,m,opt,p,cp,training,panels,fresh_panels,R,D,V,C,rows,oldtest,newtest,seed,data,rec,emit,cycles=64,train_groups=64,test_groups=32,cap=224,strict=False):
    pop,desc=E.population(train_groups,test_groups);data['binding_population']=desc
    fresh,fd=fresh_population(pop,test_groups);data['fresh_binding_population']=fd
    orig=schedule(A,p,cp,rows,pop,seed,cycles,0);new=schedule(A,p,cp,rows,pop,seed,cycles,720400)
    out={'base_sha':V.digest_model(m),'replay_schedule':orig[-1],'continuation_schedule':new[-1],'arms':{}};rec['binding']=out
    if strict:
        ref=A.R72A_REF[str(seed)];need(out['base_sha']==ref['base_sha'] and all(orig[-1][k]==ref[k] for k in orig[-1]),'R72C exact schedule authority');need(desc==A.R72C_POP,'R72C population authority')
    out['replay']=train_arm(A,m,opt,p,training,R,D,V,rows,pop,seed,data,emit,'ROUTE',orig,cycles,'route_replay')
    if strict:need(out['replay']['final_sha']==A.R72C_ROUTE_REF[str(seed)],'R72C ROUTE weight digest mismatch')
    out['route_replay_verified']=bool(strict);out['baseline_fresh']=E.assess(m,fresh);out['baseline_heldout']=E.assess(m,pop['heldout']);need(V.digest_model(m)==out['replay']['final_sha'],'baseline evaluation mutated weights')
    weights=copy.deepcopy(m.state_dict());optim=copy.deepcopy(opt.state_dict())
    for arm in ARMS:
        m.load_state_dict(weights);opt.load_state_dict(copy.deepcopy(optim));need(V.digest_model(m)==out['replay']['final_sha'],'fork mismatch')
        a=train_arm(A,m,opt,p,training,R,D,V,rows,pop,seed,data,emit,arm,new,cycles,'payload');out['arms'][arm]=a
        a['witness']={k:E.assess(m,v) for k,v in {**pop,'fresh':fresh}.items()}
        a['ablation']={pname:{iv:E.assess(m,v,iv) for iv in ('ZERO_BANK','SWAP_BANK','SWAP_ANCHOR','ORACLE')} for pname,v in [('heldout',pop['heldout']),('fresh',fresh)]}
        a['natural']={k:{'teacher':Y.teacher(m,v),'greedy':Y.evaluate(m,v,seed,cap=cap,full=False)['greedy_prefix']['0'],'matched':P.attribution(m,v)['same_length_disjoint']} for k,v in [('historical',oldtest),('fresh',newtest)]}
        a['independent']=A.independent(torch,m,p,R,D,V,causal=True);a['composition']={k:C.evaluate(torch,m,panels[k],R,D,'full')['exact'] for k in ('long','fresh_long','fresh_wording')};a['causal']={iv:{'exact':v['exact'],'opposite_exact':v['opposite_exact']} for iv,v in ((iv,C.evaluate(torch,m,panels['fresh_long'],R,D,iv)) for iv in ('swap_cell','no_first_commit','no_carry'))}
        a['geometry']={k:C.evaluate(torch,m,v,R,D,'full')['exact'] for k,v in fresh_panels.items()};need(V.digest_model(m)==a['final_sha'],'evaluation mutated weights');emit('PAYLOAD_RESULT',{'seed':seed,'arm':arm,'witness':a['witness'],'independent':a['independent']})
