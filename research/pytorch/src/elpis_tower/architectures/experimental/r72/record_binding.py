"""R72C: record-aligned HARP bank and direct APRA routing credit.
Fact sentence and question boundaries are externally staged. Route labels only
enter training loss and explicitly identified oracle/measurement paths.
"""
import copy,itertools,random,time
import torch
from torch.nn import functional as F
from . import binding as B
from . import language_task as L
from . import curriculum as J
from . import dynamics as Y
from . import conditional as P
from . import prompt_substrate as S
from . import header as H
from . import retrieval_binding as E
from .composition_task import need
from elpis_tower.components.hqr.core.attention import retrieve_message
ARMS=('ANSWER','ROUTE')

def population(train_groups,test_groups):
    groups=list(itertools.product(itertools.combinations(B.NAMES,2),itertools.combinations(B.COLORS,2)))
    rng=random.Random(720301);rng.shuffle(groups)
    def make(items,style):
        rows=[]
        for n,(names,colors) in enumerate(items):
            reverse=bool(n%2)
            rr=B.group_rows((*names,*colors,reverse),style)
            for i,r in enumerate(rr):
                rows.append(dict(r,route=(i%2)^int(reverse^(style=='reversed'))))
        return rows
    def choose(pool,n):
        unseen=set(itertools.product(B.NAMES,B.COLORS));out=[]
        for _ in range(n):
            i=max(range(len(pool)),key=lambda i:len(unseen&set(itertools.product(*pool[i])))) if unseen else 0
            g=pool.pop(i);out.append(g);unseen-=set(itertools.product(*g))
        return out
    train=choose(groups,train_groups);held=choose(groups,test_groups)
    need(not set(train)&set(held),'group overlap')
    pop={'train':make(train,'base'),'heldout':make(held,'base'),'reversed':make(held,'reversed')}
    edges=lambda rr:{tuple(e) for r in rr for e in r['edges']}
    if train_groups==64 and test_groups==32:need(len(edges(pop['train']))==len(edges(pop['heldout']))==64,'full edge support')
    need(not {r['prompt'] for r in pop['train']}&{r['prompt'] for r in pop['heldout']},'prompt overlap')
    desc={k:{'cases':len(rr),'groups':len(rr)//4,'sha256':L.digest(rr),'edges':len(edges(rr))} for k,rr in pop.items()}
    # Audit supervision independently of the generated target-position metadata.
    for rr in pop.values():
        for r in rr:
            fact,_=records(r);target=r['prompt'].split(' What color is ')[1].split("'s card?")[0]
            need(fact[r['route']].startswith(target+' ') and (' '+r['reference']+' ') in fact[r['route']],'route supervision authority')
    return pop,desc

def records(row):
    fact,ix=E.boundaries(row);p=bytes(fact.tolist()).decode();parts=p.split('. ')
    need(len(parts)==2 and parts[1].endswith('.'),'two fact sentences');parts[0]+='.'
    need(all(3<=len(x.encode())<=32 for x in parts),'one page per record')
    return parts,ix

def prepare(m,rows,h):
    parts=[records(r) for r in rows];bank=S.enroll(m,[torch.tensor(list(t.encode()),dtype=torch.long) for p,_ in parts for t in p]);n=len(rows)
    need(bank[0].shape[1]==1 and bool(bank[-1].all()),'record page geometry')
    bank=tuple(t.reshape(n,2,*t.shape[2:]) for t in bank)
    anchor=h[torch.arange(n),torch.tensor([i for _,i in parts])]
    return bank,anchor

def scores(m,anchor,bank):
    return 12*torch.einsum('br,bnpr->bnp',F.normalize(m.initial_q(anchor),dim=-1),bank[0]).amax(-1)

def logits(m,h,bank,anchor,iv='FULL',oracle=None):
    if iv=='ZERO_BANK':return m.readout(h)
    d,k,v,live=bank;score=scores(m,anchor,bank);weights=score.softmax(-1)
    if iv=='ORACLE':
        need(oracle is not None,'oracle label missing');weights=F.one_hot(oracle,2).to(score.dtype)
    q=m.read_q(anchor);alpha=(torch.einsum('br,bnkr->bnk',q,k)*m.rank**-.5).softmax(-1)
    msg=torch.einsum('bn,bnr->br',weights,retrieve_message(alpha,v))
    return m.readout(h+m.to_z(msg)[:,None,:])

def labels(rows):return torch.tensor([r['route'] for r in rows],dtype=torch.long)

def intervene(bank,anchor,iv):
    if iv=='SWAP_BANK':bank=tuple(t[torch.tensor([2,3,0,1])] for t in bank)
    if iv=='SWAP_ANCHOR':anchor=anchor[torch.tensor([1,0,3,2])]
    return bank,anchor

def forward(m,rows,iv='FULL'):
    x,y,pm,am,em=L.pack(rows);h,s=H.hidden(m,x);bank,anchor=prepare(m,rows,h);bank,anchor=intervene(bank,anchor,iv)
    z=logits(m,h,bank,anchor,iv,labels(rows) if iv=='ORACLE' else None);z=torch.where((am|em)[...,None],z,m.readout(h))
    return z,y,pm,am,em,scores(m,anchor,bank)

def objective(m,rows,arm):
    z,y,pm,am,em,route=forward(m,rows);l=F.cross_entropy(z.flatten(0,1),y.flatten(),ignore_index=258,reduction='none').reshape_as(y);ans=l[am|em].mean();rl=F.cross_entropy(route,labels(rows))
    return ans+(rl if arm=='ROUTE' else 0),int(pm.sum()),int(am.sum()),int(em.sum()),float(ans.detach()),float(rl.detach())

@torch.no_grad()
def assess(m,rows,iv='FULL',cap=12):
    m.eval();exact=[];pref=[];first=eos=wrong=route_correct=0;gain=nll=0.;outputs=set()
    for off in range(0,len(rows),4):
        batch=rows[off:off+4];need(len(batch)==4,'quartet geometry')
        ps=torch.tensor([[256,*L.wire(r['prompt']).encode()] for r in batch]);h,s=H.hidden(m,ps);bank,anchor=prepare(m,batch,h)
        bank,anchor=intervene(bank,anchor,iv)
        lab=labels(batch);route_correct+=int((scores(m,anchor,bank).argmax(-1)==lab).sum())
        z=h[:,-1:];outs=[bytearray() for _ in batch];done=[False]*4;ended=[False]*4
        for step in range(cap+1):
            ks=logits(m,z,bank,anchor,iv,lab if iv=='ORACLE' else None)[:,-1].argmax(-1).tolist();feed=[]
            for i,k in enumerate(ks):
                if not done[i]:
                    if k==257:ended[i]=True;done[i]=True
                    elif not 0<=k<256 or step==cap:done[i]=True
                    else:outs[i].append(k)
                feed.append(k if not done[i] else 0)
            if all(done):break
            z=m.encode(torch.tensor(feed)[:,None],s)
        for r,o,e in zip(batch,outs,ended):
            b=bytes(o);target=r['reference'].encode();exact.append(e and b==target);wrong+=int(e and b==r['other'].encode());eos+=int(e);first+=int(b[:1]==target[:1]);outputs.add(b)
        def score(bb):
            z,y,pm,am,em,_=forward(m,bb,iv);l=F.cross_entropy(z.flatten(0,1),y.flatten(),ignore_index=258,reduction='none').reshape_as(y)
            return (l*(am|em)).sum(1)/(am|em).sum(1)
        a=score(batch);b=score([{**r,'reference':r['other']} for r in batch]);pref.extend((a<b).tolist());gain+=float((b-a).sum());nll+=float(a.sum())
    def pairs(xs):return {'query_pairs':sum(xs[i] and xs[i+1] for i in range(0,len(xs),2)),'evidence_pairs':sum(xs[i+j] and xs[i+j+2] for i in range(0,len(xs),4) for j in (0,1)),'quartets':sum(all(xs[i:i+4]) for i in range(0,len(xs),4))}
    return {'cases':len(rows),'route_correct':route_correct,'exact':sum(exact),'eos':eos,'wrong_binding_exact':wrong,'first_byte':first,'distinct_outputs':len(outputs),'exact_pairs':pairs(exact),'preferred':sum(pref),'preference_pairs':pairs(pref),'mean_answer_eos_nll':nll/len(rows),'mean_wrong_minus_correct_nll':gain/len(rows)}


def run(A,m,opt,p,cp,training,panels,fresh_panels,R,D,V,C,rows,oldtest,newtest,seed,data,rec,emit,cycles=64,train_groups=64,test_groups=32,cap=224,strict=False):
    pop,desc=population(train_groups,test_groups);data['binding_population']=desc
    n=len(rows);need(n%32==0 and cycles*32%n==0,'natural replay census')
    gen=torch.Generator().manual_seed(seed+720201)
    order=torch.cat([torch.randperm(n,generator=gen) for _ in range(cycles*32//n)]).reshape(cycles,8,4).tolist()
    k=len(pop['train']);need(cycles*16%k==0,'binding exposure census')
    gen=torch.Generator().manual_seed(seed+720202)
    bind=torch.cat([torch.randperm(k,generator=gen) for _ in range(cycles*16//k)]).reshape(cycles,4,4).tolist()
    common,cs=A.adaptation_schedule(torch,p,cp,seed+720203,cycles)
    out={'base_sha':V.digest_model(m),'common_order_sha':cs,'natural_order_sha':L.digest(order),'binding_order_sha':L.digest(bind),'baseline_trace':E.trace(m,pop['heldout']),'baseline':{k:assess(m,v) for k,v in pop.items()},'arms':{}}
    rec['binding']=out
    if strict:
        ref=A.R72A_REF[str(seed)];need(all(out[k]==ref[k] for k in ('base_sha','common_order_sha','natural_order_sha','binding_order_sha')),'R72A matched schedule authority');need(desc==A.R72C_POP,'R72C population authority')
    weights=copy.deepcopy(m.state_dict());optim=copy.deepcopy(opt.state_dict())
    for arm in ARMS:
        m.load_state_dict(weights);opt.load_state_dict(copy.deepcopy(optim));need(V.digest_model(m)==out['base_sha'],'fork mismatch')
        for pg in opt.param_groups:pg['lr']=.0005
        counts=dict.fromkeys(('resume','continuity','revision','wording','language','binding'),0);a={'counts':counts,'positive_prompt_bytes':0,'positive_response_bytes':0,'eos_targets':0,'last_loss':{}};out['arms'][arm]=a;ts=time.monotonic()
        for j in range(cycles):
            work=[(t,ids,h) for t,(ids,h) in common[j] if t!='extra_resume'];work += [('language',ids,()) for ids in order[j][:4]];work += [('binding',ids,()) for ids in bind[j]]
            for t,ids,h in work:
                m.train();opt.zero_grad(set_to_none=True)
                if t=='resume':loss=R.objective(torch,m,p[t]['train'],ids,*h,True)
                elif t=='continuity':loss=D.objective(torch,m,p[t]['train'],ids,True)
                elif t=='revision':loss=V.objective(torch,m,p[t]['train'],ids,*h,'SCALAR')
                elif t=='enroll':loss=A.transfer_loss(torch,m,training[j%len(training)],ids,D);t='wording'
                else:
                    rr=[(pop['train'] if t=='binding' else rows)[i] for i in ids];loss,np,na,ne,answer_loss,route_loss=objective(m,rr,arm) if t=='binding' else (*J.objective(m,rr,'BALANCED'),0.,0.);a['positive_prompt_bytes']+=np;a['positive_response_bytes']+=na;a['eos_targets']+=ne
                need(bool(torch.isfinite(loss)),'nonfinite binding loss');loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step();counts[t]+=1;data['optimizer_updates']+=1;data['binding_updates']+=1;a['last_loss'][t]=float(loss.detach())
                if t=='binding':a['last_answer_loss']=answer_loss;a['last_route_loss']=route_loss
            if j==0 or (j+1)%8==0 or j+1==cycles:emit('RECORD_BINDING_TRAIN',{'seed':seed,'arm':arm,'cycle':j+1,'counts':counts,'last_loss':a['last_loss']})
        need(counts==dict(resume=cycles,continuity=cycles,revision=cycles,wording=cycles,language=4*cycles,binding=4*cycles),'binding update census');need(a['eos_targets']==32*cycles,'binding exposure census')
        a['train_seconds']=time.monotonic()-ts;a['final_sha']=V.digest_model(m)
        a['witness']={k:assess(m,v) for k,v in pop.items()};a['native_witness']={k:B.assess(m,pop[k]) for k in ('train','heldout')};a['trace']=E.trace(m,pop['heldout'])
        a['ablation']={pname:{iv:assess(m,pop[pname],iv) for iv in ('ZERO_BANK','SWAP_BANK','SWAP_ANCHOR','ORACLE')} for pname in ('train','heldout')}
        a['natural']={k:{'teacher':Y.teacher(m,v),'greedy':Y.evaluate(m,v,seed,cap=cap,full=False)['greedy_prefix']['0'],'matched':P.attribution(m,v)['same_length_disjoint']} for k,v in [('historical',oldtest),('fresh',newtest)]}
        a['independent']=A.independent(torch,m,p,R,D,V,causal=True);a['composition']={k:C.evaluate(torch,m,panels[k],R,D,'full')['exact'] for k in ('long','fresh_long','fresh_wording')};a['causal']={iv:{'exact':v['exact'],'opposite_exact':v['opposite_exact']} for iv,v in ((iv,C.evaluate(torch,m,panels['fresh_long'],R,D,iv)) for iv in ('swap_cell','no_first_commit','no_carry'))}
        a['geometry']={k:C.evaluate(torch,m,v,R,D,'full')['exact'] for k,v in fresh_panels.items()};need(V.digest_model(m)==a['final_sha'],'evaluation mutated weights');emit('RECORD_BINDING_RESULT',{'seed':seed,'arm':arm,'witness':a['witness'],'independent':a['independent']})
