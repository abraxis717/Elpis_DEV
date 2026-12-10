"""Bounded contextual-language transfer witness. Native byte path; no inference parser."""
import copy,itertools,random,time
import torch
from torch.nn import functional as F
from . import language_task as L
from . import curriculum as J
from . import dynamics as Y
from . import conditional as P
from .composition_task import need

NAMES=('Liam','Noah','Owen','Ezra','Mila','Luna','Nora','Iris')
COLORS=('blue','gold','pink','gray','teal','lime','navy','plum')

def group_rows(g,style):
    n1,n2,c1,c2,reverse=g
    out=[]
    for swap in (False,True):
        a,b=(c2,c1) if swap else (c1,c2)
        facts=[(n1,a),(n2,b)]
        if reverse ^ (style=='reversed'):facts.reverse()
        for target in (n1,n2):
            if style=='paraphrase':
                prompt=f'The card belonging to {facts[0][0]} is {facts[0][1]}. The card belonging to {facts[1][0]} is {facts[1][1]}. Which color is the card belonging to {target}?'
            else:
                prompt=f'{facts[0][0]} has a {facts[0][1]} card. {facts[1][0]} has a {facts[1][1]} card. What color is {target}\'s card?'
            out.append({'prompt':prompt,'reference':a if target==n1 else b,'other':b if target==n1 else a,'edges':[(n1,a),(n2,b)]})
    need(len({len(x['prompt'].encode()) for x in out})==1,'counterfactual length mismatch')
    return out

def population(train_groups=64,test_groups=32):
    need(train_groups%2==0 and test_groups%2==0 and 2<=train_groups<=72 and 2<=test_groups<=72,'binding group quota')
    out={}; groups={}
    for split,quota,held in [('train',train_groups,False),('heldout',test_groups,True)]:
        gg=[];rng=random.Random(720101+int(held))
        for parity in (0,1):
            pairs=list(itertools.product(itertools.combinations(NAMES[parity::2],2),itertools.combinations(COLORS[(parity^int(held))::2],2)))
            rng.shuffle(pairs)
            gg.extend((*n,*c,bool(i%2)) for i,(n,c) in enumerate(pairs[:quota//2]))
        groups[split]=gg;out[split]=[r for g in gg for r in group_rows(g,'base')]
    for style in ('reversed','paraphrase'):out[style]=[r for g in groups['heldout'] for r in group_rows(g,style)]
    def edges(rows):return {tuple(e) for r in rows for e in r['edges']}
    need(not edges(out['train'])&edges(out['heldout']),'held-out entity/value leakage')
    for k,rows in out.items():
        need(len({r['prompt'] for r in rows})==len(rows),'duplicate prompt '+k)
        need(all(len(r['reference'])==len(r['other'])==4 and r['reference']!=r['other'] for r in rows),'answer geometry')
        need(all(len(L.wire(r['prompt']).encode())<=256 for r in rows),'prompt bound')
        if k!='train':need(not {r['prompt'] for r in out['train']}&{r['prompt'] for r in rows},'train/test prompt overlap')
    return out,{k:{'cases':len(v),'groups':len(v)//4,'sha256':L.digest(v),'edges':len(edges(v))} for k,v in out.items()}

@torch.no_grad()
def assess(m,rows,cap=12):
    m.eval();exact=[];pref=[];first=0;eos=0;wrong=0;gain=0.;nll=0.;outputs=set()
    for off in range(0,len(rows),4):
        batch=rows[off:off+4];need(len(batch)==4,'quartet geometry')
        # Every prompt is the same byte length within the quartet; all rows run independently.
        ps=torch.tensor([[256,*L.wire(r['prompt']).encode()] for r in batch]);s=m.new_state(4)
        for c in ps.split(m.g.chunk,1):z=m.encode(c,s)
        outs=[bytearray() for _ in batch];done=[False]*4;ended=[False]*4
        for step in range(cap+1):
            ks=m.readout(z[:,-1]).argmax(-1).tolist();feed=[]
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
            x,y,pm,am,em=L.pack(bb);log,_=L.forward(m,x)
            l=F.cross_entropy(log.flatten(0,1),y.flatten(),ignore_index=258,reduction='none').reshape_as(y)
            return (l*(am|em)).sum(1)/(am|em).sum(1)
        a=score(batch);b=score([{**r,'reference':r['other']} for r in batch]);pref.extend((a<b).tolist());gain+=float((b-a).sum());nll+=float(a.sum())
    def pairs(xs):
        return {'query_pairs':sum(xs[i] and xs[i+1] for i in range(0,len(xs),2)), 'evidence_pairs':sum(xs[i+j] and xs[i+j+2] for i in range(0,len(xs),4) for j in (0,1)), 'quartets':sum(all(xs[i:i+4]) for i in range(0,len(xs),4))}
    return {'cases':len(rows),'exact':sum(exact),'eos':eos,'wrong_binding_exact':wrong,'first_byte':first,'distinct_outputs':len(outputs),'exact_pairs':pairs(exact),'preferred':sum(pref),'preference_pairs':pairs(pref),'mean_answer_eos_nll':nll/len(rows),'mean_wrong_minus_correct_nll':gain/len(rows)}

def run(A,m,opt,p,cp,training,panels,fresh_panels,R,D,V,C,rows,oldtest,newtest,seed,data,rec,emit,cycles=64,train_groups=64,test_groups=32,cap=224):
    pop,desc=population(train_groups,test_groups);data['binding_population']=desc
    n=len(rows);need(n%32==0 and cycles*32%n==0,'natural replay census')
    gen=torch.Generator().manual_seed(seed+720201)
    order=torch.cat([torch.randperm(n,generator=gen) for _ in range(cycles*32//n)]).reshape(cycles,8,4).tolist()
    k=len(pop['train']);need(cycles*16%k==0,'binding exposure census')
    gen=torch.Generator().manual_seed(seed+720202)
    bind=torch.cat([torch.randperm(k,generator=gen) for _ in range(cycles*16//k)]).reshape(cycles,4,4).tolist()
    common,cs=A.adaptation_schedule(torch,p,cp,seed+720203,cycles)
    out={'base_sha':V.digest_model(m),'common_order_sha':cs,'natural_order_sha':L.digest(order),'binding_order_sha':L.digest(bind),'baseline':{k:assess(m,v) for k,v in pop.items()},'arms':{}}
    rec['binding']=out;weights=copy.deepcopy(m.state_dict());optim=copy.deepcopy(opt.state_dict())
    for arm in ('REPLAY','BINDING'):
        m.load_state_dict(weights);opt.load_state_dict(copy.deepcopy(optim));need(V.digest_model(m)==out['base_sha'],'fork mismatch')
        for pg in opt.param_groups:pg['lr']=.0005
        counts=dict.fromkeys(('resume','continuity','revision','wording','language','extra_language','binding'),0);a={'counts':counts,'positive_prompt_bytes':0,'positive_response_bytes':0,'eos_targets':0,'last_loss':{}};out['arms'][arm]=a;ts=time.monotonic()
        for j in range(cycles):
            work=[(t,ids,h) for t,(ids,h) in common[j] if t!='extra_resume'];work += [('language',ids,()) for ids in order[j][:4]]
            work += [('binding' if arm=='BINDING' else 'extra_language',ids,()) for ids in (bind[j] if arm=='BINDING' else order[j][4:])]
            for t,ids,h in work:
                m.train();opt.zero_grad(set_to_none=True)
                if t=='resume':loss=R.objective(torch,m,p[t]['train'],ids,*h,True)
                elif t=='continuity':loss=D.objective(torch,m,p[t]['train'],ids,True)
                elif t=='revision':loss=V.objective(torch,m,p[t]['train'],ids,*h,'SCALAR')
                elif t=='enroll':loss=A.transfer_loss(torch,m,training[j%len(training)],ids,D);t='wording'
                else:
                    rr=[(pop['train'] if t=='binding' else rows)[i] for i in ids];loss,np,na,ne=J.objective(m,rr,'BALANCED' if t=='language' else 'RESPONSE');a['positive_prompt_bytes']+=np;a['positive_response_bytes']+=na;a['eos_targets']+=ne
                need(bool(torch.isfinite(loss)),'nonfinite binding loss');loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step();counts[t]+=1;data['optimizer_updates']+=1;data['binding_updates']+=1;a['last_loss'][t]=float(loss.detach())
            if j==0 or (j+1)%8==0 or j+1==cycles:emit('BINDING_TRAIN',{'seed':seed,'arm':arm,'cycle':j+1,'counts':counts,'last_loss':a['last_loss']})
        need(counts==dict(resume=cycles,continuity=cycles,revision=cycles,wording=cycles,language=4*cycles,extra_language=4*cycles if arm=='REPLAY' else 0,binding=4*cycles if arm=='BINDING' else 0),'binding update census')
        need(a['eos_targets']==32*cycles,'binding exposure census');a['train_seconds']=time.monotonic()-ts;a['final_sha']=V.digest_model(m)
        a['witness']={k:assess(m,v) for k,v in pop.items()};a['natural']={k:{'teacher':Y.teacher(m,v),'greedy':Y.evaluate(m,v,seed,cap=cap,full=False)['greedy_prefix']['0'],'matched':P.attribution(m,v)['same_length_disjoint']} for k,v in [('historical',oldtest),('fresh',newtest)]}
        a['independent']=A.independent(torch,m,p,R,D,V,causal=True);a['composition']={k:C.evaluate(torch,m,panels[k],R,D,'full')['exact'] for k in ('long','fresh_long','fresh_wording')};a['causal']={iv:{'exact':v['exact'],'opposite_exact':v['opposite_exact']} for iv,v in ((iv,C.evaluate(torch,m,panels['fresh_long'],R,D,iv)) for iv in ('swap_cell','no_first_commit','no_carry'))}
        a['geometry']={k:C.evaluate(torch,m,v,R,D,'full')['exact'] for k,v in fresh_panels.items()};need(V.digest_model(m)==a['final_sha'],'evaluation mutated weights');emit('BINDING_RESULT',{'seed':seed,'arm':arm,'witness':a['witness'],'independent':a['independent']})
