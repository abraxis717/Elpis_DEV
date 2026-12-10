"""R72B: matched, externally staged fact-bank and question-anchor attribution.
No new parameters, target labels, answer parsing, or writes to ERSA at inference.
"""
import copy,itertools,random,time,math
import torch
from torch.nn import functional as F
from . import binding as B
from . import language_task as L
from . import curriculum as J
from . import dynamics as Y
from . import conditional as P
from . import prompt_substrate as S
from . import header as H
from .composition_task import need

ARMS=('BANK','ANCHOR_BANK')

def boundaries(row):
    p=row['prompt']; marker=' Which color is the card belonging to ' if ' Which color is the card belonging to ' in p else ' What color is '
    suffix='?' if marker.startswith(' Which') else "'s card?"
    need(p.count(marker)==1 and p.endswith(suffix),'staged binding template boundary')
    # Known fact/question boundary and end-of-question-name boundary only.
    # No identity value or expected answer is inspected.
    fact=p.split(marker,1)[0].encode(); raw=L.wire(p).encode()
    ix=len(raw)-len((suffix+'\nAssistant: ').encode())
    need(3<=len(fact)<=256 and 0<ix<len(raw),'boundary extent')
    return torch.tensor(list(fact),dtype=torch.long),ix

def population(train_groups,test_groups):
    pop,desc=B.population(train_groups,test_groups)
    gg=[]
    for parity in (0,1):
        pairs=list(itertools.product(itertools.combinations(B.NAMES[parity::2],2),itertools.combinations(B.COLORS[parity::2],2)))
        # Reconstruct the complement of the original group's exact shuffled order.
        if parity==0:rng=random.Random(720101)
        rng.shuffle(pairs)
        gg.extend((*n,*c,bool(i%2)) for i,(n,c) in enumerate(pairs[train_groups//2:],start=train_groups//2))
    # Full run: all eight untrained within-support groups; reduced fixtures use at most eight.
    gg=gg[:8] if train_groups==64 else gg[:2]
    rr=[r for g in gg for r in B.group_rows(g,'base')];need(bool(rr),'within-support quota')
    train_edges={tuple(e) for r in pop['train'] for e in r['edges']};edges={tuple(e) for r in rr for e in r['edges']}
    if train_groups==64:need(edges<=train_edges and len(rr)==32,'within-support edge coverage')
    need(not {r['prompt'] for r in rr}&{r['prompt'] for r in pop['train']},'within-support duplicate')
    pop['within_support']=rr;desc['within_support']={'cases':len(rr),'groups':len(rr)//4,'sha256':L.digest(rr),'edges':len(edges),'seen_edges':len(edges&train_edges)}
    return pop,desc

def prepare(m,rows,h):
    parts=[boundaries(r) for r in rows];bank=S.enroll(m,[p for p,i in parts]);ix=torch.tensor([i for p,i in parts]);anchor=h[torch.arange(len(rows)),ix]
    return bank,anchor

def logits(m,h,bank,anchor,arm,iv='FULL'):
    if iv=='ZERO_BANK':return m.readout(h)
    q=anchor[:,None,:] if arm=='ANCHOR_BANK' and iv!='DYNAMIC_QUERY' else h
    ctx,_=S.read(m,q,bank)
    return m.readout(h+ctx)

def forward(m,rows,arm,iv='FULL'):
    x,y,pm,am,em=L.pack(rows);h,s=H.hidden(m,x);bank,anchor=prepare(m,rows,h)
    if iv=='SWAP_BANK':bank=tuple(t[torch.tensor([2,3,0,1])] for t in bank)
    if iv=='SWAP_ANCHOR':anchor=anchor[torch.tensor([1,0,3,2])]
    z=logits(m,h,bank,anchor,arm,iv)
    # The bank and retained anchor are available only at the response boundary.
    z=torch.where((am|em)[...,None],z,m.readout(h))
    return z,y,pm,am,em,s

def objective(m,rows,arm):
    z,y,pm,am,em,s=forward(m,rows,arm);l=F.cross_entropy(z.flatten(0,1),y.flatten(),ignore_index=258,reduction='none').reshape_as(y)
    # Only answer positions are supervised, no future byte is used in anchor or fact bank.
    return l[am|em].mean(),int(pm.sum()),int(am.sum()),int(em.sum())

@torch.no_grad()
def assess(m,rows,arm,iv='FULL',cap=12):
    m.eval();exact=[];pref=[];first=eos=wrong=0;gain=nll=0.;outputs=set()
    for off in range(0,len(rows),4):
        batch=rows[off:off+4];need(len(batch)==4,'quartet geometry')
        ps=torch.tensor([[256,*L.wire(r['prompt']).encode()] for r in batch]);h,s=H.hidden(m,ps);bank,anchor=prepare(m,batch,h)
        if iv=='SWAP_BANK':bank=tuple(t[torch.tensor([2,3,0,1])] for t in bank)
        if iv=='SWAP_ANCHOR':anchor=anchor[torch.tensor([1,0,3,2])]
        z=h[:,-1:];outs=[bytearray() for _ in batch];done=[False]*4;ended=[False]*4
        for step in range(cap+1):
            ks=logits(m,z,bank,anchor,arm,iv)[:,-1].argmax(-1).tolist();feed=[]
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
            z,y,pm,am,em,_=forward(m,bb,arm,iv);l=F.cross_entropy(z.flatten(0,1),y.flatten(),ignore_index=258,reduction='none').reshape_as(y)
            return (l*(am|em)).sum(1)/(am|em).sum(1)
        a=score(batch);b=score([{**r,'reference':r['other']} for r in batch]);pref.extend((a<b).tolist());gain+=float((b-a).sum());nll+=float(a.sum())
    def pairs(xs):return {'query_pairs':sum(xs[i] and xs[i+1] for i in range(0,len(xs),2)),'evidence_pairs':sum(xs[i+j] and xs[i+j+2] for i in range(0,len(xs),4) for j in (0,1)),'quartets':sum(all(xs[i:i+4]) for i in range(0,len(xs),4))}
    return {'cases':len(rows),'exact':sum(exact),'eos':eos,'wrong_binding_exact':wrong,'first_byte':first,'distinct_outputs':len(outputs),'exact_pairs':pairs(exact),'preferred':sum(pref),'preference_pairs':pairs(pref),'mean_answer_eos_nll':nll/len(rows),'mean_wrong_minus_correct_nll':gain/len(rows)}

@torch.no_grad()
def trace(m,rows):
    # Same sequence geometry within each quartet, identical suffix after the target name.
    m.eval();out={}
    for off in range(0,len(rows),4):
        rr=rows[off:off+4];x=torch.tensor([[256,*L.wire(r['prompt']).encode()] for r in rr]);ix=boundaries(rr[0])[1]
        need(all(boundaries(r)[1]==ix for r in rr) and bool((x[:,ix+1:]==x[0,ix+1:]).all()),'shared suffix authority')
        h,s=H.hidden(m,x[:,:ix+1]);z=h[:,-1];previous=0
        for k in sorted(set([0,4,8,16,x.shape[1]-1-ix])):
            if k>x.shape[1]-1-ix:continue
            if k>previous:z=m.encode(x[:,ix+1+previous:ix+1+k],s)[:,-1]
            previous=k
            log=m.readout(z).double().log_softmax(-1);prob=log.exp()
            for name,ids in [('query',[(0,1),(2,3)]),('evidence',[(0,2),(1,3)])]:
                t=out.setdefault(name,{}).setdefault(str(k),{'pairs':0,'js_bits':0.,'latent_rel_l2':0.,'cell_rel_l2':0.,'tail_rel_l2':0.})
                def rel(a,b):return float((a.double()-b.double()).norm()/(.5*(a.double().norm()+b.double().norm())+1e-12))
                for i,j in ids:
                    mix=(prob[i]+prob[j])*.5;js=.5*((prob[i]*(log[i]-mix.log())).sum()+(prob[j]*(log[j]-mix.log())).sum())/math.log(2)
                    t['pairs']+=1;t['js_bits']+=max(0.,float(js));t['latent_rel_l2']+=rel(z[i],z[j]);t['cell_rel_l2']+=rel(torch.cat([v[i].flatten() for v in s.cells]),torch.cat([v[j].flatten() for v in s.cells]));t['tail_rel_l2']+=rel(torch.cat([v[i].flatten() for v in s.tails]),torch.cat([v[j].flatten() for v in s.tails]))
    for panel in out.values():
        for t in panel.values():
            for k in ('js_bits','latent_rel_l2','cell_rel_l2','tail_rel_l2'):t[k]/=t['pairs']
    return out

def run(A,m,opt,p,cp,training,panels,fresh_panels,R,D,V,C,rows,oldtest,newtest,seed,data,rec,emit,cycles=64,train_groups=64,test_groups=32,cap=224,strict=False):
    pop,desc=population(train_groups,test_groups);data['binding_population']=desc
    n=len(rows);need(n%32==0 and cycles*32%n==0,'natural replay census')
    gen=torch.Generator().manual_seed(seed+720201)
    order=torch.cat([torch.randperm(n,generator=gen) for _ in range(cycles*32//n)]).reshape(cycles,8,4).tolist()
    k=len(pop['train']);need(cycles*16%k==0,'binding exposure census')
    gen=torch.Generator().manual_seed(seed+720202)
    bind=torch.cat([torch.randperm(k,generator=gen) for _ in range(cycles*16//k)]).reshape(cycles,4,4).tolist()
    common,cs=A.adaptation_schedule(torch,p,cp,seed+720203,cycles)
    out={'base_sha':V.digest_model(m),'common_order_sha':cs,'natural_order_sha':L.digest(order),'binding_order_sha':L.digest(bind),'baseline_trace':trace(m,pop['heldout']),'within_support_native_baseline':B.assess(m,pop['within_support']),'arms':{}}
    rec['binding']=out
    if strict:
        ref=A.R72A_REF[str(seed)];need(all(out[k]==ref[k] for k in ('base_sha','common_order_sha','natural_order_sha','binding_order_sha')),'R72A matched schedule authority');need(all(desc[k]==A.R72A_POP[k] for k in A.R72A_POP),'R72A population authority')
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
                    rr=[(pop['train'] if t=='binding' else rows)[i] for i in ids];loss,np,na,ne=objective(m,rr,arm) if t=='binding' else J.objective(m,rr,'BALANCED');a['positive_prompt_bytes']+=np;a['positive_response_bytes']+=na;a['eos_targets']+=ne
                need(bool(torch.isfinite(loss)),'nonfinite binding loss');loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step();counts[t]+=1;data['optimizer_updates']+=1;data['binding_updates']+=1;a['last_loss'][t]=float(loss.detach())
            if j==0 or (j+1)%8==0 or j+1==cycles:emit('RETRIEVAL_BINDING_TRAIN',{'seed':seed,'arm':arm,'cycle':j+1,'counts':counts,'last_loss':a['last_loss']})
        need(counts==dict(resume=cycles,continuity=cycles,revision=cycles,wording=cycles,language=4*cycles,binding=4*cycles),'binding update census');need(a['eos_targets']==32*cycles,'binding exposure census')
        a['train_seconds']=time.monotonic()-ts;a['final_sha']=V.digest_model(m)
        a['witness']={k:assess(m,v,arm) for k,v in pop.items()};a['native_witness']={k:B.assess(m,pop[k]) for k in ('train','heldout')};a['trace']=trace(m,pop['heldout'])
        a['ablation']={pname:{iv:assess(m,pop[pname],arm,iv) for iv in ('ZERO_BANK','SWAP_BANK')+ (('SWAP_ANCHOR','DYNAMIC_QUERY') if arm=='ANCHOR_BANK' else ())} for pname in ('train','heldout')}
        a['natural']={k:{'teacher':Y.teacher(m,v),'greedy':Y.evaluate(m,v,seed,cap=cap,full=False)['greedy_prefix']['0'],'matched':P.attribution(m,v)['same_length_disjoint']} for k,v in [('historical',oldtest),('fresh',newtest)]}
        a['independent']=A.independent(torch,m,p,R,D,V,causal=True);a['composition']={k:C.evaluate(torch,m,panels[k],R,D,'full')['exact'] for k in ('long','fresh_long','fresh_wording')};a['causal']={iv:{'exact':v['exact'],'opposite_exact':v['opposite_exact']} for iv,v in ((iv,C.evaluate(torch,m,panels['fresh_long'],R,D,iv)) for iv in ('swap_cell','no_first_commit','no_carry'))}
        a['geometry']={k:C.evaluate(torch,m,v,R,D,'full')['exact'] for k,v in fresh_panels.items()};need(V.digest_model(m)==a['final_sha'],'evaluation mutated weights');emit('RETRIEVAL_BINDING_RESULT',{'seed':seed,'arm':arm,'witness':a['witness'],'independent':a['independent']})
