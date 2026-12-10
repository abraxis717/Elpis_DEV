"""Matched continuation: native likelihood versus prompt-conditioned margin.
No architecture changes, no holdout gradients, no persistent weights.
"""
import copy, hashlib, json, math
from collections import defaultdict
import torch
from torch.nn import functional as F
from . import language_task as L
from .composition_task import need

MARGIN=.25
COEF=.5

def donors(rows,seed):
    groups=defaultdict(list)
    for i,r in enumerate(rows):groups[len(L.wire(r['prompt']).encode())].append(i)
    g=torch.Generator().manual_seed(seed);out={}
    for k,ids in sorted(groups.items()):
        if len(ids)<2:continue
        ids=[ids[i] for i in torch.randperm(len(ids),generator=g).tolist()]
        for i,j in zip(ids,ids[1:]+ids[:1]):
            need(i!=j and L.norm(rows[i]['prompt'])!=L.norm(rows[j]['prompt']),'distinct prompt donor')
            need(L.norm(rows[i]['reference'])!=L.norm(rows[j]['reference']),'distinct donor reference')
            out[i]=j
    return out

def first_mask(am):return am & (am.long().cumsum(1)<=16)

def objective(m,rows,wrong,mode):
    need(mode in ('LIKELIHOOD','CONTRAST'),'objective mode')
    if mode=='LIKELIHOOD':
        loss,nb,ne=L.objective(m,rows);return loss,nb,ne,{'matched':0,'active':0,'gain_sum':0.,'margin_loss':0.}
    x,y,pm,am,em=L.pack(rows);z,s=L.forward(m,x);need(s.position==x.shape[1],'real byte position')
    l=F.cross_entropy(z.flatten(0,1),y.flatten(),ignore_index=258,reduction='none').reshape_as(y)
    base=.5*l[pm].mean()+.5*l[am|em].mean()
    ids=sorted(wrong)
    if not ids:return base,int((pm|am).sum()),int(em.sum()),{'matched':0,'active':0,'gain_sum':0.,'margin_loss':0.}
    wr=[{**rows[i],'prompt':wrong[i]['prompt']} for i in ids]
    for i,r in zip(ids,wr):
        need(len(L.wire(r['prompt']).encode())==len(L.wire(rows[i]['prompt']).encode()),'same-length negative')
        need(r['reference']==rows[i]['reference'] and L.norm(r['prompt'])!=L.norm(rows[i]['prompt']),'negative isolation')
    wx,wy,wp,wa,we=L.pack(wr);wm=first_mask(wa);end=int(wm.nonzero()[:,1].max())+1
    wz,_=L.forward(m,wx[:,:end]);wl=F.cross_entropy(wz.flatten(0,1),wy[:,:end].flatten(),ignore_index=258,reduction='none').reshape(len(ids),end)
    cm=first_mask(am);good=(l*cm).sum(1)/cm.sum(1);bad=(wl*wm[:,:end]).sum(1)/wm[:,:end].sum(1)
    gain=bad-good[ids];pen=F.relu(MARGIN-gain).mean();loss=base+COEF*pen
    return loss,int((pm|am).sum()),int(em.sum()),{'matched':len(ids),'active':int((gain<MARGIN).sum()),'gain_sum':float(gain.detach().sum()),'margin_loss':float(pen.detach())}

def pairs(rows,exact):
    groups=defaultdict(list)
    for i,r in enumerate(rows):groups[len(L.wire(r['prompt']).encode())].append(i)
    if exact:return [(ids[i],ids[i+1]) for _,ids in sorted(groups.items()) for i in range(0,len(ids)-1,2)]
    ids=[i for _,g in sorted(groups.items()) for i in g]
    return [(ids[i],ids[i+1]) for i in range(0,len(ids)-1,2)]

@torch.no_grad()
def attribution(m,rows):
    m.eval();out={};correct=[L.score_answer(m,r)[0] for r in rows]
    for name,ps in [('same_length_disjoint',pairs(rows,True)),('nearest_length_disjoint',pairs(rows,False))]:
        accum=dict(pairs=len(ps),cases=2*len(ps),both_first16=0,both_full=0,positive_first16=0,positive_full=0,positive_first_byte=0,first16_correct_sum=0.,first16_wrong_sum=0.,full_correct_sum=0.,full_wrong_sum=0.,first16_bytes=0,full_bytes=0,max_length_difference=0,unequal_length_pairs=0)
        for i,j in ps:
            diff=abs(len(L.wire(rows[i]['prompt']).encode())-len(L.wire(rows[j]['prompt']).encode()));accum['max_length_difference']=max(diff,accum['max_length_difference']);accum['unequal_length_pairs']+=int(diff>0)
            if name=='same_length_disjoint':need(diff==0,'evaluation length match')
            wins16=[];wins=[]
            for k,d in ((i,j),(j,i)):
                c=correct[k];w=L.score_answer(m,rows[k],donor=rows[d])[0];n=min(16,len(c));need(c.shape==w.shape,'matched answer shape')
                wins16.append(bool(w[:n].sum()>c[:n].sum()));wins.append(bool(w.sum()>c.sum()));accum['positive_first_byte']+=int(w[0]>c[0]);accum['first16_bytes']+=n;accum['full_bytes']+=len(c)
                for key,val in [('first16_correct_sum',c[:n]),('first16_wrong_sum',w[:n]),('full_correct_sum',c),('full_wrong_sum',w)]:accum[key]+=float(val.sum())
            accum['both_first16']+=int(all(wins16));accum['both_full']+=int(all(wins));accum['positive_first16']+=sum(wins16);accum['positive_full']+=sum(wins)
        for scope in ('first16','full'):
            n=accum[scope+'_bytes'];c=accum.pop(scope+'_correct_sum');w=accum.pop(scope+'_wrong_sum');accum[scope+'_correct_bpb']=c/n/math.log(2) if n else None;accum[scope+'_wrong_bpb']=w/n/math.log(2) if n else None;accum[scope+'_gain_bpb']=(w-c)/n/math.log(2) if n else None
        out[name]=accum
    return out

def run(A,m,opt,p,cp,training,panels,geometry,fresh,swaps,R,D,V,C,G,train,test,seed,cycles,data,emit,arms=('LIKELIHOOD','CONTRAST')):
    n=len(train);need(n==cycles*8,'one complete continuation exposure')
    gen=torch.Generator().manual_seed(seed+691111);order=torch.randperm(n,generator=gen).reshape(cycles,2,4);dm=donors(train,seed+691113)
    if n==1024:need(len(dm)>=n//2,'insufficient exact-length matched training prompts')
    common,common_sha=A.adaptation_schedule(torch,p,cp,seed+691112,cycles)
    out={'base_sha':V.digest_model(m),'language_order_sha':hashlib.sha256(json.dumps(order.tolist()).encode()).hexdigest(),'common_order_sha':common_sha,'donor_sha':L.digest(sorted(dm.items())),'matched_training_cases':len(dm),'margin_nats_per_byte':MARGIN,'coefficient':COEF,'baseline_attribution':attribution(m,test),'arms':{}}
    weights=copy.deepcopy(m.state_dict());optim=copy.deepcopy(opt.state_dict())
    for arm in arms:
        m.load_state_dict(weights);opt.load_state_dict(copy.deepcopy(optim));need(V.digest_model(m)==out['base_sha'],'matched RAM fork')
        for pg in opt.param_groups:pg['lr']=.0005
        rec={'initial_sha':V.digest_model(m),'counts':dict.fromkeys(('resume','continuity','revision','wording','language'),0),'last_losses':{},'train_real_cases':0,'train_real_bytes':0,'train_eos_targets':0,'matched_cases':0,'active_margin_cases':0,'gain_sum':0.};out['arms'][arm]=rec
        for j,group in enumerate(common):
            spec=[(t,ids,h) for t,(ids,h) in group if t!='extra_resume'];spec.extend(('language',order[j,i],()) for i in range(2))
            for t,ids,h in spec:
                m.train();opt.zero_grad(set_to_none=True)
                if t=='language':
                    ii=ids.tolist();rows=[train[i] for i in ii];wrong={k:train[dm[i]] for k,i in enumerate(ii) if i in dm}
                    loss,nb,ne,metrics=objective(m,rows,wrong,arm);rec['train_real_cases']+=len(rows);rec['train_real_bytes']+=nb;rec['train_eos_targets']+=ne;rec['matched_cases']+=metrics['matched'];rec['active_margin_cases']+=metrics['active'];rec['gain_sum']+=metrics['gain_sum'];rec['last_margin_loss']=metrics['margin_loss']
                elif t=='resume':loss=R.objective(torch,m,p[t]['train'],ids,*h,True)
                elif t=='continuity':loss=D.objective(torch,m,p[t]['train'],ids,True)
                elif t=='revision':loss=V.objective(torch,m,p[t]['train'],ids,*h,'SCALAR')
                else:
                    need(t=='enroll','unexpected task');loss=A.transfer_loss(torch,m,training[j%len(training)],ids,D);t='wording'
                need(bool(torch.isfinite(loss)),'nonfinite continuation loss');loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step();rec['counts'][t]+=1;rec['last_losses'][t]=float(loss.detach());data['optimizer_updates']+=1
                if t=='language':data['conditional_language_updates']+=1
            if j==0 or (j+1)%16==0 or j+1==cycles:emit('CONDITIONAL_CONTINUATION',{'seed':seed,'arm':arm,'cycle':j+1,'counts':rec['counts'],'last_losses':rec['last_losses'],'matched_cases':rec['matched_cases'],'active_margin_cases':rec['active_margin_cases']})
        need(sum(rec['counts'].values())==6*cycles and rec['train_real_cases']==n and rec['train_eos_targets']==n,'continuation census');need(rec['train_real_bytes']==sum(len(L.wire(x['prompt']).encode())+len(x['reference'].encode()) for x in train),'complete positive byte census');need(rec['matched_cases']==(len(dm) if arm=='CONTRAST' else 0),'negative census')
        rec['final_sha']=V.digest_model(m);rec['language']=L.evaluate(m,test);rec['attribution']=attribution(m,test);rec['independent']=A.independent(torch,m,p,R,D,V,causal=True)
        rec['composition']={k:C.evaluate(torch,m,v,R,D,'full') for k,v in panels.items()};rec['geometry']={k:C.evaluate(torch,m,v,R,D,'full') for k,v in geometry.items()};rec['fresh']={k:C.evaluate(torch,m,v,R,D,'full') for k,v in fresh.items()};rec['role_swap']={k:G.role_test(torch,m,geometry[k],v,D) for k,v in swaps.items()};rec['composition_causal']={iv:C.evaluate(torch,m,panels['fresh_long'],R,D,iv) for iv in ('swap_cell','no_first_commit','no_carry')}
        need(V.digest_model(m)==rec['final_sha'],'evaluation mutated weights');emit('CONDITIONAL_RESULT',{'seed':seed,'arm':arm,'answer_bpb':rec['language']['answer_bpb'],'attribution':rec['attribution'],'independent':{k:rec['independent'][k] for k in ('resume','continuity','revision')}})
    return out
