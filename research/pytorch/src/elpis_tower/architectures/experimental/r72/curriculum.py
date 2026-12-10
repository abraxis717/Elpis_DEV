"""R70B matched language objective continuation. No runtime modifications."""
import copy, math
import torch
from torch.nn import functional as F
from . import language_task as L
from . import conditional as P
from . import dynamics as Y
from .composition_task import need

ARMS=('BALANCED','RESPONSE')

def objective(m,rows,arm):
    x,y,pm,am,em=L.pack(rows);log,s=L.forward(m,x)
    need(s.position==x.shape[1],'real byte position')
    l=F.cross_entropy(log.flatten(0,1),y.flatten(),ignore_index=258,reduction='none').reshape_as(y)
    answer=l[am|em].mean()
    if arm=='BALANCED': loss=.5*l[pm].mean()+.5*answer
    else:
        need(arm=='RESPONSE','unknown objective');loss=answer
    return loss,int(pm.sum()),int(am.sum()),int(em.sum())

def run(A,m,opt,p,cp,training,panels,geometry,fresh,R,D,V,C,train,test,seed,data,emit,epochs=2,arms=ARMS):
    n=len(train);need(n%4==0 and n>=8,'language batch geometry')
    width=min(8,n//4);need(n%(4*width)==0,'complete language cycles')
    per_epoch=n//(4*width);cycles=epochs*per_epoch
    g=torch.Generator().manual_seed(seed+700211)
    orders=[torch.randperm(n,generator=g).reshape(per_epoch,width,4).tolist() for _ in range(epochs)]
    for order in orders:need(sorted(i for row in order for batch in row for i in batch)==list(range(n)),'exact epoch census')
    common,common_sha=A.adaptation_schedule(torch,p,cp,seed+700212,cycles)
    probe_ids=torch.randperm(n,generator=torch.Generator().manual_seed(700213))[:min(64,n)].tolist();probe=[train[i] for i in probe_ids]
    out={'base_sha':V.digest_model(m),'epochs':epochs,'language_batches_per_cycle':width,'cycles':cycles,'language_order_sha':L.digest(orders),'common_order_sha':common_sha,'train_probe_sha':L.digest(probe_ids),'arms':{}}
    out['baseline']={'heldout_teacher':Y.teacher(m,test),'training_probe_teacher':Y.teacher(m,probe),'attribution':P.attribution(m,test)}
    weights=copy.deepcopy(m.state_dict());optim=copy.deepcopy(opt.state_dict())
    # Verify the balanced objective's value and all native gradients exactly against the old implementation.
    m.zero_grad(set_to_none=True);old,*_=L.objective(m,train[:4]);old.backward();grad={k:v.grad.detach().clone() for k,v in m.named_parameters() if v.grad is not None};m.zero_grad(set_to_none=True)
    new,*_=objective(m,train[:4],'BALANCED');new.backward();need(torch.equal(old,new) and all((v.grad is None if k not in grad else v.grad is not None and torch.equal(v.grad,grad[k])) for k,v in m.named_parameters()),'balanced objective parity');m.zero_grad(set_to_none=True);out['balanced_exact_gradient_parity']=True;del grad,old,new
    for arm in arms:
        m.load_state_dict(weights);opt.load_state_dict(copy.deepcopy(optim));need(V.digest_model(m)==out['base_sha'],'matched RAM fork')
        for pg in opt.param_groups:pg['lr']=.0005
        rec={'initial_sha':V.digest_model(m),'counts':dict.fromkeys(('resume','continuity','revision','wording','language'),0),'prompt_bytes':0,'response_bytes':0,'eos_targets':0,'snapshots':{}};out['arms'][arm]=rec
        for epoch,order in enumerate(orders):
            for i,lang in enumerate(order):
                j=epoch*per_epoch+i;spec=[(t,ids,h) for t,(ids,h) in common[j] if t!='extra_resume'];spec.extend(('language',ids,()) for ids in lang)
                for t,ids,h in spec:
                    m.train();opt.zero_grad(set_to_none=True)
                    if t=='language':
                        loss,np,na,ne=objective(m,[train[k] for k in ids],arm);rec['prompt_bytes']+=np;rec['response_bytes']+=na;rec['eos_targets']+=ne;data['curriculum_language_updates']+=1
                    elif t=='resume':loss=R.objective(torch,m,p[t]['train'],ids,*h,True)
                    elif t=='continuity':loss=D.objective(torch,m,p[t]['train'],ids,True)
                    elif t=='revision':loss=V.objective(torch,m,p[t]['train'],ids,*h,'SCALAR')
                    else:
                        need(t=='enroll','unexpected task');loss=A.transfer_loss(torch,m,training[j%len(training)],ids,D);t='wording'
                    need(bool(torch.isfinite(loss)),'nonfinite curriculum loss');loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step();rec['counts'][t]+=1;data['optimizer_updates']+=1;data['curriculum_updates']+=1
                if j==0 or (j+1)%8==0 or j+1==cycles:emit('CURRICULUM_TRAIN',{'seed':seed,'arm':arm,'epoch':epoch+1,'cycle':j+1,'counts':rec['counts'],'last_loss':float(loss.detach())})
            m.eval();rec['snapshots'][str(epoch+1)]={'heldout':Y.evaluate(m,test,seed,full=False),'training_probe_teacher':Y.teacher(m,probe),'attribution':P.attribution(m,test),'independent':A.independent(torch,m,p,R,D,V)}
            emit('CURRICULUM_EPOCH',{'seed':seed,'arm':arm,'epoch':epoch+1,'teacher':rec['snapshots'][str(epoch+1)]['heldout']['teacher'],'independent':rec['snapshots'][str(epoch+1)]['independent']})
        need(rec['counts']==dict(resume=cycles,continuity=cycles,revision=cycles,wording=cycles,language=epochs*n//4),'update census')
        need(rec['prompt_bytes']==epochs*sum(len(L.wire(x['prompt']).encode()) for x in train) and rec['response_bytes']==epochs*sum(len(x['reference'].encode()) for x in train) and rec['eos_targets']==epochs*n,'complete byte and EOS census')
        rec['final_sha']=V.digest_model(m);rec['independent_causal']=A.independent(torch,m,p,R,D,V,causal=True)
        rec['composition']={k:{'cases':v['cases'],'exact':v['exact'],'both_pair_exact':v['both_pair_exact']} for k,v in ((k,C.evaluate(torch,m,panels[k],R,D,'full')) for k in ('long','fresh_long','fresh_wording'))}
        rec['composition_causal']={iv:{'exact':v['exact'],'opposite_exact':v['opposite_exact']} for iv,v in ((iv,C.evaluate(torch,m,panels['fresh_long'],R,D,iv)) for iv in ('swap_cell','no_first_commit','no_carry'))}
        rec['geometry']={k:C.evaluate(torch,m,v,R,D,'full')['exact'] for k,v in fresh.items()};rec['prompt_trace']=Y.trace(m,test)
        need(V.digest_model(m)==rec['final_sha'],'evaluation mutated weights')
    return out
