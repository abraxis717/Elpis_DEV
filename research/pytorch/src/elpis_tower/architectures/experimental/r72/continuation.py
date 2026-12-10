"""Matched native language continuation; no new module or adapter in inference."""
import hashlib,json,copy
import torch
from . import language_task as L
from .composition_task import need

ARMS=('REPLAY','LANGUAGE')

def run(A,m,opt,p,cp,training,panels,geometry,fresh,swaps,R,D,V,C,G,train,test,seed,cycles,data,emit):
    n=len(train);need(n==cycles*8,'one complete corpus exposure required')
    gen=torch.Generator().manual_seed(seed+690111);orders=torch.randperm(n,generator=gen).reshape(cycles,2,4);need(len(set(orders.flatten().tolist()))==n,'language exposure duplication')
    common,order=A.adaptation_schedule(torch,p,cp,seed+690112,cycles);extra,extra_sha=A.schedule(torch,p,seed+690113,cycles)
    out={'language_order_sha':hashlib.sha256(json.dumps(orders.tolist()).encode()).hexdigest(),'common_order_sha':order,'extra_order_sha':extra_sha,'base_sha':V.digest_model(m),'baseline_language':L.evaluate(m,test),'causality_max_abs':L.causality_check(m,train[:4]),'arms':{}}
    out['baseline_geometry']={k:C.evaluate(torch,m,v,R,D,'full') for k,v in geometry.items()};out['baseline_fresh']={k:C.evaluate(torch,m,v,R,D,'full') for k,v in fresh.items()}
    weights=copy.deepcopy(m.state_dict());optim=copy.deepcopy(opt.state_dict())
    for arm in ARMS:
        m.load_state_dict(weights);opt.load_state_dict(copy.deepcopy(optim));need(V.digest_model(m)==out['base_sha'],'matched RAM fork');rec={'initial_sha':V.digest_model(m),'counts':dict.fromkeys(('resume','continuity','revision','wording','language','extra_resume','extra_continuity'),0),'last_losses':{},'train_real_bytes':0,'train_eos_targets':0,'train_real_cases':0};out['arms'][arm]=rec
        for group in opt.param_groups:group['lr']=.0005
        for j,group in enumerate(common):
            spec=[(t,ids,h) for t,(ids,h) in group if t!='extra_resume']
            spec.extend([('language',orders[j,i],()) for i in range(2)] if arm=='LANGUAGE' else [('extra_resume',*extra['resume'][j]),('extra_continuity',*extra['continuity'][j])])
            for t,ids,h in spec:
                m.train();opt.zero_grad(set_to_none=True)
                if t=='language':
                    loss,nb,ne=L.objective(m,[train[i] for i in ids.tolist()]);rec['train_real_bytes']+=nb;rec['train_eos_targets']+=ne;rec['train_real_cases']+=len(ids)
                elif t in ('resume','extra_resume'):loss=R.objective(torch,m,p['resume']['train'],ids,*h,True)
                elif t in ('continuity','extra_continuity'):loss=D.objective(torch,m,p['continuity']['train'],ids,True)
                elif t=='revision':loss=V.objective(torch,m,p['revision']['train'],ids,*h,'SCALAR')
                else:
                    need(t=='enroll','unexpected task');loss=A.transfer_loss(torch,m,training[j%len(training)],ids,D);t='wording'
                need(bool(torch.isfinite(loss)),'nonfinite continuation loss');loss.backward()
                if t=='language' and rec['counts'][t]==0:
                    gn={}
                    for prefix in ('embed','blocks','substrate','final_norm'):
                        gs=[v.grad for k,v in m.named_parameters() if k.startswith(prefix+'.') and v.grad is not None];need(gs,'language missing gradient '+prefix);gn[prefix]=sum(float(g.square().sum()) for g in gs)**.5;need(gn[prefix]>0,'language zero gradient '+prefix)
                    need(all(v.grad is None for k,v in m.named_parameters() if k.startswith(('page_net.','initial_q.','read_q.','write_key.','prediction_to_z.'))),'language direct APRA gradient');rec['first_language_grad']=gn
                torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step();rec['counts'][t]+=1;rec['last_losses'][t]=float(loss.detach());data['optimizer_updates']+=1
                if t=='language':data['native_language_updates']+=1
            if j==0 or (j+1)%16==0 or j+1==cycles:emit('NATIVE_CONTINUATION',{'seed':seed,'arm':arm,'cycle':j+1,'counts':rec['counts'],'last_losses':rec['last_losses'],'real_bytes':rec['train_real_bytes']})
        need(sum(rec['counts'].values())==6*cycles,'matched updates');need(rec['train_real_cases']==(n if arm=='LANGUAGE' else 0),'language case census');need(rec['train_eos_targets']==rec['train_real_cases'],'EOS census')
        if arm=='LANGUAGE':need(rec['train_real_bytes']==sum(len(L.wire(x['prompt']).encode())+len(x['reference'].encode()) for x in train),'complete byte census')
        rec['final_sha']=V.digest_model(m);rec['language']=L.evaluate(m,test);rec['independent']=A.independent(torch,m,p,R,D,V,causal=True)
        rec['composition']={k:C.evaluate(torch,m,v,R,D,'full') for k,v in panels.items()};rec['geometry']={k:C.evaluate(torch,m,v,R,D,'full') for k,v in geometry.items()};rec['fresh']={k:C.evaluate(torch,m,v,R,D,'full') for k,v in fresh.items()};rec['role_swap']={k:G.role_test(torch,m,geometry[k],v,D) for k,v in swaps.items()}
        rec['composition_causal']={iv:C.evaluate(torch,m,panels['fresh_long'],R,D,iv) for iv in ('swap_cell','no_first_commit','no_carry')}
        need(V.digest_model(m)==rec['final_sha'],'evaluation mutated weights');emit('NATIVE_RESULT',{'seed':seed,'arm':arm,'language':{k:rec['language'][k] for k in ('answer_bpb','reset_bpb','first16_bpb','first16_reset_bpb')},'independent':{k:rec['independent'][k] for k in ('resume','continuity','revision')}})
    return out
