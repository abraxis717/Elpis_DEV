"""Deterministic bounded R72 operator probe; no learned competence claim."""
import importlib,sys,hashlib,json,torch
from torch.nn import functional as F
prefix=sys.argv[1] if len(sys.argv)>1 else 'elpis_tower.architectures.experimental.r72.'
modules={n:importlib.import_module(prefix+n) for n in ('unified','header','language_task','prompt_substrate','retrieval_binding','record_binding','fact_geometry','window_enrollment')}
U,H,L,S,R,E,FG,W=modules.values()
torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.manual_seed(92341)
m=U.UnifiedTower(U.Geometry(dim=128,layers=2,heads=4,key=16,value=16,conv=3,local_width=256,expert_width=256,chunk=32),rank=16)
res={'parameters':sum(p.numel() for p in m.parameters()),'tensors':{}}
def digest(name,t):
 assert torch.isfinite(t).all(),name
 res['tensors'][name]=hashlib.sha256(t.detach().contiguous().cpu().numpy().tobytes()).hexdigest()
def state(name,s):
 res[name+'_position']=s.position
 for i,t in enumerate(s.cells+s.tails):
  if t is not None:digest(name+str(i),t)
for n,p in m.state_dict().items():digest('initial.'+n,p)
pop,_=E.population(4,4);rows=pop['heldout'][:4];x,y,pm,am,em=L.pack(rows)
a,s=L.forward(m,x);b,t=H.forward(m,x,pm,False);assert torch.equal(a,b);state('language',s);digest('language_logits',a)
a,s=H.forward(m,x,pm,True);digest('header',a);state('header_state',s)
a,s=S.forward(m,x,pm);digest('prompt',a);state('prompt_state',s)
a,_,_,_,_,s=R.forward(m,rows,'ANCHOR_BANK');digest('retrieval',a);state('retrieval_state',s)
a,_,_,_,_,route=E.forward(m,rows);digest('record',a);digest('route',route)
rr=FG.render(rows,'base');loss,*_=FG.objective(m,rr);digest('geometry_loss',loss);loss.backward()
for n,p in m.named_parameters():
 if p.grad is not None:digest('geometry_grad.'+n,p.grad)
res['gradient_tensors']=sum(p.grad is not None for p in m.parameters());assert res['gradient_tensors']>0
m.zero_grad(set_to_none=True)
for arm in ('FLAT','WINDOW'):
 loss,*_=W.objective(m,rr,arm);digest('window_'+arm+'_loss',loss);loss.backward()
 for n,p in m.named_parameters():
  if p.grad is not None:digest('window_'+arm+'_grad.'+n,p.grad)
 m.zero_grad(set_to_none=True)
# Actual multi-hop recurrence, no synthetic byte cursor advance.
s=m.new_state(1);z=m.encode(torch.tensor([[1,2,3,4]]),s)[:,-1];raw=torch.arange(64,dtype=torch.long)+32;p,v=S.pack_pages([raw]);bank=m.enroll(p,v);logits,scores,cell=m.reason(z,s,bank,3);assert s.position==4;digest('reason_logits',logits);digest('reason_scores',scores);digest('reason_cell',cell);state('reason_state',s)
print(json.dumps(res,sort_keys=True))
