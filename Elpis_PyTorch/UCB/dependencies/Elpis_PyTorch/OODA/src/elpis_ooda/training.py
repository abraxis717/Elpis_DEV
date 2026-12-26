"""R4C continuous-stream PyTorch training operations, extracted without the research harness.
Use caller-provided byte tensors; corpus sampling, experiment registration and save policy belong to DEV.
"""
import hashlib,json,math,time
from .checkpoint import state_sha as wh

def digest(b):return hashlib.sha256(b).hexdigest()
def gate(r,n,ok):
    a=r.setdefault('gate_counts',{}).setdefault(n,[0,0]);a[1]+=1;a[0]+=int(bool(ok))
    if not bool(ok):raise RuntimeError(n)

def decisions(core,h,joint=True):
    import torch
    c=torch.zeros_like(h);z=h+.5*core.backbone.apra(torch.cat((h,c,c),-1));one=core.read(z)
    if not joint:return one,None
    d=.5*core.correction(torch.cat((z,z,z),-1));rms=lambda v:v.square().mean(-1,keepdim=True).clamp_min(1e-20).sqrt();fixed=core.read(z+d*(.125/(rms(d)/rms(z))).clamp(max=1.));return one,fixed

def encode(m,x,s):
    import torch
    return torch.cat([m.encode(x[:,i:i+64],s) for i in range(0,x.shape[1],64)],1)

def train(core,x,arm,r,epochs=2,batch=8,prefix=96,tbptt=128):
    import torch
    import torch.nn.functional as F
    m=core.backbone;core.train().requires_grad_(True);joint=arm=='joint';core.correction.requires_grad_(joint);frozen_c=wh(core.correction);initial={n:p.detach().clone() for n,p in core.named_parameters()};opt=torch.optim.AdamW([p for p in core.parameters() if p.requires_grad],lr=2e-4,weight_decay=.01);rng=torch.Generator().manual_seed(410561);n=x.shape[1]-prefix;losses=[];gradmax=0.;corrgrad=0.;targets=0;t=time.perf_counter();order=[]
    for _ in range(epochs):
        ids=torch.randperm(len(x),generator=rng);order.extend(ids.tolist())
        for ix in ids.split(batch):
            a=x[ix];s=m.new_state(len(a));opt.zero_grad(set_to_none=True);total=0.
            # Warm prefix (all previous bytes); graph truncation never resets numerical state.
            with torch.no_grad():encode(m,a[:,:prefix-1],s)
            for i in range(prefix-1,a.shape[1]-1,tbptt):
                j=min(i+tbptt,a.shape[1]-1);h=encode(m,a[:,i:j],s);one,fixed=decisions(core,h,joint);y=a[:,i+1:j+1];l1=F.cross_entropy(one.flatten(0,1),y.flatten(),reduction='sum');loss=l1 if not joint else .5*(l1+F.cross_entropy(fixed.flatten(0,1),y.flatten(),reduction='sum'));(loss/(len(a)*n)).backward();total+=float(loss.detach());s.cells=[v.detach() for v in s.cells];s.tails=[v.detach() for v in s.tails];gate(r,'tbptt_clock',s.position==j and all(not v.requires_grad for v in s.cells+s.tails));gate(r,'train_protected',not bool(s.cells[0][...,:3].count_nonzero()))
            with torch.no_grad():encode(m,a[:,-1:],s)
            gate(r,'train_final_clock',s.position==a.shape[1]);g=torch.nn.utils.clip_grad_norm_(core.parameters(),1.);gate(r,'finite_gradient',torch.isfinite(g));gradmax=max(gradmax,float(g));corrgrad=max(corrgrad,max([float(p.grad.norm()) for p in core.correction.parameters() if p.grad is not None] or [0.]));opt.step();targets+=len(a)*n;losses.append(total/(len(a)*n*math.log(2)))
    gate(r,'correction_training',corrgrad>0 if joint else wh(core.correction)==frozen_c and corrgrad==0);gate(r,'train_targets',targets==epochs*len(x)*n);updated=sum(p.numel() for k,p in core.named_parameters() if not torch.equal(initial[k],p));gate(r,'weights_updated',updated>0);core.eval().requires_grad_(False)
    return {'steps':len(losses),'targets':targets,'first8_bpb':sum(losses[:8])/len(losses[:8]),'last8_bpb':sum(losses[-8:])/len(losses[-8:]),'max_grad':gradmax,'max_correction_grad':corrgrad,'updated_parameters':updated,'order_sha256':digest(json.dumps(order).encode()),'ms':round((time.perf_counter()-t)*1000,3)}

def evaluate(core,x,r,prefix=96):
    import torch
    import torch.nn.functional as F
    scores={};losses={p:[] for p in ('one','fixed')};correct={p:0 for p in losses};t=time.perf_counter()
    with torch.no_grad():
        for a in x.split(8):
            s=core.backbone.new_state(len(a));h=encode(core.backbone,a,s);one,fixed=decisions(core,h);y=a[:,prefix:];gate(r,'evaluation_clock',s.position==a.shape[1]);gate(r,'operator_parity',torch.equal(one,core.decision(h,'one')) and torch.equal(fixed,core.decision(h,'fixed')))
            for p,l in [('one',one),('fixed',fixed)]:
                l=l[:,prefix-1:-1];losses[p].append(F.cross_entropy(l.flatten(0,1),y.flatten(),reduction='none').reshape_as(y)/math.log(2));correct[p]+=int((l.argmax(-1)==y).sum())
    for p in losses:
        v=torch.cat(losses[p]);losses[p]=v;scores[p]={'bpb':float(v.mean()),'late_bpb':float(v[:,v.shape[1]//2:].mean()),'correct':correct[p],'n':v.numel()}
    return scores,losses,round((time.perf_counter()-t)*1000,3)
