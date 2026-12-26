"""Bounded signed stage-3 residual reentry. No logits or typed values in transition."""
import hashlib,math
import torch
from torch.nn import functional as F
from original_science import need
from coexist import build_batch,mixed_forward
from live_slots import TOL

D=768; GAIN=.5; ALPHA=.5; DELAYS=4; GROUPS=8; SEED=20461223

def digest(x):return hashlib.sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
def rms(x):return x.square().mean().sqrt()
def bounded(x):
    need(x.shape==(D,) and x.dtype==torch.float32 and bool(torch.isfinite(x).all()),'residual geometry')
    return x/rms(x).clamp_min(1.)
def residual(h,b):return bounded((h-b)/rms(b).clamp_min(1e-6))
def stats(x):return dict(sha256=digest(x),rms=float(rms(x)))

class State:
    def __init__(self,auth,ticket,bank,owner,request,initial):
        need(auth.valid(ticket,bank,[owner],request),'initial state authority')
        self.auth=auth;self.ticket=ticket;self.bank=bank;self.owner=owner;self.request=request
        self.h=bounded(initial).clone();self.static=self.h.clone();self.last=owner.clock;self.steps=0;self.closed=False
    def clear(self):
        self.h.zero_();self.static.zero_();self.closed=True;self.ticket=None
    def allowed(self,q):
        if self.closed:return False
        if not self.auth.valid(self.ticket,self.bank,[self.owner],self.request):self.clear();return False
        return self.auth.valid(self.ticket,self.bank,[self.owner],q)
    def read(self,q,static=False):
        return (self.static if static else self.h).clone() if self.allowed(q) else None
    def advance(self,q,innovation):
        need(self.allowed(q) and self.owner.clock==self.last+1 and self.steps<DELAYS,'state update clock or scope')
        old=stats(self.h);v=bounded(innovation);new=bounded((1-ALPHA)*self.h+ALPHA*v);delta=float(rms(new-self.h));self.h.copy_(new);self.last=self.owner.clock;self.steps+=1
        return dict(before=old,innovation=stats(v),after=stats(self.h),delta=delta,step=self.steps,clock=self.last)

@torch.no_grad()
def probe(model,chain,b,sem_dir=None,native_dir=None):
    # No post-logit edit; capture downstream stage-3 hidden prior to slot 3.
    n=int(b['seq_lengths'][0]);ids=b['input_ids'][:,:n];lp=b['latent_positions'];ap=int(b['answer_position'][0]);mask=b['attention_mask'][:,:n]
    need(ids.shape==(1,n) and lp.shape==(1,4) and n<=1024 and ap==n-1 and bool((mask==1).all()),'probe geometry')
    for d in (sem_dir,native_dir):
        if d is not None:need(d.shape==(D,) and d.dtype==torch.float32 and d.device==ids.device and bool(torch.isfinite(d).all()) and float(rms(d))<=1.00001,'direction geometry')
    calls=0;z3=None;orig=chain._forward_blocks
    def hook(m,x,am):
        nonlocal calls,z3
        h=orig(m,x,am);j=calls;calls+=1
        if j==2 and (sem_dir is not None or native_dir is not None):
            p=int(lp[0,j])-1;z=h[0,p];direction=torch.zeros_like(z)
            if sem_dir is not None:direction=direction+GAIN*sem_dir
            if native_dir is not None:direction=direction+.25*native_dir
            h=h.clone();h[0,p]=z+rms(z)*direction
        if j==3:z3=h[0,int(lp[0,j])-1].clone()
        return h
    chain._forward_blocks=hook
    try:out=chain.v5_chain_forward(model,ids,latent_positions=lp,attention_mask=mask,k_steps=4)
    finally:chain._forward_blocks=orig
    l=out.final_logits[:,ap,:].clone();need(calls==5 and z3 is not None and bool(torch.isfinite(l).all()) and bool(torch.isfinite(z3).all()),'probe finite');return l,z3

def direct_dir(proj,value):
    p=torch.zeros(8,device=proj.device);p[value-1]=4096;return F.normalize(p@proj,dim=-1,eps=1e-12)*math.sqrt(D)
def native_dir(w,coords):return bounded(torch.tensor([coords],device=w.device,dtype=torch.float32).matmul(w)[0]/math.sqrt(6))
def prediction(l,ids):return dict(token=int(l.argmax()),scores=[float(l[0,i]) for i in ids])

@torch.no_grad()
def run(model,chain,builder,tok,context,w,proj,api,ns,device,ids,frames,groups=GROUPS):
    import random
    need(1<=groups<=GROUPS and len(frames)==GROUPS,'fixed population');rng=random.Random(SEED);results=[]
    for g in range(groups):
        nonce=f'{rng.getrandbits(48):012x}';queries=[f'Registered proposition F0 {nonce} {letter} is true.' for letter in ('A','B')];tree=ns['TREES']['AND'];qs=[ns['render_request'](tree,queries,v) for v in (0,1)];other=ns['render_request'](ns['TREES']['OR'],queries,1);batch=[build_batch(builder,tok,context,q,device) for q in qs];ob=build_batch(builder,tok,context,other,device);keys=ns['orthogonal_keys']([ns['address_key'](q,device) for q in queries],queries);dk=ns['derived_address'](keys,queries,device)
        owners=[];states=[];cases=[];cells=[];banks=[];auths=[];tickets=[]
        try:
            for v in (1,2,3):
                owner=api.owner(74100+g*3+v);owners.append(owner);bank=ns['TypedBank'](dk);banks.append(bank);c=torch.zeros(1,4,32,32,device=device);mask=torch.tensor([((1,2),(2,2),(3,2))[v-1]],device=device);t=bank.prepare('AND',mask);need(int(t[3][0])==v,'typed oracle');owner.advance();owner.feed(qs[0].encode(),visible=False);owner.issue(ns['binding_snapshot'](qs[0],t[2],mask[0],c[0]));owner.finish(ns['typed_payload'](v),1);c,ok=bank.commit(c,t);need(ok,'bank commit');cells.append(c);auth=ns['CarrierAuthority'](queries);auths.append(auth);ticket=auth.admit(bank,c,[owner],qs[0],[owner.feed(qs[0].encode())]);tickets.append(ticket)
                base,h0=probe(model,chain,batch[0]);direct,h1=probe(model,chain,batch[0],direct_dir(proj,int(auth.read(ticket,bank,c,[owner],qs[0])[0])));reference,_=mixed_forward(model,chain,batch[0],[0.]*6,w,proj,v);err=float((direct-reference).abs().max());need(err<=TOL and int(direct.argmax())==int(reference.argmax()),'acquisition reference parity');state=State(auth,ticket,bank,owner,qs[0],residual(h1,h0));states.append(state);cases.append(dict(group=g,nonce=nonce,target=v,ticket=ticket,acquisition=dict(base=prediction(base,ids),direct=prediction(direct,ids),state=stats(state.h),reference_error=err),events=[]))
            # Repeated observation boundaries: intervening different prompt, then independent registered prompt.
            for j in range(1,DELAYS+1):
                b=batch[j%2];q=qs[j%2]
                for i,(owner,state,case) in enumerate(zip(owners,states,cases)):
                    owner.advance();owner.feed(other.encode());need(state.read(other) is None and not state.closed,'unrelated scope must bypass without erase');off,_=probe(model,chain,ob,state.read(other));plain,_=probe(model,chain,ob);need(torch.equal(off,plain),'scope logits');owner.feed(q.encode());d=state.read(q);s=state.read(q,True);need(d is not None and s is not None,'authorized delayed read');base,h0=probe(model,chain,b);rec,h1=probe(model,chain,b,d);static,_=probe(model,chain,b,s)
                    # Independent typed baseline reads its own carrier; recurrent path consumed only metadata and h.
                    val=auths[i].read(tickets[i],banks[i],cells[i],[owner],q);need(val is not None and int(val[0])==i+1,'typed control');direct,_=probe(model,chain,b,direct_dir(proj,int(val[0])))
                    event=dict(epoch=j,variant=j%2,clock=owner.clock,scope_exact=True,base=prediction(base,ids),recurrent=prediction(rec,ids),static=prediction(static,ids),direct=prediction(direct,ids),static_state=stats(s),transition=state.advance(q,residual(h1,h0)))
                    need(state.allowed(q),'post update authority');after=stats(state.h)
                    try:state.advance(q,residual(h1,h0))
                    except RuntimeError:pass
                    else:raise RuntimeError('duplicate epoch update accepted')
                    need(stats(state.h)==after,'duplicate update mutated state');event['duplicate_rejected']=True;case['events'].append(event)
            # Final donor and native interference are read-only offline diagnostic interventions.
            frame=frames[g];nd=native_dir(w,frame['coords']);b=batch[1];q=qs[1]
            for i,(owner,state,case) in enumerate(zip(owners,states,cases)):
                before=stats(state.h);own=state.read(q);donor=states[(i+1)%3].read(q);need(own is not None and donor is not None,'donor scope')
                dl,_=probe(model,chain,b,donor);rl,_=probe(model,chain,b,own);mb,_=probe(model,chain,b,None,nd);mr,_=probe(model,chain,b,own,nd);md,_=probe(model,chain,b,direct_dir(proj,i+1),nd)
                ref,_=mixed_forward(model,chain,b,frame['coords'],w,proj,i+1);err=float((md-ref).abs().max());need(err<=TOL and int(md.argmax())==int(ref.argmax()),'mixed direct reference parity')
                case['final']=dict(reference_error=err,own=prediction(rl,ids),donor=prediction(dl,ids),donor_target=(i+1)%3+1,donor_state=stats(donor),state=before,native_frame_sha256=frame['frame_sha256'],mixed_base=prediction(mb,ids),mixed_recurrent=prediction(mr,ids),mixed_direct=prediction(md,ids));need(stats(state.h)==before,'diagnostic read mutated state')
            for i,(owner,state,case) in enumerate(zip(owners,states,cases)):
                if (g+i)%2==0:
                    cells[i]=banks[i].invalidate(cells[i],0);owner.invalidate();kind='revision'
                else:
                    owner.advance(8);owner.live=None;kind='expiry'
                owner.feed(q.encode(),visible=False);need(state.read(q) is None and state.closed and not bool(state.h.any()) and not bool(state.static.any()),'revocation zero');rev,_=probe(model,chain,b,state.read(q));base,_=probe(model,chain,b);need(torch.equal(rev,base),'revocation logits');case['revocation']=dict(kind=kind,clock=owner.clock,exact=True,zero=True,closed=state.closed);results.append(case)
        finally:
            for state in states:state.clear()
            for owner in owners:owner.close()
    return results
