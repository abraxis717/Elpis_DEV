"""F1: closed-loop stage3 residual transport; no carrier reread after acquisition."""
import random,torch
from recurrence import D,rms,bounded,direct_dir,prediction,stats
from transport_diagnostic import capture,relative
from observability import Map,geometry,edit,pop
from original_science import need
from coexist import build_batch
from adjudicate_observability import SEED,FIT_COEFFS
from adjudicate_f1 import GROUPS,EPOCHS,TEST_SEED,ANALOG_COEFFS

class Loop:
    def __init__(self,source,auth,ticket,bank,owner,request):
        self.h=source.clone();self.initial=source.clone();self.auth=auth;self.ticket=ticket;self.bank=bank;self.owner=owner;self.request=request;self.last=owner.clock;self.steps=0;self.closed=False
    def clear(self):
        self.h.zero_();self.initial.zero_();self.closed=True;self.ticket=None
    def allowed(self,q):
        if self.closed:return False
        if not self.auth.valid(self.ticket,self.bank,[self.owner],self.request):self.clear();return False
        return self.auth.valid(self.ticket,self.bank,[self.owner],q)
    def update(self,q,r):
        need(self.allowed(q) and self.owner.clock==self.last+1 and self.steps<EPOCHS,'update clock or scope')
        need(r.shape==(D,) and r.dtype==torch.float32 and bool(torch.isfinite(r).all()) and float(rms(r))<=1.00001,'state bound')
        old=stats(self.h);delta=float(rms(r-self.h));self.h.copy_(r);self.last=self.owner.clock;self.steps+=1
        return dict(before=old,after=stats(self.h),delta=delta,clock=self.last,step=self.steps)

@torch.no_grad()
def run(model,chain,builder,tok,context,proj,api,ns,device,ids,prior=None,groups=GROUPS):
    need(1<=groups<=GROUPS,'group cap');rng=random.Random(SEED);basis=torch.stack([direct_dir(proj,v) for v in (1,2,3)]);xs=[];ys=[];fit=[];m=None;cases=[];analog=[]
    try:
        for g in range(4):
            nonce,_,_,_,b=pop(rng,ns,builder,tok,context,device);fit.append(nonce);_,base=capture(model,chain,b[0])
            for coeff in FIT_COEFFS:
                d=edit(basis,coeff);_,h=capture(model,chain,b[0],2,d);xs.append(relative(h[3],base[3]));ys.append(relative(h[2],base[2]))
        x=torch.stack(xs);y=torch.stack(ys);m=Map(x,y);meta=dict(fit_nonces=fit,map=m.meta(),zero_exact=not bool(m(torch.zeros_like(x[0])).any()),prior_exact=prior is not None)
        if prior is not None:need(meta['map']==prior['map'] and fit==prior['fit_nonces'],'F0B exact fitted factors')
        x.zero_();y.zero_()
        for z in xs+ys:z.zero_()
        xs.clear();ys.clear();rng=random.Random(TEST_SEED)
        for g in range(groups):
            nonce,queries,qs,other,b=pop(rng,ns,builder,tok,context,device);need(nonce not in fit,'fit collision');base=[capture(model,chain,q) for q in b];keys=ns['orthogonal_keys']([ns['address_key'](q,device) for q in queries],queries);dk=ns['derived_address'](keys,queries,device);owners=[];lanes=[]
            try:
                for v in (1,2,3):
                    owner=api.owner(76100+g*3+v);owners.append(owner);bank=ns['TypedBank'](dk);c=torch.zeros(1,4,32,32,device=device);mask=torch.tensor([((1,2),(2,2),(3,2))[v-1]],device=device);t=bank.prepare('AND',mask);need(int(t[3][0])==v,'typed oracle');owner.advance();owner.feed(qs[0].encode(),visible=False);owner.issue(ns['binding_snapshot'](qs[0],t[2],mask[0],c[0]));owner.finish(ns['typed_payload'](v),1);c,ok=bank.commit(c,t);need(ok,'bank commit');auth=ns['CarrierAuthority'](queries);ticket=auth.admit(bank,c,[owner],qs[0],[owner.feed(qs[0].encode())]);val=auth.read(ticket,bank,c,[owner],qs[0]);need(val is not None and int(val[0])==v,'acquisition');direct,h=capture(model,chain,b[0],2,.5*direct_dir(proj,int(val[0])));d2=relative(h[2],base[0][1][2]);d3=relative(h[3],base[0][1][3]);ref,_=capture(model,chain,b[1],2,.5*direct_dir(proj,int(val[0])));replay,_=capture(model,chain,b[1],2,d2);err=float((ref-replay).abs().max());need(err<=.002 and int(ref.argmax())==int(replay.argmax()),'static direct parity');state=Loop(d3,auth,ticket,bank,owner,qs[0]);case=dict(group=g,nonce=nonce,target=v,ticket=ticket,acquisition=prediction(direct,ids),initial=stats(d3),static_direct_error=err,events=[]);d3.zero_();lanes.append((state,c,d2,case))
                for step in range(1,EPOCHS+1):
                    j=step%2;q=qs[j];bl,h0=base[j]
                    for state,c,d2,case in lanes:
                        owner=state.owner;owner.advance();owner.feed(other.encode());old=stats(state.h);need(not state.allowed(other) and stats(state.h)==old and not state.closed,'scope mutated state');owner.feed(q.encode());need(state.allowed(q),'live scope')
                        # Recurrent path receives no typed value, label or original stage2 displacement.
                        inp=m(state.h);l,h=capture(model,chain,b[j],2,inp);new=relative(h[3],h0[3]);event=state.update(q,new);after=stats(state.h)
                        try:state.update(q,new)
                        except RuntimeError:pass
                        else:raise RuntimeError('duplicate accepted')
                        need(stats(state.h)==after,'duplicate mutated state');static=m(state.initial);ls,_=capture(model,chain,b[j],2,static);ld,_=capture(model,chain,b[j],2,d2)
                        case['events'].append(dict(**event,variant=j,scope_rejected=True,duplicate_rejected=True,geometry=geometry(inp,d2),static_geometry=geometry(static,d2),scores=dict(base=prediction(bl,ids),direct=prediction(ld,ids),static=prediction(ls,ids),recurrent=prediction(l,ids))))
                        for z in (inp,new,static):z.zero_()
                j=EPOCHS%2;q=qs[j]
                for i,(state,c,d2,case) in enumerate(lanes):
                    foreign=lanes[(i+1)%3][0];need(state.allowed(q) and foreign.allowed(q),'donor scope');own=m(state.h);donor=m(foreign.h);lo,_=capture(model,chain,b[j],2,own);ld,_=capture(model,chain,b[j],2,donor);case['final']=dict(state=stats(state.h),donor_state=stats(foreign.h),own=prediction(lo,ids),donor=prediction(ld,ids),geometry=geometry(own,d2));own.zero_();donor.zero_()
                for i,(state,c,d2,case) in enumerate(lanes):
                    owner=state.owner
                    if (g+i)%2==0:c=state.bank.invalidate(c,0);owner.invalidate();kind='revision'
                    else:owner.advance(8);owner.live=None;kind='expiry'
                    owner.feed(q.encode(),visible=False);need(not state.allowed(q) and state.closed and not bool(state.h.any()) and not bool(state.initial.any()),'revocation zero');case['revocation']=kind;cases.append(case)
                # Separate offline continuous-mixture recurrence, no native authority claims.
                for k,coeff in enumerate(ANALOG_COEFFS):
                    target=edit(basis,coeff);_,h=capture(model,chain,b[0],2,target);initial=relative(h[3],base[0][1][3]);r=initial.clone();events=[]
                    for step in range(1,EPOCHS+1):
                        j=step%2;inp=m(r);l,h=capture(model,chain,b[j],2,inp);new=relative(h[3],base[j][1][3]);ref,_=capture(model,chain,b[j],2,target);events.append(dict(step=step,before=stats(r),after=stats(new),geometry=geometry(inp,target),argmax_equal=int(l.argmax())==int(ref.argmax())));r.zero_();r=new;inp.zero_()
                    final=m(r);analog.append(dict(group=g,nonce=nonce,index=k,initial=stats(initial),events=events,final=geometry(final,target),static=geometry(m(initial),target)));final.zero_();initial.zero_();r.zero_();target.zero_()
            finally:
                for state,c,d2,case in lanes:state.clear();d2.zero_();c.zero_()
                for owner in owners:owner.close()
        need(meta['map']==m.meta(),'map mutation');return dict(meta=meta,cases=cases,analog=analog)
    finally:
        if m is not None:m.clear()
        for z in xs+ys:z.zero_()
        basis.zero_()
