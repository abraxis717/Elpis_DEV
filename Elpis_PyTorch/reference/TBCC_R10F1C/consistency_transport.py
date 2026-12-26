"""Bounded source-conditioned inverse consistency correction; no original carrier anchor."""
import random,torch,math
from recurrence import D,rms,bounded,direct_dir,stats,digest
from transport_diagnostic import capture,relative
from observability import edit,pop
from corrected_transport import PolynomialMap
from original_science import need
from adjudicate_f1b import FIT_SEED,DIRECTIONS,RADII,RANK
from adjudicate_f1c import GROUPS,EPOCHS,ARMS
from f1c_arm import run_arm

EPS=.01
TRUST=.20
RIDGE=.01

class Consistency:
    def __init__(self,m,mode,model,chain):
        need(mode in ARMS,'mode');self.m=m;self.mode=mode;self.model=model;self.chain=chain;self.trace=[];self.b=None;self.base=None
    def bind(self,b,base):
        need(len(b)==len(base)==2,'source context');self.b=b;self.base=base
    def meta(self):return dict(**self.m.meta(),mode=self.mode,epsilon=EPS,trust=TRUST,ridge=RIDGE)
    def decode(self,r,j,role):
        need(j in (0,1) and self.b is not None and r.shape==(D,) and bool(torch.isfinite(r).all()),'source context');u=self.m(r);start=stats(u);calls=0;before=after=None;accepted=False;reason='control';step=0.
        def f(v):
            nonlocal calls
            calls+=1;_,h=capture(self.model,self.chain,self.b[j],2,v);return relative(h[3],self.base[j][1][3])
        if self.mode!='quadratic':
            # With an interior point, the central differences use true signed tangent perturbations.
            pred=f(u);e=r-pred;before=after=float(rms(e));reason='boundary_or_zero'
            if .0001<float(rms(u))<=.98:
                Q=(u/rms(u)).reshape(D,1) if self.mode=='radial' else self.m.q
                J=torch.stack([(f(u+EPS*q)-f(u-EPS*q))/(2*EPS) for q in Q.T],dim=1)
                jd=J.double();g=jd.T@jd/D;rhs=jd.T@e.double()/D;lam=max(float(g.diag().mean())*RIDGE,1e-8)
                dx=torch.linalg.solve(g+lam*torch.eye(g.shape[0],device=g.device,dtype=g.dtype),rhs).float();need(bool(torch.isfinite(dx).all()),'finite solve')
                delta=Q@dx;delta=delta*(TRUST/rms(delta).clamp_min(TRUST));trial=bounded(u+delta);step=float(rms(trial-u));reason='trust_rejected'
                if step<=TRUST+1e-5:
                    err=float(rms(r-f(trial)))
                    if err<before: u=trial;after=err;accepted=True;reason='accepted'
                # No mutation of the residual or coefficients, no second attempt.
        self.trace.append(dict(role=role,source=j,residual=stats(r),start=start,output=stats(u),before=before,after=after,accepted=accepted,reason=reason,step_rms=step,forwards=calls))
        return u

@torch.no_grad()
def run(model,chain,builder,tok,context,proj,api,ns,device,ids,prior=None,groups=GROUPS):
    basis=torch.stack([direct_dir(proj,v) for v in (1,2,3)]);q,rr=torch.linalg.qr(basis.cpu().double().T,mode='reduced');need(float(rr.diag().abs().min())>1e-5,'carrier rank');Q=q.to(device,dtype=torch.float32)*D**.5
    xs=[];ys=[];m=None;x=y=None
    try:
        rng=random.Random(FIT_SEED);nonces=[]
        for g in range(4):
            nonce,_,_,_,b=pop(rng,ns,builder,tok,context,device);nonces.append(nonce)
            for j in (0,1):
                _,base=capture(model,chain,b[j])
                for c in DIRECTIONS:
                    for a in RADII:
                        d=edit(basis,c)*(a/.5);_,h=capture(model,chain,b[j],2,d);xs.append(relative(h[3],base[3]));ys.append(relative(h[2],base[2]))
        x=torch.stack(xs);y=torch.stack(ys);m=PolynomialMap(x,y,Q,2)
        if prior is not None:need(m.meta()==prior['meta']['maps']['quadratic'] and nonces==prior['meta']['fit']['expanded'],'exact F1B quadratic identity')
        meta=dict(map=m.meta(),fit_nonces=nonces,prior_exact=prior is not None,zero_exact=not bool(m(torch.zeros(D,device=device)).any()))
        for z in xs+ys+[x,y]:z.zero_()
        xs.clear();ys.clear();arms={}
        for name in ARMS:
            op=Consistency(m,name,model,chain);arms[name]=run_arm(model,chain,builder,tok,context,proj,api,ns,device,ids,op,groups=groups);arms[name]['decode_trace']=op.trace
            need(m.meta()==meta['map'],'map mutation');op.b=op.base=None
        return dict(meta=meta,arms=arms)
    finally:
        if m is not None:m.clear()
        for z in xs+ys+[x,y]:
            if z is not None:z.zero_()
        basis.zero_();Q.zero_()
