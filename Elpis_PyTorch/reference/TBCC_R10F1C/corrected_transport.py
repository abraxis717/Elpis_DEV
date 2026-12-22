"""F1B: fixed learned inverses, matched closed loops; no per-case fitting or anchoring."""
import itertools,random,torch
from recurrence import D,rms,bounded,direct_dir,stats,digest
from transport_diagnostic import capture,relative
from observability import Map,edit,pop
from original_science import need
from adjudicate_observability import SEED,FIT_COEFFS
from adjudicate_f1b import FIT_SEED,TEST_SEED,GROUPS,EPOCHS,DIRECTIONS,RADII,RANK,ANALOG_COEFFS
from f1b_arm import run_arm

class PolynomialMap:
    def __init__(self,x,y,Q,degree):
        need(degree in (1,2) and x.shape==y.shape==(624,D),'fit shape')
        xd=x.cpu().double();yd=y.cpu().double();qd=Q.cpu().double()
        _,s,v=torch.linalg.svd(xd,full_matrices=False)
        need(float(s[RANK-1])>1e-8,'feature rank')
        p=v[:RANK].T.contiguous();z=xd@p;scale=z.square().mean(0).sqrt().clamp_min(z.square().mean(0).sqrt().max()*.05)
        p=p/scale;z=xd@p;features=self.features(z,degree)
        target=yd@qd/D;gram=features.T@features;lam=float(gram.diag().mean())*.01
        a=torch.linalg.solve(gram+lam*torch.eye(len(gram),dtype=torch.float64),features.T@target)
        self.p=p.to(x.device,dtype=torch.float32);self.a=a.to(x.device,dtype=torch.float32);self.q=Q.clone();self.degree=degree;self.lam=lam
        need(all(bool(torch.isfinite(t).all()) for t in (self.p,self.a,self.q)),'fit finite')
    @staticmethod
    def features(z,degree):
        if degree==1:return z
        return torch.cat((z,torch.stack([z[...,i]*z[...,j] for i in range(RANK) for j in range(i,RANK)],dim=-1)),dim=-1)
    def __call__(self,r):
        need(r.shape==(D,) and bool(torch.isfinite(r).all()),'map input')
        return bounded(self.q@(self.features(r@self.p,self.degree)@self.a))
    def meta(self):
        return dict(degree=self.degree,rows=624,rank=RANK,features=self.a.shape[0],bytes=sum(t.numel()*4 for t in (self.p,self.a,self.q)),p_sha256=digest(self.p),a_sha256=digest(self.a),q_sha256=digest(self.q),lambda_=self.lam)
    def clear(self):
        for t in (self.p,self.a,self.q):t.zero_()

@torch.no_grad()
def run(model,chain,builder,tok,context,proj,api,ns,device,ids,prior=None,groups=GROUPS):
    basis=torch.stack([direct_dir(proj,v) for v in (1,2,3)]);q,rr=torch.linalg.qr(basis.cpu().double().T,mode='reduced');need(float(rr.diag().abs().min())>1e-5,'carrier rank');Q=q.to(device,dtype=torch.float32)*D**.5
    maps={};fit={};xs=[];ys=[]
    try:
        for label,seed in (('legacy',SEED),('expanded',FIT_SEED)):
            rng=random.Random(seed);nonces=[]
            for g in range(4):
                nonce,_,_,_,b=pop(rng,ns,builder,tok,context,device);nonces.append(nonce)
                for j in ((0,) if label=='legacy' else (0,1)):
                    _,base=capture(model,chain,b[j]);settings=[(c,.5) for c in FIT_COEFFS] if label=='legacy' else [(c,a) for c in DIRECTIONS for a in RADII]
                    for c,a in settings:
                        d=edit(basis,c)*(a/.5);_,h=capture(model,chain,b[j],2,d);xs.append(relative(h[3],base[3]));ys.append(relative(h[2],base[2]))
            x=torch.stack(xs);y=torch.stack(ys);fit[label]=nonces
            if label=='legacy':
                maps['legacy']=Map(x,y)
                if prior is not None:need(maps['legacy'].meta()==prior['meta']['map'] and nonces==prior['meta']['fit_nonces'],'exact F1A inverse')
            else:
                for name,degree in (('expanded_linear',1),('quadratic',2)):maps[name]=PolynomialMap(x,y,Q,degree)
            x.zero_();y.zero_()
            for z in xs+ys:z.zero_()
            xs.clear();ys.clear()
        meta=dict(fit=fit,prior_exact=prior is not None,maps={k:m.meta() for k,m in maps.items()},zero_exact=all(not bool(m(torch.zeros(D,device=device)).any()) for m in maps.values()))
        arms={}
        for name,m in maps.items():
            arms[name]=run_arm(model,chain,builder,tok,context,proj,api,ns,device,ids,m,groups=groups)
            need(meta['maps'][name]==m.meta(),'map mutation')
        return dict(meta=meta,arms=arms)
    finally:
        for m in maps.values():m.clear()
        for z in xs+ys:z.zero_()
        basis.zero_();Q.zero_()
