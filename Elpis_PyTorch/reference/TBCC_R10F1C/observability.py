"""F0B: offline paired geometric inverse; live typed admissions only for held-out readouts.
The map sees a stage-3 residual, not an answer label, ticket, prompt or stage-2 target.
No recurrent updates, optimizer, or persisted fitted tensors.
"""
import math,random,torch
from recurrence import D,rms,bounded,direct_dir,prediction,stats
from transport_diagnostic import capture,relative,cos
from original_science import need
from coexist import build_batch
from live_slots import TOL
from adjudicate_observability import SEED,FIT_GROUPS,TEST_GROUPS,FIT_COEFFS,TEST_COEFFS

def edit(basis,coeff):
    d=torch.tensor(coeff,device=basis.device,dtype=basis.dtype)@basis
    need(float(rms(d))>1e-8,'degenerate mixture');return .5*d/rms(d)

class Map:
    def __init__(self,x,y):
        need(x.shape==y.shape and x.ndim==2 and x.shape[1]==D and len(x)<=36,'fit geometry')
        # Uncentered linear ridge, no intercept; zero input maps to zero. Solve on CPU FP64.
        xd=x.detach().cpu().double();yd=y.detach().cpu().double();gram=xd@xd.T
        lam=float(gram.diag().mean())*.01;need(lam>0 and math.isfinite(lam),'ridge scale')
        a=torch.linalg.solve(gram+lam*torch.eye(len(x),dtype=torch.float64),yd)
        self.x=x.clone();self.a=a.to(x.device,dtype=torch.float32);self.lam=lam
        need(bool(torch.isfinite(self.a).all()),'ridge finite')
    def __call__(self,r):
        need(r.shape==(D,) and bool(torch.isfinite(r).all()),'map input');return bounded((r@self.x.T)@self.a)
    def clear(self):self.x.zero_();self.a.zero_()
    def meta(self):
        from recurrence import digest
        return dict(x_sha256=digest(self.x),a_sha256=digest(self.a),rows=len(self.x),bytes=2*self.x.numel()*4,lambda_=self.lam)

def geometry(got,target):
    return dict(relative_error=float(rms(got-target)/rms(target).clamp_min(1e-8)),cosine=cos(got,target),rms=float(rms(got)))

def pop(rng,ns,builder,tok,context,device):
    nonce=f'{rng.getrandbits(48):012x}';queries=[f'Registered proposition F0B {nonce} {letter} is true.' for letter in ('A','B')];tree=ns['TREES']['AND'];qs=[ns['render_request'](tree,queries,v) for v in (0,1)];other=ns['render_request'](ns['TREES']['OR'],queries,1);batch=[build_batch(builder,tok,context,q,device) for q in qs];return nonce,queries,qs,other,batch

@torch.no_grad()
def run(model,chain,builder,tok,context,proj,api,ns,device,ids,fit_groups=FIT_GROUPS,test_groups=TEST_GROUPS):
    need(1<=fit_groups<=FIT_GROUPS and 1<=test_groups<=TEST_GROUPS,'population cap');rng=random.Random(SEED);basis=torch.stack([direct_dir(proj,v) for v in (1,2,3)]);xs=[];ys=[];fit_nonces=[];maps=[];cases=[];analog=[]
    try:
        for g in range(fit_groups):
            nonce,_,_,_,b=pop(rng,ns,builder,tok,context,device);fit_nonces.append(nonce);_,base=capture(model,chain,b[0])
            for coeff in FIT_COEFFS:
                d=edit(basis,coeff);_,h=capture(model,chain,b[0],2,d);xs.append(relative(h[3],base[3]));ys.append(relative(h[2],base[2]))
        x=torch.stack(xs);y=torch.stack(ys);perm=[g*len(FIT_COEFFS)+(i+1)%len(FIT_COEFFS) for g in range(fit_groups) for i in range(len(FIT_COEFFS))];m=Map(x,y);maps.append(m);shuf=Map(x,y[perm]);maps.append(shuf)
        meta=dict(fit_nonces=fit_nonces,fit_rows=len(x),map=m.meta(),shuffled=shuf.meta(),zero_exact=not bool(m(torch.zeros_like(x[0])).any()) and not bool(shuf(torch.zeros_like(x[0])).any()))
        for z in xs+ys:z.zero_()
        xs.clear();ys.clear();x.zero_();y.zero_()
        for g in range(test_groups):
            nonce,queries,qs,other,b=pop(rng,ns,builder,tok,context,device);need(nonce not in fit_nonces,'holdout collision');_,h0=capture(model,chain,b[0]);bl,_=capture(model,chain,b[1]);keys=ns['orthogonal_keys']([ns['address_key'](q,device) for q in queries],queries);dk=ns['derived_address'](keys,queries,device);owners=[];lanes=[]
            try:
                for v in (1,2,3):
                    owner=api.owner(75100+g*3+v);owners.append(owner);bank=ns['TypedBank'](dk);c=torch.zeros(1,4,32,32,device=device);mask=torch.tensor([((1,2),(2,2),(3,2))[v-1]],device=device);t=bank.prepare('AND',mask);need(int(t[3][0])==v,'typed oracle');owner.advance();owner.feed(qs[0].encode(),visible=False);owner.issue(ns['binding_snapshot'](qs[0],t[2],mask[0],c[0]));owner.finish(ns['typed_payload'](v),1);c,ok=bank.commit(c,t);need(ok,'bank commit');auth=ns['CarrierAuthority'](queries);ticket=auth.admit(bank,c,[owner],qs[0],[owner.feed(qs[0].encode())]);val=auth.read(ticket,bank,c,[owner],qs[0]);need(val is not None and int(val[0])==v,'acquisition');direct,h=capture(model,chain,b[0],2,.5*direct_dir(proj,int(val[0])));d2=relative(h[2],h0[2]);d3=relative(h[3],h0[3]);lanes.append((owner,bank,c,auth,ticket,d2,d3,prediction(direct,ids)))
                for i,(owner,bank,c,auth,ticket,d2,d3,acq) in enumerate(lanes):
                    owner.advance();owner.feed(other.encode());need(not auth.valid(ticket,bank,[owner],other),'scope bypass');owner.feed(qs[1].encode());need(auth.valid(ticket,bank,[owner],qs[1]),'heldout scope')
                    # No value read, projection or label is passed into map inference.
                    recovered=m(d3);scrambled=shuf(d3);foreign=lanes[(i+1)%3][6];donor=m(foreign);scores={'base':prediction(bl,ids)}
                    for name,z in (('static',d2),('mapped',recovered),('shuffled',scrambled),('donor',donor)):
                        l,_=capture(model,chain,b[1],2,z);scores[name]=prediction(l,ids)
                        if name=='static':static_logits=l
                        if name=='mapped':mapped_logits=l
                    val=auth.read(ticket,bank,c,[owner],qs[1]);need(val is not None and int(val[0])==i+1,'direct control');l,_=capture(model,chain,b[1],2,.5*direct_dir(proj,int(val[0])));scores['direct']=prediction(l,ids);static_error=float((static_logits-l).abs().max());need(static_error<=TOL and scores['static']['token']==scores['direct']['token'],'static direct parity');mapped_error=float((mapped_logits-l).abs().max())
                    row=dict(static_direct_error=static_error,mapped_direct_error=mapped_error,group=g,nonce=nonce,target=i+1,clock=owner.clock,ticket=ticket,scope_exact=True,source=stats(d3),donor_source=stats(foreign),acquisition=acq,scores=scores,geometry=geometry(recovered,d2),shuffled_geometry=geometry(scrambled,d2),donor_geometry=geometry(donor,lanes[(i+1)%3][5]));cases.append(row)
                    for z in (recovered,scrambled,donor):z.zero_()
                for i,(owner,bank,c,auth,ticket,d2,d3,acq) in enumerate(lanes):
                    # No donor intervention after revocation. Erase both held vectors immediately.
                    c=bank.invalidate(c,0);owner.invalidate();owner.feed(qs[1].encode(),visible=False);need(not auth.valid(ticket,bank,[owner],qs[1]),'revision gate');d2.zero_();d3.zero_();cases[g*3+i]['revoked']=True
                for j,coeff in enumerate(TEST_COEFFS):
                    target=edit(basis,coeff);_,h=capture(model,chain,b[0],2,target);source=relative(h[3],h0[3]);expected=relative(h[2],h0[2]);got=m(source);bad=shuf(source);l,_=capture(model,chain,b[1],2,got);ref,_=capture(model,chain,b[1],2,expected)
                    analog.append(dict(group=g,nonce=nonce,index=j,source=stats(source),geometry=geometry(got,expected),shuffled_geometry=geometry(bad,expected),logit_error=float((l-ref).abs().max()),argmax_equal=int(l.argmax())==int(ref.argmax())))
                    for z in (target,source,expected,got,bad):z.zero_()
            finally:
                for lane in lanes:lane[5].zero_();lane[6].zero_()
                for owner in owners:owner.close()
        need(meta['map']==m.meta() and meta['shuffled']==shuf.meta(),'fitted factors mutated');return dict(meta=meta,cases=cases,analog=analog)
    finally:
        for a in maps:a.clear()
        for z in xs+ys:z.zero_()
        basis.zero_()
