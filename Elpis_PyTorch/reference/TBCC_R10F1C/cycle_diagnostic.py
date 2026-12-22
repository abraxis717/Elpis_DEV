"""Offline F1 analog replay and local differential diagnosis. No adaptive correction."""
import random,torch
from recurrence import D,rms,direct_dir,stats
from transport_diagnostic import capture,relative
from observability import Map,geometry,edit,pop
from original_science import need
from adjudicate_observability import SEED,FIT_COEFFS
from adjudicate_f1 import GROUPS,EPOCHS,TEST_SEED,ANALOG_COEFFS

@torch.no_grad()
def run(model,chain,builder,tok,context,proj,api,ns,device,ids,prior=None,groups=GROUPS):
    need(1<=groups<=GROUPS,'group cap');rng=random.Random(SEED);basis=torch.stack([direct_dir(proj,v) for v in (1,2,3)]);xs=[];ys=[];fit=[];m=None;cases=[]
    # RMS-orthonormal basis; coordinates are Euclidean projections onto Q/sqrt(D).
    q,rr=torch.linalg.qr(basis.detach().cpu().double().T,mode='reduced');need(float(rr.diag().abs().min())>1e-5,'carrier rank');Q=q.to(device,dtype=torch.float32)*D**.5
    def coords(v):return (Q.T@v)/D
    def perp(v):return v-Q@coords(v)
    try:
        for g in range(4):
            nonce,_,_,_,b=pop(rng,ns,builder,tok,context,device);fit.append(nonce);_,base=capture(model,chain,b[0])
            for coeff in FIT_COEFFS:
                d=edit(basis,coeff);_,h=capture(model,chain,b[0],2,d);xs.append(relative(h[3],base[3]));ys.append(relative(h[2],base[2]))
        x=torch.stack(xs);y=torch.stack(ys);m=Map(x,y);meta=dict(fit_nonces=fit,map=m.meta(),prior_exact=prior is not None,rank=3,orthogonality_error=float(((Q.T@Q)/D-torch.eye(3,device=device)).abs().max()),fit_target_max_leakage=max(float(rms(perp(v))) for v in y))
        if prior is not None:need(meta['map']==prior['meta']['map'] and fit==prior['meta']['fit_nonces'],'exact F1 fitted factors')
        x.zero_();y.zero_()
        for z in xs+ys:z.zero_()
        xs.clear();ys.clear();rng=random.Random(TEST_SEED)
        for g in range(groups):
            nonce,_,_,_,b=pop(rng,ns,builder,tok,context,device);base=[capture(model,chain,v) for v in b]
            for k,coeff in enumerate(ANALOG_COEFFS):
                target=edit(basis,coeff);_,h=capture(model,chain,b[0],2,target);initial=relative(h[3],base[0][1][3]);r=initial.clone();events=[];sites=[];decomp=[]
                def components(v):
                    # Squared normalized error split orthogonally along target vs within/off carrier span.
                    e=v-target;scale=rms(target);rad=(e*target).mean()/scale.square();off=rms(perp(e))/scale;tot=(rms(e)/scale).square();tang=(tot-rad.square()-off.square()).clamp_min(0)
                    return dict(radial=float(rad),tangent_sq=float(tang),off_span_sq=float(off.square()),total_sq=float(tot),leakage=float(rms(perp(v))))
                for step in range(1,EPOCHS+1):
                    j=step%2;inp=m(r);l,h=capture(model,chain,b[j],2,inp);new=relative(h[3],base[j][1][3]);ref,_=capture(model,chain,b[j],2,target);events.append(dict(step=step,before=stats(r),after=stats(new),geometry=geometry(inp,target),argmax_equal=int(l.argmax())==int(ref.argmax())));decomp.append(components(inp))
                    if step<=2:sites.append(inp.clone())
                    r.zero_();r=new;inp.zero_()
                final=m(r);replay=dict(group=g,nonce=nonce,index=k,initial=stats(initial),events=events,final=geometry(final,target),static=geometry(m(initial),target));decomp.append(components(final))
                if prior is not None:need(replay==prior['analog'][g*3+k],f'F1 analog exact replay {g}/{k}')
                jac=[]
                for j,u in zip((1,0),sites):
                    def H(v):
                        _,hh=capture(model,chain,b[j],2,v);return m(relative(hh[3],base[j][1][3]))
                    mats=[];leaks=[]
                    for eps in (.02,.01):
                        cols=[];outside=[]
                        for i in range(3):
                            plus=H(u+eps*Q[:,i]);minus=H(u-eps*Q[:,i]);d=(plus-minus)/(2*eps);cols.append(coords(d));outside.append(float(rms(perp(d))))
                        mats.append(torch.stack(cols,dim=1).cpu().tolist());leaks.append(outside)
                    jac.append(dict(variant=j,matrices=mats,leakage=leaks,center=stats(u)))
                cases.append(dict(replay=replay,decomposition=decomp,jacobians=jac))
                for z in [target,initial,r,final]+sites:z.zero_()
        need(meta['map']==m.meta(),'map mutation');return dict(meta=meta,cases=cases)
    finally:
        if m is not None:m.clear()
        for z in xs+ys:z.zero_()
        basis.zero_();Q.zero_()
