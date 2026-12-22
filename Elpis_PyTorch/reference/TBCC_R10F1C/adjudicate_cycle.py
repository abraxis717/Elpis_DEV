"""Independent bounded matrix accounting, standard library only."""
import math,random,re
from adjudicate_observability import SEED
from adjudicate_f1 import GROUPS,EPOCHS,TEST_SEED

def need(ok,msg):
    if not ok:raise RuntimeError(msg)
def finite(x):return type(x) in (int,float) and math.isfinite(x)
def mm(a,b):return [[sum(a[i][k]*b[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
def transpose(a):return list(map(list,zip(*a)))
def norm(a):return math.sqrt(sum(x*x for row in a for x in row))
def diff(a,b):return [[a[i][j]-b[i][j] for j in range(3)] for i in range(3)]
def det(a):return sum(a[0][i]*(a[1][(i+1)%3]*a[2][(i+2)%3]-a[1][(i+2)%3]*a[2][(i+1)%3]) for i in range(3))
def singular(a):
    # Jacobi eigensolver on symmetric Gram. Fixed bounded iteration count.
    b=mm(transpose(a),a)
    for _ in range(40):
        p,q=max(((0,1),(0,2),(1,2)),key=lambda t:abs(b[t[0]][t[1]]))
        if abs(b[p][q])<1e-14:break
        theta=.5*math.atan2(2*b[p][q],b[q][q]-b[p][p]);c=math.cos(theta);s=math.sin(theta);r=[[float(i==j) for j in range(3)] for i in range(3)];r[p][p]=r[q][q]=c;r[p][q]=s;r[q][p]=-s;b=mm(mm(transpose(r),b),r)
    return sorted([math.sqrt(max(0,b[i][i])) for i in range(3)],reverse=True)
def summarize(data,prior=None,groups=GROUPS):
    meta=data['meta'];rng=random.Random(SEED);fit=[f'{rng.getrandbits(48):012x}' for _ in range(4)];rng=random.Random(TEST_SEED);test=[f'{rng.getrandbits(48):012x}' for _ in range(groups)];need(meta['fit_nonces']==fit and meta['rank']==3 and meta['map']['rows']==36 and meta['map']['bytes']==221184 and meta['orthogonality_error']<=1e-5 and 0<=meta['fit_target_max_leakage']<=1e-5,'basis/fit');need(type(meta['prior_exact']) is bool,'prior flag')
    if prior is not None:need(meta['prior_exact'] and meta['map']==prior['meta']['map'],'prior map')
    n=groups*3;need(len(data['cases'])==n,'coverage');cycles=[];site_sv=[];convergence=[];decomps=[[] for _ in range(EPOCHS+1)];leaks=[]
    for i,c in enumerate(data['cases']):
        a=c['replay'];need((a['group'],a['nonce'],a['index'])==(i//3,test[i//3],i%3) and len(a['events'])==EPOCHS,'replay identity')
        if prior is not None:need(a==prior['analog'][i],'prior replay')
        last=a['initial']
        for j,e in enumerate(a['events']):
            need(e['before']==last and e['step']==j+1 and type(e['argmax_equal']) is bool,'chain');last=e['after']
        need(len(c['decomposition'])==EPOCHS+1,'decomp count')
        for j,d in enumerate(c['decomposition']):
            g=a['events'][j]['geometry'] if j<EPOCHS else a['final'];need(set(d)=={'radial','tangent_sq','off_span_sq','total_sq','leakage'} and all(finite(v) for v in d.values()) and all(d[k]>=0 for k in ('tangent_sq','off_span_sq','total_sq','leakage')),'decomp finite');need(abs(d['total_sq']-g['relative_error']**2)<1e-5 and abs(d['total_sq']-(d['radial']**2+d['tangent_sq']+d['off_span_sq']))<1e-5,'decomp identity');need(abs(d['radial']-(2*g['rms']*g['cosine']-1))<2e-5,'radial identity');decomps[j].append(d)
        need(len(c['jacobians'])==2,'jacobian coverage');js=[]
        for j,z in enumerate(c['jacobians']):
            need(z['variant']==1-j and len(z['matrices'])==len(z['leakage'])==2,'site identity');need(abs(z['center']['rms']-a['events'][j]['geometry']['rms'])<1e-7,'site center')
            for m,l in zip(z['matrices'],z['leakage']):need(len(m)==3 and all(len(row)==3 and all(finite(x) and abs(x)<=100 for x in row) for row in m) and len(l)==3 and all(finite(x) and 0<=x<=100 for x in l),'matrix finite')
            coarse,fine=z['matrices'];convergence.append(norm(diff(coarse,fine))/max(norm(fine),1e-12));leaks.extend(z['leakage'][1]);site_sv.append(singular(fine));js.append(fine)
        cyc=mm(js[1],js[0]);sv=singular(cyc);cycles.append(dict(sv=sv,det=det(cyc),defect=norm(diff(cyc,[[float(i==j) for j in range(3)] for i in range(3)]))))
    avg=lambda xs:sum(xs)/len(xs)
    return dict(n=n,epochs=EPOCHS,replay_transitions=n*EPOCHS,prior_exact=meta['prior_exact'],fit_factor_bytes=meta['map']['bytes'],basis_rank=3,fit_target_max_leakage=meta['fit_target_max_leakage'],jacobian_sites=2*n,finite_difference_forwards=12*2*n,mean_fd_relative_disagreement=avg(convergence),max_fd_relative_disagreement=max(convergence),fd_sites_within_5pct=sum(x<=.05 for x in convergence),max_derivative_off_span=max(leaks),mean_site_singular_values=[avg([s[i] for s in site_sv]) for i in range(3)],mean_cycle_singular_values=[avg([c['sv'][i] for c in cycles]) for i in range(3)],min_cycle_singular_value=min(c['sv'][2] for c in cycles),max_cycle_singular_value=max(c['sv'][0] for c in cycles),cycles_min_below_0_9=sum(c['sv'][2]<.9 for c in cycles),cycles_max_above_1_1=sum(c['sv'][0]>1.1 for c in cycles),mean_cycle_determinant=avg([c['det'] for c in cycles]),mean_cycle_identity_defect=avg([c['defect'] for c in cycles]),decomposition_by_epoch=[dict(mean_radial=avg([d['radial'] for d in ds]),mean_radial_sq=avg([d['radial']**2 for d in ds]),mean_tangent_sq=avg([d['tangent_sq'] for d in ds]),mean_off_span_sq=avg([d['off_span_sq'] for d in ds]),mean_total_sq=avg([d['total_sq'] for d in ds]),max_leakage=max(d['leakage'] for d in ds)) for ds in decomps],diagnostic_only=True,science_pass=False)
