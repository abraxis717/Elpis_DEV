"""Independent F1B evidence adjudication; fixed candidate, no selection on evaluation."""
import itertools,random,math,re
from adjudicate_observability import SEED
GROUPS=8;EPOCHS=6;FIT_SEED=20461241;TEST_SEED=20461243;RANK=16
DIRECTIONS=tuple(c for c in itertools.product((-1,0,1),repeat=3) if any(c));RADII=(.35,.5,.65)
ANALOG_COEFFS=((1.3,-1.7,.6),(-.8,1.3,-1.9),(1.6,.7,-1.2))
ARMS=('legacy','expanded_linear','quadratic')
def need(ok,msg):
    if not ok:raise RuntimeError(msg)
def nonces(seed,n):
    r=random.Random(seed);return [f'{r.getrandbits(48):012x}' for _ in range(n)]
def summarize(data,prior=None,ids=(25101,17821,20035),groups=GROUPS):
    from adjudicate_f1b_arm import summarize as arm_summary
    meta=data['meta'];need(set(data['arms'])==set(ARMS) and set(meta['maps'])==set(ARMS),'arms');need(meta['fit']==dict(legacy=nonces(SEED,4),expanded=nonces(FIT_SEED,4)) and meta['zero_exact'] is True and meta['prior_exact']==(prior is not None),'fit provenance')
    alln=nonces(SEED,12)+nonces(20461231,8)+nonces(20461223,8)+nonces(FIT_SEED,4)+nonces(TEST_SEED,groups);need(len(set(alln))==len(alln),'population overlap')
    m=meta['maps']['legacy'];need(m['rows']==36 and m['bytes']==221184,'legacy map geometry')
    if prior is not None:need(m==prior['meta']['map'] and meta['fit']['legacy']==prior['meta']['fit_nonces'],'legacy exact identity')
    def dig(s):need(isinstance(s,str) and re.fullmatch('[a-f0-9]{64}',s) is not None,'digest')
    for name in ARMS:
        m=meta['maps'][name];need(m==data['arms'][name]['meta']['map'] and math.isfinite(m['lambda_']) and m['lambda_']>0,'map metadata')
        if name=='legacy':dig(m['x_sha256']);dig(m['a_sha256']);continue
        degree=1 if name=='expanded_linear' else 2;f=RANK+(RANK*(RANK+1)//2 if degree==2 else 0)
        need((m['degree'],m['rows'],m['rank'],m['features'],m['bytes'])==(degree,624,RANK,f,4*(768*(RANK+3)+3*f)),'candidate map bound')
        for k in ('p_sha256','a_sha256','q_sha256'):dig(m[k])
    a,b=meta['maps']['expanded_linear'],meta['maps']['quadratic'];need(a['p_sha256']==b['p_sha256'] and a['q_sha256']==b['q_sha256'],'matched feature geometry')
    summaries={name:arm_summary(data['arms'][name],ids,groups) for name in ARMS}
    old=data['arms']['legacy']
    for name in ARMS[1:]:
        new=data['arms'][name]
        for c,d in zip(old['cases'],new['cases']):
            for k in ('group','nonce','target','initial','acquisition','static_direct_error'):need(c[k]==d[k],'matched semantic acquisition')
            for e,f in zip(c['events'],d['events']):need(e['scores']['base']==f['scores']['base'] and e['scores']['direct']==f['scores']['direct'],'matched direct baseline')
        for c,d in zip(old['analog'],new['analog']):need(all(c[k]==d[k] for k in ('group','nonce','index','initial')),'matched analog acquisition')
    q=summaries['quadratic'];l=summaries['legacy'];improvement=l['final_analog_geometry']['mean_relative_error']-q['final_analog_geometry']['mean_relative_error'];checks=dict(q['checks']);checks['matched_legacy_improvement']=improvement>=.10
    return dict(n=groups*3,epochs=EPOCHS,fit_rows=624,fit_factor_bytes=sum(m['bytes'] for m in meta['maps'].values()),prior_exact=meta['prior_exact'],candidate='quadratic',arms=summaries,analog_improvement_pp=100*improvement,checks=checks,science_pass=all(checks.values()))
