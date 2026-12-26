"""Independent evidence checks for F1C, fixed candidate and source-bound traces."""
import math,random,re
from adjudicate_f1b import FIT_SEED,TEST_SEED as PREVIOUS_TEST,nonces
GROUPS=8;EPOCHS=6;TEST_SEED=20461251
ANALOG_COEFFS=((1.1,-.9,1.8),(-1.5,.4,1.2),(.7,1.9,-1.1))
ARMS=('quadratic','radial','full')
def need(ok,msg):
    if not ok:raise RuntimeError(msg)
def summarize(data,prior=None,ids=(25101,17821,20035),groups=GROUPS):
    from adjudicate_f1c_arm import summarize as arm_summary
    meta=data['meta'];m=meta['map'];need(set(data['arms'])==set(ARMS),'arms');need(meta['fit_nonces']==nonces(FIT_SEED,4) and meta['prior_exact']==(prior is not None) and meta['zero_exact'] is True,'fit provenance')
    alln=nonces(20461229,12)+nonces(20461231,8)+nonces(20461223,8)+nonces(FIT_SEED,4)+nonces(PREVIOUS_TEST,8)+nonces(TEST_SEED,groups);need(len(set(alln))==len(alln),'population overlap')
    need((m['degree'],m['rows'],m['rank'],m['features'],m['bytes'])==(2,624,16,152,60192),'map geometry')
    need(math.isfinite(m['lambda_']) and m['lambda_']>0 and all(re.fullmatch('[a-f0-9]{64}',m[k]) for k in ('p_sha256','q_sha256','a_sha256')),'map identity')
    if prior is not None:need(m==prior['meta']['maps']['quadratic'] and meta['fit_nonces']==prior['meta']['fit']['expanded'],'F1B identity')
    summaries={};diagnostics={}
    for name in ARMS:
        a=data['arms'][name];need(a['meta']['map']==dict(**m,mode=name,epsilon=.01,trust=.20,ridge=.01),'operator configuration');s=arm_summary(a,ids,groups);summaries[name]=s
        expected=[]
        for g in range(groups):
            cs=a['cases'][3*g:3*g+3];ans=a['analog'][3*g:3*g+3]
            for t in range(EPOCHS):
                for c in cs:
                    expected.extend([('semantic',t%2,c['events'][t]['before']),('static_semantic',0,c['initial'])])
            for i,c in enumerate(cs):expected.extend([('final_own',EPOCHS%2,c['final']['state']),('donor',EPOCHS%2,cs[(i+1)%3]['final']['state'])])
            for c in ans:
                for t,e in enumerate(c['events']):expected.append(('analog',t%2,e['before']))
                expected.extend([('final_analog',EPOCHS%2,c['events'][-1]['after']),('static_analog',0,c['initial'])])
        trace=a['decode_trace'];need(len(trace)==len(expected),'decode trace length');accepted=0;fw=0;before=after=0.;n=0
        for row,(role,j,r) in zip(trace,expected):
            need((row['role'],row['source'],row['residual'])==(role,j,r),'source state lineage')
            for k in ('start','output'):
                z=row[k];need(re.fullmatch('[a-f0-9]{64}',z['sha256']) and math.isfinite(z['rms']) and 0<=z['rms']<=1.00001,'bounded output')
            need(type(row['accepted']) is bool and math.isfinite(row['step_rms']) and 0<=row['step_rms']<=.20001,'step bound');f=row['forwards'];need(type(f) is int,'forward count')
            if name=='quadratic':need(f==0 and row['reason']=='control' and row['before'] is None and row['after'] is None and not row['accepted'] and row['output']==row['start'],'control trace')
            else:
                p,q=row['before'],row['after'];need(math.isfinite(p) and math.isfinite(q) and 0<=q<=p,'objective monotonicity');need(f in ((1,3,4) if name=='radial' else (1,7,8)),'forward cap')
                if row['accepted']:need(row['reason']=='accepted' and q<p and f==(4 if name=='radial' else 8) and row['output']!=row['start'],'accepted step')
                else:need(row['reason'] in ('boundary_or_zero','trust_rejected') and p==q and row['output']==row['start'],'rejected step')
                accepted+=row['accepted'];before+=p;after+=q;n+=1
            fw+=f
        diagnostics[name]=dict(decodes=len(trace),accepted=accepted,extra_forwards=fw,mean_before=before/max(n,1),mean_after=after/max(n,1))
    a=data['arms']['quadratic']
    for name in ARMS[1:]:
        b=data['arms'][name]
        for c,d in zip(a['cases'],b['cases']):
            for k in ('group','nonce','target','initial','acquisition','static_direct_error'):need(c[k]==d[k],'matched acquisition')
            for e,f in zip(c['events'],d['events']):need(e['scores']['base']==f['scores']['base'] and e['scores']['direct']==f['scores']['direct'],'matched controls')
        for c,d in zip(a['analog'],b['analog']):need(all(c[k]==d[k] for k in ('group','nonce','index','initial')),'matched analog')
    full=summaries['full'];old=summaries['quadratic'];improve=old['final_analog_geometry']['mean_relative_error']-full['final_analog_geometry']['mean_relative_error'];checks=dict(full['checks']);checks['matched_quadratic_improvement']=improve>=.10
    return dict(n=groups*3,epochs=EPOCHS,fit_rows=624,fit_factor_bytes=m['bytes'],prior_exact=meta['prior_exact'],candidate='full',arms=summaries,diagnostics=diagnostics,analog_improvement_pp=100*improve,checks=checks,science_pass=all(checks.values()))
