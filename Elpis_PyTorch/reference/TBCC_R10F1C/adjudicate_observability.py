"""Independent count/threshold adjudication; no torch dependency."""
import math,random,re
SEED=20461229;FIT_GROUPS=4;TEST_GROUPS=8
FIT_COEFFS=((1,0,0),(0,1,0),(0,0,1),(-1,0,0),(0,-1,0),(0,0,-1),(1,1,0),(0,1,1),(1,0,1))
TEST_COEFFS=((2,-1,.5),(-.5,2,-1),(1,.5,-2))
ARMS=('base','direct','static','mapped','shuffled','donor')
def need(ok,msg):
    if not ok:raise RuntimeError(msg)
def summarize(data,ids=(25101,17821,20035),fit_groups=FIT_GROUPS,test_groups=TEST_GROUPS):
    rng=random.Random(SEED);fit=[f'{rng.getrandbits(48):012x}' for _ in range(fit_groups)];test=[f'{rng.getrandbits(48):012x}' for _ in range(test_groups)];n=test_groups*3;meta=data['meta'];rows=data['cases'];analog=data['analog'];need(len(set(fit+test))==len(fit+test) and meta['fit_nonces']==fit and meta['fit_rows']==fit_groups*len(FIT_COEFFS) and meta['zero_exact'] is True,'fit partition');need(len(rows)==len(analog)==n,'holdout coverage')
    def digest(x):return isinstance(x,str) and re.fullmatch('[a-f0-9]{64}',x) is not None
    for k in ('map','shuffled'):
        m=meta[k];need(m['rows']==meta['fit_rows'] and m['bytes']==m['rows']*768*8 and digest(m['x_sha256']) and digest(m['a_sha256']) and math.isfinite(m['lambda_']) and m['lambda_']>0,'map bound')
    need(meta['map']['x_sha256']==meta['shuffled']['x_sha256'] and meta['map']['lambda_']==meta['shuffled']['lambda_'],'matched fit control')
    def source(s):need(digest(s['sha256']) and math.isfinite(s['rms']) and 0<=s['rms']<=1.00001,'source geometry')
    def geom(z):
        need(set(z)=={'relative_error','cosine','rms'} and all(math.isfinite(x) for x in z.values()) and 0<=z['relative_error']<=3.0001 and abs(z['cosine'])<=1.00001 and 0<=z['rms']<=1.00001,'reconstruction geometry')
    def pred(p):
        need(set(p)=={'token','scores'} and type(p['token']) is int and 0<=p['token']<50304 and len(p['scores'])==3 and all(math.isfinite(x) for x in p['scores']),'prediction geometry')
        if p['token'] in ids:need(p['scores'][ids.index(p['token'])]>=max(p['scores']),'argmax inconsistency')
        return p['token']
    correct={a:[0]*3 for a in ARMS};donor_own=0;acq=0;sem=[];shuf=[];donor=[];ana=[];ana_shuf=[];margins={a:[] for a in ARMS};logits=[];agree=0;static_errors=[];mapped_errors=[]
    for g,nonce in enumerate(test):
        for v in (1,2,3):
            c=rows[g*3+v-1];need((c['group'],c['nonce'],c['target'],c['clock'],c['scope_exact'],c['revoked'])==(g,nonce,v,2,True,True),'holdout identity');t=c['ticket'];need(t[0]==[[0,0],[1,0]] and len(t[1])==1 and t[1][0][0]==75100+g*3+v and t[1][0][2:5]==[1,0,8] and t[2]=='AND' and t[3]==1,'ticket identity');source(c['source']);need(c['donor_source']==rows[g*3+v%3]['source'],'donor source binding');acq+=pred(c['acquisition'])==ids[v-1];need(set(c['scores'])==set(ARMS),'arm coverage');need(math.isfinite(c['static_direct_error']) and 0<=c['static_direct_error']<=.002 and c['scores']['static']['token']==c['scores']['direct']['token'] and math.isfinite(c['mapped_direct_error']) and c['mapped_direct_error']>=0,'direct parity');static_errors.append(c['static_direct_error']);mapped_errors.append(c['mapped_direct_error'])
            for a,p in c['scores'].items():
                k=v%3 if a=='donor' else v-1;correct[a][v-1]+=pred(p)==ids[k];s=p['scores'];margins[a].append(s[k]-max(x for i,x in enumerate(s) if i!=k))
            donor_own+=c['scores']['donor']['token']==ids[v-1]
            for name,dst in (('geometry',sem),('shuffled_geometry',shuf),('donor_geometry',donor)):geom(c[name]);dst.append(c[name])
        for j in range(len(TEST_COEFFS)):
            a=analog[g*3+j];need((a['group'],a['nonce'],a['index'])==(g,nonce,j),'analog holdout identity');source(a['source']);geom(a['geometry']);geom(a['shuffled_geometry']);ana.append(a['geometry']);ana_shuf.append(a['shuffled_geometry']);need(math.isfinite(a['logit_error']) and a['logit_error']>=0 and type(a['argmax_equal']) is bool,'analog score');logits.append(a['logit_error']);agree+=a['argmax_equal']
    mean=lambda x:sum(x)/len(x)
    def agg(z):return dict(mean_relative_error=mean([a['relative_error'] for a in z]),max_relative_error=max(a['relative_error'] for a in z),mean_cosine=mean([a['cosine'] for a in z]),min_cosine=min(a['cosine'] for a in z))
    c={a:sum(v) for a,v in correct.items()};gs=agg(sem);ga=agg(ana);gb=agg(ana_shuf)
    checks=dict(direct_control=c['direct']>=.9*n and c['static']>=.9*n and acq>=.9*n,mapped_accuracy=c['mapped']>=.9*n,each_value=min(correct['mapped'])>=.8*test_groups,baseline_advantage=c['mapped']-c['base']>=.2*n,donor_causality=c['donor']>=.8*n and donor_own<=.2*n,semantic_geometry=gs['mean_relative_error']<=.35 and gs['mean_cosine']>=.9,analog_geometry=ga['mean_relative_error']<=.35 and ga['mean_cosine']>=.9,analog_control=ga['mean_relative_error']<=.75*gb['mean_relative_error'] and gb['mean_relative_error']>0)
    return dict(n=n,fit_groups=fit_groups,test_groups=test_groups,fit_rows=meta['fit_rows'],fit_factor_bytes=meta['map']['bytes'],two_map_factor_bytes=meta['map']['bytes']+meta['shuffled']['bytes'],acquisition_correct=acq,correct=c,per_value=correct,donor_original_correct=donor_own,mean_margin={a:mean(m) for a,m in margins.items()},semantic_geometry=gs,shuffled_semantic_geometry=agg(shuf),donor_geometry=agg(donor),analog_geometry=ga,shuffled_analog_geometry=gb,analog_n=n,analog_argmax_agreement=agree,analog_mean_logit_error=mean(logits),analog_max_logit_error=max(logits),max_static_direct_error=max(static_errors),mean_mapped_direct_error=mean(mapped_errors),max_mapped_direct_error=max(mapped_errors),scope_rejections=n,revision_rejections=n,checks=checks,science_pass=all(checks.values()))
