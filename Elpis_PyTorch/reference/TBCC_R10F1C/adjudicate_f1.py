"""Independent F1 evidence accounting, no torch."""
import math,random,re
from adjudicate_observability import SEED,FIT_COEFFS,TEST_COEFFS
GROUPS=8;EPOCHS=6;TEST_SEED=20461231
ANALOG_COEFFS=((1.5,-.75,2),(-2,-.5,1.25),(.5,-2,-1.5))
ARMS=('base','direct','static','recurrent')
def need(ok,msg):
    if not ok:raise RuntimeError(msg)
def summarize(data,ids=(25101,17821,20035),groups=GROUPS):
    rng=random.Random(SEED);fit=[f'{rng.getrandbits(48):012x}' for _ in range(4)];rng=random.Random(TEST_SEED);test=[f'{rng.getrandbits(48):012x}' for _ in range(groups)];meta=data['meta'];n=groups*3;rng0=random.Random(SEED);old=[f'{rng0.getrandbits(48):012x}' for _ in range(12)];need(not set(test)&set(old),'F0B holdout reuse');need(meta['fit_nonces']==fit and len(set(fit+test))==4+groups and meta['zero_exact'] is True and type(meta['prior_exact']) is bool,'fit split');m=meta['map'];need(m['rows']==36 and m['bytes']==36*768*8 and math.isfinite(m['lambda_']) and m['lambda_']>0,'map bound')
    def dig(s):need(isinstance(s,str) and re.fullmatch('[a-f0-9]{64}',s) is not None,'digest')
    dig(m['x_sha256']);dig(m['a_sha256'])
    def state(s):dig(s['sha256']);need(math.isfinite(s['rms']) and 0<=s['rms']<=1.00001,'state rms')
    def geom(z):need(set(z)=={'relative_error','cosine','rms'} and all(math.isfinite(x) for x in z.values()) and 0<=z['relative_error']<=3.0001 and abs(z['cosine'])<=1.00001 and 0<=z['rms']<=1.00001,'geometry')
    def pred(p):
        need(set(p)=={'token','scores'} and type(p['token']) is int and 0<=p['token']<50304 and len(p['scores'])==3 and all(math.isfinite(x) for x in p['scores']),'prediction');need(p['token'] not in ids or p['scores'][ids.index(p['token'])]>=max(p['scores']),'argmax');return p['token']
    rows=data['cases'];analog=data['analog'];need(len(rows)==len(analog)==n,'population');epochs=[{a:[0]*3 for a in ARMS} for _ in range(EPOCHS)];sem=[[] for _ in range(EPOCHS)];ana=[[] for _ in range(EPOCHS)];finals=[];astatic=[];afinal=[];donor=own=donor_own=acq=changed=0;rev={'revision':0,'expiry':0};agree=[0]*EPOCHS;max_rms=0
    for g,nonce in enumerate(test):
        for i in range(3):
            c=rows[g*3+i];need((c['group'],c['nonce'],c['target'])==(g,nonce,i+1),'case identity');t=c['ticket'];need(t[0]==[[0,0],[1,0]] and len(t[1])==1 and t[1][0][0]==76100+g*3+i+1 and t[1][0][2:5]==[1,0,8] and t[2]=='AND' and t[3]==1,'ticket');need(math.isfinite(c['static_direct_error']) and 0<=c['static_direct_error']<=.002,'static direct parity');acq+=pred(c['acquisition'])==ids[i];last=c['initial'];state(last);need(len(c['events'])==EPOCHS,'event count')
            for j,e in enumerate(c['events']):
                need((e['step'],e['clock'],e['variant'],e['scope_rejected'],e['duplicate_rejected'])==(j+1,j+2,(j+1)%2,True,True) and e['before']==last,'transition chain');state(e['after']);need(math.isfinite(e['delta']) and 0<=e['delta']<=2.00001,'delta');changed+=e['delta']>0 and e['before']['sha256']!=e['after']['sha256'];last=e['after'];max_rms=max(max_rms,last['rms']);geom(e['geometry']);geom(e['static_geometry']);sem[j].append(e['geometry']);need(set(e['scores'])==set(ARMS),'arms')
                for a,p in e['scores'].items():epochs[j][a][i]+=pred(p)==ids[i]
            f=c['final'];need(f['state']==last and f['donor_state']==rows[g*3+(i+1)%3]['events'][-1]['after'],'final donor binding');own+=pred(f['own'])==ids[i];donor+=pred(f['donor'])==ids[(i+1)%3];donor_own+=pred(f['donor'])==ids[i];geom(f['geometry']);finals.append(f['geometry']);kind='revision' if (g+i)%2==0 else 'expiry';need(c['revocation']==kind,'revocation');rev[kind]+=1
            a=analog[g*3+i];need((a['group'],a['nonce'],a['index'])==(g,nonce,i) and len(a['events'])==EPOCHS,'analog identity');last=a['initial'];state(last)
            for j,e in enumerate(a['events']):
                need(e['step']==j+1 and e['before']==last and type(e['argmax_equal']) is bool,'analog chain');state(e['after']);last=e['after'];geom(e['geometry']);ana[j].append(e['geometry']);agree[j]+=e['argmax_equal']
            geom(a['final']);geom(a['static']);afinal.append(a['final']);astatic.append(a['static'])
    def agg(v):return dict(mean_relative_error=sum(x['relative_error'] for x in v)/len(v),max_relative_error=max(x['relative_error'] for x in v),mean_cosine=sum(x['cosine'] for x in v)/len(v),min_cosine=min(x['cosine'] for x in v),mean_rms=sum(x['rms'] for x in v)/len(v),min_rms=min(x['rms'] for x in v),max_rms=max(x['rms'] for x in v))
    counts=[{a:sum(v) for a,v in ep.items()} for ep in epochs];sg=agg(finals);ag=agg(afinal);st=agg(astatic);checks=dict(direct_control=acq>=.9*n and all(e['direct']>=.9*n for e in counts),all_epochs=all(e['recurrent']>=.9*n for e in counts),each_value=all(min(e['recurrent'])>=.8*groups for e in epochs),baseline_advantage=all(e['recurrent']-e['base']>=.2*n for e in counts),static_noninferiority=all(e['recurrent']>=e['static']-.05*n for e in counts),final_readout=own>=.9*n,donor=donor>=.8*n and donor_own<=.2*n,semantic_geometry=sg['mean_relative_error']<=.35 and sg['mean_cosine']>=.9,analog_geometry=ag['mean_relative_error']<=.35 and ag['mean_cosine']>=.9,analog_drift=ag['mean_relative_error']<=st['mean_relative_error']+.15,actual_evolution=changed==n*EPOCHS)
    return dict(n=n,epochs=EPOCHS,fit_factor_bytes=m['bytes'],prior_exact=meta['prior_exact'],acquisition_correct=acq,by_epoch=counts,per_value=epochs,semantic_geometry_by_epoch=[agg(x) for x in sem],analog_geometry_by_epoch=[agg(x) for x in ana],analog_argmax_agreement=agree,final_semantic_geometry=sg,final_analog_geometry=ag,static_analog_geometry=st,final_own_correct=own,donor_correct=donor,donor_original_correct=donor_own,updates=n*EPOCHS,changed_updates=changed,duplicate_rejections=n*EPOCHS,scope_rejections=n*EPOCHS,revocations=rev,max_rms=max_rms,retained_loop_vector_bytes=3*2*768*4,checks=checks,science_pass=all(checks.values()))
