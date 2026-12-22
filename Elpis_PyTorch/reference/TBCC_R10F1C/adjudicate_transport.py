"""Independent diagnostic summary; no Torch dependency. No scientific promotion."""
import math,random,re
SEED=20461223;GROUPS=8;TOL=.002
ARMS=('base','direct','s2_to_s2','s3_to_s2_f0','s3_to_s2_normalized','s3_to_s3','s3_to_s3_normalized');DONORS=ARMS[2:]
def need(ok,msg):
    if not ok:raise RuntimeError(msg)
def summarize(rows,prior=None,ids=(25101,17821,20035),groups=GROUPS):
    need(len(rows)==3*groups,'population count');rng=random.Random(SEED);correct={a:[0]*3 for a in ARMS};donor={a:0 for a in DONORS};donor_own={a:0 for a in DONORS};restricted={a:0 for a in ARMS};margins={a:[] for a in ARMS};by_variant={str(j):{a:0 for a in ARMS} for j in (0,1)};max_roundtrip=[0.,0.];max_local=0.;max_seed=0.;max_replay=0.;max_delayed_s2=0.;norms=[[],[]];cosines=[];stage3_same=0;direct_acq=0
    def pred(p):
        need(set(p)=={'token','scores'} and type(p['token']) is int and 0<=p['token']<50304 and len(p['scores'])==3 and all(math.isfinite(x) for x in p['scores']),'prediction geometry')
        if p['token'] in ids:need(p['scores'][ids.index(p['token'])]>=max(p['scores']),'argmax inconsistency')
        return p['token']
    for g in range(groups):
        nonce=f'{rng.getrandbits(48):012x}'
        for v in (1,2,3):
            c=rows[g*3+v-1];need((c['group'],c['nonce'],c['target'])==(g,nonce,v),'population identity');t=c['ticket'];need(t[0]==[[0,0],[1,0]] and len(t[1])==1 and t[1][0][0]==74100+g*3+v and t[1][0][2:5]==[1,0,8] and t[2]=='AND' and t[3]==1,'ticket identity');ac=c['acquisition'];pred(ac['base']);direct_acq+=pred(ac['direct'])==ids[v-1];stage3_same+=pred(ac['stage3_same_prompt'])==ids[v-1]
            for k,name in enumerate(('stage2','stage3')):
                z=ac[name];need(re.fullmatch('[a-f0-9]{64}',z['sha256']) and math.isfinite(z['rms']) and 0<z['rms']<=1.00001,'state bound');norms[k].append(z['rms'])
            need(abs(ac['stage2']['rms']-.5)<=1e-5 and 0<=ac['seed_delta']<=1e-5 and math.isfinite(ac['cosine']) and abs(ac['cosine'])<=1.00001,'capture normalization');cosines.append(ac['cosine']);rt=ac['roundtrip_errors'];need(len(rt)==2 and all(math.isfinite(x) and x>=0 for x in rt) and rt[0]<=TOL and 0<=ac['stage3_local_error']<=1e-5,'roundtrip mechanics');max_roundtrip=[max(a,b) for a,b in zip(max_roundtrip,rt)];max_local=max(max_local,ac['stage3_local_error']);max_seed=max(max_seed,ac['seed_delta'])
            if prior is not None:need(ac['stage3']==prior[g*3+v-1]['acquisition']['state'],'F0 original state evidence')
            need(len(c['events'])==2,'delay count')
            for j,e in enumerate(c['events'],1):
                need((e['epoch'],e['variant'],e['clock'],e['scope_rejected'],e['donor_target'])==(j,j%2,j+1,True,v%3+1),'clock/scope/donor');foreign=rows[g*3+v%3]['acquisition'];need(e['donor_stage2']==foreign['stage2'] and e['donor_stage3']==foreign['stage3'],'donor binding');need(set(e['scores'])==set(ARMS) and set(e['donor'])==set(DONORS),'arm coverage')
                need(0<=e['stage2_direct_error']<=TOL and e['scores']['s2_to_s2']['token']==e['scores']['direct']['token'],'delayed stage2 parity');max_delayed_s2=max(max_delayed_s2,e['stage2_direct_error'])
                for a,p in e['scores'].items():
                    hit=int(pred(p)==ids[v-1]);correct[a][v-1]+=hit;by_variant[str(j%2)][a]+=hit;s=p['scores'];restricted[a]+=s[v-1]==max(s);margins[a].append(s[v-1]-max(x for i,x in enumerate(s) if i!=v-1))
                for a,p in e['donor'].items():token=pred(p);donor[a]+=token==ids[v%3];donor_own[a]+=token==ids[v-1]
                if prior is not None:
                    old=prior[g*3+v-1]['events'][j-1]['static'];got=e['scores']['s3_to_s2_f0'];err=max(abs(a-b) for a,b in zip(old['scores'],got['scores']));need(err<=TOL and old['token']==got['token'] and err==e['f0_static_replay_error'],'F0 static replay binding');max_replay=max(max_replay,err)
                else:need(e['f0_static_replay_error'] is None,'local replay flag')
    n=groups*6;tot={a:sum(x) for a,x in correct.items()};mean=lambda x:sum(x)/len(x);controls=dict(direct_matches=tot['direct']>=.9*n,stage2_transport_matches=tot['s2_to_s2']>=.9*n and donor['s2_to_s2']>=.8*n)
    return dict(n=n,groups=groups,acquisitions=groups*3,actual_f0_replay=prior is not None,correct=tot,per_value=correct,by_variant=by_variant,restricted_correct=restricted,mean_margin={a:mean(m) for a,m in margins.items()},donor_correct=donor,donor_original_correct=donor_own,acquisition_direct_correct=direct_acq,stage3_same_prompt_correct=stage3_same,max_roundtrip_error=max_roundtrip,max_stage3_local_error=max_local,max_stage2_seed_delta=max_seed,max_delayed_stage2_direct_error=max_delayed_s2,max_f0_static_replay_error=max_replay,stage2_rms_mean=mean(norms[0]),stage3_rms_mean=mean(norms[1]),stage3_rms_min=min(norms[1]),stage3_rms_max=max(norms[1]),cross_stage_cosine=dict(mean=mean(cosines),min=min(cosines),max=max(cosines)),controls=controls,diagnostic_only=True,science_pass=False)
