"""Independent evidence reconciliation; reports science HOLD separately from mechanics."""
import math,random,re
SEED=20461223;GROUPS=8;DELAYS=4

def need(ok,msg):
    if not ok:raise RuntimeError(msg)
def check_state(s):
    need(set(s)=={'sha256','rms'} and re.fullmatch('[a-f0-9]{64}',s['sha256']) and math.isfinite(s['rms']) and 0<=s['rms']<=1.00001,'state bound')
def summarize(rows,frames,ids=(25101,17821,20035),groups=GROUPS):
    need(len(rows)==3*groups and len(frames)==GROUPS,'panel geometry');rng=random.Random(SEED);arms=('base','direct','static','recurrent');scores={a:[0]*3 for a in arms};by_epoch={str(j):{a:0 for a in arms} for j in range(1,DELAYS+1)};acq=donor=own=donor_original=mixed_direct=mixed_recurrent=mixed_base=changed=0;rev={'revision':0,'expiry':0};max_rms=0.;lasts={};finals=[]
    def p(x):
        need(set(x)=={'token','scores'} and type(x['token']) is int and 0<=x['token']<50304 and len(x['scores'])==3 and all(math.isfinite(z) for z in x['scores']),'prediction evidence')
        if x['token'] in ids:need(x['scores'][ids.index(x['token'])]>=max(x['scores']),'restricted/full prediction contradiction')
        return x['token']
    for g in range(groups):
        nonce=f'{rng.getrandbits(48):012x}'
        for v in (1,2,3):
            c=rows[g*3+v-1];need((c['group'],c['nonce'],c['target'])==(g,nonce,v),'population identity');ticket=c['ticket'];need(ticket[0]==[[0,0],[1,0]] and len(ticket[1])==1 and ticket[1][0][0]==74100+g*3+v and ticket[1][0][2:5]==[1,0,8] and ticket[2]=='AND' and ticket[3]==1,'initial native ticket');initial=c['acquisition']['state'];need(0<=c['acquisition']['reference_error']<=.002,'acquisition reference parity');check_state(initial);p(c['acquisition']['base']);acq+=p(c['acquisition']['direct'])==ids[v-1];prev=initial
            need(len(c['events'])==DELAYS,'delay count')
            for j,e in enumerate(c['events'],1):
                need((e['epoch'],e['variant'],e['clock'],e['scope_exact'],e['duplicate_rejected'])==(j,j%2,j+1,True,True),'epoch order/scope');t=e['transition'];need(t['step']==j and t['clock']==j+1 and t['before']==prev and e['static_state']==initial,'state chain or static mutation');check_state(t['after']);check_state(t['innovation']);need(math.isfinite(t['delta']) and 0<=t['delta']<=2.00001,'update bound');need(t['after']['rms']<=.5*(prev['rms']+t['innovation']['rms'])+2e-6,'convex RMS bound');changed+=t['after']['sha256']!=prev['sha256'];max_rms=max(max_rms,prev['rms'],t['after']['rms']);prev=t['after']
                for a in arms:
                    hit=int(p(e[a])==ids[v-1]);scores[a][v-1]+=hit;by_epoch[str(j)][a]+=hit
            f=c['final'];need(0<=f['reference_error']<=.002,'mixed reference parity');need(f['state']==prev and f['native_frame_sha256']==frames[g]['frame_sha256'] and f['donor_target']==v%3+1,'final identity');lasts[g,v]=prev;finals.append((g,v,f));own+=p(f['own'])==ids[v-1];donor+=p(f['donor'])==ids[v%3];donor_original+=p(f['donor'])==ids[v-1];mixed_direct+=p(f['mixed_direct'])==ids[v-1];mixed_recurrent+=p(f['mixed_recurrent'])==ids[v-1];mixed_base+=p(f['mixed_base'])==ids[v-1]
            z=c['revocation'];kind='revision' if (g+v-1)%2==0 else 'expiry';need(z==dict(kind=kind,clock=5 if kind=='revision' else 13,exact=True,zero=True,closed=True),'revocation evidence');rev[kind]+=1
    for g,v,f in finals:need(f['donor_state']==lasts[g,v%3+1],'donor state binding')
    n=3*groups*DELAYS;m=3*groups;tot={a:sum(s) for a,s in scores.items()};checks=dict(direct_control=tot['direct']>=.90*n,recurrent_accuracy=tot['recurrent']>=.90*n,each_value=all(x>=.80*groups*DELAYS for x in scores['recurrent']),baseline_advantage=tot['recurrent']>=tot['base']+.20*n,direct_gap=tot['recurrent']>=tot['direct']-.05*n,static_noninferiority=tot['recurrent']>=tot['static']-.05*n,late_accuracy=by_epoch[str(DELAYS)]['recurrent']>=.90*m,donor_causality=donor>=.80*m and own>=donor_original+.50*m,actual_state_evolution=changed==n)
    return dict(n=n,groups=groups,acquisitions=m,acquisition_direct_correct=acq,correct=tot,per_value=scores,by_epoch=by_epoch,final_own_correct=own,donor_correct=donor,donor_original_correct=donor_original,mixed=dict(base=mixed_base,direct=mixed_direct,recurrent=mixed_recurrent,n=m),revocations=rev,scope_exact=n,duplicate_rejected=n,updates=n,changed_updates=changed,max_rms=max_rms,state_bytes=3072,static_control_bytes=3072,max_simultaneous_state_bytes=18432,checks=checks,science_pass=all(checks.values()))
