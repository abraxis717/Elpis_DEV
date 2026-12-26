"""Independent timing arithmetic and live frame/byte reconciliation."""
import math,statistics,hashlib
from adjudicate_e3 import authority
from adjudicate import need
MODES=('original','slots','incremental');ORDER=(MODES,tuple(reversed(MODES)))
def ns(x):need(type(x) is int and 0<x<900*10**9,'invalid duration');return x

def stats(v):
    if not v:return dict(n=0)
    a=sorted(v);need(all(math.isfinite(x) and x>=0 for x in a),'invalid sample');n=len(a)
    return dict(n=n,sum_ms=sum(a)/1e6,min_ms=a[0]/1e6,p50_ms=statistics.median(a)/1e6,p95_ms=a[math.ceil(.95*n)-1]/1e6,p99_ms=a[math.ceil(.99*n)-1]/1e6,max_ms=a[-1]/1e6)

def measured(e,gpu):
    ns(e['wall_ns']);d=e['cuda_ms']
    if gpu:need(type(d) in (float,int) and math.isfinite(d) and 0<d<=e['wall_ns']/1e6+5,'CUDA event duration')
    else:need(d is None,'CPU timing device scope')

def matched_summary(trials,worlds,gpu=True,orders=ORDER):
    flat=[(wi,ti,t) for wi,w in enumerate(worlds) for ti,t in enumerate(w['trace'])];prompts=[(wi,ti) for wi,ti,t in flat if t['token_index']==0];need(len(trials)==3*len(orders) and len(flat)==4*len(prompts),'matched geometry');out=[]
    for trial,(rep,mode) in zip(trials,[(i,m) for i,o in enumerate(orders) for m in o]):
        need(trial['mode']==mode and trial['repeat']==rep and len(trial['events'])==len(flat) and len(trial['prompts'])==len(prompts),'trial identity');rows=0;by={};events=[];gpu_events=[]
        for e,(wi,ti,t) in zip(trial['events'],flat):
            measured(e,gpu);need((e['world'],e['index'],e['token'])==(wi,ti,t['token']),'matched token identity');kv=t['kv'];reason=kv['meta']['reason'];n=kv['meta']['n']
            if mode=='original':need(e['meta']=={'passes':5},'original work');rows+=5*n
            elif mode=='slots':need(e['meta']==kv['slot'],'slots work');rows+=n*e['meta']['passes']
            else:need(e['meta']==kv['meta'],'incremental work');rows+=e['meta']['query_rows']
            events.append(e['wall_ns']);by.setdefault(reason,[]).append(e['wall_ns'])
            if gpu:gpu_events.append(e['cuda_ms']*1e6)
        alloc=dispose=0
        for p,(wi,ti) in zip(trial['prompts'],prompts):
            need((p['world'],p['index'])==(wi,ti),'prompt timing identity');alloc+=ns(p['allocation_ns']);dispose+=ns(p['disposal_ns'])
        wall=ns(trial['wall_ns']);tot=sum(events);need(wall>=tot+alloc+dispose,'overlapping matched timers')
        if gpu:need(0<trial['start_allocated_bytes']<=trial['peak_allocated_bytes']<=trial['peak_reserved_bytes'] and trial['start_allocated_bytes']<=trial['start_reserved_bytes']<=trial['peak_reserved_bytes'],'GPU peak')
        else:need(trial['peak_allocated_bytes'] is None and trial['peak_reserved_bytes'] is None,'CPU peak scope')
        out.append(dict(mode=mode,repeat=rep,tokens=len(flat),query_rows=rows,wall_ms=wall/1e6,readout=stats(events),cuda_event=stats(gpu_events),by_reason={k:stats(v) for k,v in by.items()},allocation_ms=alloc/1e6,disposal_ms=dispose/1e6,readout_tokens_s=len(flat)*1e9/tot,replay_tokens_s=len(flat)*1e9/wall,start_allocated_bytes=trial['start_allocated_bytes'],start_reserved_bytes=trial['start_reserved_bytes'],peak_allocated_bytes=trial['peak_allocated_bytes'],peak_reserved_bytes=trial['peak_reserved_bytes']))
    med={m:dict(readout_tokens_s=statistics.median(x['readout_tokens_s'] for x in out if x['mode']==m),replay_tokens_s=statistics.median(x['replay_tokens_s'] for x in out if x['mode']==m)) for m in MODES}
    return dict(trials=out,median=med,speedup_vs_original={k:med['incremental'][k]/med['original'][k] for k in med['original']},speedup_vs_slots={k:med['incremental'][k]/med['slots'][k] for k in med['slots']})

def natural_summary(result,gpu=True,n=4,base=50257,eos=50256):
    c=result['counts'];rows=result['rows'];need(len(rows)==c['worlds']==n,'natural world count');out=[];total={k:0 for k in ('issued','collected','prepared','committed_tokens','committed_generated_bytes','prompt_bytes','overload_rejected','full_argmax','pending_token_boundaries','completed_during_token','owner_boundary_polls','forecast_refreshes','policy_reuses','workers_joined','scope_rejected','semantic_reads','revocation_rejected','continuation_scope_denied')};all_ns=[];wall=0;clean=0;offers=0;admitted=0;availability={'temp':0,'chx':0,'both':0};scores={};service={1:[],2:[]};collect={1:[],2:[]}
    for i,r in enumerate(rows):
        tr=r['trace'];need(r['epoch']==73100+i and 1<=len(tr)<=72 and r['semantic_target']==i%3+1,'natural identity');ledger=bytearray();prev=None;prevn=None;prev_lp=None;prevprefix=None;prevtoken=None;timings=[];by={};world_av=dict(temp=0,chx=0,both=0);emits=0;terminal=r['terminal'];reject=r['rejected'];need(not(terminal and reject),'ambiguous disposition');jobs=r['worker_jobs'];need(len(jobs)==2 and jobs[0]==jobs[1] and 1<=jobs[0]<=9 and r['final_origins']=={'1':jobs[0],'2':jobs[1]},'domain origin continuity');jmax=jobs[0];admitted+=jmax;offers+=jmax+bool(reject);total['issued']+=2*jmax;total['owner_boundary_polls']+=jmax+bool(reject);total['workers_joined']+=2
        for k,t in enumerate(tr):
            j=k//8;part=k%8;first=part%4==0;mode=('temp','chx','joint')[j%3] if part<4 else 'semantic';need((t['round'],t['token_index'],t['mode'])==(j,part%4,mode) and t['domain_clocks']==[j+1,j+1],'natural trace order');prompt=bytes.fromhex(t['prompt_hex']);data=bytes.fromhex(t['bytes_hex']);need(bool(prompt)==first,'prompt boundary');ledger.extend(prompt);total['prompt_bytes']+=len(prompt);need(t['tick']==len(ledger),'pretoken clock');key=authority(t,r);valid=mode=='semantic' and first and j<8 and (i%2!=0 or j<4);need(t['semantic']==(r['semantic_target'] if valid else None),'semantic scope');total['prepared']+=1
            if first:total['scope_rejected']+=mode!='semantic';total['semantic_reads']+=valid;total['revocation_rejected']+=mode=='semantic' and not valid
            else:total['continuation_scope_denied']+=1
            need(set(t['completed_during'])<=set(t['pending'])<=set((1,2)),'worker interval');total['pending_token_boundaries']+=bool(t['pending']);total['completed_during_token']+=len(t['completed_during'])
            for name,p in [('temp',bool(t['keys'][0])),('chx',bool(t['keys'][1])),('both',all(t['keys']))]:world_av[name]+=p;availability[name]+=p
            e=t['timing'];measured(e,gpu);m=e['meta'];nrow=m['n'];lp=m['lp'];need(0<lp[0]<lp[1]<lp[2]<lp[3]<nrow-1 and nrow<=m['cap']<=1024 and m['kv_bytes']==2*m['layers']*m['cap']*768*4 and m['boundary_bytes']==6144 and (not gpu or (m['layers']==12 and m['cap']==1024)),'natural cache geometry');reason='cold' if first else 'hit' if key==prev else 'conditioning_reset';ret=0 if first else nrow-1 if reason=='hit' else lp[2];need(first or (nrow==prevn+1 and lp==prev_lp),'append geometry');need(m['reason']==reason and m['retained_rows']==ret and m['query_rows']==nrow-ret and m['segments']=={'cold':5,'hit':1,'conditioning_reset':2}[reason],'natural cache arithmetic');prefix=t['prefix'];need(len(prefix)==nrow and all(type(x) is int and 0<=x<50304 for x in prefix) and all(prefix[x]==(50258 if gpu else 63) for x in lp),'natural token geometry');need(first or prefix==prevprefix+[prevtoken],'exact natural autoregression');prev=key;prevn=nrow;prev_lp=lp;prevprefix=prefix;prevtoken=t['token'];timings.append(e['wall_ns']);by.setdefault(reason,[]).append(e['wall_ns']);need(e['token']==t['token'],'natural argmax')
            if t['kind']=='emit':
                need(0<=t['token']<base and t['token']!=eos and 1<=len(data)<=128,'emission geometry');ledger.extend(data);emits+=1;total['committed_generated_bytes']+=len(data);total['committed_tokens']+=1;total['full_argmax']+=1
            else:need(terminal and k==len(tr)-1 and not data and t['kind']==terminal['kind'] and t['token']==terminal['token'],'terminal decision')
            if t['first_answer_correct'] is not None:
                need(first and t['kind']=='emit' and (mode!='semantic' or valid) and type(t['first_answer_correct']) is bool,'first answer scope');sc=scores.setdefault(mode,dict(correct=0,n=0));sc['correct']+=t['first_answer_correct'];sc['n']+=1
            need(bool(t.get('cache_disposed'))==(part%4==3 or bool(terminal and k==len(tr)-1)),'prompt disposal')
        need(len(ledger)==r['bytes']<=16384 and hashlib.sha256(ledger).hexdigest()==r['byte_sha256'],'natural byte ledger');need(tr[-1]['round']==jmax-1,'admitted last round')
        if reject:need(jmax<9 and len(tr)==8*jmax and reject['arrival']==jmax+1 and reject['origins']==r['final_origins'] and reject['tick']==reject['final_tick']==r['bytes'] and not reject['prepared'] and reject['active']==reject['uncollected'] and bool(reject['active']),'overload disposal');total['overload_rejected']+=1
        elif terminal:need(terminal['prepared'] and terminal['tick']==terminal['final_tick']==r['bytes'] and len(tr)<=8*jmax,'zero byte stop')
        else:need(jmax==9 and len(tr)==72,'completed world')
        ev=r['worker_events'];uncollected=(reject or terminal or {}).get('uncollected',[]);need(len(ev)+len(uncollected)==2*jmax,'worker reconciliation');seen=set()
        for e in ev:
            d=e['domain'];o=e['origin'];need(d in (1,2) and 1<=o<=jmax and (d,o) not in seen,'worker collection identity');seen.add((d,o));service[d].append(ns(e['service_ns']));collect[d].append(ns(e['collect_ns']-e['issue_ns']));total['collected']+=1
            if d==1:need(e['fresh']==int(o in (1,9)),'forecast refresh identity');total['forecast_refreshes']+=e['fresh'];total['policy_reuses']+=1-e['fresh']
        need({e['domain'] for e in r['uncollected_events']}==set(uncollected) and len(r['uncollected_events'])==len(uncollected),'uncollected worker records');
        for e in r['uncollected_events']:
            need(e['origin']==jmax and ns(e['service_ns'])<=ns(e['issue_to_finish_ns']),'uncollected worker timing')
        need(seen=={(d,o) for d in (1,2) for o in range(1,jmax+1)}-{(d,jmax) for d in uncollected},'worker collection continuity')
        times=r['timing'];wall_i=ns(times['inference_ns']);clean_i=ns(times['cleanup_ns']);need(all(type(v) is int and 0<=v<=wall_i for k,v in times.items() if k not in ('inference_ns','cleanup_ns')),'owner timing');need(sum(timings)+sum(v for k,v in times.items() if k not in ('inference_ns','cleanup_ns'))<=wall_i,'overlapping natural timers');wall+=wall_i;clean+=clean_i;all_ns.extend(timings);out.append(dict(family=r['family'],admitted_origins=jmax,offered_origins=jmax+bool(reject),emitted_tokens=emits,bytes=r['bytes'],availability=world_av,overload=reject,terminal=terminal,uncollected_events=r['uncollected_events'],timing_ms={k:v/1e6 for k,v in times.items()},readout=stats(timings),by_reason={k:stats(v) for k,v in by.items()}))
    need(all(c[k]==v for k,v in total.items()),'natural aggregate evidence');need(0<=c['final_drain_waits']<=n and 0<=c['prompt_bytes_with_pending_work']<=c['prompt_bytes'],'natural auxiliary counts')
    return dict(worlds=out,offered_origins=offers,admitted_origins=admitted,unoffered_origins=9*n-offers,availability=availability,first_answers=scores,readout=stats(all_ns),owner_wall_ms=wall/1e6,cleanup_ms=clean/1e6,emitted_tokens_s=total['committed_tokens']*1e9/wall,worker_service_ms={str(d):stats(v) for d,v in service.items()},issue_to_collect_ms={str(d):stats(v) for d,v in collect.items()},schedule_complete=admitted==9*n and all(not r['terminal'] and not r['rejected'] for r in rows))
