"""Independent standard-library replay of the bounded byte ledger."""
import hashlib,math

def need(ok,msg):
    if not ok:raise RuntimeError(msg)

def sha(x):return hashlib.sha256(x).hexdigest()

def summarize(report,n=4,overload=False):
    rows=report['rows'];c=report['counts'];need(len(rows)==n and c['worlds']==n,'world count')
    rounds=1 if overload else 9;tokens=4
    if overload:
        need(n==1 and c['issued']==2 and 0<=c['collected']<=1 and c['forecast_refreshes']==c['policy_reuses']==0 and c['overload_rejected']==1 and c['owner_boundary_polls']==2 and c['final_drain_waits']==0,'overload geometry')
    else:
        need(c['issued']==c['collected']==18*n and c['forecast_refreshes']==2*n and c['policy_reuses']==7*n and c['overload_rejected']==0 and c['owner_boundary_polls']==9*n,'request/refresh geometry')
    need(c['prepared']==c['committed_tokens']==rounds*2*tokens*n and c['workers_joined']==2*n,'commit/worker geometry')
    expected_rev=0 if overload else sum(5 if i%2==0 else 1 for i in range(n));need(c['scope_rejected']==rounds*n and c['continuation_scope_denied']==rounds*2*(tokens-1)*n and c['revocation_rejected']==expected_rev and c['semantic_reads']==rounds*n-expected_rev,'authority geometry')
    frames=set();totals=dict(prompt_bytes=0,committed_generated_bytes=0,full_argmax=0,pending_token_boundaries=0,completed_during_token=0);scores={};results=[]
    for i,r in enumerate(rows):
        need(r['epoch']==71100+i+(100 if overload else 0) and r['worker_jobs']==[rounds,rounds] and r['final_origins']=={'1':rounds,'2':rounds},'retained world identity')
        ledger=bytearray();tr=r['trace'];need(len(tr)==rounds*2*tokens,'trace length');wcounts={}
        for k,t in enumerate(tr):
            j=k//(2*tokens);part=k%(2*tokens);mode=('temp','chx','joint')[j%3] if part<tokens else 'semantic';first=part%tokens==0
            need(t['round']==j and t['mode']==mode and t['token_index']==part%tokens,'trace ordering')
            prompt=bytes.fromhex(t['prompt_hex']);data=bytes.fromhex(t['bytes_hex']);need(bool(prompt)==first and 1<=len(data)<=128,'byte geometry');ledger.extend(prompt);totals['prompt_bytes']+=len(prompt)
            need(t['tick']==len(ledger),'pretoken clock');need(t['frame_sha256'] not in frames and len(t['frame_sha256'])==64,'frame identity');frames.add(t['frame_sha256']);ledger.extend(data);totals['committed_generated_bytes']+=len(data)
            need(t['domain_clocks']==[j+1,j+1],'native domain clocks');need(len(t['keys'])==len(t['origins'])==2 and all(0<=x<=j+1 for x in t['origins']),'origin bound');need(all((key==0)==(origin==0) for key,origin in zip(t['keys'],t['origins'])),'key origin');v=t['coords'];need(len(v)==6 and all(math.isfinite(x) for x in v) and all(-1<=x<=1 for x in v),'coords')
            need(v[0]==int(bool(t['keys'][0])) and (all(x in (-1,1) for x in v[2:]) if t['keys'][1] else not any(v[2:])),'admission coordinates')
            valid=mode=='semantic' and first and j<8 and (i%2!=0 or j<4);need(t['semantic']==(r['semantic_target'] if valid else None),'semantic scope');need(t['first_answer_correct'] is None if (not first or mode=='semantic' and not valid) else type(t['first_answer_correct']) is bool,'answer scope')
            need(set(t['completed_during'])<=set(t['pending'])<=set((1,2)),'worker interval');totals['pending_token_boundaries']+=bool(t['pending']);totals['completed_during_token']+=len(t['completed_during']);totals['full_argmax']+=int(t['full_argmax'])
            if t['first_answer_correct'] is not None:
                for d in (scores,wcounts):
                    a=d.setdefault(mode,dict(correct=0,n=0));a['correct']+=int(t['first_answer_correct']);a['n']+=1
        need(len(ledger)==r['bytes']<=16384 and sha(ledger)==r['byte_sha256'],'byte ledger digest')
        if overload:
            a=r['rejected'];need(a['arrival']==2 and 1 in a['active'] and a['origins']=={'1':1,'2':1} and a['issued']==2 and a['collected']==c['collected'] and a['tick']==a['final_tick']==len(ledger) and a['callback_entered'] and not a['prepared'] and a['worker_completed_after_release'] and a['uncollected'] and a['poll_ns']>=0,'overload disposition')
            need(all(t['keys'][0]==0 and t['coords'][0:2]==[0,0] and 1 in t['pending'] for t in tr),'held publication leaked or not pending')
        else:need(r['rejected'] is None,'unexpected rejection')
        results.append(dict(family=r['family'],epoch=r['epoch'],bytes=r['bytes'],byte_sha256=r['byte_sha256'],first_answers=wcounts,first_tokens=[t['token'] for t in tr[::tokens]],last_tick=tr[-1]['tick'],rejected=r['rejected']))
    need(all(c[k]==v for k,v in totals.items()),'aggregate trace mismatch');need(0<=c['prompt_bytes_with_pending_work']<=c['prompt_bytes'],'prompt progress count');need(0<=c['final_drain_waits']<=n,'terminal drain count')
    return dict(first_answers=scores,worlds=results,unique_frames=len(frames),verified_byte_ledger=True,scope_exact=True)
