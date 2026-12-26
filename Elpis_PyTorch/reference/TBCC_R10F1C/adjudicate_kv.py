import math

def need(ok,msg):
    if not ok:raise RuntimeError(msg)

def summarize(rows):
    need(len(rows)==8 and len({r['case'] for r in rows})==8,'session count');total=base=e0=segments=hits=0;maxerr=maxe0=0.;overrides=0;alloc=set();caps=set();layers=set()
    expected=['cold','conditioning_reset','hit','conditioning_reset','conditioning_reset','conditioning_reset']+['hit']*9+['prefix_reset']
    for i,r in enumerate(rows):
        need(r['session']==i and r['closed_rejected'] and r['cleared'] and len(r['trace'])==16,'session evidence');a=r['trace']
        for k,t in enumerate(a):
            reason=expected[k];n=t['n'];lp=t['lp'];need(t['step']==k and t['reason']==reason and len(lp)==4 and 0<lp[0]<lp[1]<lp[2]<lp[3]<n-1<=t['cap']-1,'geometry')
            need(t['cap']<=1024 and t['kv_bytes']==t['layers']*2*t['cap']*768*4 and t['boundary_bytes']==6144,'bounded allocation')
            if k:need(n==a[k-1]['n']+int(k<15) and lp==a[k-1]['lp'],'prefix length')
            retained=0 if reason in ('cold','prefix_reset') else lp[2] if reason=='conditioning_reset' else a[k-1]['n'];p=5 if reason in ('cold','prefix_reset') else 3 if reason=='conditioning_reset' else 1
            need(t['retained_rows']==retained and t['query_rows']==n-retained and t['e0_passes']==p and t['segments']==(5 if p==5 else 2 if p==3 else 1),'row count')
            need(all(math.isfinite(t[x]) and 0<=t[x]<=.002 for x in ('error','e0_error')) and t['cached_argmax']==t['reference_argmax']==t['e0_argmax'] and t['cached_argmax']>=0,'parity')
            need(len(t['coords'])==6 and len(t['authority'])==3,'input geometry');total+=t['query_rows'];base+=5*n;e0+=p*n;segments+=t['segments'];hits+=int(reason=='hit');maxerr=max(maxerr,t['error']);maxe0=max(maxe0,t['e0_error']);alloc.add(t['kv_bytes']);caps.add(t['cap']);layers.add(t['layers']);overrides+=int(t.get('append_override',False))
            if k in (1,2,4,6):need(t['coords']==a[k-1]['coords'],'unchanged coords')
            if reason=='hit':need(t['query_rows']==1 and t['authority']==a[k-1]['authority'] and t['coords']==a[k-1]['coords'],'incremental hit')
        need(a[0]['semantic']==i%3+1 and all(t['semantic'] is None for t in a[1:]),'scope removal');need(a[3]['coords']!=a[2]['coords'] and a[4]['authority']!=a[3]['authority'] and all(x==0 for x in a[5]['coords']),'lineage control')
    need(hits==80 and len(alloc)==len(caps)==len(layers)==1 and total<e0<base,'aggregate geometry')
    return dict(sessions=8,readouts=128,full_argmax_matches=128,original_query_rows_per_layer=base,e0_query_rows_per_layer=e0,incremental_query_rows_per_layer=total,avoided_vs_e0_rows=e0-total,incremental_segment_calls=segments,one_row_hits=hits,conditioning_resets=32,prefix_resets=8,cold_starts=8,kv_bytes=alloc.pop(),cap=caps.pop(),layers=layers.pop(),boundary_bytes=6144,max_logit_abs_error=maxerr,max_e0_abs_error=maxe0,append_overrides=overrides,closed_rejections=8)
