"""Independent standard-library raw-frame, prefix and attention arithmetic replay."""
import hashlib,json,math,struct
from adjudicate import need,summarize as stream_summary
from adjudicate_live import cache_summary as slot_summary
from adjudicate_terminal import summarize as terminal_summary

def authority(t,r):
    raw=bytes.fromhex(t['frame_hex']);need(len(raw)==632 and hashlib.sha256(raw).hexdigest()==t['frame_sha256'],'frame hash')
    abi,mask,epoch,tick=struct.unpack_from('<IIQQ',raw);need(abi==1 and not mask&~7 and epoch==r['epoch'] and tick==t['tick'],'frame identity')
    clocks=struct.unpack_from('<3Q',raw,152);revs=struct.unpack_from('<3Q',raw,176);coords=[0.]*6;keys=[]
    for d in (1,2):
        k=struct.unpack_from('<6QI',raw,200+56*(d-1));pub,age,*vals=struct.unpack_from('<QQ8h',raw,40+32*d);present=int(bool(mask&(1<<d)))
        need(pub==k[1]==t['keys'][d-1] and bool(pub)==bool(present),'publication presence')
        if present:
            need(k[0]==epoch and k[3]==revs[d] and k[6]==d and k[5]<=tick and 0<k[2]<=clocks[d] and clocks[d]-k[2]==age<k[4] and k[4]==(6 if d==1 else 5),'lineage')
            if d==1:
                need(-4096<=vals[1]<=4096,'temp range');coords[:2]=[1.,vals[1]/4096.]
            else:
                bits=vals[3:7];need(all(x in (-4096,4096) for x in bits),'chx range');code=sum((x>0)<<(3-i) for i,x in enumerate(bits));need(vals[2]==(code*8192+7)//15-4096,'chx redundancy');coords[2:]=[x/4096. for x in bits]
        else:need(not any(k) and not any(vals) and not age,'absent key')
        keys.append(struct.pack('<10Q',epoch,revs[d],present,*k).hex())
    sem=t['semantic'];ticket=r['semantic_ticket']
    if sem is not None:
        need(len(ticket)==5 and ticket[2]=='AND' and len(ticket[1])==1 and len(ticket[1][0])==6 and len(ticket[4])==64,'semantic ticket shape');k=ticket[1][0];need(k[3]==t['semantic_revision'] and 0<=t['semantic_clock']-k[2]<k[4],'semantic ticket')
    keys.append(json.dumps(ticket,separators=(',',':'),ensure_ascii=True) if sem is not None else '')
    need(keys==t['authority'] and coords==t['coords'],'live authority or coordinates')
    if 'domain_clocks' in t:need(list(clocks[1:])==t['domain_clocks'],'frame clocks')
    else:need(list(clocks[1:])==[1,1] and mask==t['availability'],'terminal frame clocks/mask')
    return (coords,sem,keys)

def group(rows,terminal=False,layers=12,cap=1024,latent=50258):
    out=dict(readouts=0,cold=0,hit=0,conditioning_reset=0,reference_query_rows=0,e1_query_rows=0,incremental_query_rows=0,segments=0,max_logit_error=0.,max_e1_logit_error=0.,max_prefix=0,kv_bytes=2*layers*cap*768*4,boundary_bytes=6144,disposed_prompts=0)
    for r in rows:
        prev=None;prevprefix=None;prevlp=None;prevtoken=None
        seq=r['rows'] if terminal else r['trace'];need(bool(seq),'empty trace')
        for i,t in enumerate(seq):
            first=(t['index'] if terminal else t['token_index'])==0;ev=t['kv'];m=ev['meta'];key=authority(t,r);p=ev['prefix'];n=len(p);lp=m['lp']
            need(type(p) is list and all(type(x) is int and 0<=x<50304 for x in p) and 0<n<=cap and len(lp)==4 and all(type(x) is int for x in lp) and 0<lp[0]<lp[1]<lp[2]<lp[3]<n-1 and all(p[x]==latent for x in lp),'prefix geometry')
            if not first:need(prevprefix is not None and p==prevprefix+[prevtoken] and lp==prevlp,'exact autoregressive prefix')
            elif i and not terminal:need(seq[i-1].get('cache_disposed') is True,'previous prompt disposal')
            reason='cold' if first else 'hit' if prev==key else 'conditioning_reset';ret=0 if first else n-1 if reason=='hit' else lp[2];calls={'cold':5,'hit':1,'conditioning_reset':2}[reason];slot_pass={'cold':5,'hit':1,'conditioning_reset':3}[reason]
            need(m==dict(reason=reason,n=n,lp=lp,retained_rows=ret,query_rows=n-ret,segments=calls,kv_bytes=out['kv_bytes'],boundary_bytes=6144,cap=cap,layers=layers),'incremental arithmetic')
            need(ev['slot']==dict(reason=reason,reused=5-slot_pass,passes=slot_pass,slot_bytes=12288) and ev['suffix_zero_checked'] is True,'slot oracle or stale suffix')
            token=t['actual_argmax'] if terminal else t['token'];need(ev['cached_argmax']==ev['reference_argmax']==ev['e1_argmax']==token,'full-vocabulary argmax')
            for k in ('error','e1_error','slot_original_error'):need(math.isfinite(ev[k]) and 0<=ev[k]<=.002,'full-vocabulary tolerance '+k)
            if not terminal:need(t['error']==ev['slot_original_error'] and t['cache']==ev['slot'] and t['reference_argmax']==t['cached_argmax']==token,'E1 evidence cross-binding')
            out[reason]+=1;out['readouts']+=1;out['reference_query_rows']+=5*n;out['e1_query_rows']+=slot_pass*n;out['incremental_query_rows']+=n-ret;out['segments']+=calls;out['max_logit_error']=max(out['max_logit_error'],ev['error']);out['max_e1_logit_error']=max(out['max_e1_logit_error'],ev['e1_error']);out['max_prefix']=max(out['max_prefix'],n)
            if not terminal and t.get('cache_disposed') is True:need(t['token_index']==3,'early disposal');out['disposed_prompts']+=1
            prev=key;prevprefix=p;prevlp=lp;prevtoken=token
        if terminal:need(r['cache_disposed'] is True,'terminal cache disposal');out['disposed_prompts']+=1
        else:need(seq[-1].get('cache_disposed') is True,'final prompt disposal')
    need(out['disposed_prompts']==out['cold'],'disposal count')
    return out

def summarize(report,n=4,layers=12,cap=1024,latent=50258):
    stress=report['stress'];term=report['terminal'];need(term['tokenizer']['latent']==latent,'latent token')
    normal=stream_summary(report,n);overload=stream_summary(stress,1,True);slots=slot_summary(report);oslots=slot_summary(stress);ts=terminal_summary(term)
    a=group(report['rows'],False,layers,cap,latent);b=group(stress['rows'],False,layers,cap,latent);c=group(term['rows'],True,layers,cap,latent)
    need(a['readouts']==72*n and b['readouts']==8 and c['readouts']==10 and a['hit']>0 and a['conditioning_reset']>0 and c['conditioning_reset']==1,'integrated geometry')
    # Compact terminal decisions, without copying prefix/frame evidence into terminal receipt.
    for r in ts['arms']:
        r.pop('semantic_ticket',None)
        for t in r['decisions']:
            for k in ('kv','frame_hex','authority','coords'):t.pop(k,None)
    return dict(normal=normal,overload=overload,slots=slots,overload_slots=oslots,incremental=a,overload_incremental=b,terminal_incremental=c,terminal=ts)
