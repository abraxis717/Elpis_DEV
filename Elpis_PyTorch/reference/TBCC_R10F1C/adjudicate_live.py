"""Independent standard-library replay of exact authority identities and cache transitions."""
import struct,json,math,hashlib
from adjudicate import need

def cache_summary(report):
    totals=dict(readouts=0,reference_passes=0,candidate_passes=0,avoided_passes=0,cold=0,hit=0,conditioning_reset=0,scope_removals=0,live_identity_changes=0,controlled_releases=0,slot_tensor_bytes=12288,max_logit_abs_error=0.)
    for r in report['rows']:
        previous=None;prev_sem=None;prev_auth=None
        ticket=r['semantic_ticket']
        need(len(ticket)==5 and ticket[2]=='AND' and len(ticket[1])==1 and len(ticket[1][0])==6 and len(ticket[4])==64,'semantic ticket geometry')
        for ix,t in enumerate(r['trace']):
            raw=bytes.fromhex(t['frame_hex']);need(len(raw)==632 and hashlib.sha256(raw).hexdigest()==t['frame_sha256'],'frame bytes digest')
            abi,mask,epoch,tick=struct.unpack_from('<IIQQ',raw);need(abi==1 and mask&~7==0 and epoch==r['epoch'] and tick==t['tick'],'frame identity')
            clocks=struct.unpack_from('<3Q',raw,152);revs=struct.unpack_from('<3Q',raw,176);need(list(clocks[1:])==t['domain_clocks'],'frame clocks')
            keys=[];coords=[0.]*6
            for d in (1,2):
                k=struct.unpack_from('<6QI',raw,200+56*(d-1));pub_id,age,*vals=struct.unpack_from('<QQ8h',raw,40+32*d);present=int(bool(mask&(1<<d)))
                need(k[1]==pub_id==t['keys'][d-1] and k[2]==t['origins'][d-1] and bool(pub_id)==bool(present),'native publication key')
                if present:
                    need(k[0]==epoch and k[3]==revs[d] and k[6]==d and k[5]<=tick and clocks[d]>=k[2] and clocks[d]-k[2]==age<k[4],'native lineage')
                    if d==1:coords[:2]=[1.,vals[1]/4096.]
                    else:coords[2:]=[x/4096. for x in vals[3:7]]
                else:need(not any(k) and not any(vals),'absent lineage')
                keys.append(struct.pack('<10Q',epoch,revs[d],present,*k).hex())
            sem=t['semantic'];need(coords==t['coords'],'actual coordinates')
            if sem is not None:
                k=ticket[1][0];need(k[3]==t['semantic_revision'] and 0<=t['semantic_clock']-k[2]<k[4] and sem==r['semantic_target'],'semantic ticket validity')
            keys.append(json.dumps(ticket,separators=(',',':'),ensure_ascii=True) if sem is not None else '')
            need(keys==t['authority'],'exact live cache key')
            key=(coords,sem,keys);first=t['token_index']==0;reason='cold' if first else 'hit' if previous==key else 'conditioning_reset';reused={'cold':0,'hit':4,'conditioning_reset':2}[reason];meta=t['cache'];err=t['error']
            need(meta==dict(reason=reason,reused=reused,passes=5-reused,slot_bytes=12288),'cache transition')
            need(math.isfinite(err) and 0<=err<=.002 and t['reference_argmax']==t['cached_argmax']==t['token'] and t['full_argmax'],'parity')
            if t['controlled_release']:
                need(ix==0 and r['epoch']==71100 and 1 in t['pending'] and 1 in t['completed_during'] and not t['keys'][0] and r['trace'][ix+1]['keys'][0] and r['trace'][ix+1]['cache']['reason']=='conditioning_reset','controlled late admission')
                totals['controlled_releases']+=1
            if not first and prev_sem is not None and sem is None:totals['scope_removals']+=1;need(reason=='conditioning_reset','scope reset')
            if not first and prev_auth[:2]!=keys[:2]:totals['live_identity_changes']+=1;need(reason=='conditioning_reset','lineage reset')
            totals[reason]+=1;totals['readouts']+=1;totals['reference_passes']+=5;totals['candidate_passes']+=5-reused;totals['avoided_passes']+=reused;totals['max_logit_abs_error']=max(totals['max_logit_abs_error'],err)
            previous=key;prev_sem=sem;prev_auth=keys
    need(totals['readouts']==report['counts']['committed_tokens'] and totals['cold']*4==totals['readouts'] and totals['scope_removals']==report['counts']['semantic_reads'] and totals['hit']>0,'cache geometry')
    need(totals['controlled_releases']==(0 if report['counts']['overload_rejected'] else 1),'controlled release count')
    return totals
