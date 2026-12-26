"""Independent byte and terminal state adjudication; no neural dependencies."""
import hashlib
ARMS=('budget','eos_first','eos_after','special','byte_budget','nonfinite','pending_eos')
def need(ok,msg):
    if not ok:raise RuntimeError(msg)
def summarize(report):
    tok=report['tokenizer'];need(0<=tok['eos']<tok['base']<=tok['latent'],'tokenizer geometry');rows=report['rows'];need([r['arm'] for r in rows]==list(ARMS),'arms');frames=set();out=[];total=0;emits=0
    for i,r in enumerate(rows):
        arm=r['arm'];expected=['token_budget','eos','eos','special','byte_budget','nonfinite','eos'][i];n=[3,1,2,1,1,1,1][i];need(r['epoch']==71300+i and r['reason']==expected and len(r['rows'])==n,'geometry');ledger=bytearray.fromhex(r['prompt_hex']);need(0<len(ledger)<=4096,'prompt');start=len(ledger);need(r['limit']==(start if arm=='byte_budget' else 16384),'bound')
        for k,t in enumerate(r['rows']):
            emit=arm=='budget' or arm=='eos_after' and k==0;kind='emit' if emit else expected;data=bytes.fromhex(t['bytes_hex']);need(t['index']==k and t['kind']==kind and t['tick']==len(ledger),'order');need(t['frame_sha256'] not in frames and len(t['frame_sha256'])==64,'frame');frames.add(t['frame_sha256']);need(t['availability']==(4 if arm=='pending_eos' else 6) and t['keys']==([0,2] if arm=='pending_eos' else [1,2]),'admission');need(t['semantic']==(2 if arm=='eos_after' and k==0 else None),'scope')
            if emit:need(t['override'] is None and t['selected']==t['actual_argmax'] and 0<=t['selected']<tok['base'] and t['selected']!=tok['eos'] and 1<=len(data)<=128 and not t['prepared_after'],'actual token');emits+=1
            else:need(not data and t['prepared_after'] and t['override']==('ordinary_for_budget' if kind=='byte_budget' else kind),'terminal intervention');need(t['selected'] is None if kind=='nonfinite' else type(t['selected']) is int,'stop selection')
            if kind=='eos':need(t['selected']==tok['eos'],'EOS identity')
            if kind=='special':need(t['selected']==tok['latent'],'special identity')
            if kind=='byte_budget':need(0<=t['selected']<tok['base'] and t['selected']!=tok['eos'] and len(ledger)==r['limit'],'byte budget identity')
            ledger.extend(data);need(t['after_tick']==len(ledger)<=r['limit'],'byte clock');total+=len(data)
        need(len(ledger)==r['bytes']==r['terminal_tick'] and hashlib.sha256(ledger).hexdigest()==r['byte_sha256'],'ledger');need(r['terminal_prepared']==(arm!='budget') and r['wrapper_rejections']==4 and r['native_rejections']==(0 if arm=='budget' else 3),'terminal isolation');need(r['pending_worker_joined']==r['late_uncollected']==(arm=='pending_eos') and r['collected']==([2] if arm=='pending_eos' else [1,2]),'cleanup');need(r['semantic_reads']==int(arm=='eos_after'),'legacy scope')
        out.append({k:v for k,v in r.items() if k not in ('rows','prompt_hex')});out[-1]['decisions']=[{k:v for k,v in t.items() if k!='frame_sha256'} for t in r['rows']]
    need(emits==4 and len(frames)==10,'aggregate');return dict(arms=out,actual_emitted_tokens=emits,actual_emitted_bytes=total,prepared_frames=len(frames),controlled_terminal_decisions=6,wrapper_rejections=28,native_rejections=18,verified_byte_ledger=True)
