"""Shared actual/local arm orchestration, bounded evidence only."""
from stream import stream_panel
from lifecycle import panel as lifecycle_panel
from original_science import need

def run_live(model,chain,builder,tok,context,w,proj,api,ns,native_api,cb,device,answer_ids,live,record=lambda *args:None):
    args=(model,chain,builder,tok,context,w,proj,api,ns,native_api,cb,device,answer_ids)
    need(len(live)==4,'normal population cap')
    record('normal_started',{})
    counts,rows=stream_panel(*args,live);record('normal_complete',counts)
    record('overload_started',{})
    sc,sr=stream_panel(*args,live[:1],overload=True);record('overload_complete',sc)
    record('terminal_started',{})
    tr=lifecycle_panel(*args);record('terminal_complete',dict(arms=len(tr),readouts=sum(len(r['rows']) for r in tr),zero_byte_stops=sum(r['terminal_prepared'] for r in tr)))
    # Separate tokenizer API to verify emitted bytes after all generation. No reference forwards here.
    checked=0
    for world in rows+sr:
        for t in world['trace']:
            need(tok.base_tokenizer.decode_bytes([t['token']])==bytes.fromhex(t['bytes_hex']),'ordinary token/byte reconciliation');checked+=1
    for arm in tr:
        for t in arm['rows']:
            if t['kind']=='emit':need(tok.base_tokenizer.decode_bytes([t['selected']])==bytes.fromhex(t['bytes_hex']),'terminal token/byte reconciliation');checked+=1
    need(checked==300,'token byte reconciliation count');record('byte_reconciliation_complete',dict(tokens=checked))
    return dict(counts=counts,rows=rows,stress=dict(counts=sc,rows=sr),terminal=dict(rows=tr,tokenizer=dict(base=tok.base_vocab_size,eos=tok.eos_token_id,latent=tok.latent_token_id)),token_bytes_reconciled=checked)
