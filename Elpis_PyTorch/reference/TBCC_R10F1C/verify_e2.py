import json,sys,hashlib
from pathlib import Path
P=json.loads(Path(__file__).with_name('r10e2_pins.json').read_text());W=Path(P['workspace'])
def need(ok,msg):
    if not ok:raise RuntimeError(msg)
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
for n,h in sorted(P['hashes'].items()):need(Path(n).name==n and sha(W/n)==h,'E2 pin '+n)
r=json.loads((W/'receipt.json').read_text());need(r['status']=='PASS_BOUNDED_INCREMENTAL_ATTENTION_SAMPLE' and r['mechanics_pass'] and r['rc']==0 and r['all_ten_holds_preserved'] and r['r10c4a_science_hold_preserved'] and r['r10c4a2_sample_pass_preserved'] and r['causal_latent_slot_reuse_sample_qualified'] and r['live_authority_keyed_latent_reuse_sample_qualified'] and r['terminal_generation_lifecycle_sample_qualified'] and r['nonblocking_observation_admission_sample_qualified'] and r['retained_token_clock_bridge_sample_qualified'] and r['actual_autoregressive_continuation_sample_qualified'] and r['bounded_incremental_attention_sample_qualified'] and not r['weights_persisted'] and not r['performance_promotion'],'E2 scope')
need(r['hashes']=={n:h for n,h in P['hashes'].items() if n!='receipt.json'},'E2 receipt pin table')
print(json.dumps(dict(stage=sys.argv[1],status='PASS',pins=len(P['hashes']))))
