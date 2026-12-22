import hashlib,json,sys
from pathlib import Path
P=json.loads(Path(__file__).with_name('r10f1a_pins.json').read_text());W=Path(P['workspace'])
def need(ok,msg):
    if not ok:raise RuntimeError(msg)
for n,h in sorted(P['hashes'].items()):
    p=W/n;need(Path(n).name==n and p.is_file() and not p.is_symlink() and p.stat().st_size<=4*1024**2,'F1A file '+n)
    with p.open('rb') as f:need(hashlib.file_digest(f,'sha256').hexdigest()==h,'F1A pin '+n)
r=json.loads((W/'receipt.json').read_text());need(r['hashes']=={n:h for n,h in P['hashes'].items() if n!='receipt.json'},'F1A receipt table')
need(r['status']=='PASS_RECURRENT_CYCLE_DIAGNOSTIC' and r['stage']=='complete' and r['rc']==0 and r['mechanics_pass'] and r['all_ten_holds_preserved'] and r['r10f0_science_hold_preserved'] and r['r10f1_science_hold_preserved'] and r['p2c3d_continuous_retention_hold_preserved'] and r['recurrent_cycle_diagnostic_qualified'] and not any(r[k] for k in ('weights_persisted','performance_promotion','bounded_signed_latent_recurrence_sample_qualified','mapped_recurrent_transport_sample_qualified','continuous_latent_retention_qualified','sophontic_coupling_qualified')),'F1A scope')
s=r['panel']['summary'];need(s['diagnostic_only'] and not s['science_pass'] and s['prior_exact'] and s['replay_transitions']==144 and s['jacobian_sites']==48 and s['cycles_min_below_0_9']==24,'F1A result')
print(json.dumps(dict(stage=sys.argv[1],status='PASS',pins=len(P['hashes']),historical_hold_preserved=True)))
