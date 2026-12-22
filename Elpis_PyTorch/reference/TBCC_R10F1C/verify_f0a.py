import hashlib,json,sys
from pathlib import Path
P=json.loads(Path(__file__).with_name('r10f0a_pins.json').read_text());W=Path(P['workspace'])
def need(ok,msg):
    if not ok:raise RuntimeError(msg)
for n,h in sorted(P['hashes'].items()):
    p=W/n;need(Path(n).name==n and p.is_file() and not p.is_symlink() and p.stat().st_size<=4*1024**2,'F0A file '+n)
    with p.open('rb') as f:need(hashlib.file_digest(f,'sha256').hexdigest()==h,'F0A pin '+n)
r=json.loads((W/'receipt.json').read_text());need(r['hashes']=={n:h for n,h in P['hashes'].items() if n!='receipt.json'},'F0A receipt table')
need(r['status']=='PASS_RESIDUAL_TRANSPORT_DIAGNOSTIC' and r['stage']=='complete' and r['rc']==0 and r['mechanics_pass'] and r['all_ten_holds_preserved'] and r['r10f0_science_hold_preserved'] and r['p2c3d_continuous_retention_hold_preserved'] and not any(r[k] for k in ('weights_persisted','performance_promotion','bounded_signed_latent_recurrence_sample_qualified','continuous_latent_retention_qualified','sophontic_coupling_qualified')),'F0A scope')
s=r['panel']['summary'];need(s['correct']==dict(base=16,direct=48,s2_to_s2=48,s3_to_s2_f0=16,s3_to_s2_normalized=16,s3_to_s3=16,s3_to_s3_normalized=16) and s['donor_correct']['s2_to_s2']==48 and not s['science_pass'],'F0A result')
print(json.dumps(dict(stage=sys.argv[1],status='PASS',pins=len(P['hashes']),historical_hold_preserved=True)))
