import hashlib,json,sys
from pathlib import Path
P=json.loads(Path(__file__).with_name('r10f1_pins.json').read_text());W=Path(P['workspace'])
def need(ok,msg):
    if not ok:raise RuntimeError(msg)
for n,h in sorted(P['hashes'].items()):
    p=W/n;need(Path(n).name==n and p.is_file() and not p.is_symlink() and p.stat().st_size<=4*1024**2,'F1 file '+n)
    with p.open('rb') as f:need(hashlib.file_digest(f,'sha256').hexdigest()==h,'F1 pin '+n)
r=json.loads((W/'receipt.json').read_text());need(r['hashes']=={n:h for n,h in P['hashes'].items() if n!='receipt.json'},'F1 receipt table')
need(r['status']=='HOLD_MAPPED_RECURRENT_TRANSPORT_SAMPLE' and r['stage']=='complete' and r['rc']==2 and r['mechanics_pass'] and r['all_ten_holds_preserved'] and r['r10f0_science_hold_preserved'] and r['p2c3d_continuous_retention_hold_preserved'] and not any(r[k] for k in ('weights_persisted','performance_promotion','bounded_signed_latent_recurrence_sample_qualified','mapped_recurrent_transport_sample_qualified','continuous_latent_retention_qualified','sophontic_coupling_qualified')),'F1 scope')
s=r['panel']['summary'];need(not s['science_pass'] and s['prior_exact'] and s['checks']['all_epochs'] and s['checks']['donor'] and not s['checks']['analog_geometry'] and not s['checks']['analog_drift'] and s['updates']==144,'F1 result')
print(json.dumps(dict(stage=sys.argv[1],status='PASS',pins=len(P['hashes']),historical_hold_preserved=True)))
