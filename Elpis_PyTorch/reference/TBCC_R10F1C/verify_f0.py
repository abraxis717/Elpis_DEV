import hashlib,json,sys
from pathlib import Path
P=json.loads(Path(__file__).with_name('r10f0_pins.json').read_text());W=Path(P['workspace'])
def need(ok,msg):
    if not ok:raise RuntimeError(msg)
for n,h in sorted(P['hashes'].items()):
    p=W/n;need(Path(n).name==n and p.is_file() and not p.is_symlink() and p.stat().st_size<=4*1024**2,'F0 file '+n)
    with p.open('rb') as f:need(hashlib.file_digest(f,'sha256').hexdigest()==h,'F0 pin '+n)
r=json.loads((W/'receipt.json').read_text());need(r['hashes']=={n:h for n,h in P['hashes'].items() if n!='receipt.json'},'F0 receipt table')
need(r['status']=='HOLD_BOUNDED_SIGNED_LATENT_RECURRENCE_SAMPLE' and r['stage']=='complete' and r['rc']==2 and r['mechanics_pass'] and r['all_ten_holds_preserved'] and r['p2c3d_continuous_retention_hold_preserved'] and not any(r[k] for k in ('weights_persisted','performance_promotion','bounded_signed_latent_recurrence_sample_qualified','continuous_latent_retention_qualified','sophontic_coupling_qualified')),'F0 scope')
need(r['panel']['summary']['correct']==dict(base=32,direct=96,recurrent=32,static=32) and not r['panel']['summary']['science_pass'],'F0 result')
print(json.dumps(dict(stage=sys.argv[1],status='PASS',pins=len(P['hashes']),historical_hold_preserved=True)))
