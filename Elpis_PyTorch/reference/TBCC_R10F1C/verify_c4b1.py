import json,sys,hashlib
from pathlib import Path
P=json.loads(Path(__file__).with_name('r10c4b1_pins.json').read_text());W=Path(P['workspace'])
def need(ok,msg):
    if not ok:raise RuntimeError(msg)
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
for n,h in sorted(P['hashes'].items()):need(Path(n).name==n and sha(W/n)==h,'B1 pin '+n)
r=json.loads((W/'receipt.json').read_text());need(r['status']=='PASS_LIVE_DUAL_AUTHORITY_COEXISTENCE_SAMPLE' and r['mechanics_pass'] and r['rc']==0 and r['all_ten_holds_preserved'] and r['r10c4a_science_hold_preserved'] and r['r10c4a2_sample_pass_preserved'] and not r['weights_persisted'] and not r['performance_promotion'],'B1 scope')
need(r['hashes']=={n:h for n,h in P['hashes'].items() if n!='receipt.json'},'B1 receipt pin table')
print(json.dumps(dict(stage=sys.argv[1],status='PASS',pins=len(P['hashes']))))
