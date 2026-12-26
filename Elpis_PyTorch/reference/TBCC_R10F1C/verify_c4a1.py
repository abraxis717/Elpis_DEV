import json,sys,hashlib
from pathlib import Path
P=json.loads(Path(__file__).with_name('r10c4a1_pins.json').read_text());W=Path(P['workspace'])
def need(ok,msg):
    if not ok:raise RuntimeError(msg)
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
need(len(P['hashes'])==41,'pin count')
for n,h in sorted(P['hashes'].items()):need(Path(n).name==n and sha(W/n)==h,'R10C4A1 pin '+n)
r=json.loads((W/'receipt.json').read_text());need(r['status']=='PASS_DIAGNOSTIC_REPLAY' and r['mechanics_pass'] and r['rc']==0 and r['r10c4a_science_hold_preserved'] and r['panel']['reproduction']['pass_'] and r['all_ten_holds_preserved'] and not r['synthetic_utility_sample_qualified'] and not r['weights_persisted'] and not r['performance_promotion'],'historical HOLD')
need(r['hashes']=={n:h for n,h in P['hashes'].items() if n!='receipt.json'},'receipt pin table')
print(json.dumps(dict(stage=sys.argv[1],status='PASS',pins=len(P['hashes']),historical_hold_preserved=True)))
