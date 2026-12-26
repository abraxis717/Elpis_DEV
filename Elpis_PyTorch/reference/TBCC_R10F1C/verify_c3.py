import json,sys,hashlib
from pathlib import Path
W=Path('/mnt/primesauce/Elpis_Experiments/TBCC/research/TBCC_R10C3_20261214T145030Z.DqXUqI')
PIN='3ba48acd288a8789f44834eb96b0929a53e2f3aa50c779e3c85805f6d3319dfc'
def need(c,m):
    if not c:raise RuntimeError(m)
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
need(sha(W/'receipt.json')==PIN,'R10C3 receipt mismatch')
r=json.loads((W/'receipt.json').read_text());need(r['status']=='PASS_CONTROLLED_CONCURRENT_PREPARED_REFINEMENT_SAMPLE' and r['rc']==0 and r['stage']=='complete' and not r['errors'],'R10C3 status')
need(len(r['gates'])==12 and all(r['gates'].values()) and r['controlled_concurrent_refinement_sample_qualified'] and r['all_ten_holds_preserved'] and not r['performance_promotion'] and not r['sophontic_coupling_qualified'] and not r['weights_persisted'],'R10C3 scope')
need(len(r['hashes'])==29,'R10C3 pin count')
for n,h in sorted(r['hashes'].items()):need(Path(n).name==n and sha(W/n)==h,'R10C3 pin mismatch '+n)
print(json.dumps(dict(stage=sys.argv[1],status='PASS',r10c3_pins=len(r['hashes'])+1,receipt_sha256=PIN),sort_keys=True))
