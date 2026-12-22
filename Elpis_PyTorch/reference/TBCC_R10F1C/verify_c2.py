import json,sys,hashlib
from pathlib import Path
W=Path('/mnt/primesauce/Elpis_Experiments/TBCC/research/TBCC_R10C2_20261214T144349Z.qU9icz')
PIN='ea5c7d93e30ebd21dc6d3227f38a2c0276d6b24cc8146e9a77720256a1321914'
def need(c,m):
    if not c:raise RuntimeError(m)
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
need(sha(W/'receipt.json')==PIN,'R10C2 receipt mismatch')
r=json.loads((W/'receipt.json').read_text());need(r['status']=='PASS_NATIVE_PUBLICATION_LATENT_INGRESS_SAMPLE' and r['rc']==0 and r['stage']=='complete' and not r['errors'],'R10C2 status')
need(r['native_neural_ingress_sample_qualified'] and r['all_ten_holds_preserved'] and not r['performance_promotion'] and not r['sophontic_coupling_qualified'] and not r['weights_persisted'],'R10C2 scope')
need(len(r['hashes'])<=40 and len(r['hashes'])>=20,'R10C2 pin bounds')
for n,h in sorted(r['hashes'].items()):
    need(Path(n).name==n and sha(W/n)==h,'R10C2 pin mismatch '+n)
for n,h in {'native.py':'fea540eb5a70d08deabfe18f1cd6d138beb0e218d78b0f196d054e5f528c3693','ingress.py':'f5566e814a3c5e5d51e1d7c7707a8c3fdba4aca708b8e9562f21e44b1a8e476b','episodes.py':'776fd170dec5c1dabfa6a963f2d49c64a27493681d38e0c1910e0766bf34debf'}.items():need(r['hashes'][n]==h,'required consumer pin '+n)
need(r['panel']['model_digest_before']==r['panel']['model_digest_after']=='f2427bbec1179469910c93bbc9ebd3f6a71987bbdfcb741807c64b5a4ca47908','checkpoint digest')
print(json.dumps(dict(stage=sys.argv[1],status='PASS',r10c2_pins=len(r['hashes'])+1,receipt_sha256=PIN),sort_keys=True))
