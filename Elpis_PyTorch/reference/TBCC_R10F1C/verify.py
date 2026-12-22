import json,hashlib,sys,os
from pathlib import Path
HERE=Path(__file__).resolve().parent
A=json.loads((HERE/'authority.json').read_text());B=Path(A['tbcc_workspace']);T=Path('/mnt/primesauce/models/Chronos3');N=T/'research/TEMP_R2A_20261212T144126Z.3XyDvz'
def require(c,msg):
    if not c:raise RuntimeError(msg)
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def check(p,h):require(p.is_file() and sha(p)==h,'pin mismatch '+str(p))
require(len(A['pins'])==310,'authority pin count');require(A['authority_sha256']=='35756bf924551b56bc7c08ea18cb0a4b7c3e6aeda7beca2250fea40f1d56a65f','authority identity')
for n,h in sorted(A['pins'].items()):
    p=Path(n);require(p.is_absolute() and p.is_relative_to('/mnt/primesauce') and '..' not in p.parts,'pin path');check(p,h)
check(B/'receipt.json','2bdcb74a763b133e33eb4db37a568bbba82869fdd1c77b661db88ecba0a48183');r=json.loads((B/'receipt.json').read_text());s=json.loads((B/'spec.json').read_text());require(r['status']=='PASS_NATIVE_TEMP_VERIFIED_CHX_SPINE_BINDING' and len(r['gates'])==16 and all(r['gates'].values()) and r['all_ten_holds_preserved'] and not r['performance_promotion'] and not r['weights_persisted'] and not r['sophontic_coupling_qualified'],'parent disposition')
for n,h in s['model_pins'].items():check(T/n,h)
lines=(N/'PAYLOAD_SHA256SUMS').read_text().splitlines();require(len(lines)==13,'native source count')
for line in lines:
    h,n=line.split('  ',1);p=Path(n);require(not p.is_absolute() and '..' not in p.parts,'native path');check(N/p,h)
check(B/'temp_loader.py',s['source_pins']['temp_loader.py']);require((T/'acquisition/model_revision.txt').read_text().strip()==s['model_revision'],'model revision')
for p in A['runtime_paths']:require(os.access(p,os.X_OK),'runtime missing '+p)
require(s['temp_weight_digest']=='8e4314b45045ca751cd570a652bcae78235de85cb3ce3ec67e8000f5f082e217','weight digest')
print(json.dumps(dict(stage=sys.argv[1],canonical_pins=310,chronos_native_pins=len(lines),temp_loader_pin=s['source_pins']['temp_loader.py'],status='PASS',all_ten_holds_preserved=True,model_revision=s['model_revision'],parent_receipt_sha256=sha(B/'receipt.json'),spine_sha256=sha(B/'libspine.so'),binding_sha256=sha(B/'libbinding.so'),fixture_sha256=sha(B/'binding_fixture.so')),sort_keys=True))
