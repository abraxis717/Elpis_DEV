import hashlib,json,shutil
from pathlib import Path

def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def check(p,h):
 if not p.is_file() or sha(p)!=h:raise RuntimeError('missing or SHA256 mismatch: '+str(p))
def load(p):return json.loads(p.read_text())
s=load(Path('spec.json')); a=Path(s['parent']); e=Path(s['reference']);root=Path('/mnt/primesauce/Elpis_Experiments/TBCC/research')
assert a.parent==e.parent==root and Path.cwd().parent==root
flags=['all_ten_holds_preserved','original_r7f3_hold_preserved']+[p+'_performance_nonpromotion_preserved' for p in ('r8h','r8i','r9a','r9b','r9c','r9d')]
for p,k,status in ((a,'parent','PASS_MODEL_INDEPENDENT_CONDITIONING_SPINE'),(e,'reference','PASS_CONTINUOUS_MULTIRATE_SCHEDULER')):
 check(p/'receipt.json',s[k+'_receipt_sha']);r=load(p/'receipt.json');assert r['status']==status and all(r['gates'].values()) and r['hashes']==s[k+'_hashes'] and all(r[f] for f in flags) and not r['performance_promotion'] and not r['weights_persisted'] and r['failed_r8f_workspace']==s['failed_r8f_workspace']
 for n,h in s[k+'_hashes'].items():check(p/n,h)
 assert load(p/'spec.json')['source_pins']==s['source_pins']
 if k=='parent':assert r['r9e_performance_nonpromotion_preserved'] and r['abi_version']==1 and r['export_count']==15 and r['ordinary']['state_bytes']==s['spine_bytes'] and r['ordinary']['frame_bytes']==s['frame_bytes']
 else:assert r['actual_chronos_run'] and r['actual_concurrent_worker']
assert len(s['source_pins'])==85
for n,h in s['source_pins'].items():
 check(a/n,h);check(e/n,h)
for n in ('spine.c','spine.h','exports.map','libspine.so'):
 dest=Path(n);assert not dest.exists();shutil.copyfile(a/n,dest);check(dest,s['parent_hashes'][n])
for n,h in s['source_pins'].items():
 dest=Path(n);assert not dest.exists();shutil.copyfile(a/n,dest);check(dest,h)
for n in ('continuous_fixture.c','continuous_helpers.inc','stream_prefill.inc','prefill_prepare.inc'):
 dest=Path('r9e_continuous_fixture.c' if n=='continuous_fixture.c' else n);assert not dest.exists();shutil.copyfile(e/n,dest);check(dest,s['reference_hashes'][n])
print(json.dumps(dict(parent_receipt='PASS',reference_receipt='PASS',parent_files=len(s['parent_hashes']),reference_files=len(s['reference_hashes']),shared_pins=85,frozen_spine_sha=s['parent_hashes']['libspine.so'],all_ten_holds_preserved=True,read_only=True)))
