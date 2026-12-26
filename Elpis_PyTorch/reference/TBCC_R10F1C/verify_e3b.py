import hashlib,json,sys
from pathlib import Path
P=json.loads(Path(__file__).with_name('r10e3b_pins.json').read_text());W=Path(P['workspace'])
def need(ok,msg):
    if not ok:raise RuntimeError(msg)
for n,h in sorted(P['hashes'].items()):
    p=W/n;need(Path(n).name==n and p.is_file() and not p.is_symlink() and p.stat().st_size<=4*1024**2,'E3B file '+n)
    with p.open('rb') as f:need(hashlib.file_digest(f,'sha256').hexdigest()==h,'E3B pin '+n)
r=json.loads((W/'receipt.json').read_text());need(r['hashes']=={n:h for n,h in P['hashes'].items() if n!='receipt.json'},'E3B receipt table')
need(r['status']=='PASS_MATCHED_CANDIDATE_ONLY_TIMING_SAMPLE' and r['stage']=='complete' and r['rc']==0 and r['mechanics_pass'] and all(r[k] for k in ('matched_candidate_only_timing_sample_qualified','natural_live_schedule_sample_qualified','live_incremental_attention_sample_qualified','integrated_terminal_lifecycle_sample_qualified','all_ten_holds_preserved','r10c4a_science_hold_preserved')) and not any(r[k] for k in ('weights_persisted','performance_promotion','continuous_latent_retention_qualified','sophontic_coupling_qualified')),'E3B scope')
need(r['panel']['natural_counts']['committed_tokens']==288 and r['panel']['forecast_calls']==8,'E3B result')
print(json.dumps(dict(stage=sys.argv[1],status='PASS',pins=len(P['hashes']))))
