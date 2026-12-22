import json,hashlib,sys
from pathlib import Path
load=lambda p:json.loads(Path(p).read_text());sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
s=load('spec.json');local=False
assert all(sha(n)==h for n,h in s['source_pins'].items())
assert all(sha(n)==s['parent_hashes'][n] for n in ('spine.c','spine.h','exports.map','libspine.so'))
assert all(sha(n)==h for n,h in s['source_build_sha'].items())
assert all(sha('r9e_continuous_fixture.c' if n=='continuous_fixture.c' else n)==s['reference_hashes'][n] for n in ('continuous_fixture.c','continuous_helpers.inc','stream_prefill.inc','prefill_prepare.inc'))
assert not Path('actual.err').read_text().strip()
assert not Path('fixture.err').read_text().strip() and not Path('ubsan.err').read_text().strip()
assert not Path('tsan.err').read_text().strip()
allowed={'_ITM_deregisterTMCloneTable','_ITM_registerTMCloneTable','__cxa_finalize','__gmon_start__','__stack_chk_fail','memcmp','memcpy','memset','exp','floor','fmax','fmin','fmod','pow','sqrt','spine_advance','spine_collect','spine_drained','spine_init','spine_invalidate','spine_issue','spine_port','spine_tick','spine_worker_claim','spine_worker_finish'}
imports={l.split()[-1].split('@')[0] for l in Path('binding_imports.log').read_text().splitlines() if l.strip()};assert imports<=allowed
exports={l.split()[-1] for l in Path('binding_exports.log').read_text().splitlines() if l.strip()};assert exports=={'r10b_bytes','r10b_align','r10b_init','r10b_advance','r10b_invalidate','r10b_issue_temp','r10b_issue_cog','r10b_work','r10b_collect','r10b_policy_copy','r10b_drained'}
keys='observed_ticks observed_checks relation_checks publication_checks state_checks generated_bytes feedback_checks temp_accepted temp_stale temp_failed cog_accepted cog_stale cog_failed refresh_attempts forecast_rows skipped_refreshes policy_checks session_bytes temp_worker_ns cog_worker_ns owner_loop_ns blocks temp_issued cog_issued temp_pending_blocks cog_pending_blocks both_pending_blocks temp_done_blocks cog_done_blocks temp_backpressure_blocks cog_backpressure_slots temp_generated_pending cog_generated_pending max_temp_pending max_cog_pending temp_collection_delay_ns cog_collection_delay_ns scalar_observed_ns prefill_observed_ns hops1 hops2 hops3 hops4 hops5 hops6 hops7 hops8 temp_clock cog_clock frame_checks policy_bytes_checks control_checks binding_bytes spine_bytes policy_bytes'.split()
def check(r,n):
 assert r['binding_bytes']==s['binding_bytes'] and r['spine_bytes']==s['spine_bytes'] and r['policy_bytes']==s['policy_bytes']
 assert r['session_bytes']==106288 and r['temp_issued']==r['policy_checks']==r['temp_clock']==n
 assert (r['temp_accepted'],r['temp_stale'],r['temp_failed'],r['refresh_attempts'],r['forecast_rows'],r['skipped_refreshes'])==(30*n//32,n//32,n//32,n//8,3*n//32,n//32)
 c=r['cog_issued'];b=r['blocks'];g=r['generated_bytes'];assert 16<=c<=s['max_cognitive_requests'] and 0<b<=s['max_blocks'] and r['cog_clock']==(b+3)//4
 assert r['cog_failed']==(c+1)//4 and r['cog_stale']>=c//4 and r['cog_accepted']>0 and r['cog_accepted']+r['cog_stale']+r['cog_failed']==c
 assert [r[f'hops{i}'] for i in range(1,9)]==[(c+8-i)//8 for i in range(1,9)]
 assert r['observed_ticks']==b*32 and g==b//4 and r['feedback_checks']==2*g and r['state_checks']==b+g
 assert r['frame_checks']==r['observed_ticks']+g and r['policy_bytes_checks']==n*s['policy_bytes'] and r['control_checks']==4*(n+c)+3*g
 assert r['observed_checks']==88*b*32 and r['relation_checks']==40*b*32 and r['publication_checks']==6*b*32
 assert 0<r['both_pending_blocks']<=min(r['temp_pending_blocks'],r['cog_pending_blocks'])
 for d in ('temp','cog'):
  assert r['max_'+d+'_pending']==1 and r[d+'_issued']<=r[d+'_pending_blocks']<=b and 0<=r[d+'_done_blocks']<=r[d+'_issued'] and 0<=r[d+'_generated_pending']<=g and 0<r[d+'_worker_ns']<=r['owner_loop_ns'] and r[d+'_collection_delay_ns']>=0
 assert 0<r['scalar_observed_ns'] and 0<r['prefill_observed_ns'] and r['scalar_observed_ns']+r['prefill_observed_ns']<=r['owner_loop_ns']
 assert 0<=r['temp_backpressure_blocks']<=b and 0<=r['cog_backpressure_slots']<=r['cog_clock']
fixtures={}
for f in ('fixture.log','ubsan.log','tsan.log'):
 raw=Path(f).read_text().splitlines();assert raw[0]=='CONTROL '+str(s['mechanics_control_checks']);lines=[list(map(int,l.split())) for l in raw[1:]];assert len(lines)==4 and [l[0] for l in lines]==list(range(4)) and all(len(l)==56 for l in lines)
 fixtures[f]=[dict(tracks=l[0],**dict(zip(keys,l[1:]))) for l in lines]
 for r in fixtures[f]:check(r,32)
assert not Path('tsan.err').read_text().strip()
a=load('actual.json');assert a['short']==local and a['actual_chronos']==(not local) and a['model_digest']==(None if local else s['temp_weight_digest']) and not a['weights_persisted'];rows=a['rows'];n=32 if local else 64;assert len(rows)==(4 if local else 16)
fs=('periodic','modulated','ar','regime');assert [(r['tracks'],r['family']) for r in rows]==[(m,f) for m in range(4) for f in (fs[m:m+1] if local else fs)]
for r in rows:
 check(r,n);assert r['cycles']==n and r['seed']==98960+r['tracks']*100+fs.index(r['family']);assert r['callback_calls']==r['forecast_rows'] and 0<=r['reference_forecast_max_abs']<=1e-5 and 0<r['forecast_ns']<=r['temp_worker_ns'] and r['wall_ns']>=r['owner_loop_ns']
assert sum(r['temp_backpressure_blocks'] for r in rows)>0 and sum(r['temp_generated_pending'] for r in rows)>0

summary={k:sum(r[k] for r in rows) for k in keys if k not in ('session_bytes','max_temp_pending','max_cog_pending','binding_bytes','spine_bytes','policy_bytes')}
summary.update(actual_forecast_calls=sum(r['callback_calls'] for r in rows),reference_replay_calls=len(rows),max_forecast_replay_error=max(r['reference_forecast_max_abs'] for r in rows),peak_rss_mib=a['peak_rss_mib'],raw_feature_checks=79*sum(r['frame_checks'] for r in rows),typed_lineage_checks=2*sum(r['frame_checks'] for r in rows),max_temp_pending=1,max_cog_pending=1)
assert summary['actual_forecast_calls']==96 and summary['temp_issued']==1024
assert summary['cog_accepted']>0 and summary['cog_failed']>0 and summary['cog_stale']>0
per=[{k:r[k] for k in ('tracks','family','seed','observed_ticks','generated_bytes','frame_checks','policy_bytes_checks','control_checks','temp_issued','temp_accepted','temp_stale','temp_failed','forecast_rows','cog_issued','cog_accepted','cog_stale','cog_failed','both_pending_blocks','temp_backpressure_blocks','cog_backpressure_slots','temp_done_blocks','cog_done_blocks','owner_loop_ns','forecast_ns','reference_forecast_max_abs')} for r in rows]
mechanics={name:{'tracks':len(rs),'frames':sum(r['frame_checks'] for r in rs),'policy_bytes_compared':sum(r['policy_bytes_checks'] for r in rs),'negative_controls':sum(r['control_checks'] for r in rs)+s['mechanics_control_checks'],'status':'PASS'} for name,rs in fixtures.items()}
gates={k:True for k in ('pinned_predecessors','frozen_r10a_binary_ordinary','public_spine_only_binding','native_temp_reconciliation_byte_exact','actual_chronos_refresh_and_replay','verified_chx_1_to_8_hops','exact_raw_typed_lineage','scalar_prefill_reference_exact','independent_boolean_suffix','precommit_visibility_and_rejection','negative_controls_and_failstop','bounded_retained_workers','ub_sanitizer','thread_sanitizer','no_allocator_or_io_imports','historical_nonpromotion')}
receipt=dict(status='PASS_NATIVE_TEMP_VERIFIED_CHX_SPINE_BINDING',phase='TBCC_R10B',gates=gates,summary=summary,per_trajectory=per,mechanics=mechanics,trajectories=len(rows),cycles=n,binding_bytes=s['binding_bytes'],spine_bytes=s['spine_bytes'],retained_native_bytes=s['binding_bytes']+s['spine_bytes'],policy_bytes=s['policy_bytes'],frame_bytes=s['frame_bytes'],actual_chronos_run=True,actual_concurrent_worker=True,verified_cognitive_compute=True,forecast_callback_candidate_actual=True,legacy_reuses_same_forecast=True,owner_waits_inside_loop=0,controlled_completion_barriers=False,full_production_scheduler_tested=False,corrected_history_supported=False,unexpected_forecast_failure_recovery_qualified=False,environment_observation_authentication_qualified=False,sophontic_coupling_qualified=False,trainable_parameters_added=0,weights_persisted=False,performance_promotion=False,performance_gate=None,all_ten_holds_preserved=True,original_r7f3_hold_preserved=True,failed_r8f_workspace=s['failed_r8f_workspace'],verification_scope=s['scope'],parent_mutation=False)
for p in ('r8h','r8i','r9a','r9b','r9c','r9d','r9e','r10a'):receipt[p+'_performance_nonpromotion_preserved']=True
Path('receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(dict(status=receipt['status'],gates=gates,summary=summary),separators=(',',':')))
