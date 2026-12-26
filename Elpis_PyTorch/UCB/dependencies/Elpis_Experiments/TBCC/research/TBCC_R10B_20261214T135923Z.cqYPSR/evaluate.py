import ctypes as C,json,sys,time,resource
from pathlib import Path
import numpy as np
import torch
import temp_loader as T
torch.set_num_threads(2);torch.set_num_interop_threads(1)
short='--smoke' in sys.argv or '--mechanics' in sys.argv
lib=C.CDLL(str(Path('binding_fixture.so').resolve()));F=C.POINTER(C.c_float);D=C.POINTER(C.c_double);U=C.POINTER(C.c_uint64);CB=C.CFUNCTYPE(C.c_int,F,D)
lib.continuous_run.argtypes=[C.c_uint,C.c_uint,C.c_uint,F,CB,U];lib.continuous_run.restype=C.c_int
names='observed_ticks observed_checks relation_checks publication_checks state_checks generated_bytes feedback_checks temp_accepted temp_stale temp_failed cog_accepted cog_stale cog_failed refresh_attempts forecast_rows skipped_refreshes policy_checks session_bytes temp_worker_ns cog_worker_ns owner_loop_ns blocks temp_issued cog_issued temp_pending_blocks cog_pending_blocks both_pending_blocks temp_done_blocks cog_done_blocks temp_backpressure_blocks cog_backpressure_slots temp_generated_pending cog_generated_pending max_temp_pending max_cog_pending temp_collection_delay_ns cog_collection_delay_ns scalar_observed_ns prefill_observed_ns hops1 hops2 hops3 hops4 hops5 hops6 hops7 hops8 temp_clock cog_clock frame_checks policy_bytes_checks control_checks binding_bytes spine_bytes policy_bytes'.split()
rows=[];families=('periodic','modulated','ar','regime');cycles=32 if short else 64
for tracks in range(4):
 for family in (families[tracks:tracks+1] if short else families):
  seed=98960+tracks*100+families.index(family);x=np.ascontiguousarray(T.context(family,seed)[:511+cycles],dtype=np.float32);assert x.shape==(511+cycles,)
  calls=0;elapsed=0;first=None
  @CB
  def infer(p,q):
   global calls,elapsed,first
   try:
    history=np.ctypeslib.as_array(p,shape=(512,)).copy();start=time.monotonic_ns();v=np.ascontiguousarray(T.infer(history),dtype=np.float64);elapsed+=time.monotonic_ns()-start;assert v.shape==(16,3) and np.isfinite(v).all() and (np.diff(v,axis=1)>=0).all()
    if first is None:first=(history.copy(),v.copy())
    np.ctypeslib.as_array(q,shape=(48,))[:]=v.ravel();calls+=1;return 1
   except BaseException:
    import traceback;traceback.print_exc();return 0
  out=(C.c_uint64*55)();start=time.monotonic_ns();assert lib.continuous_run(tracks,seed,cycles,x.ctypes.data_as(F),infer,out)==1;wall=time.monotonic_ns()-start;r=dict(zip(names,map(int,out)));assert first is not None and calls==r['forecast_rows'];q=T.infer(first[0]);err=float(np.max(np.abs(q-first[1])));assert err<=1e-5
  rows.append(dict(tracks=tracks,family=family,seed=seed,cycles=cycles,callback_calls=calls,forecast_ns=elapsed,reference_forecast_max_abs=err,wall_ns=wall,**r))
if not short:assert T.digest()==T.pinned
print(json.dumps(dict(short=short,actual_chronos=not short,model_digest=T.pinned,rows=rows,peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,weights_persisted=False),separators=(',',':')))
