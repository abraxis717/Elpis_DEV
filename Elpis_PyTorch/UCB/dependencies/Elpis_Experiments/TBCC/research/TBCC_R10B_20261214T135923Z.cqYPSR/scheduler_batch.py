"""Exact anchored transformation of the pinned owner loop."""
def patch_scheduler(src):
 def rep(a,b):
  nonlocal src
  assert src.count(a)==1,a
  src=src.replace(a,b)
 rep(' start=time.perf_counter_ns();watch='," metrics.update(expressive_calls=0,expressive_batch_hist=[0]*9,expressive_adapter_ns=0)\n start=time.perf_counter_ns();watch=")
 rep('   for k,a in enumerate(active):','   ready=[]\n   for k,a in enumerate(active):')
 old="     other=any(q is not None and pending(sessions[j].p) for j,q in enumerate(active) if j!=k);t=time.perf_counter_ns();z,l,m,b=getbyte(s);metrics['owner_service_ns']+=time.perf_counter_ns()-t;ev="
 new="     other=any(q is not None and pending(sessions[j].p) for j,q in enumerate(active) if j!=k)\n     if BATCH_MODE!='byte':\n      assert not a['b'];ready.append((k,a,other,r));continue\n     t=time.perf_counter_ns();z,l,m,b=getbyte(s);dt=time.perf_counter_ns()-t;metrics['owner_service_ns']+=dt;metrics['expressive_adapter_ns']+=dt;metrics['expressive_calls']+=1;metrics['expressive_batch_hist'][1]+=1;ev="
 rep(old,new)
 rep('   if not progress:\n',"   if ready:\n    emit_ready(sessions,ready,metrics);progress=True\n   if not progress:\n")
 return src
