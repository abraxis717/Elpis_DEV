"""R20N0M prospective paired option-completion diagnostic; no new learning."""
from __future__ import annotations
import json,statistics,torch
from .n0j_runner import SEEDS,reconstruct_historical
from .n0a_runner import weight_digest
from .n0m_two_read_option import FAMILIES_M,TARGETS,paired_eval,aggregate,gates
EVAL_SEEDS={11:7159111,23:7259123,37:7359137}
COUNT=96

def run_study():
 torch.set_num_threads(1)
 print('STUDY=R20N0M_PUBLIC_TWO_READ_OPTION_COMPLETION',flush=True)
 print('DESIGN=FROZEN_N0I_POLICY_ROOT_X_COMPLETION_X_PAIR_FIRST_X_TERMINAL_PAIRED_NO_TRAIN',flush=True)
 admitted={}
 for seed in SEEDS:
  print('RECONSTRUCT_BEGIN seed=%d'%seed,flush=True)
  models,meta=reconstruct_historical(seed,report=True)
  print('HISTORICAL_N0I_WEIGHT_PARITY seed=%d MATCH '%seed+json.dumps(meta['trained'],sort_keys=True),flush=True)
  admitted[seed]=(models,{k:weight_digest(net) for k,net in models.items()})
 print('HISTORICAL_ADMISSION=3/3_ALL_VERIFIED_BEFORE_EVAL',flush=True)
 rows=[]
 for seed in SEEDS:
  models,before=admitted[seed]
  for family in FAMILIES_M:
   print('EVAL_BEGIN seed=%d family=%s fresh_seed=%d'%(seed,family,EVAL_SEEDS[seed]),flush=True)
   sub=paired_eval(models['n_rank_aux'],EVAL_SEEDS[seed],count=COUNT,families=(family,))
   rows.extend(sub)
   s=aggregate(sub)[family]
   print('EVAL seed=%d family=%s base=%.6f root=%.6f completion=%.6f joint=%.6f pair_start=%.6f pair=%.6f'%(
    seed,family,s['learned_guard'],s['root_gate'],s['completion_only'],s['root_completion'],s['pair_start_completion'],s['pair']),flush=True)
  if {k:weight_digest(net) for k,net in models.items()}!=before:raise AssertionError('inference weight mutation')
  print('INFERENCE_WEIGHT_IMMUTABILITY seed=%d PASS'%seed,flush=True)
 return rows

def report(rows):
 agg=aggregate(rows)
 for fam,s in agg.items():
  print('FAMILY '+fam+' '+json.dumps({k:round(v,6) if isinstance(v,float) else v for k,v in s.items()},sort_keys=True),flush=True)
 per={}
 for seed in SEEDS:
  sub=aggregate([r for r in rows if r['seed']==EVAL_SEEDS[seed]])
  per[seed]={a:statistics.mean(sub[f]['delta_'+a] for f in TARGETS)
             for a in ('root_gate','completion_only','root_completion','pair_start_completion','pair_start_completion_exit')}
  print('PER_SEED seed=%d '%seed+json.dumps({k:round(v,6) for k,v in per[seed].items()},sort_keys=True),flush=True)
 print('MEAN_GAINS '+json.dumps({k:round(statistics.mean(per[sd][k] for sd in SEEDS),6) for k in per[11]},sort_keys=True),flush=True)
 gs=gates(agg,per,True)
 print('FROZEN_PROMOTION_GATES '+json.dumps(gs,sort_keys=True),flush=True)
 print('SCIENTIFIC_DISPOSITION=LEARNED_SYNTHETIC_TWO_READ_OPTION_DIAGNOSTIC_'+('QUAL_BOUNDED' if all(gs.values()) else 'NONQUAL'),flush=True)
 print('NATIVE_ELPIS_UTILITY=HOLD',flush=True)
if __name__=='__main__':report(run_study())
