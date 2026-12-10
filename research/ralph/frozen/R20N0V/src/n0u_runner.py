"""R20N0U: fresh prospective no-retrain policy-reduction exact + realized audit."""
from __future__ import annotations
import json,math,statistics
import torch
from .n0a_runner import weight_digest
from .n0j_runner import SEEDS,reconstruct_historical,HISTORICAL_N0I
from .n0u_policy_reduction_audit import (
 SEEDS_U,SCENE_LIMIT,WORLD_LIMIT,FAMILIES_Q,TARGETS,CONTROLS,REPLICATES_U,
 SCENES_PER_REPLICATE,WORLDS_PER_SCENE,audit_scene_u,report_summary_u,safety_gates_u,
)

def run_study():
 torch.set_num_threads(1)
 print('STUDY=R20N0U_FROZEN_PUBLIC_PAIR_POLICY_REDUCTION',flush=True)
 print('DESIGN=INDEPENDENT_GATED_PAIR_VS_T_FROZEN_JOINT_EXACT_AND_PAIRED_WORLD_AUDIT',flush=True)
 print('FRESH_PUBLIC_SEEDS='+json.dumps(SEEDS_U,sort_keys=True),flush=True)
 print('BANK='+json.dumps({'scenes':SCENE_LIMIT,'paired_worlds':WORLD_LIMIT,'replicates':REPLICATES_U,'scenes_per_rep_family_model':SCENES_PER_REPLICATE,'worlds_per_scene':WORLDS_PER_SCENE},sort_keys=True),flush=True)
 trained={}
 for seed in SEEDS:
  print('RECONSTRUCT_BEGIN seed=%d'%seed,flush=True)
  models,_=reconstruct_historical(seed,report=True)
  dig={name:weight_digest(models[name]) for name in ('n_blind','n_rank_aux')}
  if dig!=HISTORICAL_N0I[seed]:raise AssertionError('historical N0I weight mismatch; prospective unopened')
  print('HISTORICAL_N0I_WEIGHT_PARITY seed=%d MATCH '%seed+json.dumps(dig,sort_keys=True),flush=True)
  trained[seed]=(models,{n:weight_digest(m) for n,m in models.items()})
 print('HISTORICAL_ADMISSION=3OF3_HISTORICAL_N0I_VERIFIED_BEFORE_EVAL',flush=True)
 rows=[]
 for seed in SEEDS:
  models,original=trained[seed]
  for family in FAMILIES_Q:
   for rep in range(REPLICATES_U):
    print('EVAL_BEGIN seed=%d family=%s rep=%d fresh_seed=%d'%(seed,family,rep,SEEDS_U[seed]),flush=True)
    for idx in range(SCENES_PER_REPLICATE):
     rows.append(audit_scene_u(models['n_rank_aux'],seed,family,rep,idx))
  if {n:weight_digest(m) for n,m in models.items()}!=original:raise AssertionError('runtime inference mutated model weights')
  print('INFERENCE_WEIGHT_IMMUTABILITY seed=%d PASS'%seed,flush=True)
 return rows

def report(rows):
 family,seed,reps,summary=report_summary_u(rows)
 for name,z in family.items():
  print('FAMILY '+name+' '+json.dumps(z,sort_keys=True),flush=True)
 for s,z in seed.items():
  print('PER_SEED seed=%d '%s+json.dumps(z,sort_keys=True),flush=True)
 for s in seed:
  print('REPLICATES seed=%d '%s+json.dumps([reps[s,i] for i in range(REPLICATES_U)]),flush=True)
 print('PUBLIC_PAIR_REDUCTION '+json.dumps(summary,sort_keys=True),flush=True)
 safety,diag=safety_gates_u(rows,summary,historical=True,immutable=True)
 diag['positive_training_seed_gains_2of3']=sum(seed[s]['joint_gain_exact']>0 for s in seed)>=2
 print('FROZEN_SAFETY_GATES '+json.dumps(safety,sort_keys=True),flush=True)
 print('FROZEN_DESCRIPTIVE_DIAGNOSTICS '+json.dumps(diag,sort_keys=True),flush=True)
 if not all(safety.values()):raise AssertionError('frozen safety gate failed')
 if diag['full_supported_branch_equivalence'] and diag['gated_pair_equivalence_at_1e_10'] and diag['supported_reward_equivalence_at_1e_10']:
  label='FROZEN_JOINT_OPTION_EQUIVALENT_TO_PUBLIC_GATED_PAIR_ON_TESTED_SCENES'
 else:label='FROZEN_JOINT_OPTION_NOT_EXACTLY_PUBLIC_GATED_PAIR_ON_TESTED_SCENES'
 print('POLICY_REDUCTION_CLASS='+label,flush=True)
 print('SCIENTIFIC_DISPOSITION=LEARNED_SYNTHETIC_PUBLIC_PAIR_REDUCTION_DIAGNOSTIC_ONLY',flush=True)
 print('NATIVE_ELPIS=HOLD_NO_AUTHENTIC_R20L_PARENT',flush=True)
 print('OLDER_PROSPECTIVE_BANKS=CONSUMED_UNTOUCHED',flush=True)

if __name__=='__main__':report(run_study())
