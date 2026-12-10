"""R20N0S fresh-scene offline exact-regret ceiling audit; never a runtime oracle."""
from __future__ import annotations
import json,math,statistics
import torch
from .n0a_runner import weight_digest
from .n0j_runner import reconstruct_historical,SEEDS
from .n0r_exact_teacher_factorial import matched_training_bank,train_factorial
from .n0r_exact_teacher_factorial import EXPECTED_Q_HEAD
from .n0s_exact_option_regret_ceiling import (
 SEEDS_S,COUNT_S,HEADS,TARGETS,FAMILIES_Q,
 paired_offline_panel,summarize_panel,per_seed_ceiling,frozen_checks,
)

EXPECTED_EXACT_HEADS={
 11:{
  'mc_all':'cd3f4e6ab885f469d0122f5fcc7aaebb060caecaab471eeb062bbe9b9b31d1cc',
  'mc_support':'77c2ddfb983641730f6dd306a06984b6ac9792b241f02d9f0898c0cdfba602c4',
  'exact_all':'a90bb9c7ccbd9fe16dc4388c9a8e341892a10df335ec844dc3de0bc6a011cc32',
  'exact_support':'a9223149d7d97094cb2d65010db49ecf32492b49d705cecb63751615df6a7b96'},
 23:{
  'mc_all':'909b340b5e0b27fbb0e27ac2af9d8dc6d1a6f87108888cf00750662139f86aa3',
  'mc_support':'ddcbae2e7bde8562d491b93e2d88cfc45185d5d32be4615c6f49a93daa10bc2a',
  'exact_all':'493962af168690d1656bd6edaa37279f33b82c5f5edf411ef3cf04bb590a9f47',
  'exact_support':'185b87e9529379ab4b45c64cf528e206b60b7d1924e15561ad63a1aeb78b6a07'},
 37:{
  'mc_all':'82bac890d07dc5eef020c3ad029f16bf18a189c78c13f6f25a247b1fa691b11f',
  'mc_support':'d67db419154821cbaf1167e91ca9afe3e26274ab3164eaebc7c55d86f5914ec9',
  'exact_all':'b7a61cd058da162a1eae6431125bc81d1205760ed450ffb0e188259867ace7bf',
  'exact_support':'5ecce206b919194ce0be564a093de4bbff6a2ce5f2725b1620648964404cebda'},
}
assert all(EXPECTED_EXACT_HEADS[s]['mc_all']==EXPECTED_Q_HEAD[s] for s in SEEDS)


def run_study():
 torch.set_num_threads(1)
 print('STUDY=R20N0S_FROZEN_BINARY_OPTION_EXACT_REGRET_CEILING',flush=True)
 print('DESIGN=OFFLINE_ONLY_FRESH_PUBLIC_SCENES_EXACT_FROZEN_POLICY_RETURN_NO_NEW_CONTROL_TRAINING',flush=True)
 trained={}
 for seed in SEEDS:
  print('RECONSTRUCT_BEGIN seed=%d'%seed,flush=True)
  models,meta=reconstruct_historical(seed,report=True)
  print('HISTORICAL_N0I_WEIGHT_PARITY seed=%d MATCH '%seed+json.dumps(meta['trained'],sort_keys=True),flush=True)
  parent_hashes={name:weight_digest(model) for name,model in models.items()}
  bank=matched_training_bank(models['n_rank_aux'],seed)
  heads,_=train_factorial(seed,bank)
  observed={name:weight_digest(head) for name,head in heads.items()}
  if observed!=EXPECTED_EXACT_HEADS[seed]:
   print('R20N0R_HISTORICAL_HEAD_MISMATCH seed=%d expected=%s observed=%s'%(seed,
     json.dumps(EXPECTED_EXACT_HEADS[seed],sort_keys=True),json.dumps(observed,sort_keys=True)),flush=True)
   raise AssertionError('frozen R20N0R head hash drift: prospective bank UNOPENED')
  if {name:weight_digest(model) for name,model in models.items()}!=parent_hashes:
   raise AssertionError('historical model mutation in offline reconstruction')
  print('R20N0R_HISTORICAL_HEAD_PARITY seed=%d MATCH '%seed+json.dumps(observed,sort_keys=True),flush=True)
  trained[seed]=(models,heads,parent_hashes,observed)
 print('HISTORICAL_ADMISSION=3OF3_N0I_PLUS_12OF12_R20N0R_HEADS_PRE_EVAL',flush=True)
 rows=[]
 for seed in SEEDS:
  models,heads,parent_hashes,head_hashes=trained[seed]
  for family in FAMILIES_Q:
   print('EVAL_BEGIN seed=%d family=%s public_stream=%d'%(seed,family,SEEDS_S[seed]),flush=True)
   rows.extend(paired_offline_panel(models['n_rank_aux'],heads,seed,family,count=COUNT_S))
  if {name:weight_digest(model) for name,model in models.items()}!=parent_hashes:
   raise AssertionError('historical model mutated during exact offline analysis')
  if {name:weight_digest(head) for name,head in heads.items()}!=head_hashes:
   raise AssertionError('trained head mutated during exact offline analysis')
  print('MODEL_AND_HEAD_IMMUTABILITY seed=%d PASS'%seed,flush=True)
 return rows


def report(rows):
 summary=summarize_panel(rows)
 for family,z in summary.items():
  compact={k:round(v,6) if isinstance(v,float) else v for k,v in z.items()}
  print('FAMILY '+family+' '+json.dumps(compact,sort_keys=True),flush=True)
 per=per_seed_ceiling(rows)
 for seed,z in per.items():
  print('PER_SEED seed=%d '%seed+json.dumps({k:round(v,6) if isinstance(v,float) else v for k,v in z.items()},sort_keys=True),flush=True)
 values=[per[s]['oracle_ceiling_vs_fixed'] for s in SEEDS]
 average=statistics.mean(values);half=4.302652729696142*statistics.stdev(values)/math.sqrt(3)
 print('DESCRIPTIVE_3SEED_T95_CI_OFFLINE_CEILING=[%+.6f,%+.6f]'%(average-half,average+half),flush=True)
 target=[r for r in rows if r['family'] in TARGETS]
 stats={
   'public_target_scenes':len(target),
   'oracle_ceiling_vs_fixed_mean':average,
   'fixed_expected_option_gain':statistics.mean(per[s]['fixed_gain'] for s in SEEDS),
   'oracle_expected_option_gain':statistics.mean(per[s]['oracle_gain'] for s in SEEDS),
   'exact_negative_option_fraction':statistics.mean(r['advantage']< -1e-7 for r in target if r['eligible']),
   'exact_positive_option_fraction':statistics.mean(r['advantage']> 1e-7 for r in target if r['eligible']),
   'head_expected_vs_fixed':{name:statistics.mean(per[s][name+'_expected_vs_fixed'] for s in SEEDS) for name in HEADS},
   'head_regret_to_oracle':{name:statistics.mean(per[s][name+'_regret_to_oracle'] for s in SEEDS) for name in HEADS},
   'head_lost_positive_gain':{name:statistics.mean(r[name+'_false_reject_cost'] for r in target) for name in HEADS},
   'head_saved_negative_gain':{name:statistics.mean(r[name+'_avoided_negative_cost'] for r in target) for name in HEADS},
 }
 print('OFFLINE_CEILING_ATTRIBUTION '+json.dumps(stats,sort_keys=True),flush=True)
 gates=frozen_checks(rows,per,historical=True,head_parity=True,immutable=True)
 safety={k:v for k,v in gates.items() if not k.startswith('diagnostic_')}
 if not all(safety.values()):raise AssertionError('offline diagnostic integrity failure '+repr(safety))
 print('FROZEN_DIAGNOSTIC_CHECKS '+json.dumps(gates,sort_keys=True),flush=True)
 classification=('MATERIAL_FROZEN_BINARY_SELECTION_CEILING' if gates['diagnostic_ceiling_material_ge_0_010'] and
                 gates['diagnostic_ceiling_material_2of3_seeds'] else 'SMALL_OR_SEED_UNSTABLE_BINARY_SELECTION_CEILING')
 print('DESCRIPTIVE_CEILING_CLASS='+classification,flush=True)
 print('SCIENTIFIC_DISPOSITION=LEARNED_SYNTHETIC_OFFLINE_OPTION_REGRET_CEILING_DIAGNOSTIC_ONLY',flush=True)
 print('NATIVE_ELPIS=HOLD_NO_AUTHENTIC_R20L_PARENT',flush=True)
 print('OLDER_PROSPECTIVE_BANKS=CONSUMED_UNTOUCHED',flush=True)

if __name__=='__main__':
 report(run_study())
