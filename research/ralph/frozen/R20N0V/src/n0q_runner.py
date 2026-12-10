"""R20N0Q frozen source-admitted, offline learned option selector study."""
from __future__ import annotations
import json,math,statistics
import torch
from .n0a_runner import weight_digest
from .n0j_runner import reconstruct_historical,SEEDS
from .n0q_learned_option_admission import (
  TRAIN_FAMILIES,TRAIN_SCENES_PER_FAMILY,TRAIN_WORLDS_PER_SCENE,
  TRAIN_UPDATES,TRAIN_BATCH,EVAL_SEEDS,EVAL_COUNT,FAMILIES_Q,TARGETS,
  offline_training_bank,train_selector,evaluate_panel_q,summarize_q,frozen_gates_q)


def run_study():
    torch.set_num_threads(1)
    print('STUDY=R20N0Q_FROZEN_SUPPORT_POLICY_RELATIVE_LEARNED_OPTION_ADMISSION',flush=True)
    print('DESIGN=HISTORICAL_N0I_PLUS_257_PARAM_OPTION_VALUE_HEAD_VS_R20N0O_FIXED_GATE',flush=True)
    restored={}
    for seed in SEEDS:
        print('RECONSTRUCT_BEGIN seed=%d'%seed,flush=True)
        models,meta=reconstruct_historical(seed,report=True)
        print('HISTORICAL_N0I_WEIGHT_PARITY seed=%d MATCH '%seed+json.dumps(meta['trained'],sort_keys=True),flush=True)
        base_hashes={k:weight_digest(m) for k,m in models.items()}
        x,y,groups=offline_training_bank(models['n_rank_aux'],seed)
        selector,trainmeta=train_selector(seed,x,y)
        if {k:weight_digest(m) for k,m in models.items()}!=base_hashes:
            raise AssertionError('offline supervision mutated frozen learned controller')
        print('OFFLINE_TRAINING seed=%d '%seed+json.dumps({**trainmeta,
               'scene_families':len(TRAIN_FAMILIES),'worlds_per_scene':TRAIN_WORLDS_PER_SCENE,
               'eligible_scene_fraction':sum(g[1] for g in groups)/len(groups),
               'head_digest':weight_digest(selector)},sort_keys=True),flush=True)
        restored[seed]=(models,selector,base_hashes,weight_digest(selector))
    print('HISTORICAL_ADMISSION=3/3_AND_OFFLINE_TRAINING_COMPLETE_BEFORE_EVAL',flush=True)
    rows=[]
    for seed in SEEDS:
        models,selector,parent_hashes,selector_hash=restored[seed]
        for family in FAMILIES_Q:
            print('EVAL_BEGIN seed=%d family=%s fresh_base=%d'%(seed,family,EVAL_SEEDS[seed]),flush=True)
            rows.extend(evaluate_panel_q(models['n_rank_aux'],selector,seed,family,count=EVAL_COUNT))
        if {k:weight_digest(m) for k,m in models.items()}!=parent_hashes or weight_digest(selector)!=selector_hash:
            raise AssertionError('inference mutated frozen or learned weights')
        print('INFERENCE_WEIGHT_IMMUTABILITY seed=%d PASS'%seed,flush=True)
    return rows


def report(rows):
    s=summarize_q(rows)
    for fam,z in s.items():
        print('FAMILY '+fam+' '+json.dumps({k:round(v,6) if isinstance(v,float) else v for k,v in z.items()},sort_keys=True),flush=True)
    per={}
    for seed in SEEDS:
        z=summarize_q([r for r in rows if r['trained_seed']==seed])
        per[seed]=statistics.mean(z[f]['gain_vs_fixed'] for f in TARGETS)
        print('PER_SEED seed=%d learned_vs_fixed=%+.6f'%(seed,per[seed]),flush=True)
    m=statistics.mean(per.values());half=4.302652729696142*statistics.stdev(per.values())/math.sqrt(3)
    print('DESCRIPTIVE_3SEED_T95_CI_LEARNED_VS_FIXED=[%+.6f,%+.6f]'%(m-half,m+half),flush=True)
    target=[r for r in rows if r['family'] in TARGETS]
    disagreement=sum(r['conservative_admitted']!=r['eligible_info'] for r in target)/len(target)
    summary={'mean_target_gain_vs_base':statistics.mean(s[f]['gain_vs_baseline'] for f in TARGETS),
             'mean_target_gain_vs_fixed':statistics.mean(s[f]['gain_vs_fixed'] for f in TARGETS),
             'conservative_gate_difference_fraction':disagreement,
             'target_episodes':len(target),'total_eval_episodes':len(rows),
             'option_parameters':257}
    print('LEARNED_OPTION_SUMMARY '+json.dumps({k:round(v,6) if isinstance(v,float) else v for k,v in summary.items()},sort_keys=True),flush=True)
    gs=frozen_gates_q(s,per,True,True,selector_difference=disagreement)
    print('FROZEN_PROMOTION_GATES '+json.dumps(gs,sort_keys=True),flush=True)
    print('SCIENTIFIC_DISPOSITION='+('LEARNED_SYNTHETIC_OPTION_VALUE_ADMISSION_QUAL_BOUNDED' if all(gs.values())
          else 'LEARNED_SYNTHETIC_OPTION_VALUE_ADMISSION_NONQUAL'),flush=True)
    print('NATIVE_ELPIS=HOLD_NO_AUTHENTIC_R20L_PARENT',flush=True)
    print('OLDER_PROSPECTIVE_BANKS=CONSUMED_UNTOUCHED',flush=True)

if __name__=='__main__':report(run_study())
