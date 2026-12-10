"""R20N0R exact teacher x support mask factorial; frozen prospective evaluator."""
from __future__ import annotations
import json,math,statistics
import torch
from .n0a_runner import weight_digest
from .n0j_runner import reconstruct_historical,SEEDS
from .n0q_learned_option_admission import TARGETS,FAMILIES_Q
from .n0r_exact_teacher_factorial import (
 EVAL_SEEDS_R,EVAL_COUNT_R,STUDENT_ARMS,EXPECTED_Q_HEAD,
 matched_training_bank,bank_diagnostics,train_factorial,paired_eval_r,
 summarize_r,frozen_gates_r)


def run_study():
    torch.set_num_threads(1)
    print('STUDY=R20N0R_MATCHED_EXACT_VS_MONTE_CARLO_TEACHER_X_PUBLIC_SUPPORT',flush=True)
    print('DESIGN=THREE_SEED_FOUR_HEAD_2X2_IDENTICAL_SCENES_FEATURES_INITIALIZATION_ARCHITECTURE_UPDATES',flush=True)
    trained={};maes=[]
    for seed in SEEDS:
        print('RECONSTRUCT_BEGIN seed=%d'%seed,flush=True)
        models,meta=reconstruct_historical(seed,report=True)
        print('HISTORICAL_N0I_WEIGHT_PARITY seed=%d MATCH '%seed+json.dumps(meta['trained'],sort_keys=True),flush=True)
        parent_hashes={name:weight_digest(m) for name,m in models.items()}
        bank=matched_training_bank(models['n_rank_aux'],seed)
        diag=bank_diagnostics(bank)
        heads,headsmeta=train_factorial(seed,bank)
        head_digests={name:weight_digest(v) for name,v in heads.items()}
        if head_digests['mc_all']!=EXPECTED_Q_HEAD[seed]:
            print('HISTORICAL_R20N0Q_MC_HEAD_MISMATCH seed=%d expected=%s observed=%s'%(
                  seed,EXPECTED_Q_HEAD[seed],head_digests['mc_all']),flush=True)
            raise AssertionError('R20N0Q student hash mismatch: prospective bank unopened')
        if {name:weight_digest(m) for name,m in models.items()}!=parent_hashes:
            raise AssertionError('offline teachers mutated historic model')
        if diag['eligible_scenes']<20 or diag['ineligible_scenes']<20:
            raise AssertionError('insufficient factorial support contrast')
        maes.append(diag['mc_exact_mae_eligible'])
        print('OFFLINE_TEACHER_DIAGNOSTICS seed=%d '%seed+json.dumps(diag,sort_keys=True),flush=True)
        print('TRAINED_HEAD_DIGESTS seed=%d '%seed+json.dumps(head_digests,sort_keys=True),flush=True)
        print('TRAINED_HEAD_META seed=%d '%seed+json.dumps({n:{'rows':m['rows'],'updates':m['updates'],
             'parameters':m['parameters'],'mse':m['mse']} for n,m in headsmeta.items()},sort_keys=True),flush=True)
        print('R20N0Q_HISTORICAL_MC_HEAD seed=%d MATCH %s'%(seed,head_digests['mc_all']),flush=True)
        trained[seed]=(models,heads,parent_hashes,head_digests)
    print('HISTORICAL_ADMISSION=3/3_N0I_AND_R20N0Q_MC_HEADS_VERIFIED_BEFORE_EVAL',flush=True)
    rows=[]
    for seed in SEEDS:
        models,heads,parent_hashes,head_hashes=trained[seed]
        for family in FAMILIES_Q:
            print('EVAL_BEGIN seed=%d family=%s fresh_base=%d'%(seed,family,EVAL_SEEDS_R[seed]),flush=True)
            rows.extend(paired_eval_r(models['n_rank_aux'],heads,seed,family,count=EVAL_COUNT_R))
        if {name:weight_digest(m) for name,m in models.items()}!=parent_hashes:
            raise AssertionError('historical model mutated by inference')
        if {name:weight_digest(h) for name,h in heads.items()}!=head_hashes:
            raise AssertionError('student head mutated by inference')
        print('INFERENCE_WEIGHT_IMMUTABILITY seed=%d PASS'%seed,flush=True)
    return rows,maes


def report(rows,maes):
    summary=summarize_r(rows)
    for fam,z in summary.items():
        print('FAMILY '+fam+' '+json.dumps({k:round(v,6) if isinstance(v,float) else v for k,v in z.items()},sort_keys=True),flush=True)
    per={};per_mc={};factorial={}
    for seed in SEEDS:
        sub=summarize_r([r for r in rows if r['trained_seed']==seed])
        per[seed]=statistics.mean(sub[f]['exact_vs_fixed'] for f in TARGETS)
        per_mc[seed]=statistics.mean(sub[f]['exact_vs_mc'] for f in TARGETS)
        factorial[seed]=statistics.mean(sub[f]['exact_support']-sub[f]['exact_all']-
                            sub[f]['mc_support']+sub[f]['mc_all'] for f in TARGETS)
        print('PER_SEED seed=%d exact_vs_fixed=%+.6f exact_vs_mc=%+.6f interaction=%+.6f'%(
              seed,per[seed],per_mc[seed],factorial[seed]),flush=True)
    avg=statistics.mean(per.values());half=4.302652729696142*statistics.stdev(per.values())/math.sqrt(3)
    print('DESCRIPTIVE_3SEED_T95_CI_EXACT_VS_FIXED=[%+.6f,%+.6f]'%(avg-half,avg+half),flush=True)
    target=[r for r in rows if r['family'] in TARGETS]
    fraction=sum(r['exact_support_admitted']!=r['mc_all_admitted'] for r in target)/len(target)
    diff_fixed=sum(r['exact_support_admitted']!=r['eligible'] for r in target)/len(target)
    means={a:statistics.mean(summary[f][a+'_vs_fixed'] for f in TARGETS) for a in STUDENT_ARMS}
    total_mae=statistics.mean(maes)
    print('FACTORIAL_ATTRIBUTION '+json.dumps({
        'target_episodes':len(target),
        'mean_gain_vs_fixed_by_arm':means,
        'mean_gain_exact_vs_original_mc':statistics.mean(per_mc.values()),
        'mean_interaction':statistics.mean(factorial.values()),
        'exact_support_vs_mc_admission_difference':fraction,
        'exact_support_vs_fixed_admission_difference':diff_fixed,
        'eligible_mc_exact_teacher_mae':total_mae,
    },sort_keys=True),flush=True)
    gs=frozen_gates_r(summary,per,historical=True,mc_parity=True,immutable=True,
                      difference=fraction,teacher_mae=total_mae)
    print('FROZEN_PROMOTION_GATES '+json.dumps(gs,sort_keys=True),flush=True)
    result=('LEARNED_SYNTHETIC_EXACT_TEACHER_SUPPORT_FACTORIAL_UTILITY_QUAL_BOUNDED' if all(gs.values())
            else 'LEARNED_SYNTHETIC_EXACT_TEACHER_SUPPORT_FACTORIAL_UTILITY_NONQUAL')
    print('SCIENTIFIC_DISPOSITION='+result,flush=True)
    print('NATIVE_ELPIS=HOLD_NO_AUTHENTIC_R20L_PARENT',flush=True)
    print('OLDER_PROSPECTIVE_BANKS=CONSUMED_UNTOUCHED',flush=True)

if __name__=='__main__':
    rows,maes=run_study()
    report(rows,maes)
