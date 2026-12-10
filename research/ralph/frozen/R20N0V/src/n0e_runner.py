"""Frozen-donor Q^pi vs Q* target control, fresh sealed prospective bank.

The teacher is an offline analytical expectation. Runtime student policies use
only the public 22-feature representation. The only causal intervention is
which training labels are applied on identical states with identical updates.
"""
from __future__ import annotations
import json
import math
import statistics
import torch
from .matched_action_gain import FAMILIES,LearnedPolicy,public_pair_policy,root_attribution
from .n0c_runner import scenes_worlds
from .n0e_frozen_target_learning import (
    ARMS,HISTORICAL_N0C_REGRESSION,reconstruct_donor,construct_bank,
    fit_targets,bank_meta,
)
from .n0a_runner import weight_digest
from .trace_bridge import EvidenceTrace,execute_ordered

SEEDS=(11,23,37)
EVAL_SEEDS={11:917911,23:927923,37:937937}
COUNT=96
NAMES=('donor',*ARMS)


def eval_arms(models,evalseed:int,*,count:int=COUNT,families=FAMILIES):
    if set(models)!=set(NAMES):raise ValueError('evaluation model-set contract mismatch')
    policies={n:LearnedPolicy(m) for n,m in models.items()}
    rows=[]
    for fam,i,scene,world in scenes_worlds(evalseed,count,families):
        pair,pair_reads=public_pair_policy(scene,world)
        row=dict(seed=evalseed,family=fam,episode=i,pair=pair,pair_reads=pair_reads)
        for name,policy in policies.items():
            reward,actions=execute_ordered(scene,world,EvidenceTrace(),policy,selection_mode='joint_mask')
            row[name]=reward
            row[name+'_reads']=sum(x.startswith('READ(') for x in actions)
        row.update(root_attribution(scene,models))
        if not all(math.isfinite(float(x)) for x in row.values() if isinstance(x,(int,float))):
            raise AssertionError('nonfinite evaluation metric')
        rows.append(row)
    return rows


def aggregate(rows):
    if not rows:raise ValueError('empty evaluation')
    res={}
    for fam in FAMILIES:
        sub=[r for r in rows if r['family']==fam]
        if not sub:continue
        d={'n':len(sub)}
        for n in ('pair',*NAMES):
            d[n]=statistics.mean(r[n] for r in sub)
        for name in NAMES:
            for metric in ('reads','root_action_regret','premature_exit','overread','wrong_address'):
                d[name+'_'+metric]=statistics.mean(r[name+'_'+metric] for r in sub)
            d[name+'_vs_pair']=d[name]-d['pair']
            d[name+'_vs_donor']=d[name]-d['donor']
        d['delta_policy_vs_optimal']=d['donor_policy_target']-d['optimal_target']
        # Independent training-seed clusters are retained in the raw rows.
        res[fam]=d
    return res


def seed_interval(seed_gains):
    """Conservative descriptive t interval based on three independently trained seeds.

    Not a generalization guarantee. Seed n=3; report all values explicitly.
    """
    vals=list(seed_gains.values())
    if len(vals)!=3:raise ValueError('requires three independent seeds')
    mu=statistics.mean(vals)
    half=4.30265273*statistics.stdev(vals)/math.sqrt(3)
    return (mu-half,mu+half)


def promotion_gate(summary,seed_gains,hashes_match):
    deltas=[summary[f]['delta_policy_vs_optimal'] for f in FAMILIES]
    held=summary['held_n6']
    return {
      'historical_parent_hashes_3of3':hashes_match,
      'mean_gain_at_least_0_012':statistics.mean(deltas)>=.012,
      'family_wins_at_least_6of8':sum(v>1e-10 for v in deltas)>=6,
      'all_training_seeds_positive':all(seed_gains[s]>0 for s in SEEDS),
      'worst_family_regression_at_least_minus_0_025':min(deltas)>=-.025,
      'mean_pair_gap_at_least_minus_0_03':statistics.mean(summary[f]['donor_policy_target_vs_pair'] for f in FAMILIES)>=-.03,
      'held_n6_gain_at_least_0_025':held['delta_policy_vs_optimal']>=.025,
      'held_n6_reads_reduction_at_least_0_30':held['optimal_target_reads']-held['donor_policy_target_reads']>=.30,
      'held_n6_wrong_address_not_worse_0_05':held['donor_policy_target_wrong_address']<=held['optimal_target_wrong_address']+.05,
      'expensive_overread_nonincrease':summary['expensive']['donor_policy_target_overread']<=summary['expensive']['optimal_target_overread']+.005,
      'mixed_overread_nonincrease':summary['mixed']['donor_policy_target_overread']<=summary['mixed']['optimal_target_overread']+.005,
      'weak_return_at_least_0_275':summary['weak']['donor_policy_target']>=.275,
      'redundant_return_at_least_0_299':summary['redundant']['donor_policy_target']>=.299,
    }


def run_prospective():
    torch.set_num_threads(1)
    print('STUDY=R20N0E_MATCHED_QSTAR_VS_FROZEN_DONOR_QPI',flush=True)
    print('TRAINING_ORACLE=EXACT_OFFLINE; STUDENT_INFERENCE_ORACLE=NONE',flush=True)
    print(f'TRAIN_SEEDS={SEEDS} EVAL_SEEDS={tuple(EVAL_SEEDS.values())} FAMILY_COUNT={len(FAMILIES)} SCENES_PER_FAMILY={COUNT}',flush=True)
    allrows=[]; hashchecks=[]
    for seed in SEEDS:
        print(f'TRAIN_BEGIN seed={seed} reconstruct_frozen_N0C_regression=240_updates',flush=True)
        donor,meta,digest=reconstruct_donor(seed,check_historical=True,report=True)
        hashchecks.append(digest==HISTORICAL_N0C_REGRESSION[seed])
        print('HISTORICAL_PARENT seed=%d MATCH %s'%(seed,digest),flush=True)
        print('TEACHER_BEGIN seed=%d scene_count=140 trajectories=2'%(seed),flush=True)
        bank=construct_bank(seed,donor,scenes=140,trajectories=2)
        print('TEACHER_META seed='+str(seed)+' '+json.dumps(bank_meta(bank),sort_keys=True),flush=True)
        students=fit_targets(seed,donor,bank,updates=120,groups_per_batch=24,report=True)
        models=dict(donor=donor,**students)
        before={name:weight_digest(model) for name,model in models.items()}
        print('TRAINED_DIGESTS seed='+str(seed)+' '+json.dumps(before,sort_keys=True),flush=True)
        for fam in FAMILIES:
            print('EVAL_BEGIN seed=%d family=%s fresh_seed=%d'%(seed,fam,EVAL_SEEDS[seed]),flush=True)
            batch=eval_arms(models,EVAL_SEEDS[seed],count=COUNT,families=(fam,))
            allrows.extend(batch)
            d=aggregate(batch)[fam]
            print('EVAL seed=%d family=%s qstar=%.6f qpi=%.6f donor=%.6f pair=%.6f reads_qpi=%.3f'%(
                seed,fam,d['optimal_target'],d['donor_policy_target'],d['donor'],d['pair'],d['donor_policy_target_reads']),flush=True)
        if before!={name:weight_digest(model) for name,model in models.items()}:
            raise AssertionError('evaluation mutated weight tensors')
        print('TRAIN_EVAL_COMPLETE seed=%d INFERENCE_WEIGHT_IMMUTABILITY=PASS'%seed,flush=True)
    return allrows,all(hashchecks)


def report(rows,parent_parity):
    summary=aggregate(rows)
    keys=('donor','optimal_target','donor_policy_target','pair','delta_policy_vs_optimal',
          'optimal_target_vs_pair','donor_policy_target_vs_pair',
          'optimal_target_reads','donor_policy_target_reads',
          'optimal_target_overread','donor_policy_target_overread',
          'optimal_target_wrong_address','donor_policy_target_wrong_address',
          'optimal_target_premature_exit','donor_policy_target_premature_exit',
          'optimal_target_root_action_regret','donor_policy_target_root_action_regret')
    for fam,d in summary.items():
        print('FAMILY '+fam+' '+json.dumps({k:round(d[k],6) for k in keys},sort_keys=True),flush=True)
    per_seed={}
    for seed in SEEDS:
        d=aggregate([r for r in rows if r['seed']==EVAL_SEEDS[seed]])
        per_seed[seed]=statistics.mean(d[f]['delta_policy_vs_optimal'] for f in FAMILIES)
        print('PER_SEED seed=%d delta=%+.6f'%(seed,per_seed[seed]),flush=True)
    mean=statistics.mean(summary[f]['delta_policy_vs_optimal'] for f in FAMILIES)
    print('MEAN_GAIN_QPI_VS_QSTAR=%+.6f'%mean,flush=True)
    print('MEAN_QPI_PAIR_GAP=%+.6f'%statistics.mean(summary[f]['donor_policy_target_vs_pair'] for f in FAMILIES),flush=True)
    print('FAMILY_WINS=%d/8'%sum(summary[f]['delta_policy_vs_optimal']>1e-10 for f in FAMILIES),flush=True)
    ci=seed_interval(per_seed)
    print('DESCRIPTIVE_3_SEED_T95_CI=[%+.6f,%+.6f]'%ci,flush=True)
    gates=promotion_gate(summary,per_seed,parent_parity)
    print('FROZEN_PROMOTION_GATES '+json.dumps(gates,sort_keys=True),flush=True)
    status='LEARNED_SYNTHETIC_FROZEN_POLICY_TARGET_UTILITY_QUAL' if all(gates.values()) else 'LEARNED_SYNTHETIC_FROZEN_POLICY_TARGET_UTILITY_NONQUAL'
    print('SCIENTIFIC_DISPOSITION='+status,flush=True)
    print('NATIVE_ELPIS_UTILITY=HOLD',flush=True)
    return status

if __name__=='__main__':
    rows,parity=run_prospective()
    report(rows,parity)
