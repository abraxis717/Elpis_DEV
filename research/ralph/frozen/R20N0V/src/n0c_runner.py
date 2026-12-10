"""R20N0C frozen prospective study. DO NOT run before the protocol is sealed.

Four matched learned objectives, historical R20N0A comparator, same paired worlds.
The exact VOI appears in OFFLINE dataset creation and post-hoc root audit only.
"""
from __future__ import annotations
import hashlib
import json
import math
import random
import statistics
import torch
from .matched_action_gain import FAMILIES, GainNet, LearnedPolicy, fit, generate_scene, public_pair_policy
from .n0a_runner import weight_digest
from .n0b_runner import HISTORICAL
from .n0c_component_objectives import ARMS,fit_matched,verify_group_parity
from .trace_bridge import EvidenceTrace,execute_ordered
from .rollout_audit import sample_world
from .voi_reference import ExactVOI,PublicState
from .rollout_audit import choose

SEEDS=(11,23,37)
EVAL_SEEDS={11:481911,23:581923,37:681937}
EPISODES_PER_FAMILY=96
ALL_ARMS=(*ARMS,'historical_full')


def check_parity(seed,models):
    assert all(m.count()==2705 for m in models.values())
    observed={k:weight_digest(v) for k,v in models.items()}
    parity={k:observed[k]==HISTORICAL[seed][k] for k in HISTORICAL[seed]}
    return observed,parity


def scenes_worlds(seed:int,count:int=EPISODES_PER_FAMILY,families=FAMILIES):
    if not 2<=count<=128:raise ValueError('evaluation count outside 2..128')
    if not families or any(f not in FAMILIES for f in families):raise ValueError('invalid family')
    for family in families:
        i_family=FAMILIES.index(family)
        for i in range(count):
            scene=generate_scene(seed*1214333+i*9971+i_family*31783,family)
            world=sample_world(scene,random.Random(seed*33187+i*1997+i_family*1019))
            yield family,i,scene,world


def eval_learners(models, seed:int, count:int=EPISODES_PER_FAMILY, families=FAMILIES):
    from .matched_action_gain import root_attribution
    if set(models)!=set(ALL_ARMS):raise ValueError('invalid arm set')
    policies={name:LearnedPolicy(model) for name,model in models.items()}
    out=[]
    for fam,i,scene,world in scenes_worlds(seed,count,families):
        pair,reads=public_pair_policy(scene,world)
        row=dict(seed=seed,family=fam,episode=i,pair=pair,pair_reads=reads,unknown=.3)
        for name,policy in policies.items():
            reward,actions=execute_ordered(scene,world,EvidenceTrace(),policy,selection_mode='joint_mask')
            row[name]=reward
            row[name+'_reads']=sum(a.startswith('READ(') for a in actions)
        root=root_attribution(scene,models)
        for key,value in root.items():
            if not math.isfinite(float(value)):raise AssertionError('nonfinite root audit')
            row[key]=value
        out.append(row)
    return out


def aggregate(rows):
    if not rows:raise ValueError('no episodes')
    results={}
    for fam in FAMILIES:
        sub=[x for x in rows if x['family']==fam]
        if not sub:continue
        d=dict(n=len(sub))
        for key in ('pair','unknown',*ALL_ARMS):
            d[key]=statistics.mean(r[key] for r in sub)
        for arm in ALL_ARMS:
            for metric in ('reads','root_action_regret','premature_exit','overread','wrong_address'):
                d[arm+'_'+metric]=statistics.mean(r[arm+'_'+metric] for r in sub)
            d[arm+'_vs_pair']=d[arm]-d['pair']
            d[arm+'_vs_regression']=d[arm]-d['regression']
            d[arm+'_vs_historical_full']=d[arm]-d['historical_full']
        d['joint_interaction']=(d['joint']-d['regression']
                 -(d['address']-d['regression'])-(d['gate']-d['regression']))
        results[fam]=d
    return results


def promotion_check(summary, per_seed, parity:bool):
    fams=list(FAMILIES)
    diffs=[summary[f]['joint_vs_regression'] for f in fams]
    mean_gain=statistics.mean(diffs)
    pair_gap=statistics.mean(summary[f]['joint_vs_pair'] for f in fams)
    seeds_positive=sum(v>0 for v in per_seed.values())
    gates={
      'historical_parent_parity':parity,
      'mean_gain_ge_0.015':mean_gain>=.015,
      'family_wins_ge_6_of_8':sum(v>1e-10 for v in diffs)>=6,
      'all_3_seeds_positive':seeds_positive==3,
      'worst_family_regression_ge_minus_0.025':min(diffs)>=-.025,
      'pair_gap_ge_minus_0.025':pair_gap>=-.025,
      'weak_reward_ge_0.275':summary['weak']['joint']>=.275,
      'redundant_reward_ge_0.299':summary['redundant']['joint']>=.299,
      'held_n6_gain_ge_0.03':summary['held_n6']['joint_vs_regression']>=.03,
      'held_n6_read_delta_le_0.2':summary['held_n6']['joint_reads']<=summary['held_n6']['regression_reads']+.2,
    }
    return gates


def run_prospective():
    torch.set_num_threads(1)
    print('STUDY=R20N0C_MATCHED_LEARNED_RANK_GATE_OBJECTIVE',flush=True)
    print('CONTROLLER_ORACLE_RUNTIME=NONE_OFFLINE_TEACHER_ONLY',flush=True)
    print('CONTROL=2705_PARAMS_PER_ARM_MATCHED_BATCHES_INITIALIZATION_OPTIMIZER',flush=True)
    print('TRAIN_SEEDS='+str(SEEDS)+' EVAL_SEEDS='+str(tuple(EVAL_SEEDS.values()))+' FAMILIES='+str(len(FAMILIES))+' COUNT='+str(EPISODES_PER_FAMILY),flush=True)
    results=[];exact_matches=[];initial_digests=[]
    for seed in SEEDS:
        print(f'TRAIN_BEGIN seed={seed} policy_orig=R20N0A full horizon; matched=regression/address/gate/joint',flush=True)
        original,rows=fit(seed,scenes=140,trajectories=2,updates=240,report=True)
        observed,checks=check_parity(seed,original)
        exact_matches.append(all(checks.values()))
        print('HISTORICAL_PARENT_WEIGHTS seed='+str(seed)+' matches='+str(checks)+' hashes='+json.dumps(observed,sort_keys=True),flush=True)
        matches,_=verify_group_parity(seed,scenes=4,trajectories=2)
        print(f'GROUPED_PARENT_TRAIN_ROW_PARITY seed={seed} PASS rows={matches}',flush=True)
        matched,meta=fit_matched(seed,scenes=140,trajectories=2,updates=240,groups_per_batch=24,report=True)
        models={**matched,'historical_full':original['full_horizon']}
        trained_hashes={k:weight_digest(m) for k,m in models.items()}
        print('TRAINED_DIGESTS seed='+str(seed)+' '+json.dumps(trained_hashes,sort_keys=True)+' group_meta='+json.dumps(meta,sort_keys=True),flush=True)
        for fam in FAMILIES:
            print(f'EVAL_BEGIN seed={seed} family={fam} evalseed={EVAL_SEEDS[seed]}',flush=True)
            batch=eval_learners(models,EVAL_SEEDS[seed],count=EPISODES_PER_FAMILY,families=(fam,))
            results.extend(batch)
            d=aggregate(batch)[fam]
            print(f'EVAL seed={seed} family={fam} baseline={d["regression"]:.6f} rank={d["address"]:.6f} gate={d["gate"]:.6f} joint={d["joint"]:.6f} hist={d["historical_full"]:.6f} pair={d["pair"]:.6f}',flush=True)
        if trained_hashes!={k:weight_digest(m) for k,m in models.items()}:
            raise AssertionError('evaluation mutated model parameters')
        print('TRAIN_EVAL_COMPLETE seed='+str(seed)+' WEIGHTS_IMMUTABLE=PASS',flush=True)
    return results,all(exact_matches)


def report(rows,parity):
    summary=aggregate(rows)
    for fam,details in summary.items():
        keys=('regression','address','gate','joint','historical_full','pair',
              'joint_vs_regression','joint_vs_pair','joint_vs_historical_full',
              'address_vs_regression','gate_vs_regression','joint_interaction',
              'regression_reads','joint_reads',
              'regression_overread','joint_overread','regression_wrong_address','joint_wrong_address',
              'regression_root_action_regret','joint_root_action_regret')
        print('FAMILY '+fam+' '+json.dumps({k:round(details[k],6) for k in keys},sort_keys=True),flush=True)
    seed_gains={}
    for seed in SEEDS:
        sub=aggregate([r for r in rows if r['seed']==EVAL_SEEDS[seed]])
        means={arm:statistics.mean(sub[f][arm+'_vs_regression'] for f in FAMILIES)
               for arm in ('address','gate','joint')}
        seed_gains[seed]=means['joint']
        print('PER_SEED '+str(seed)+' '+json.dumps(means,sort_keys=True),flush=True)
    mean_by={arm:statistics.mean(summary[f][arm+'_vs_regression'] for f in FAMILIES) for arm in ('address','gate','joint')}
    print('MEAN_GAINS '+json.dumps(mean_by,sort_keys=True),flush=True)
    print('MEAN_JOINT_VS_PAIR='+format(statistics.mean(summary[f]['joint_vs_pair'] for f in FAMILIES),'+.6f'),flush=True)
    print('FAMILY_WINS_JOINT='+str(sum(summary[f]['joint_vs_regression']>1e-10 for f in FAMILIES))+'/8',flush=True)
    print('WORST_FAMILY_JOINT='+format(min(summary[f]['joint_vs_regression'] for f in FAMILIES),'+.6f'),flush=True)
    print('HISTORICAL_PARENT_PARITY='+('3/3' if parity else 'INCOMPLETE'),flush=True)
    gates=promotion_check(summary,seed_gains,parity)
    print('FROZEN_PROMOTION_GATES '+json.dumps(gates,sort_keys=True),flush=True)
    status='LEARNED_SYNTHETIC_UTILITY_QUAL' if all(gates.values()) else 'LEARNED_SYNTHETIC_UTILITY_NONQUAL'
    print('SCIENTIFIC_DISPOSITION='+status,flush=True)
    print('NATIVE_ELPIS_UTILITY=HOLD',flush=True)
    return status


def main():
    rows,parity=run_prospective()
    report(rows,parity)

if __name__=='__main__':main()
