"""R20N0D frozen-donor data-aggregation study; new prospective seeds only.

Two students begin with the exact same reconstructed R20N0C regression weights.
The same scene/world/depth groups and Q* teacher are used for both arms.
The sole intervention is the distribution of observed, chronological actions
used to construct the post-root states: random feasible vs frozen donor.
"""
from __future__ import annotations
import json
import math
import statistics
import random
import time
import torch
from .matched_action_gain import FAMILIES,LearnedPolicy,public_pair_policy,root_attribution
from .n0c_runner import scenes_worlds
from .n0d_occupancy_learning import (
    ARMS,HISTORICAL_N0C_REGRESSION,reconstruct_donor,
    paired_examples,fit_occupancy,bank_meta,
)
from .n0a_runner import weight_digest
from .trace_bridge import EvidenceTrace,execute_ordered

SEEDS=(11,23,37)
EVAL_SEEDS={11:811911,23:821923,37:831937}
EPISODES_PER_FAMILY=96
NAMES=('donor',*ARMS)

def eval_arms(models, eval_seed:int, *, count:int=EPISODES_PER_FAMILY, families=FAMILIES):
    if set(models)!=set(NAMES):raise ValueError('evaluation arm contract mismatch')
    policies={name:LearnedPolicy(m) for name,m in models.items()}
    rows=[]
    for fam,i,scene,world in scenes_worlds(eval_seed,count,families):
        pair,pair_reads=public_pair_policy(scene,world)
        row=dict(seed=eval_seed,episode=i,family=fam,pair=pair,pair_reads=pair_reads,unknown=.3)
        for name,pol in policies.items():
            ret,actions=execute_ordered(scene,world,EvidenceTrace(),pol,selection_mode='joint_mask')
            row[name]=ret
            row[name+'_reads']=sum(a.startswith('READ(') for a in actions)
        roots=root_attribution(scene,models)
        row.update(roots)
        rows.append(row)
    return rows


def aggregate(rows):
    if not rows:raise ValueError('empty evaluation result')
    result={}
    for fam in FAMILIES:
        subset=[r for r in rows if r['family']==fam]
        if not subset:continue
        d={'n':len(subset)}
        for k in ('pair','unknown',*NAMES):
            d[k]=statistics.mean(r[k] for r in subset)
        for arm in NAMES:
            for met in ('reads','root_action_regret','premature_exit','overread','wrong_address'):
                d[arm+'_'+met]=statistics.mean(r[arm+'_'+met] for r in subset)
            d[arm+'_vs_pair']=d[arm]-d['pair']
            d[arm+'_vs_donor']=d[arm]-d['donor']
        d['delta_occupancy_vs_random']=d['frozen_occupancy']-d['depth_random']
        d['delta_occupancy_vs_donor']=d['frozen_occupancy']-d['donor']
        result[fam]=d
    return result


def promotion_gate(summary,per_seed,parents_match:bool):
    gains=[summary[f]['delta_occupancy_vs_random'] for f in FAMILIES]
    mean_gain=statistics.mean(gains)
    pair_gap=statistics.mean(summary[f]['frozen_occupancy_vs_pair'] for f in FAMILIES)
    held=summary['held_n6']
    return {
      'parent_hashes_3_of_3':parents_match,
      'mean_gain_at_least_0_012':mean_gain>=.012,
      'family_wins_at_least_6_of_8':sum(v>1e-10 for v in gains)>=6,
      'positive_gain_all_three_seeds':all(per_seed.get(s,0)>0 for s in SEEDS),
      'worst_family_delta_at_least_minus_0_025':min(gains)>=-.025,
      'mean_pair_gap_at_least_minus_0_03':pair_gap>=-.03,
      'held_n6_gain_at_least_0_03':held['delta_occupancy_vs_random']>=.03,
      'held_n6_wrong_address_reduction_at_least_0_10':(
         held['depth_random_wrong_address']-held['frozen_occupancy_wrong_address'])>=.10,
      'held_n6_read_reduction_at_least_0_30':(
         held['depth_random_reads']-held['frozen_occupancy_reads'])>=.30,
      'weak_reward_at_least_0_275':summary['weak']['frozen_occupancy']>=.275,
      'redundant_reward_at_least_0_299':summary['redundant']['frozen_occupancy']>=.299,
    }


def run_prospective():
    torch.set_num_threads(1)
    print('STUDY=R20N0D_DEPTH_MATCHED_FROZEN_DONOR_OCCUPANCY',flush=True)
    print('TRAINING_ONLY_ORACLE=EXACT_QSTAR; INFERENCE_ORACLE=NONE; NO_PRIVATE_SIGNS_IN_POLICY',flush=True)
    print(f'TRAIN_SEEDS={SEEDS} EVAL_SEEDS={tuple(EVAL_SEEDS.values())} FAMILIES={FAMILIES} EPISODES_PER_FAMILY={EPISODES_PER_FAMILY}',flush=True)
    all_rows=[]
    hashes_match=[]
    for seed in SEEDS:
        print(f'TRAIN_BEGIN seed={seed} reconstruct_n0c_regression=240_updates',flush=True)
        donor,meta,digest=reconstruct_donor(seed,check_historical=True,report=True)
        hashes_match.append(digest==HISTORICAL_N0C_REGRESSION[seed])
        print('HISTORICAL_PARENT seed=%d MATCH %s'%(seed,digest),flush=True)
        print(f'TRAIN_DATA_BEGIN seed={seed} pair_collection=140_scenes_x_2_worlds',flush=True)
        bank=paired_examples(seed,donor,scenes=140,trajectories=2)
        print('TRAINING_OCCUPANCY '+str(seed)+' '+json.dumps(bank_meta(bank),sort_keys=True),flush=True)
        students=fit_occupancy(seed,donor,bank,updates=120,groups_per_batch=24,report=True)
        models=dict(donor=donor,**students)
        before={name:weight_digest(model) for name,model in models.items()}
        print('TRAINED_DIGESTS seed='+str(seed)+' '+json.dumps(before,sort_keys=True),flush=True)
        for fam in FAMILIES:
            print(f'EVAL_BEGIN seed={seed} family={fam} new_eval_seed={EVAL_SEEDS[seed]}',flush=True)
            batch=eval_arms(models,EVAL_SEEDS[seed],count=EPISODES_PER_FAMILY,families=(fam,))
            all_rows.extend(batch)
            d=aggregate(batch)[fam]
            print('EVAL seed=%d family=%s donor=%.6f random=%.6f occupancy=%.6f pair=%.6f reads_occ=%.3f'%(seed,fam,d['donor'],d['depth_random'],d['frozen_occupancy'],d['pair'],d['frozen_occupancy_reads']),flush=True)
        after={name:weight_digest(model) for name,model in models.items()}
        if before!=after:raise AssertionError('evaluation altered trained model weights')
        print('TRAIN_EVAL_COMPLETE seed='+str(seed)+' INFERENCE_WEIGHTS_IMMUTABLE=PASS',flush=True)
    return all_rows,all(hashes_match)


def report(rows,parity):
    summary=aggregate(rows)
    keys=('donor','depth_random','frozen_occupancy','pair','delta_occupancy_vs_random',
          'delta_occupancy_vs_donor','depth_random_reads','frozen_occupancy_reads',
          'depth_random_wrong_address','frozen_occupancy_wrong_address',
          'depth_random_overread','frozen_occupancy_overread',
          'depth_random_root_action_regret','frozen_occupancy_root_action_regret',
          'frozen_occupancy_vs_pair')
    for fam,d in summary.items():
        print('FAMILY '+fam+' '+json.dumps({k:round(d[k],6) for k in keys},sort_keys=True),flush=True)
    per_seed={}
    for seed in SEEDS:
        d=aggregate([r for r in rows if r['seed']==EVAL_SEEDS[seed]])
        val=statistics.mean(d[f]['delta_occupancy_vs_random'] for f in FAMILIES)
        per_seed[seed]=val
        print('PER_SEED seed='+str(seed)+' gain='+format(val,'+.6f'),flush=True)
    mean=statistics.mean(summary[f]['delta_occupancy_vs_random'] for f in FAMILIES)
    mean_pair=statistics.mean(summary[f]['frozen_occupancy_vs_pair'] for f in FAMILIES)
    wins=sum(summary[f]['delta_occupancy_vs_random']>1e-10 for f in FAMILIES)
    gates=promotion_gate(summary,per_seed,parity)
    print('MEAN_GAIN_OCCUPANCY_VS_DEPTH_RANDOM='+format(mean,'+.6f'),flush=True)
    print('MEAN_OCCUPANCY_GAP_VS_PAIR='+format(mean_pair,'+.6f'),flush=True)
    print('FAMILY_WINS='+str(wins)+'/8',flush=True)
    print('FROZEN_PROMOTION_GATES '+json.dumps(gates,sort_keys=True),flush=True)
    disposition='LEARNED_SYNTHETIC_OCCUPANCY_UTILITY_QUAL' if all(gates.values()) else 'LEARNED_SYNTHETIC_OCCUPANCY_UTILITY_NONQUAL'
    print('SCIENTIFIC_DISPOSITION='+disposition,flush=True)
    print('NATIVE_ELPIS_UTILITY=HOLD',flush=True)
    return disposition

if __name__=='__main__':
    rows,parity=run_prospective()
    report(rows,parity)
