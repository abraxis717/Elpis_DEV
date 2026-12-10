"""R20N0P: frozen R20N0O public option-admission IID replication.

No new training, no policy edits, no hidden information at inference.
The conditional 95% interval applies to evaluation-world sampling ONLY;
three historical training seeds are separately treated as three model clusters.
"""
from __future__ import annotations
from collections import defaultdict
import math
import statistics
from .n0o_selective_admission import FAMILIES_O, eligible, fresh_worlds, policies
from .matched_action_gain import public_pair_policy
from .trace_bridge import EvidenceTrace, execute_ordered
from .n0g_neutral_dominance import neutral_stats

MODEL_SEEDS=(11,23,37)
REPLICATES=8
EPISODES_PER_REPLICATE=64
CONTROL_EPISODES=96
EVAL_SEEDS={11:11899111,23:11999223,37:12099337}
REPLICATED_FAMILIES=('n6_iid_alias','n8_informative','n9_informative','n10_informative',
                     'n12_informative','n16_informative')
TARGETS=REPLICATED_FAMILIES[1:]
CONTROLS=('n7_informative','n10_expensive','n8_one_neutral','n8_neutral_four',
          'n16_neutral_twelve','weak_negative','redundant_negative')
FAMILIES_P=(*REPLICATED_FAMILIES,*CONTROLS)
ARMS=('learned_guard','info_gate','total_gate','pair')
T95_DF2=4.302652729696142
REPLICATE_STRIDE=104729
CONTROL_OFFSET=830003


def fresh_seed(trained_seed:int,replicate:int|None)->int:
    if trained_seed not in MODEL_SEEDS:raise ValueError('invalid historical training seed')
    if replicate is None:return EVAL_SEEDS[trained_seed]+CONTROL_OFFSET
    if type(replicate) is not int or not 0<=replicate<REPLICATES:raise ValueError('invalid replicate')
    return EVAL_SEEDS[trained_seed]+REPLICATE_STRIDE*replicate


def evaluate_panel(model,trained_seed:int,replicate:int|None,family:str,*,count:int):
    if family not in FAMILIES_P:raise ValueError('invalid family')
    if (family in REPLICATED_FAMILIES)!=(replicate is not None):raise ValueError('panel replicate contract')
    expected=EPISODES_PER_REPLICATE if replicate is not None else CONTROL_EPISODES
    if type(count) is not int or not 2<=count<=expected:raise ValueError('invalid bounded episode count')
    seed=fresh_seed(trained_seed,replicate)
    pol=policies(model)
    rows=[]
    for fam,episode,scene,world in fresh_worlds(seed,count=count,families=(family,)):
        pair,_=public_pair_policy(scene,world)
        row={'trained_seed':trained_seed,'eval_seed':seed,'replicate':replicate,
             'family':fam,'episode':episode,'pair':pair,
             'eligible_info':int(eligible(scene,'info')),
             'eligible_total':int(eligible(scene,'total')),
             'n_sources':len(scene.sources),
             'n_informative':sum(s.role in ('A','B') for s in scene.sources)}
        for key in ARMS[:-1]:
            reward,actions=execute_ordered(scene,world,EvidenceTrace(),pol[key],selection_mode='joint_mask')
            stat=neutral_stats(scene,actions)
            if not math.isfinite(reward) or stat['neutral_reads']!=0 or not 0<=stat['total_reads']<=scene.max_reads:
                raise AssertionError('inference safety/neutral invariant')
            row[key]=reward
            row[key+'_reads']=stat['total_reads']
            row[key+'_root']=actions[0]
        for mode in ('info','total'):
            if not row['eligible_'+mode]:
                key=mode+'_gate'
                if any(row[key+suf]!=row['learned_guard'+suf] for suf in ('','_reads','_root')):
                    raise AssertionError('ineligible gate changed baseline policy')
        row['delta_info']=row['info_gate']-row['learned_guard']
        row['delta_total']=row['total_gate']-row['learned_guard']
        rows.append(row)
    return rows


def aggregate(rows):
    if not rows:raise ValueError('empty evaluation rows')
    out={}
    for fam in FAMILIES_P:
        sub=[r for r in rows if r['family']==fam]
        if not sub:continue
        rec={'n':len(sub), 'n_sources':sub[0]['n_sources'],
             'n_informative':sub[0]['n_informative'],
             'eligible_info':statistics.mean(r['eligible_info'] for r in sub),
             'eligible_total':statistics.mean(r['eligible_total'] for r in sub)}
        for arm in ARMS:
            rec[arm]=statistics.mean(r[arm] for r in sub)
            if arm!='pair':rec[arm+'_reads']=statistics.mean(r[arm+'_reads'] for r in sub)
        rec['gain_info']=rec['info_gate']-rec['learned_guard']
        rec['gain_total']=rec['total_gate']-rec['learned_guard']
        rec['gap_info_vs_pair']=rec['info_gate']-rec['pair']
        out[fam]=rec
    return out


def replication_statistics(rows):
    if not rows:raise ValueError('empty replication')
    target=[r for r in rows if r['family'] in TARGETS]
    if len(target)!=len(MODEL_SEEDS)*REPLICATES*len(TARGETS)*EPISODES_PER_REPLICATE:
        raise ValueError('incomplete independent target replication')
    per_seed={}
    reps={}
    for seed in MODEL_SEEDS:
        means=[]
        for rep in range(REPLICATES):
            sub=[r for r in target if r['trained_seed']==seed and r['replicate']==rep]
            if len(sub)!=len(TARGETS)*EPISODES_PER_REPLICATE:raise ValueError('missing replicate')
            if {f:sum(r['family']==f for r in sub) for f in TARGETS}!={f:EPISODES_PER_REPLICATE for f in TARGETS}:
                raise ValueError('imbalanced replicate')
            means.append(statistics.mean(r['delta_info'] for r in sub))
        reps[seed]=tuple(means)
        per_seed[seed]=statistics.mean(means)
    mean=statistics.mean(per_seed.values())
    conditional_se=math.sqrt(sum(statistics.variance(means)/REPLICATES for means in reps.values()))/len(MODEL_SEEDS)
    seed_se=statistics.stdev(per_seed.values())/math.sqrt(len(MODEL_SEEDS))
    return {
      'mean_gain':mean,'conditional_se':conditional_se,
      'fixed_models_conditional_95ci':(mean-1.96*conditional_se,mean+1.96*conditional_se),
      'seed_level_t95_ci':(mean-T95_DF2*seed_se,mean+T95_DF2*seed_se),
      'trained_seed_means':per_seed,'replicate_means':reps,
      'replicate_positive_count':sum(v>0 for x in reps.values() for v in x),
      'replicate_total_count':len(MODEL_SEEDS)*REPLICATES,
      'target_episodes':len(target)}


def frozen_gates(s:dict,stat:dict,historical_ok:bool,all_zero_neutral:bool):
    if set(s)!=set(FAMILIES_P):raise ValueError('missing families')
    if set(stat['trained_seed_means'])!=set(MODEL_SEEDS):raise ValueError('missing historical seed')
    target=[s[f]['gain_info'] for f in TARGETS]
    return {
     'historical_r20n0i_weights_3of3':bool(historical_ok),
     'source_neutral_exclusion_all_arms':bool(all_zero_neutral),
     'n6_exact_policy_nonintervention':s['n6_iid_alias']['gain_info']==0.0,
     'n7_exact_policy_nonintervention':s['n7_informative']['gain_info']==0.0,
     'weak_abstention':s['weak_negative']['info_gate']>=.299,
     'redundant_abstention':s['redundant_negative']['info_gate']>=.299,
     'mean_target_gain_ge_0_025':stat['mean_gain']>=.025,
     'conditional_95ci_lower_gt_0':stat['fixed_models_conditional_95ci'][0]>0,
     'positive_training_seed_gains_ge_2of3':sum(v>0 for v in stat['trained_seed_means'].values())>=2,
     'worst_trained_seed_gain_ge_minus_0_015':min(stat['trained_seed_means'].values())>=-.015,
     'positive_replicates_ge_15of24':stat['replicate_positive_count']>=15,
     'target_families_wins_ge_4of5':sum(v>0 for v in target)>=4,
     'n8_informative_gain_ge_0':s['n8_informative']['gain_info']>=0,
     'n16_informative_gain_ge_0_10':s['n16_informative']['gain_info']>=.10,
     'n16_informative_pair_gap_ge_minus_0_12':s['n16_informative']['gap_info_vs_pair']>=-.12,
     'n10_expensive_regression_ge_minus_0_020':s['n10_expensive']['gain_info']>=-.020,
     'n8_one_neutral_regression_ge_minus_0_020':s['n8_one_neutral']['gain_info']>=-.020,
     'n16_neutral_exact_nonintervention':s['n16_neutral_twelve']['gain_info']==0.0,
    }
