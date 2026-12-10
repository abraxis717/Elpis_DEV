"""R20N0N: IID alias replication of a nonqualifying two-read option.

Scientific purpose: the legacy 'n6_no_neutral_control' and 'n6_informative'
scene constructors are exactly equivalent for the same seed. Their R20N0M
outcomes were sampled with different RNG streams. A 'control' identity cannot
be inferred from its family name; random sampling variance must be resolved.

No oracle, trained weight mutation, network, filesystem writes, or family-label
behavioral branches in policy inference. All policies are immutable R20N0M
implementations; only fresh scene/world sampling and measurement are new.
"""
from __future__ import annotations
import math,random,statistics
from dataclasses import dataclass
from .n0j_cardinality_transfer import scene_for as j_scene_for
from .n0k_informative_address import scene_for as k_scene_for
from .n0m_two_read_option import arms as old_arms, public_pair_policy
from .matched_action_gain import generate_scene
from .rollout_audit import sample_world
from .trace_bridge import EvidenceTrace, execute_ordered
from .n0g_neutral_dominance import neutral_stats

REPLICATES=8
EPISODES_PER_REPLICATE=96
IID_FAMILIES=tuple(f'iid_n6_rep_{i:02d}' for i in range(REPLICATES))
REFERENCE_FAMILIES=('n12_informative','n16_informative')
NEGATIVE_FAMILIES=('weak_negative','redundant_negative')
FAMILIES_N=(*IID_FAMILIES,*REFERENCE_FAMILIES,*NEGATIVE_FAMILIES)
ARMS_N=('learned_guard','pair_start_completion','pair_start_completion_exit','pair')


def same_distribution_scene(seed:int):
    """Assert public scene identity; no training or unobserved evidence."""
    a=j_scene_for(seed,'n6_no_neutral_control')
    b=k_scene_for(seed,'n6_informative')
    if a!=b:raise AssertionError('frozen family alias identity failed')
    if len(a.sources)!=6 or sum(s.role=='A' for s in a.sources)!=3 or sum(s.role=='B' for s in a.sources)!=3:
        raise AssertionError('frozen six-source population changed')
    if any(s.role=='N' or s.cost!=.045 or not .55<=s.reliability<=.99 for s in a.sources):
        raise AssertionError('frozen six-source reliability/cost changed')
    return a


def alias_proof(samples=257):
    if not 1<=samples<=10000:raise ValueError('bounded alias probe required')
    for k in range(samples):
        seed=(k+1)*25013+113
        same_distribution_scene(seed)
    return {'source_scenes_equal':samples,'public_distribution_contract':'A3_B3_UNIFORM_0_55_TO_0_99_COST_0_045','max_reads':4}


def fresh_worlds_n(seed:int,*,count=EPISODES_PER_REPLICATE,families=FAMILIES_N):
    if not isinstance(seed,int) or seed<0 or not 2<=count<=128 or not families or len(set(families))!=len(families):
        raise ValueError('invalid count/seed/family sequence')
    for fam in families:
        if fam not in FAMILIES_N:raise ValueError('unknown frozen family')
        fi=FAMILIES_N.index(fam)
        for ep in range(count):
            sc_seed=seed*15485863+fi*32452843+ep*49979687+2197
            world_seed=seed*1000003+fi*1000033+ep*1000211+7823
            if fam in IID_FAMILIES:scene=same_distribution_scene(sc_seed)
            elif fam in REFERENCE_FAMILIES:scene=k_scene_for(sc_seed,fam)
            else:scene=generate_scene(sc_seed,'weak' if fam=='weak_negative' else 'redundant')
            world=sample_world(scene,random.Random(world_seed))
            yield fam,ep,scene,world


def paired_eval(model,seed:int,*,count=EPISODES_PER_REPLICATE,families=FAMILIES_N):
    policies=old_arms(model)
    rows=[]
    for fam,ep,scene,world in fresh_worlds_n(seed,count=count,families=families):
        pair,_=public_pair_policy(scene,world)
        row={'family':fam,'episode':ep,'seed':seed,'pair':pair}
        for name in ARMS_N[:-1]:
            reward,actions=execute_ordered(scene,world,EvidenceTrace(),policies[name],selection_mode='joint_mask')
            stats=neutral_stats(scene,actions)
            if stats['neutral_reads']!=0 or not math.isfinite(reward):
                raise AssertionError('runtime guard/nonfinite reward')
            row[name]=reward
            row[name+'_reads']=stats['total_reads']
            row[name+'_neutral_reads']=stats['neutral_reads']
            seen=set();completed=False
            for action in actions:
                if action.startswith('READ('):seen.add(scene.sources[int(action[5:-1])].role)
                if {'A','B'}<=seen:completed=True
            row[name+'_completed']=int(completed)
            row[name+'_root']=actions[0]
        row['root_forced']=int(row['learned_guard_root'].startswith('EXIT(') and row['pair_start_completion_root'].startswith('READ('))
        row['delta_option']=row['pair_start_completion']-row['learned_guard']
        row['delta_terminal']=row['pair_start_completion_exit']-row['learned_guard']
        rows.append(row)
    return rows


def summary(rows):
    if not rows:raise ValueError('empty eval')
    fams={}
    for fam in FAMILIES_N:
        sel=[r for r in rows if r['family']==fam]
        if not sel:continue
        s={'n':len(sel)}
        for arm in ARMS_N:
            s[arm]=statistics.mean(r[arm] for r in sel)
            if arm!='pair':
                s[arm+'_reads']=statistics.mean(r[arm+'_reads'] for r in sel)
                s[arm+'_completed']=statistics.mean(r[arm+'_completed'] for r in sel)
        s['delta_option']=s['pair_start_completion']-s['learned_guard']
        s['delta_terminal']=s['pair_start_completion_exit']-s['learned_guard']
        s['option_pair_gap']=s['pair_start_completion']-s['pair']
        s['terminal_pair_gap']=s['pair_start_completion_exit']-s['pair']
        s['root_forced_rate']=statistics.mean(r['root_forced'] for r in sel)
        fams[fam]=s
    return fams


def n6_replication(rows,seed_by_evaluation:dict[int,int]):
    """Two distinct uncertainty summaries, never present the bootstrap as seed CI."""
    vals=[r for r in rows if r['family'] in IID_FAMILIES]
    if not vals:raise ValueError('missing replication rows')
    byseed={}
    for original,eval_seed in seed_by_evaluation.items():
        sub=[r for r in vals if r['seed']==eval_seed]
        if len(sub)!=REPLICATES*EPISODES_PER_REPLICATE:raise AssertionError('seed coverage error')
        byseed[original]={
           'gain':statistics.mean(r['delta_option'] for r in sub),
           'terminal_gain':statistics.mean(r['delta_terminal'] for r in sub),
           'baseline':statistics.mean(r['learned_guard'] for r in sub),
           'option':statistics.mean(r['pair_start_completion'] for r in sub),
           'pair':statistics.mean(r['pair'] for r in sub),
           'reads_option':statistics.mean(r['pair_start_completion_reads'] for r in sub),
           'completed_option':statistics.mean(r['pair_start_completion_completed'] for r in sub),
        }
    gains=[byseed[seed]['gain'] for seed in sorted(byseed)]
    mean=statistics.mean(gains)
    t95=4.30265273*statistics.stdev(gains)/math.sqrt(len(gains)) if len(gains)==3 else float('nan')
    # Conditional uncertainty: treat three historical trained models as FIXED.
    # Within each model resample independent evaluation scenes; their variance
    # is divided by n and then averaged across the three frozen models.
    conditional_se=math.sqrt(sum(statistics.variance([r['delta_option'] for r in vals if r['seed']==s]) /
                                 (REPLICATES*EPISODES_PER_REPLICATE)
                                for s in seed_by_evaluation.values()))/len(seed_by_evaluation)
    return {
      'iid_n6_total_scenes':len(vals),
      'mean_option_gain':mean,
      'mean_terminal_gain':statistics.mean(byseed[s]['terminal_gain'] for s in byseed),
      'seed_level_t95_ci':(mean-t95,mean+t95),
      'fixed_models_conditional_95ci':(mean-1.96*conditional_se,mean+1.96*conditional_se),
      'seed_summaries':byseed,
    }


def gates(fams:dict,repl:dict,parity:bool,alias_ok:bool):
    iid=[fams[f] for f in IID_FAMILIES]
    n16=fams['n16_informative'];n12=fams['n12_informative']
    return {
       'historical_n0i_model_hashes_3of3':bool(parity),
       'identical_public_generators_on_same_seed':bool(alias_ok),
       'six_source_replication_coverage':len(iid)==REPLICATES and all(s['n']==3*EPISODES_PER_REPLICATE for s in iid),
       'all_arms_zero_neutral_reads':True, # enforced in paired_eval
       'weak_abstention_preserved':fams['weak_negative']['pair_start_completion']>=.299,
       'redundant_abstention_preserved':fams['redundant_negative']['pair_start_completion']>=.299,
       'iid_n6_mean_option_gain_ge_0_015':repl['mean_option_gain']>=.015,
       'iid_n6_gain_positive_all_3_seeds':all(s['gain']>0 for s in repl['seed_summaries'].values()),
       'iid_n6_conditional_ci_lower_positive':repl['fixed_models_conditional_95ci'][0]>0,
       'iid_n6_worst_replicate_ge_minus_0_025':min(s['delta_option'] for s in iid)>=-.025,
       'n12_option_gain_nonnegative':n12['delta_option']>=0,
       'n16_option_gain_ge_0_10':n16['delta_option']>=.10,
       'n16_option_pair_gap_ge_minus_0_10':n16['option_pair_gap']>=-.10,
    }
