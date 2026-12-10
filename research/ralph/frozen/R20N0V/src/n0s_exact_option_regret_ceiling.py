"""R20N0S: bounded, OFFLINE-ONLY exact-regret/selection-ceiling audit.

No new control policy is introduced and no learned head is trained.  The offline
branch evaluator is intentionally absent from every runtime policy.  Given a
frozen public scene and a frozen learned base + two-read option, it computes
an exact EXPECTED-return counterfactual and measures the diagnostic ceiling
of perfectly selecting between only those two fixed alternatives.

This is not optimal Q*, an inference oracle, or a native RALPH qualification.
"""
from __future__ import annotations
import math
import statistics
from dataclasses import dataclass
import torch
from .n0q_learned_option_admission import TARGETS,CONTROLS,FAMILIES_Q,CONSERVATIVE_MARGIN,features,scene_q
from .n0r_exact_option_teacher import exact_policy_root_return
from .n0o_selective_admission import eligible,policies

SEEDS_S={11:15119111,23:15219223,37:15319337}
COUNT_S=64
EPS=1e-7
HEADS=('mc_all','mc_support','exact_all','exact_support')
CEILING_MEAN_MATERIAL=.01
CEILING_SEED_MATERIAL=.005

@dataclass(frozen=True)
class OptionCounterfactual:
    expected_base:float
    expected_option:float
    advantage:float
    eligible:bool
    oracle_accept:bool
    visited_nodes:int


def exact_option_counterfactual(scene,base,option)->OptionCounterfactual:
    """Exact offline conditional value; neither value used by runtime choice."""
    b=exact_policy_root_return(scene,base)
    o=exact_policy_root_return(scene,option)
    gain=o.value-b.value
    if not all(math.isfinite(v) for v in (b.value,o.value,gain)):
        raise AssertionError('invalid expected return')
    on=bool(eligible(scene,'info'))
    return OptionCounterfactual(b.value,o.value,gain,on,bool(on and gain>0.),
                                b.visited_nodes+o.visited_nodes)


def fresh_public_scenes(seed:int,family:str,*,count:int=COUNT_S):
    """Independent predeclared scene stream, disjoint from every earlier bank.

    Unlike rollout evaluation, no hidden world or observed sign is sampled:
    exact public branch integration supplies the frozen policy expectation.
    """
    if seed not in SEEDS_S or family not in FAMILIES_Q:raise ValueError('unauthorized family/seed')
    if type(count) is not int or not 2<=count<=COUNT_S:raise ValueError('scene budget')
    fidx=FAMILIES_Q.index(family);base=SEEDS_S[seed]
    for j in range(count):
        x=base*15485867+fidx*32452843+j*49979687+44123
        yield j,scene_q(x,family)


def choice_row(scene,base,option,heads:dict)->dict:
    """Head predictions read only public features, without invoking a teacher."""
    if set(heads)!=set(HEADS):raise ValueError('missing heads')
    cf=exact_option_counterfactual(scene,base,option)
    x=features(scene,base)
    if x.numel()!=14 or not bool(torch.isfinite(x).all()):raise AssertionError('bad public features')
    fixed=int(cf.eligible)
    opt=int(cf.oracle_accept)
    row={
        'n_total':len(scene.sources),
        'n_informative':sum(s.role in ('A','B') for s in scene.sources),
        'eligible':fixed,
        'q_base':cf.expected_base,
        'q_option':cf.expected_option,
        'advantage':cf.advantage,
        'oracle_accept':opt,
        'fixed_accept':fixed,
        'exact_nodes':cf.visited_nodes,
        'fixed_gain':fixed*cf.advantage,
        'oracle_gain':opt*cf.advantage,
        'oracle_ceiling_vs_fixed':(opt-fixed)*cf.advantage,
    }
    if row['oracle_ceiling_vs_fixed'] < -1e-8:
        raise AssertionError('oracle expected regret must be nonnegative')
    with torch.no_grad():
        for name in HEADS:
            head=heads[name]
            score=float(head(x).item())
            if not math.isfinite(score):raise AssertionError('nonfinite learned score')
            admit=int(cf.eligible and score>CONSERVATIVE_MARGIN)
            row[name+'_score']=score
            row[name+'_accept']=admit
            row[name+'_expected_vs_fixed']=(admit-fixed)*cf.advantage
            row[name+'_regret_to_oracle']=(opt-admit)*cf.advantage
            row[name+'_false_reject_cost']=cf.advantage if fixed and not admit and cf.advantage>EPS else 0.
            row[name+'_avoided_negative_cost']=-cf.advantage if fixed and not admit and cf.advantage< -EPS else 0.
            if row[name+'_regret_to_oracle'] < -1e-8:
                raise AssertionError('negative expected option oracle regret')
    if not cf.eligible:
        assert not row['oracle_accept'] and not any(row[n+'_accept'] for n in HEADS)
    return row


def paired_offline_panel(model,heads:dict,seed:int,family:str,*,count:int=COUNT_S)->list[dict]:
    if set(heads)!=set(HEADS):raise ValueError('head set')
    p=policies(model);base=p['learned_guard'];option=p['always_option']
    out=[]
    for j,scene in fresh_public_scenes(seed,family,count=count):
        row=choice_row(scene,base,option,heads)
        row.update(trained_seed=seed,family=family,scene_index=j)
        out.append(row)
    return out


def _mean(rows,key):return statistics.mean(float(r[key]) for r in rows)


def summarize_panel(rows:list[dict],*,require_full:bool=True)->dict:
    if not rows:raise ValueError('empty audit')
    out={}
    for family in FAMILIES_Q:
        subset=[r for r in rows if r['family']==family]
        if not subset:
            if require_full:raise ValueError('missing family '+family)
            continue
        z={'n':len(subset),'eligible':_mean(subset,'eligible'),
           'oracle_accept':_mean(subset,'oracle_accept'),
           'advantage_mean':_mean(subset,'advantage'),
           'fixed_gain':_mean(subset,'fixed_gain'),
           'oracle_gain':_mean(subset,'oracle_gain'),
           'oracle_ceiling_vs_fixed':_mean(subset,'oracle_ceiling_vs_fixed'),
           'expected_negative_fraction':sum(r['eligible'] and r['advantage']< -EPS for r in subset)/len(subset),
           'exact_nodes':sum(r['exact_nodes'] for r in subset)}
        for name in HEADS:
            z[name+'_accept']=_mean(subset,name+'_accept')
            z[name+'_expected_vs_fixed']=_mean(subset,name+'_expected_vs_fixed')
            z[name+'_regret_to_oracle']=_mean(subset,name+'_regret_to_oracle')
            z[name+'_false_reject_cost']=_mean(subset,name+'_false_reject_cost')
            z[name+'_avoided_negative_cost']=_mean(subset,name+'_avoided_negative_cost')
            z[name+'_mae']=statistics.mean(abs(r[name+'_score']-r['advantage']) for r in subset if r['eligible']) if any(r['eligible'] for r in subset) else 0.
        out[family]=z
    return out


def per_seed_ceiling(rows:list[dict])->dict[int,dict]:
    result={}
    if set(r['trained_seed'] for r in rows)!=set(SEEDS_S):
        raise ValueError('incomplete seed set')
    for seed in SEEDS_S:
        sub=[r for r in rows if r['trained_seed']==seed and r['family'] in TARGETS]
        if not sub:raise ValueError('missing seed')
        z={'target_count':len(sub),'oracle_ceiling_vs_fixed':_mean(sub,'oracle_ceiling_vs_fixed'),
           'fixed_gain':_mean(sub,'fixed_gain'),'oracle_gain':_mean(sub,'oracle_gain')}
        for name in HEADS:
            z[name+'_expected_vs_fixed']=_mean(sub,name+'_expected_vs_fixed')
            z[name+'_regret_to_oracle']=_mean(sub,name+'_regret_to_oracle')
        result[seed]=z
    return result


def frozen_checks(rows,seed_summary:dict,*,historical:bool,head_parity:bool,immutable:bool)->dict:
    if set(seed_summary)!=set(SEEDS_S):raise ValueError('incomplete seed summary')
    s=summarize_panel(rows)
    targets=[r for r in rows if r['family'] in TARGETS]
    controls=[r for r in rows if r['family'] in CONTROLS]
    all_positive_oracle=all(r['oracle_ceiling_vs_fixed']>=-1e-8 for r in rows)
    all_positive_regret=all(r[n+'_regret_to_oracle']>=-1e-8 for r in rows for n in HEADS)
    nonintervention=all(r['oracle_accept']==0 and all(r[n+'_accept']==0 for n in HEADS)
                        for r in controls if not r['eligible'])
    means=[seed_summary[seed]['oracle_ceiling_vs_fixed'] for seed in SEEDS_S]
    return {
      'historical_models_3of3_verified':bool(historical),
      'all_four_r20n0r_head_hashes_3of3_verified':bool(head_parity),
      'all_inference_weights_immutable':bool(immutable),
      'complete_target_count':len(targets)==len(SEEDS_S)*len(TARGETS)*COUNT_S,
      'complete_control_count':len(controls)==len(SEEDS_S)*len(CONTROLS)*COUNT_S,
      'offline_oracle_ceiling_nonnegative_every_scene':all_positive_oracle,
      'offline_oracle_head_regrets_nonnegative':all_positive_regret,
      'hard_support_nonintervention':nonintervention,
      'expected_accounting_identity':all(abs(r['oracle_gain']-r['fixed_gain']-r['oracle_ceiling_vs_fixed'])<1e-7 and all(
           abs(r['oracle_gain']-r['fixed_gain']-r[n+'_expected_vs_fixed']-r[n+'_regret_to_oracle'])<1e-7 for n in HEADS)
           for r in rows),
      'diagnostic_ceiling_material_ge_0_010':statistics.mean(means)>=CEILING_MEAN_MATERIAL,
      'diagnostic_ceiling_material_2of3_seeds':sum(x>=CEILING_SEED_MATERIAL for x in means)>=2,
    }
