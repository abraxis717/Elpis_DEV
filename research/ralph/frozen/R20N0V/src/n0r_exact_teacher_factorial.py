"""R20N0R: matched 2x2 offline teacher/eligibility-factorial experiment.

This module may train small option heads with an exact offline *frozen-policy*
value evaluator. This is NOT Bayes-optimal Q*, NOT native RALPH, and its
teacher is NEVER called by the runtime/scoring policy.
"""
from __future__ import annotations
from dataclasses import dataclass
import math,random,statistics
import torch
from .voi_reference import PublicScene
from .trace_bridge import EvidenceTrace,execute_ordered
from .n0g_neutral_dominance import neutral_stats
from .n0o_selective_admission import policies,eligible
from .n0q_learned_option_admission import (
 OptionValueNet,LearnedOptionGate,CONSERVATIVE_MARGIN,
 TRAIN_FAMILIES,TRAIN_SCENES_PER_FAMILY,TRAIN_WORLDS_PER_SCENE,
 TRAIN_SEED_OFFSET,TRAIN_UPDATES,TRAIN_BATCH,
 TARGETS,CONTROLS,FAMILIES_Q,F,
 features,scene_q,offline_training_bank,train_selector,
)
from .n0r_exact_option_teacher import exact_policy_root_return

# All labels remain restricted to the original R20N0Q training scenes.
# Fresh R20N0R evaluation seeds are entirely separate from every old bank.
EVAL_SEEDS_R={11:14119111,23:14219223,37:14319337}
EVAL_COUNT_R=96
ARMS_R=('learned_guard','info_gate','mc_all','mc_support','exact_all','exact_support','pair')
STUDENT_ARMS=('mc_all','mc_support','exact_all','exact_support')
EXPECTED_Q_HEAD={
 11:'cd3f4e6ab885f469d0122f5fcc7aaebb060caecaab471eeb062bbe9b9b31d1cc',
 23:'909b340b5e0b27fbb0e27ac2af9d8dc6d1a6f87108888cf00750662139f86aa3',
 37:'82bac890d07dc5eef020c3ad029f16bf18a189c78c13f6f25a247b1fa691b11f',
}

@dataclass(frozen=True)
class MatchedBank:
 x:torch.Tensor
 mc:torch.Tensor
 exact:torch.Tensor
 eligible:torch.Tensor
 families:tuple[str,...]
 nodes:int


def matched_training_bank(model:object,trained_seed:int,*,scenes_per_family:int=TRAIN_SCENES_PER_FAMILY,
                          worlds_per_scene:int=TRAIN_WORLDS_PER_SCENE)->MatchedBank:
    """Exact and MC labels for IDENTICAL public scenes, features and base policy.

    MC oracle is exactly the frozen R20N0Q training-bank implementation. The
    exact arm integrates public sign branches of the same base/option policies.
    Filtering is applied only after the complete bank has been constructed.
    """
    if trained_seed not in EVAL_SEEDS_R:
        raise ValueError('unknown historical trained seed')
    if type(scenes_per_family) is not int or not 2<=scenes_per_family<=TRAIN_SCENES_PER_FAMILY:
        raise ValueError('scene budget')
    if type(worlds_per_scene) is not int or not 2<=worlds_per_scene<=TRAIN_WORLDS_PER_SCENE:
        raise ValueError('world budget')
    x,mc,metadata=offline_training_bank(model,trained_seed,scenes_per_family=scenes_per_family,
                                        worlds_per_scene=worlds_per_scene)
    p=policies(model)
    base=p['learned_guard'];option=p['always_option']
    exact=[];mask=[];names=[];nodes=0
    for fi,fam in enumerate(TRAIN_FAMILIES):
        for j in range(scenes_per_family):
            scene_seed=TRAIN_SEED_OFFSET+trained_seed*198491317+fi*32452843+j*15485867
            scene=scene_q(scene_seed,fam)
            ix=len(exact)
            if not torch.equal(x[ix],features(scene,base)):
                raise AssertionError('MC/exact public input drift')
            active=int(eligible(scene,'info'))
            if metadata[ix]!=(fam,active,len(scene.sources)):
                raise AssertionError('MC/exact source/eligibility drift')
            b=exact_policy_root_return(scene,base)
            o=exact_policy_root_return(scene,option)
            exact.append(o.value-b.value)
            nodes+=b.visited_nodes+o.visited_nodes
            mask.append(active);names.append(fam)
    yi=torch.tensor(exact,dtype=torch.float32)
    elig=torch.tensor(mask,dtype=torch.bool)
    if not torch.isfinite(yi).all() or not torch.isfinite(mc).all():
        raise AssertionError('invalid offline teacher target')
    if len(names)!=x.shape[0] or x.shape[0] > TRAIN_SCENES_PER_FAMILY*len(TRAIN_FAMILIES):
        raise AssertionError('unbounded offline scene count')
    return MatchedBank(x,mc,yi,elig,tuple(names),nodes)


def bank_diagnostics(bank:MatchedBank)->dict:
    if not bool(bank.eligible.any()):raise AssertionError('zero supported training groups')
    error=bank.mc-bank.exact
    supported=bank.eligible
    y=bank.exact[supported];z=bank.mc[supported]
    # Treat values within numerical expectation tolerance as zero.
    # This avoids false sign flips from branch-summation roundoff at 1e-16.
    label_sign=lambda t:torch.where(t>1e-7,torch.ones_like(t),torch.where(t< -1e-7,-torch.ones_like(t),torch.zeros_like(t)))
    return {
      'scenes':len(bank.mc),'eligible_scenes':int(supported.sum()),
      'ineligible_scenes':int((~supported).sum()),
      'exact_nodes':bank.nodes,
      'mc_exact_mae_all':float(error.abs().mean()),
      'mc_exact_mae_eligible':float(error[supported].abs().mean()),
      'mc_exact_rmse_eligible':float((error[supported].square().mean()).sqrt()),
      'mc_exact_sign_disagreement_eligible':float((label_sign(z)!=label_sign(y)).float().mean()),
      'exact_positive_fraction_eligible':float((y>1e-7).float().mean()),
      'mc_positive_fraction_eligible':float((z>1e-7).float().mean()),
      'exact_adv_mean_eligible':float(y.mean()),
      'mc_adv_mean_eligible':float(z.mean()),
    }


def train_factorial(trained_seed:int,bank:MatchedBank,*,updates:int=TRAIN_UPDATES,
                    batch:int=TRAIN_BATCH):
    if len(bank.mc)!=len(bank.exact) or len(bank.mc)!=len(bank.eligible):
        raise ValueError('misaligned targets')
    if int(bank.eligible.sum())<2:
        raise ValueError('insufficient support')
    groups={
      'mc_all':(bank.x,bank.mc),
      'mc_support':(bank.x[bank.eligible],bank.mc[bank.eligible]),
      'exact_all':(bank.x,bank.exact),
      'exact_support':(bank.x[bank.eligible],bank.exact[bank.eligible]),
    }
    heads={};metas={}
    for name,(x,y) in groups.items():
        head,meta=train_selector(trained_seed,x,y,updates=updates,batch=batch)
        if head.count()!=257:raise AssertionError('changed architecture')
        heads[name]=head;metas[name]=meta
    return heads,metas


def policy_arms(model:object,heads:dict)->dict:
    if set(heads)!=set(STUDENT_ARMS):raise ValueError('incomplete factorial')
    p=policies(model)
    base=p['learned_guard'];option=p['always_option']
    return {
      'learned_guard':base,
      'info_gate':p['info_gate'],
      **{name:LearnedOptionGate(base,option,heads[name],CONSERVATIVE_MARGIN)
         for name in STUDENT_ARMS},
    }


def fresh_worlds_r(seed:int,family:str,*,count:int=EVAL_COUNT_R):
    from .rollout_audit import sample_world
    if seed not in EVAL_SEEDS_R or family not in FAMILIES_Q:
        raise ValueError('unauthorized prospective seed or family')
    if type(count) is not int or not 2<=count<=EVAL_COUNT_R:
        raise ValueError('evaluation count exceeds frozen bounds')
    fi=FAMILIES_Q.index(family);base=EVAL_SEEDS_R[seed]
    for j in range(count):
        s_seed=base*15485867+fi*32452843+j*49979687+33017
        w_seed=base*1000003+fi*1000033+j*1000211+33119
        scene=scene_q(s_seed,family)
        world=sample_world(scene,random.Random(w_seed))
        yield j,scene,world


def paired_eval_r(model:object,heads:dict,seed:int,family:str,*,count:int=EVAL_COUNT_R)->list[dict]:
    from .matched_action_gain import public_pair_policy
    p=policy_arms(model,heads)
    rows=[]
    for episode,scene,world in fresh_worlds_r(seed,family,count=count):
        pair,_=public_pair_policy(scene,world)
        ok=int(eligible(scene,'info'))
        row={'trained_seed':seed,'family':family,'episode':episode,'pair':pair,
             'eligible':ok,'n_informative':sum(s.role in ('A','B') for s in scene.sources)}
        for name in STUDENT_ARMS:
            row[name+'_admitted']=int(p[name].admitted(scene))
        for name,policy in p.items():
            reward,actions=execute_ordered(scene,world,EvidenceTrace(),policy,selection_mode='joint_mask')
            st=neutral_stats(scene,actions)
            if st['neutral_reads'] or st['total_reads']>4 or not math.isfinite(reward):
                raise AssertionError('inference invariant')
            row[name]=reward;row[name+'_reads']=st['total_reads'];row[name+'_actions']=actions
        if not ok:
            for name in (*STUDENT_ARMS,'info_gate'):
                if (row[name],row[name+'_reads'],row[name+'_actions']) != (
                     row['learned_guard'],row['learned_guard_reads'],row['learned_guard_actions']):
                    raise AssertionError('student acted outside qualified public support')
        row['delta_exact_vs_fixed']=row['exact_support']-row['info_gate']
        row['delta_exact_vs_mc']=row['exact_support']-row['mc_all']
        rows.append(row)
    return rows


def summarize_r(rows:list[dict])->dict:
    out={}
    for family in FAMILIES_Q:
        sub=[r for r in rows if r['family']==family]
        if not sub:continue
        z={'n':len(sub),'eligible':statistics.mean(r['eligible'] for r in sub)}
        for arm in ARMS_R:
            z[arm]=statistics.mean(r[arm] for r in sub)
            if arm not in ('pair',):z[arm+'_reads']=statistics.mean(r[arm+'_reads'] for r in sub)
        for arm in STUDENT_ARMS:
            z[arm+'_admitted']=statistics.mean(r[arm+'_admitted'] for r in sub)
            z[arm+'_vs_fixed']=z[arm]-z['info_gate']
            z[arm+'_vs_mc_all']=z[arm]-z['mc_all']
        z['exact_vs_fixed']=z['exact_support']-z['info_gate']
        z['exact_vs_mc']=z['exact_support']-z['mc_all']
        z['exact_pair_gap']=z['exact_support']-z['pair']
        z['exact_vs_baseline']=z['exact_support']-z['learned_guard']
        out[family]=z
    return out


def frozen_gates_r(s:dict,per_seed:dict,*,historical:bool,mc_parity:bool,immutable:bool,
                   difference:float,teacher_mae:float):
    if set(s)!=set(FAMILIES_Q) or set(per_seed)!=set(EVAL_SEEDS_R):
        raise ValueError('incomplete qualification results')
    t=[s[k] for k in TARGETS]
    mean=lambda k:statistics.mean(v[k] for v in t)
    return {
      'historical_r20n0i_hashes_3of3':bool(historical),
      'historical_r20n0q_mc_head_hashes_3of3':bool(mc_parity),
      'inference_immutable_all_heads':bool(immutable),
      'genuine_mc_exact_label_contrast_mae_gt_0_002':teacher_mae>.002,
      'genuine_exact_support_vs_mc_admission_difference_ge_0_025':difference>=.025,
      'n6_n7_exact_nonintervention':all(s[f][a]==s[f]['learned_guard'] for f in ('n6_iid_alias','n7_informative') for a in STUDENT_ARMS),
      'n16_neutral_exact_nonintervention':all(s['n16_neutral_twelve'][a]==s['n16_neutral_twelve']['learned_guard'] for a in STUDENT_ARMS),
      'weak_redundant_abstain':all(s[f]['exact_support']>=.299 for f in ('weak_negative','redundant_negative')),
      'n10_expensive_nonregression_vs_fixed':s['n10_expensive']['exact_vs_fixed']>=-.020,
      'n8_one_neutral_nonregression_vs_fixed':s['n8_one_neutral']['exact_vs_fixed']>=-.020,
      'exact_support_target_mean_vs_fixed_ge_0_005':mean('exact_vs_fixed')>=.005,
      'exact_support_target_mean_vs_original_mc_ge_0_010':mean('exact_vs_mc')>=.010,
      'exact_support_target_wins_vs_fixed_ge_4of7':sum(v['exact_vs_fixed']>0 for v in t)>=4,
      'exact_support_seed_gains_vs_fixed_positive_2of3':sum(v>0 for v in per_seed.values())>=2,
      'exact_support_worst_family_regression_vs_fixed_ge_minus_0_025':min(v['exact_vs_fixed'] for v in t)>=-.025,
      'exact_support_n16_gain_vs_baseline_ge_0_10':s['n16_informative']['exact_vs_baseline']>=.10,
      'exact_support_n16_pair_gap_ge_minus_0_12':s['n16_informative']['exact_pair_gap']>=-.12,
    }
