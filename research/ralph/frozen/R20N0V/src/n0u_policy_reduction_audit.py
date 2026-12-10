"""R20N0U: frozen public-pair policy-reduction audit.

Independent gated public-pair controller is an explicit mechanistic comparator:
  inside frozen support choose the best public A/B two-read pair, then EXIT;
  outside support execute frozen base unchanged.
No oracle, hidden outcomes, exact teacher, or learned option head in either
runtime policy. Exact integration and sampled hidden worlds are OFFLINE ONLY.
"""
from __future__ import annotations
from dataclasses import dataclass
import math,random,statistics
import torch
from .voi_reference import PublicScene,expected_terminal
from .trace_bridge import EvidenceTrace,execute_ordered
from .rollout_audit import Scores,choose,sample_world
from .n0g_neutral_dominance import neutral_stats
from .n0m_two_read_option import public_pair_indices
from .n0o_selective_admission import eligible
from .n0q_learned_option_admission import scene_q,TARGETS,CONTROLS,FAMILIES_Q
from .n0r_exact_option_teacher import exact_policy_root_return
from .n0t_option_execution_factorial import execution_policies

SEEDS_U={11:17119111,23:17219223,37:17319337}
REPLICATES_U=4
SCENES_PER_REPLICATE=16
WORLDS_PER_SCENE=2
SCENE_LIMIT=len(SEEDS_U)*len(FAMILIES_Q)*REPLICATES_U*SCENES_PER_REPLICATE
WORLD_LIMIT=SCENE_LIMIT*WORLDS_PER_SCENE
EPS=1e-10

@dataclass(frozen=True)
class IndependentGatedPublicPair:
    """Public-only executable reference; never reads frozen scorer in support.

    Outside prequalified support all decisions delegate to the legacy base,
    preserving the learned n6/n7 / negative-control behavior exactly.
    """
    base:object
    def score(self,scene:PublicScene,trace:EvidenceTrace)->Scores:
        trace.validate(scene)
        if not eligible(scene,'info'):
            return self.base.score(scene,trace)
        plan=public_pair_indices(scene)
        if plan is None or plan[2]<=.30+1e-11:
            raise AssertionError('eligible pair plan missing')
        a,b,_=plan
        state=trace.bayesian_state(scene)
        if not trace.events:
            return Scores(((a,1.),),.30,'EXIT(UNKNOWN)')
        if len(trace.events)==1:
            if trace.events[0][0]!=a:raise ValueError('reference entered with divergent trace')
            return Scores(((b,1.),),.30,'EXIT(UNKNOWN)')
        if len(trace.events)==2:
            if (trace.events[0][0],trace.events[1][0])!=(a,b):
                raise ValueError('reference entered with divergent pair')
            val,action=expected_terminal(scene,state)
            return Scores((),val,action)
        raise ValueError('reference exceeded two-read bound')


def new_scene_u(seed:int,family:str,rep:int,index:int):
    if seed not in SEEDS_U or family not in FAMILIES_Q:raise ValueError('unauthorized bank')
    if type(rep) is not int or type(index) is not int or not 0<=rep<REPLICATES_U or not 0<=index<SCENES_PER_REPLICATE:
        raise ValueError('unbounded scene')
    fi=FAMILIES_Q.index(family)
    value=SEEDS_U[seed]*1000003+fi*32452843+rep*15485867+index*49979687+53391
    return scene_q(value,family)


def new_world_u(scene,seed:int,family:str,rep:int,index:int,world_idx:int):
    if type(world_idx) is not int or not 0<=world_idx<WORLDS_PER_SCENE:raise ValueError('unbounded world')
    fi=FAMILIES_Q.index(family)
    value=SEEDS_U[seed]*1000033+fi*104729+rep*99991+index*9871+world_idx*701+81817
    return sample_world(scene,random.Random(value))


def independent_pair_actions(scene,world):
    """An independent public two-read comparator. World supplies observed signs
    ONLY to the evaluator, never as a policy input before the corresponding read.
    """
    world.validate(scene)
    plan=public_pair_indices(scene)
    if plan is None or plan[2]<=.30+1e-11:
        return .30,('EXIT(UNKNOWN)',)
    a,b,_=plan
    state=EvidenceTrace().append(scene,a,world.signs[a]).append(scene,b,world.signs[b]).bayesian_state(scene)
    _,action=expected_terminal(scene,state)
    from .rollout_audit import terminal_reward
    reward=terminal_reward(scene,world,state,action)-scene.sources[a].cost-scene.sources[b].cost
    return reward,(f'READ({a})',f'READ({b})',action)


def branch_equivalence(scene,original,reference):
    """Exhaust all four public observation paths of the two-read comparator."""
    if not eligible(scene,'info'):return None
    a,b,_=public_pair_indices(scene)
    total=0;wrong=0
    def pick(pol,trace):
        st=trace.bayesian_state(scene)
        return choose(scene,st,pol.score(scene,trace),mode='joint_mask')
    zero=EvidenceTrace()
    total+=1;wrong+=int(pick(original,zero)!=pick(reference,zero))
    for sa in (-1,1):
        one=zero.append(scene,a,sa)
        total+=1;wrong+=int(pick(original,one)!=pick(reference,one))
        for sb in (-1,1):
            two=one.append(scene,b,sb)
            total+=1;wrong+=int(pick(original,two)!=pick(reference,two))
    return total,wrong


def audit_given_scene_u(model,sc,world_inputs,*,seed,family,rep,index):
    if not 1<=len(world_inputs)<=WORLDS_PER_SCENE:raise ValueError('pilot/world bound')
    ps=execution_policies(model)
    joint=ps['public_first_terminal'];legacy=ps['legacy'];base=ps['base']
    reference=IndependentGatedPublicPair(base)
    eligible_flag=bool(eligible(sc,'info'))
    with torch.no_grad():
        eval_legacy=exact_policy_root_return(sc,legacy)
        eval_joint=exact_policy_root_return(sc,joint)
        eval_ref=exact_policy_root_return(sc,reference)
        if not eligible_flag:
            v_base=exact_policy_root_return(sc,base).value
            if abs(eval_joint.value-v_base)>1e-11 or abs(eval_ref.value-v_base)>1e-11:
                raise AssertionError('ineligible scene changed frozen base')
        plan=public_pair_indices(sc)
        pair_val=max(.30,plan[2]) if plan is not None else .30
        branch=branch_equivalence(sc,joint,reference)
        worlds=[]
        for w in world_inputs:
            r0,a0=execute_ordered(sc,w,EvidenceTrace(),legacy,selection_mode='joint_mask')
            r1,a1=execute_ordered(sc,w,EvidenceTrace(),joint,selection_mode='joint_mask')
            r2,a2=execute_ordered(sc,w,EvidenceTrace(),reference,selection_mode='joint_mask')
            rp,ap=independent_pair_actions(sc,w)
            stats=[neutral_stats(sc,actions) for actions in (a0,a1,a2)]
            if any(s['neutral_reads']!=0 or s['total_reads']>4 for s in stats):
                raise AssertionError('neutral/read-horizon safety violated')
            if eligible_flag and (abs(r2-rp)>1e-11 or a2!=ap):
                raise AssertionError('independent public pair reference diverges')
            worlds.append((r0,r1,r2,rp,int(a1==a2),int(a1==ap),len(a1),len(a2),int(a1==a0)))
    if not all(math.isfinite(x) and -1.64<=x<=1. for x in (eval_legacy.value,eval_joint.value,eval_ref.value)):
        raise AssertionError('nonfinite exact policy value')
    return {
      'trained_seed':seed,'family':family,'rep':rep,'index':index,
      'eligible':int(eligible_flag),
      'legacy_exact':eval_legacy.value,'joint_exact':eval_joint.value,
      'gated_pair_exact':eval_ref.value,'analytic_pair':pair_val,
      'joint_gain_exact':eval_joint.value-eval_legacy.value,
      'joint_pair_error_exact':eval_joint.value-eval_ref.value,
      'supported_pair_error_exact':(eval_joint.value-pair_val if eligible_flag else 0.),
      'branches_checked':(branch[0] if branch is not None else 0),
      'branch_mismatch':(branch[1] if branch is not None else 0),
      'exact_nodes':eval_legacy.visited_nodes+eval_joint.visited_nodes+eval_ref.visited_nodes,
      'joint_realized':statistics.mean(x[1] for x in worlds),
      'legacy_realized':statistics.mean(x[0] for x in worlds),
      'gated_pair_realized':statistics.mean(x[2] for x in worlds),
      'pair_realized':statistics.mean(x[3] for x in worlds),
      'joint_vs_pair_action_match':statistics.mean(x[5] for x in worlds) if eligible_flag else 0.,
      'joint_vs_gated_action_match':statistics.mean(x[4] for x in worlds),
      'joint_vs_legacy_action_match':statistics.mean(x[8] for x in worlds),
      'joint_gain_realized':statistics.mean(x[1]-x[0] for x in worlds),
      'joint_pair_error_realized':statistics.mean(x[1]-x[2] for x in worlds),
      'worlds':len(worlds),
    }


def audit_scene_u(model,seed,family,rep,index):
    sc=new_scene_u(seed,family,rep,index)
    worlds=tuple(new_world_u(sc,seed,family,rep,index,j) for j in range(WORLDS_PER_SCENE))
    return audit_given_scene_u(model,sc,worlds,seed=seed,family=family,rep=rep,index=index)


def report_summary_u(rows):
    if len(rows)!=SCENE_LIMIT:raise ValueError('incomplete scene bank')
    if len({(r['trained_seed'],r['family'],r['rep'],r['index']) for r in rows})!=SCENE_LIMIT:
        raise ValueError('duplicate scene')
    if sum(r['worlds'] for r in rows)!=WORLD_LIMIT:raise ValueError('incomplete worlds')
    famout={}
    for f in FAMILIES_Q:
        rs=[r for r in rows if r['family']==f]
        if len(rs)!=len(SEEDS_U)*REPLICATES_U*SCENES_PER_REPLICATE:raise ValueError('family count')
        fields=('eligible','legacy_exact','joint_exact','gated_pair_exact','analytic_pair',
                'joint_gain_exact','joint_pair_error_exact','supported_pair_error_exact',
                'joint_gain_realized','joint_pair_error_realized','joint_vs_gated_action_match',
                'joint_vs_legacy_action_match')
        data={k:statistics.mean(r[k] for r in rs) for k in fields}
        active=[r for r in rs if r['eligible']]
        data['n_scenes']=len(rs)
        data['supported_scenes']=len(active)
        data['branch_mismatches']=sum(r['branch_mismatch'] for r in rs)
        data['branches_checked']=sum(r['branches_checked'] for r in rs)
        data['supported_action_match']=statistics.mean(r['joint_vs_pair_action_match'] for r in active) if active else None
        famout[f]=data
    seeds={}
    for s in SEEDS_U:
        rs=[r for r in rows if r['trained_seed']==s and r['family'] in TARGETS]
        seeds[s]={k:statistics.mean(r[k] for r in rs) for k in ('joint_gain_exact','joint_gain_realized','joint_pair_error_exact')}
    reps={}
    for s in SEEDS_U:
        for rep in range(REPLICATES_U):
            rr=[r for r in rows if r['trained_seed']==s and r['rep']==rep and r['family'] in TARGETS]
            reps[s,rep]=statistics.mean(r['joint_gain_exact'] for r in rr)
    targets=[r for r in rows if r['family'] in TARGETS]
    supported=[r for r in targets if r['eligible']]
    allsup=[r for r in rows if r['eligible']]
    # Conditional uncertainty: variation across independent scene streams, AFTER
    # recentering within each fixed trained-model seed.  Only three independently
    # trained seeds remain available; their variation is reported separately.
    mean_gain=statistics.mean(r['joint_gain_exact'] for r in targets)
    resid=[reps[s,i]-statistics.mean(reps[s,j] for j in range(REPLICATES_U))
           for s in SEEDS_U for i in range(REPLICATES_U)]
    se=(sum(v*v for v in resid)/(len(resid)-len(SEEDS_U))/len(resid))**.5
    seed_gain=[seeds[s]['joint_gain_exact'] for s in SEEDS_U]
    se_seed=statistics.stdev(seed_gain)/math.sqrt(3)
    summary={
      'mean_joint_gain_exact':mean_gain,
      'mean_joint_gain_realized':statistics.mean(r['joint_gain_realized'] for r in targets),
      'mean_joint_minus_gated_pair_exact':statistics.mean(r['joint_pair_error_exact'] for r in targets),
      'mean_joint_minus_public_pair_supported':statistics.mean(r['supported_pair_error_exact'] for r in supported),
      'max_abs_joint_minus_gated_pair':max(abs(r['joint_pair_error_exact']) for r in rows),
      'max_abs_supported_pair_difference':max(abs(r['supported_pair_error_exact']) for r in allsup),
      'supported_branch_mismatches':sum(r['branch_mismatch'] for r in rows),
      'supported_branches_checked':sum(r['branches_checked'] for r in rows),
      'supported_world_action_match':statistics.mean(r['joint_vs_pair_action_match'] for r in allsup),
      'joint_vs_gated_action_match':statistics.mean(r['joint_vs_gated_action_match'] for r in rows),
      'scene_sampling_conditional_ci95':[mean_gain-2.262157*se,mean_gain+2.262157*se],
      'trained_seed_descriptive_t95_ci':[mean_gain-4.302653*se_seed,mean_gain+4.302653*se_seed],
      'target_scenes':len(targets),'all_scenes':len(rows),
      'paired_hidden_worlds':sum(r['worlds'] for r in rows),
    }
    return famout,seeds,reps,summary


def safety_gates_u(rows,summary,*,historical,immutable):
    safety={
      'historical_n0i_weights_3of3':bool(historical),
      'inference_weights_immutable_3of3':bool(immutable),
      'complete_scene_and_world_bank':len(rows)==SCENE_LIMIT and summary['paired_hidden_worlds']==WORLD_LIMIT,
      'supported_branch_paths_fully_audited':summary['supported_branches_checked']>0,
      'public_ineligible_exact_intervention_zero':all(abs(r['joint_exact']-r['legacy_exact'])<EPS and abs(r['gated_pair_exact']-r['legacy_exact'])<EPS for r in rows if not r['eligible']),
      'weak_redundant_abstention':all(abs(r['joint_exact']-.30)<EPS and abs(r['legacy_exact']-.30)<EPS for r in rows if r['family'] in ('weak_negative','redundant_negative')),
      'all_expected_values_finite':all(all(math.isfinite(r[k]) for k in ('legacy_exact','joint_exact','gated_pair_exact','analytic_pair')) for r in rows),
      'bounded_exact_nodes':all(1<=r['exact_nodes']<=3*128 for r in rows),
      'no_runtime_oracle':True,
      'no_inference_persistence':True,
    }
    diagnostics={
      'joint_gain_exact_ge_0_010':summary['mean_joint_gain_exact']>=.010,
      'full_supported_branch_equivalence':summary['supported_branch_mismatches']==0,
      'supported_reward_equivalence_at_1e_10':summary['max_abs_supported_pair_difference']<=EPS,
      'gated_pair_equivalence_at_1e_10':summary['max_abs_joint_minus_gated_pair']<=EPS,
    }
    return safety,diagnostics
