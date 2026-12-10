"""R20M0G: Exact finite-horizon regret flow under *optimal* public trajectories.

This is an OFFLINE diagnostic. The synthetic posterior and Bayes-optimal action
selection are evaluator-only; never callable from the frozen runtime policy.

Performance-difference identity (finite, undiscounted, policy-fixed):
  V*(s0) - V^pi(s0) = E_{trajectories under pi*} sum_t
                                [Q^pi(s_t,a*_t) - V^pi(s_t)]
where a*_t is optimal given public observations and Q^pi forces just the
current action then follows the SAME frozen pi. Read costs are paid exactly
once, and chronological histories are preserved for pi.
"""
from __future__ import annotations
from dataclasses import dataclass
from functools import lru_cache
from math import isfinite
from typing import Any
from .voi_reference import (PublicScene, PublicState, expected_terminal,
                            feasible_after, predictive_sign_probability)
from .trace_bridge import EvidenceTrace, OrderedPublicPolicy
from .rollout_audit import Scores, choose
from .exact_policy_value import value_of_exit, evaluate_frozen_policy

MAX_FLOW_SOURCES = 6
MAX_FLOW_NODES = 20000
TOLERANCE = 2e-9

@dataclass(frozen=True)
class DepthFlow:
    depth: int
    probability_mass: float
    signed_contribution: float
    positive_contribution: float
    negative_contribution: float
    different_decision_mass: float
    expected_abs_reported_q_error: float | None
    reported_q_coverage: float
    histories: int

@dataclass(frozen=True)
class RegretFlow:
    policy_value: float
    optimal_value: float
    total_regret: float
    root_one_step_gain: float
    identity_error: float
    depth: tuple[DepthFlow, ...]
    evaluated_policy_histories: int
    evaluated_optimal_states: int
    oracle_reach_histories: int
    oracle_reach_mass: float
    root_policy_action: str
    root_optimal_action: str


def decompose_regret(scene: PublicScene, trace: EvidenceTrace,
                     policy: OrderedPublicPolicy, *, mode: str='post_guard',
                     max_nodes: int=12000) -> RegretFlow:
    """Exact trajectory-occupancy decomposition with independent cross-check.

    MAX_FLOW_SOURCES bounds factorial chronological histories. This routine
    intentionally does NOT scale to n=16 or serve as a runtime controller.
    """
    trace.validate(scene)
    if mode not in ('post_guard','joint_mask'):
        raise ValueError('unsupported policy mode')
    if len(scene.sources)>MAX_FLOW_SOURCES:
        raise ValueError('regret-flow reference is limited to six sources')
    if type(max_nodes) is not int or not 1 <= max_nodes <= MAX_FLOW_NODES:
        raise ValueError('regret-flow node budget invalid')
    policy_states=0
    optimal_states=0

    @lru_cache(maxsize=MAX_FLOW_NODES)
    def score_hist(events: tuple[tuple[int,int],...]) -> tuple[Scores,str]:
        t=EvidenceTrace(events)
        s=policy.score(scene,t)
        if not isinstance(s,Scores):
            raise TypeError('policy must return Scores')
        s.validate(scene,t.bayesian_state(scene))
        if len(events)>=scene.max_reads and s.read_values:
            raise ValueError('policy offered reads after budget exhaustion')
        return (s,choose(scene,t.bayesian_state(scene),s,mode=mode))

    @lru_cache(maxsize=MAX_FLOW_NODES)
    def vpi(events: tuple[tuple[int,int],...]) -> float:
        nonlocal policy_states
        policy_states+=1
        if policy_states > max_nodes:
            raise RuntimeError('regret-flow policy-state budget exhausted')
        t=EvidenceTrace(events)
        _,a=score_hist(events)
        if a.startswith('EXIT('):
            return value_of_exit(scene,t,a)
        i=int(a[5:-1])
        return qpi(events,i)

    @lru_cache(maxsize=MAX_FLOW_NODES)
    def qpi(events: tuple[tuple[int,int],...], index:int) -> float:
        t=EvidenceTrace(events)
        t.validate(scene)
        if index in {i for i,_ in events} or not 0 <= index < len(scene.sources) or len(events)>=scene.max_reads:
            raise ValueError('illegal counterfactual read')
        p=predictive_sign_probability(scene,t.bayesian_state(scene),index)
        result=-scene.sources[index].cost
        if p>0: result+=p*vpi(events+((index,+1),))
        if p<1: result+=(1-p)*vpi(events+((index,-1),))
        if not isfinite(result): raise ValueError('nonfinite conditional Qpi')
        return result

    @lru_cache(maxsize=MAX_FLOW_NODES)
    def opt(obs: tuple[tuple[int,int],...]) -> tuple[float,str]:
        nonlocal optimal_states
        optimal_states+=1
        if optimal_states > max_nodes:
            raise RuntimeError('regret-flow optimal-state budget exhausted')
        st=PublicState(obs)
        st.validate(scene)
        best,a=expected_terminal(scene,st)
        if len(obs)>=scene.max_reads:return best,a
        for i,s in enumerate(scene.sources):
            if not feasible_after(scene,st,i): continue
            p=predictive_sign_probability(scene,st,i)
            val=-s.cost
            if p>0: val+=p*opt(st.append(scene,i,+1).observations)[0]
            if p<1: val+=(1-p)*opt(st.append(scene,i,-1).observations)[0]
            if val>best+1e-11:
                best,a=val,f'READ({i})'
        return best,a

    root=trace.events
    root_state=trace.bayesian_state(scene)
    pv=vpi(root)
    ov,oa=opt(root_state.observations)
    root_scores,root_pa=score_hist(root)
    optimal_visits=0
    by_depth: dict[int,dict[str,Any]]={}

    def visit(events:tuple[tuple[int,int],...],mass:float):
        nonlocal optimal_visits
        optimal_visits+=1
        if optimal_visits>max_nodes:
            raise RuntimeError('regret-flow oracle occupancy budget exhausted')
        t=EvidenceTrace(events)
        st=t.bayesian_state(scene)
        _,act=opt(st.observations)
        scores,pa=score_hist(events)
        v=vpi(events)
        if act.startswith('EXIT('):
            q=value_of_exit(scene,t,act)
            reporter=None
        else:
            idx=int(act[5:-1])
            q=qpi(events,idx)
            reporter=dict(scores.read_values).get(idx)
        gain=q-v
        d=len(events)
        acc=by_depth.setdefault(d,dict(mass=0.,signed=0.,pos=0.,neg=0.,disagreement=0.,
                                        weighted_abs_error=0.,coverage=0.,histories=0))
        acc['mass']+=mass
        acc['signed']+=mass*gain
        acc['pos']+=mass*max(0.,gain)
        acc['neg']+=mass*min(0.,gain)
        acc['disagreement']+=mass*(act!=pa)
        if reporter is not None:
            acc['weighted_abs_error']+=mass*abs(reporter-q)
            acc['coverage']+=mass
        acc['histories']+=1
        if act.startswith('READ('):
            idx=int(act[5:-1]);pp=predictive_sign_probability(scene,st,idx)
            if pp>0: visit(events+((idx,+1),),mass*pp)
            if pp<1: visit(events+((idx,-1),),mass*(1-pp))

    visit(root,1.)
    root_eval=evaluate_frozen_policy(scene,trace,policy,mode=mode,max_nodes=max_nodes)
    # root_eval is a separately authored frozen-policy Q evaluator; protect
    # against internal recursion errors before any policy qualification.
    if abs(root_eval.policy_value-pv)>TOLERANCE:
        raise AssertionError('independent exact policy value mismatch')
    if abs(root_eval.best_one_step_value - max(
        [root_eval.preferred_exit_value]+[q for _,q in root_eval.read_q]))>TOLERANCE:
        raise AssertionError('root one-step comparator disagreement')
    signed=sum(v['signed'] for v in by_depth.values())
    residual=(ov-pv)-signed
    if abs(residual)>TOLERANCE:
        raise AssertionError('exact performance-difference identity violated')
    if root_scores!=policy.score(scene,trace):
        raise ValueError('policy score changed during reference evaluation')
    depths=tuple(DepthFlow(d,v['mass'],v['signed'],v['pos'],v['neg'],
                          v['disagreement'],
                          v['weighted_abs_error']/v['coverage'] if v['coverage']>0 else None,
                          v['coverage'],v['histories'])
                 for d,v in sorted(by_depth.items()))
    return RegretFlow(pv,ov,ov-pv,root_eval.one_step_deviation_gain,residual,
                      depths,policy_states,optimal_states,optimal_visits,
                      sum(v['mass'] for v in by_depth.values()),root_pa,oa)
