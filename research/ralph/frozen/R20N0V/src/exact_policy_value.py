"""R20M0F: exact *frozen-policy* value of information, offline only.

Exact V^pi is NOT Bayes-optimal V*.  The action policy receives public scene
metadata and chronological observed signs only. The evaluator integrates
unread signs under the exact synthetic public posterior, with an explicit
state-budget and a 4-read horizon. No model training or inference persistence.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from math import isfinite
from typing import Protocol

from .voi_reference import PublicScene, predictive_sign_probability, expected_terminal, posterior
from .trace_bridge import EvidenceTrace, OrderedPublicPolicy
from .rollout_audit import Scores, choose

MAX_NODES = 100_000
MAX_READ_CANDIDATES = 16


def value_of_exit(scene: PublicScene, trace: EvidenceTrace, action: str) -> float:
    """Conditional expected *actual* terminal reward, not a learned estimate."""
    trace.validate(scene)
    if action == 'EXIT(UNKNOWN)':
        return 0.30
    if action not in ('EXIT(+1)', 'EXIT(-1)'):
        raise ValueError('invalid terminal action')
    if not {'A','B'}.issubset(scene.sources[i].role for i,_ in trace.events):
        raise ValueError('signed answer without observed A/B support')
    product = posterior(scene, trace.bayesian_state(scene))[2]
    return product if action == 'EXIT(+1)' else -product


@dataclass(frozen=True)
class ExactPolicyDecision:
    mode: str
    depth: int
    policy_action: str
    policy_value: float
    policy_exit_value: float
    preferred_exit_action: str
    preferred_exit_value: float
    read_q: tuple[tuple[int, float], ...]
    best_one_step_action: str
    best_one_step_value: float
    one_step_deviation_gain: float
    visited_states: int
    score_calls: int


def evaluate_frozen_policy(scene: PublicScene, trace: EvidenceTrace,
                           policy: OrderedPublicPolicy, *, mode: str = 'post_guard',
                           max_nodes: int = 50_000,
                           check_score_stability: bool = True) -> ExactPolicyDecision:
    """Calculate Q^pi(READ(i)) and V^pi from an *ordered* decision state.

    Counterfactual: force ONE legal read, then follow the SAME frozen policy.
    Past read costs are sunk. The public source reliability model is the
    offline oracle. Every future public state is reached through a sampled
    sign; neither the policy interface nor scores receive latent A/B truth.

    The full one-step deviation comparator uses the best supported terminal
    choice as well as forced-read values, not just the model's proposed EXIT.
    This comparator is an OFFLINE diagnostic and cannot become an inference
    policy without a separate qualification.
    """
    trace.validate(scene)
    if mode not in ('post_guard', 'joint_mask'):
        raise ValueError('unsupported action mode')
    if type(max_nodes) is not int or not 1 <= max_nodes <= MAX_NODES:
        raise ValueError('exact frozen-policy state budget invalid')
    nodes=0
    score_calls=0

    def get_score(t: EvidenceTrace) -> Scores:
        nonlocal score_calls
        score_calls+=1
        scores=policy.score(scene,t)
        if not isinstance(scores,Scores):
            raise TypeError('policy must return Scores')
        scores.validate(scene,t.bayesian_state(scene))
        if len(t.events)>=scene.max_reads and scores.read_values:
            raise ValueError('scorer emitted read candidates at exhausted budget')
        if len(scores.read_values)>MAX_READ_CANDIDATES:
            raise ValueError('too many read candidates')
        return scores

    @lru_cache(maxsize=MAX_NODES)
    def v(events: tuple[tuple[int,int], ...]) -> float:
        nonlocal nodes
        nodes+=1
        if nodes>max_nodes:
            raise RuntimeError('exact policy-state budget exhausted')
        t=EvidenceTrace(events)
        scores=get_score(t)
        act=choose(scene,t.bayesian_state(scene),scores,mode=mode)
        if act.startswith('EXIT('):
            return value_of_exit(scene,t,act)
        index=int(act[5:-1])
        return q(t,index)

    def q(t: EvidenceTrace,index:int) -> float:
        st=t.bayesian_state(scene)
        used={i for i,_ in t.events}
        if type(index) is not int or index<0 or index>=len(scene.sources) or index in used or len(used)>=scene.max_reads:
            raise ValueError('forced read not physically legal')
        src=scene.sources[index]
        prob=predictive_sign_probability(scene,st,index)
        expected=-src.cost
        if prob>0:
            expected+=prob*v(t.events+((index,+1),))
        if prob<1:
            expected+=(1-prob)*v(t.events+((index,-1),))
        if not isfinite(expected):
            raise ValueError('nonfinite exact policy value')
        return expected

    scores=get_score(trace)
    scores_before=scores
    selected=choose(scene,trace.bayesian_state(scene),scores,mode=mode)
    selected_value=v(trace.events)
    reads=tuple((idx,q(trace,idx)) for idx,_ in scores.read_values)
    ex_val=value_of_exit(scene,trace,scores.exit_action)
    best_exit_val,best_exit_action=expected_terminal(scene,trace.bayesian_state(scene))
    best_action=best_exit_action
    best_val=best_exit_val
    for i,qval in reads:
        if qval > best_val + 1e-11:
            best_action,best_val=f'READ({i})',qval
    if check_score_stability and scores_before!=get_score(trace):
        raise ValueError('policy score changed during frozen exact evaluation')
    if best_val + 1e-8 < selected_value:
        raise AssertionError('one-step best value smaller than frozen policy value')
    return ExactPolicyDecision(mode,len(trace.events),selected,selected_value,ex_val,
                               best_exit_action,best_exit_val,reads,best_action,best_val,
                               max(0.,best_val-selected_value),nodes,score_calls)
