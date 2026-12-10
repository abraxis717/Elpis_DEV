"""Offline posterior-conditioned frozen-policy action values for RALPH C1.

This evaluator has privileged access to a synthetic generative model. The policy
interface NEVER receives the sampled private world or any unread source sign.
The resulting values estimate Q^pi (under the synthetic model and a frozen
policy), NOT Q*, a native controller value, or a prospective qualification.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from math import isfinite, sqrt
import random
from typing import Sequence

from .voi_reference import PublicScene, posterior
from .rollout_audit import HiddenWorld, Scores, terminal_reward
from .trace_bridge import EvidenceTrace, OrderedPublicPolicy, execute_ordered

MAX_CONDITIONAL_WORLDS = 128
MAX_CONDITIONAL_READS = 16
MAX_CONDITIONAL_ROLLOUTS = 2048


def sample_conditional_world(scene: PublicScene, trace: EvidenceTrace,
                             rng: random.Random) -> HiddenWorld:
    """Sample P(A,B,unread signs | public observed trace) exactly.

    Independently uniform A and B priors factorize after observing A/B signs;
    neutral observations do not update either latent. Previously observed
    signs are retained identically, even when conditionally unlikely.
    """
    trace.validate(scene)
    ma, mb, _ = posterior(scene, trace.bayesian_state(scene))
    a = +1 if rng.random() < (1. + ma) / 2. else -1
    b = +1 if rng.random() < (1. + mb) / 2. else -1
    read = dict(trace.events)
    signs=[]
    for i, src in enumerate(scene.sources):
        if i in read:
            signs.append(read[i])
        elif src.role == 'N':
            signs.append(+1 if rng.random() < 0.5 else -1)
        else:
            truth = a if src.role == 'A' else b
            signs.append(truth if rng.random() < src.reliability else -truth)
    world=HiddenWorld(a,b,tuple(signs))
    world.validate(scene)
    return world


def stable_diagnostic_seed(base_seed: int, scene: PublicScene,
                           trace: EvidenceTrace, context: str) -> int:
    """Stable per-state offline random stream; Python hash randomization irrelevant."""
    trace.validate(scene)
    if type(base_seed) is not int or not (0 <= base_seed < 2**63):
        raise ValueError('base_seed out of bounds')
    if not isinstance(context, str) or len(context) > 128:
        raise ValueError('invalid context')
    payload = json.dumps([base_seed,context,scene.max_reads,
                          [(s.role,s.reliability,s.cost) for s in scene.sources],
                          trace.events],separators=(',',':'),ensure_ascii=True)
    return int.from_bytes(hashlib.sha256(payload.encode('ascii')).digest()[:8],'big')


class RunningMoments:
    """Streaming mean, sample SD and SE: no per-world arrays retained."""
    __slots__=('n','mean','m2')
    def __init__(self):
        self.n=0; self.mean=0.; self.m2=0.
    def push(self,value:float):
        if not isfinite(value):
            raise ValueError('nonfinite sampled return')
        self.n+=1
        delta=value-self.mean
        self.mean+=delta/self.n
        self.m2+=delta*(value-self.mean)
    def sample_se(self):
        return sqrt(self.m2 / (self.n*(self.n-1))) if self.n>1 else None


@dataclass(frozen=True)
class ConditionalReadEstimate:
    source_index: int
    predicted_read_q: float
    predicted_exit_q: float
    conditioned_read_q: float
    conditioned_exit_q: float
    conditioned_advantage: float
    predicted_advantage: float
    advantage_bias: float
    advantage_se: float | None
    draws: int


@dataclass(frozen=True)
class ConditionalAudit:
    seed: int
    depth: int
    conditioned_exit_q: float
    candidate_count: int
    worlds: int
    rollout_count: int
    results: tuple[ConditionalReadEstimate,...]


def estimate_conditional_q(scene: PublicScene, trace: EvidenceTrace,
                           policy: OrderedPublicPolicy, *,
                           base_seed: int, context: str, draws: int = 32,
                           candidates: Sequence[int] | None = None,
                           selection_mode: str = 'post_guard') -> ConditionalAudit:
    """Evaluate frozen-policy forced-read returns with paired sampled hidden worlds.

    Current-state Q excludes already-paid prefix costs. All candidate returns
    share worlds, so *paired* advantage uncertainty can be estimated. Estimates
    are conditional on the synthetically known public generative process and
    policy pi; they are not the true value of a real-world retrieval action.
    """
    trace.validate(scene)
    if not (1 <= draws <= MAX_CONDITIONAL_WORLDS) or type(draws) is not int:
        raise ValueError('conditional world budget exceeded')
    if selection_mode not in ('post_guard','joint_mask'):
        raise ValueError('unsupported selector mode')
    if len(trace.events)>=scene.max_reads:
        raise ValueError('no remaining read budget')
    initial=policy.score(scene,trace)
    if not isinstance(initial,Scores):
        raise TypeError('policy score must return frozen Scores')
    state=trace.bayesian_state(scene)
    initial.validate(scene,state)
    q=dict(initial.read_values)
    chosen=tuple(q) if candidates is None else tuple(candidates)
    if not (1<=len(chosen)<=MAX_CONDITIONAL_READS) or len(chosen)*draws>MAX_CONDITIONAL_ROLLOUTS:
        raise ValueError('candidate count/rollout budget exceeded')
    if len(chosen)!=len(set(chosen)) or any(type(i) is not int or i not in q for i in chosen):
        raise ValueError('candidates must be distinct scored legal unread sources')
    seed=stable_diagnostic_seed(base_seed,scene,trace,context)
    rng=random.Random(seed)
    exit_m=RunningMoments()
    read_m={i:RunningMoments() for i in chosen}
    paired_m={i:RunningMoments() for i in chosen}
    for _ in range(draws):
        world=sample_conditional_world(scene,trace,rng)
        exit_reward=terminal_reward(scene,world,state,initial.exit_action)
        exit_m.push(exit_reward)
        for i in chosen:
            realized,_=execute_ordered(scene,world,trace,policy,
                                       forced_first=f'READ({i})',
                                       selection_mode=selection_mode)
            read_m[i].push(realized)
            paired_m[i].push(realized-exit_reward)
    # Fail closed against an unexpectedly stateful or mutating score boundary.
    after=policy.score(scene,trace)
    if after != initial:
        raise ValueError('frozen policy score changed across conditional evaluation')
    results=[]
    for i in chosen:
        predicted_adv=q[i]-initial.exit_value
        measured_adv=paired_m[i].mean
        results.append(ConditionalReadEstimate(
            i,q[i],initial.exit_value,read_m[i].mean,exit_m.mean,
            measured_adv,predicted_adv,predicted_adv-measured_adv,
            paired_m[i].sample_se(),draws))
    return ConditionalAudit(seed,len(trace.events),exit_m.mean,len(chosen),draws,
                            len(chosen)*draws,tuple(results))
