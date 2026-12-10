"""Chronological public-evidence trace for prospective recurrent-policy adapters.

No native R20L integration is claimed. Every policy input is public: observed
signs in the actual read order, role, reliability, and costs. The hidden world
is confined to the evaluator, not passed through the policy protocol.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Protocol
from .voi_reference import PublicScene, PublicState, feasible_after
from .rollout_audit import HiddenWorld, Scores, CounterfactualRecord, choose, terminal_reward, _read_index


@dataclass(frozen=True)
class EvidenceTrace:
    """Chronological observed (source index, sign) events, never sorted."""
    events: tuple[tuple[int,int], ...] = ()

    def validate(self, scene: PublicScene) -> None:
        if len(self.events) > scene.max_reads:
            raise ValueError('trace exceeds read budget')
        used=set()
        for index, sign in self.events:
            if type(index) is not int or index < 0 or index >= len(scene.sources):
                raise ValueError('invalid trace source index')
            if type(sign) is not int or sign not in (-1,+1):
                raise ValueError('invalid trace observed sign')
            if index in used:
                raise ValueError('duplicate trace source index')
            used.add(index)

    def append(self, scene: PublicScene, index: int, sign: int) -> 'EvidenceTrace':
        self.validate(scene)
        result=EvidenceTrace(self.events + ((index,sign),))
        result.validate(scene)
        return result

    def bayesian_state(self, scene: PublicScene) -> PublicState:
        """Exchangeable posterior view ONLY, not native recurrent replay."""
        self.validate(scene)
        result=PublicState(tuple(sorted(self.events)))
        result.validate(scene)
        return result

    def public_events(self, scene: PublicScene) -> tuple:
        self.validate(scene)
        return tuple((i, scene.sources[i].role, scene.sources[i].reliability,
                      scene.sources[i].cost, sign) for i,sign in self.events)


class OrderedPublicPolicy(Protocol):
    def score(self, scene: PublicScene, trace: EvidenceTrace) -> Scores: ...


def execute_ordered(scene: PublicScene, world: HiddenWorld, initial: EvidenceTrace,
                    policy: OrderedPublicPolicy, *, forced_first: str | None = None,
                    selection_mode: str = 'post_guard') -> tuple[float,tuple[str,...]]:
    """Actual terminal reward less FUTURE read costs; past costs are sunk.

    The post_guard/joint_mask reference selector is not automatically equivalent
    to any frozen R20L policy; exact parity is a separate required gate.
    """
    world.validate(scene)
    initial.validate(scene)
    trace=initial
    future_cost=0.0
    actions=[]
    for _ in range(scene.max_reads+1):
        state=trace.bayesian_state(scene)
        scores=policy.score(scene,trace)
        scores.validate(scene,state)
        action=(forced_first if not actions and forced_first is not None
                else choose(scene,state,scores,mode=selection_mode))
        actions.append(action)
        if action.startswith('EXIT('):
            return terminal_reward(scene,world,state,action)-future_cost,tuple(actions)
        index=_read_index(action)
        if index in {i for i,_ in trace.events} or not 0 <= index < len(scene.sources):
            raise ValueError('illegal or repeated READ')
        if len(trace.events)>=scene.max_reads:
            raise ValueError('READ beyond hard budget')
        future_cost+=scene.sources[index].cost
        trace=trace.append(scene,index,world.signs[index])
    raise RuntimeError('policy failed to terminate')


def audit_ordered_episode(scene: PublicScene, world: HiddenWorld, policy: OrderedPublicPolicy,
                          *, family: str, train_seed: int, episode_id: int, arm: str,
                          mode: str = 'post_guard', max_candidate_evaluations: int = 64) -> list[CounterfactualRecord]:
    """Paired outcome probes on the *visited* ordered trajectory, never an oracle policy.

    Same hidden world across candidate alternatives; episode-level clustering
    required. Exploration of unvisited states is a different scientific audit.
    """
    if not 1 <= max_candidate_evaluations <= 64:
        raise ValueError('invalid candidate bound')
    world.validate(scene)
    trace=EvidenceTrace()
    rows=[]
    candidate_count=0
    for depth in range(scene.max_reads+1):
        state=trace.bayesian_state(scene)
        scores=policy.score(scene,trace)
        scores.validate(scene,state)
        if depth < scene.max_reads:
            exit_real=terminal_reward(scene,world,state,scores.exit_action)
            for i,q in scores.read_values:
                candidate_count+=1
                if candidate_count>max_candidate_evaluations:
                    raise RuntimeError('candidate bound exceeded')
                actual,_=execute_ordered(scene,world,trace,policy,forced_first=f'READ({i})',selection_mode=mode)
                rows.append(CounterfactualRecord(arm,family,train_seed,episode_id,depth,
                            len(scene.sources),scene.sources[i].cost,
                            feasible_after(scene,state,i),q,scores.exit_value,actual,exit_real))
        chosen=choose(scene,state,scores,mode=mode)
        if chosen.startswith('EXIT('):
            return rows
        i=_read_index(chosen)
        trace=trace.append(scene,i,world.signs[i])
    raise RuntimeError('unbounded policy progression')
