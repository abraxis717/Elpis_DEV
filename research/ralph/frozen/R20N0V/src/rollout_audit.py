"""Outcome-grounded, bounded paired rollout probe with a strict public-policy seam.

The 'world' object is held ONLY by the evaluator. A policy receives exclusively
PublicScene, PublicState and is never passed hidden A/B or unread signs. This
module performs no training, disk I/O, or state persistence. It is a reusable
integration core; NO R20L frozen policy adapter is presently qualified.
"""
from __future__ import annotations
from dataclasses import dataclass
import random
from typing import Protocol
from .voi_reference import (PublicScene, PublicState, feasible_after,
                            expected_terminal, MAX_READS)
from .calibration import CounterfactualRecord


@dataclass(frozen=True)
class HiddenWorld:
    true_a: int
    true_b: int
    signs: tuple[int, ...]

    def validate(self, scene: PublicScene) -> None:
        if self.true_a not in (-1, 1) or self.true_b not in (-1, 1):
            raise ValueError('invalid hidden latent values')
        if len(self.signs) != len(scene.sources) or any(s not in (-1, 1) for s in self.signs):
            raise ValueError('invalid hidden observation vector')


def sample_world(scene: PublicScene, rng: random.Random) -> HiddenWorld:
    a, b = rng.choice((-1, 1)), rng.choice((-1, 1))
    signs = []
    for src in scene.sources:
        if src.role == 'N':
            signs.append(rng.choice((-1, 1)))
        else:
            hidden = a if src.role == 'A' else b
            signs.append(hidden if rng.random() < src.reliability else -hidden)
    return HiddenWorld(a, b, tuple(signs))


@dataclass(frozen=True)
class Scores:
    read_values: tuple[tuple[int, float], ...]
    exit_value: float
    exit_action: str

    def validate(self, scene: PublicScene, state: PublicState) -> None:
        from math import isfinite
        state.validate(scene)
        already = {i for i, _ in state.observations}
        idxs = [i for i, _ in self.read_values]
        if idxs != sorted(set(idxs)) or any(i in already or i < 0 or i >= len(scene.sources) for i in idxs):
            raise ValueError('read values must contain unique ascending unread indices')
        if not isfinite(self.exit_value) or any(not isfinite(value) for _, value in self.read_values):
            raise ValueError('nonfinite action value')
        if self.exit_action not in ('EXIT(UNKNOWN)','EXIT(-1)','EXIT(+1)'):
            raise ValueError('invalid terminal choice')
        roles = {scene.sources[i].role for i, _ in state.observations}
        if self.exit_action != 'EXIT(UNKNOWN)' and not {'A','B'}.issubset(roles):
            raise ValueError('unsupported signed EXIT')


class PublicPolicy(Protocol):
    def score(self, scene: PublicScene, state: PublicState) -> Scores:
        """Must NOT receive or recover private latent truths or unread signs."""


def choose(scene: PublicScene, state: PublicState, scores: Scores,
           *, mode: str = 'post_guard') -> str:
    """Two *explicitly different* comparison semantics.

    post_guard: choose unconstrained highest Q, guard chosen impossible READ by
                EXIT(UNKNOWN) without reranking (R20K-like).
    joint_mask: choose max among structurally feasible reads and terminal EXIT.
    Neither is asserted equivalent to the frozen R20J API before source review.
    """
    if mode not in ('post_guard','joint_mask'):
        raise ValueError('unsupported selection mode')
    scores.validate(scene, state)
    best = scores.exit_value
    decision = scores.exit_action
    for index, q in scores.read_values:
        if mode == 'joint_mask' and not feasible_after(scene,state,index):
            continue
        if q > best + 1e-11:
            best, decision = q, f'READ({index})'
    if decision.startswith('READ('):
        i = int(decision[5:-1])
        if not feasible_after(scene, state, i):
            return 'EXIT(UNKNOWN)'
    return decision


def terminal_reward(scene: PublicScene, world: HiddenWorld, state: PublicState,
                    action: str) -> float:
    state.validate(scene)
    world.validate(scene)
    if action == 'EXIT(UNKNOWN)':
        return 0.30
    roles = {scene.sources[i].role for i, _ in state.observations}
    if not {'A','B'}.issubset(roles):
        raise ValueError('signed answer without complementary support')
    if action == 'EXIT(+1)':
        label = +1
    elif action == 'EXIT(-1)':
        label = -1
    else:
        raise ValueError('not a terminal action')
    return 1.0 if world.true_a * world.true_b == label else -1.0


def _read_index(move: str) -> int:
    if not (move.startswith('READ(') and move.endswith(')') and move[5:-1].isdigit()):
        raise ValueError('invalid READ action')
    return int(move[5:-1])


def execute(scene: PublicScene, world: HiddenWorld, initial: PublicState,
            policy: PublicPolicy, *, forced_first: str | None = None,
            selection_mode: str = 'post_guard') -> tuple[float, tuple[str, ...]]:
    """Realized reward FROM current state: terminal reward - FUTURE read costs.

    The already-incurred cost of initial.observations is never subtracted.
    """
    world.validate(scene)
    initial.validate(scene)
    state = initial
    future_cost = 0.0
    trace = []
    for _ in range(MAX_READS + 1):
        scores = policy.score(scene, state)
        scores.validate(scene, state)
        action = forced_first if not trace and forced_first is not None else choose(scene,state,scores,mode=selection_mode)
        trace.append(action)
        if action.startswith('EXIT('):
            return terminal_reward(scene,world,state,action) - future_cost, tuple(trace)
        i = _read_index(action)
        if i in {j for j, _ in state.observations} or not 0 <= i < len(scene.sources):
            raise ValueError('policy attempted illegal or duplicate read')
        if len(state.observations) >= scene.max_reads:
            raise ValueError('policy exceeded read budget')
        future_cost += scene.sources[i].cost
        state = state.append(scene,i,world.signs[i])
    raise RuntimeError('hard rollout depth exceeded')


def audit_one_episode(scene: PublicScene, world: HiddenWorld, policy: PublicPolicy,
                      *, family: str, train_seed: int, episode_id: int,
                      arm: str, mode: str = 'post_guard',
                      max_candidate_evaluations: int = 64) -> list[CounterfactualRecord]:
    """Paired observed-world alternatives under frozen continuation policy.

    Visits ONLY states actually reached by this policy. Alternative actions
    reuse the SAME hidden world for covariance reduction. Measurements from
    the same episode remain one statistical cluster.
    """
    world.validate(scene)
    state = PublicState()
    out=[]
    costs = 0.0
    forced_count = 0
    for depth in range(scene.max_reads + 1):
        scores = policy.score(scene,state)
        scores.validate(scene,state)
        if depth < scene.max_reads:
            exit_real = terminal_reward(scene,world,state,scores.exit_action)
            for i, pred in scores.read_values:
                if forced_count >= max_candidate_evaluations:
                    raise RuntimeError('counterfactual evaluation limit reached')
                forced_count += 1
                realized,_ = execute(scene,world,state,policy,
                                     forced_first=f'READ({i})',selection_mode=mode)
                out.append(CounterfactualRecord(
                    arm,family,train_seed,episode_id,depth,len(scene.sources),
                    scene.sources[i].cost,feasible_after(scene,state,i),
                    pred,scores.exit_value,realized,exit_real))
        move = choose(scene,state,scores,mode=mode)
        if move.startswith('EXIT('):
            return out
        idx = _read_index(move)
        costs += scene.sources[idx].cost
        state = state.append(scene,idx,world.signs[idx])
    raise RuntimeError('policy did not exit within read budget')
