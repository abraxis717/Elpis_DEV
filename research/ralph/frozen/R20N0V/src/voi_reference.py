"""Independent, OFFLINE-only exact Bayes/VOI reference for the C1 A*B toy task.

Never import this into a production RALPH policy or inference path.
No private latent truth is represented in PublicScene or PublicState.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from math import exp, isfinite, log, tanh
from typing import Literal

MAX_SOURCES = 16
MAX_READS = 4
UNKNOWN_REWARD = 0.30
TIE_EPSILON = 1e-11

Role = Literal["A", "B", "N"]


@dataclass(frozen=True)
class PublicSource:
    role: Role
    reliability: float
    cost: float

    def __post_init__(self) -> None:
        if self.role not in ("A", "B", "N"):
            raise ValueError("role must be A/B/N")
        if not isfinite(self.reliability) or not 0.5 <= self.reliability <= 1.0:
            raise ValueError("reliability must be finite and within [0.5,1]")
        if not isfinite(self.cost) or self.cost < 0:
            raise ValueError("cost must be finite and nonnegative")


@dataclass(frozen=True)
class PublicScene:
    sources: tuple[PublicSource, ...]
    max_reads: int = MAX_READS

    def __post_init__(self) -> None:
        if not 1 <= len(self.sources) <= MAX_SOURCES:
            raise ValueError("source count outside 1..16")
        if not 0 <= self.max_reads <= MAX_READS:
            raise ValueError("read budget outside 0..4")


@dataclass(frozen=True)
class PublicState:
    # (source index, observed sign), sorted by source index; sign is never an unread value.
    observations: tuple[tuple[int, int], ...] = ()

    def validate(self, scene: PublicScene) -> None:
        indices = [i for i, _ in self.observations]
        if indices != sorted(set(indices)):
            raise ValueError("observations must have unique sorted indices")
        if len(indices) > scene.max_reads:
            raise ValueError("more reads than permitted")
        for idx, sign in self.observations:
            if idx < 0 or idx >= len(scene.sources) or sign not in (-1, +1):
                raise ValueError("invalid observation")

    def append(self, scene: PublicScene, idx: int, sign: int) -> PublicState:
        if idx < 0 or idx >= len(scene.sources) or sign not in (-1, +1):
            raise ValueError("invalid read")
        if any(i == idx for i, _ in self.observations):
            raise ValueError("source already observed")
        result = PublicState(tuple(sorted((*self.observations, (idx, sign)))))
        result.validate(scene)
        return result


def _posterior_mean(role: Role, scene: PublicScene, state: PublicState) -> float:
    plus_log, minus_log = 0.0, 0.0
    for i, sign in state.observations:
        src = scene.sources[i]
        if src.role != role:
            continue
        pp = src.reliability if sign == +1 else 1.0 - src.reliability
        pm = 1.0 - pp
        plus_log += log(pp) if pp else float("-inf")
        minus_log += log(pm) if pm else float("-inf")
    if plus_log == minus_log == float("-inf"):
        raise ValueError("logically impossible observations (contradictory perfect sources)")
    if plus_log == float("-inf"):
        return -1.0
    if minus_log == float("-inf"):
        return +1.0
    return tanh((plus_log - minus_log) / 2.0)


def posterior(scene: PublicScene, state: PublicState) -> tuple[float, float, float]:
    state.validate(scene)
    ma = _posterior_mean("A", scene, state)
    mb = _posterior_mean("B", scene, state)
    return (ma, mb, ma * mb)


def expected_terminal(scene: PublicScene, state: PublicState) -> tuple[float, str]:
    ma, mb, my = posterior(scene, state)
    observed_roles = {scene.sources[i].role for i, _ in state.observations}
    if "A" in observed_roles and "B" in observed_roles and abs(my) > UNKNOWN_REWARD + TIE_EPSILON:
        return (abs(my), "EXIT(+1)" if my > 0 else "EXIT(-1)")
    return (UNKNOWN_REWARD, "EXIT(UNKNOWN)")


def feasible_after(scene: PublicScene, state: PublicState, index: int) -> bool:
    state.validate(scene)
    read_idxs = {i for i, _ in state.observations}
    if index in read_idxs or not 0 <= index < len(scene.sources) or len(read_idxs) >= scene.max_reads:
        return False
    supported = {scene.sources[i].role for i in read_idxs | {index}}
    missing = {"A", "B"} - supported
    remaining = scene.max_reads - len(read_idxs) - 1
    available = {src.role for j, src in enumerate(scene.sources) if j not in read_idxs and j != index}
    return missing.issubset(available) and len(missing) <= remaining


def predictive_sign_probability(scene: PublicScene, state: PublicState, index: int) -> float:
    """P(unread sign=+1 | only public observations)."""
    if index < 0 or index >= len(scene.sources) or index in {i for i, _ in state.observations}:
        raise ValueError("index must denote unread source")
    src = scene.sources[index]
    if src.role == "N":
        return 0.5
    ma, mb, _ = posterior(scene, state)
    m = ma if src.role == "A" else mb
    return 0.5 * (1.0 + (2.0 * src.reliability - 1.0) * m)


@dataclass(frozen=True)
class ExactDecision:
    value: float
    choice: str
    exit_value: float
    exit_choice: str
    read_q: tuple[tuple[int, float], ...]
    visited_states: int


class ExactVOI:
    """Exact finite-horizon Bayes-optimal offline planner.

    Computes conditional expected value from the current state WITHOUT sunk costs.
    Budgeted by max_nodes. Intended only as a diagnostic/teacher, never deployed.
    """

    def __init__(self, scene: PublicScene, max_nodes: int = 80000):
        self.scene = scene
        if not 1 <= max_nodes <= 100000:
            raise ValueError("max_nodes outside [1,100000]")
        self.max_nodes = max_nodes
        self.nodes = 0

    def solve(self, state: PublicState = PublicState()) -> ExactDecision:
        state.validate(self.scene)
        self.nodes = 0
        sources = self.scene.sources
        scene = self.scene

        @lru_cache(maxsize=100000)
        def v(obs: tuple[tuple[int, int], ...]) -> float:
            self.nodes += 1
            if self.nodes > self.max_nodes:
                raise RuntimeError("OFFLINE exact VOI node budget exhausted")
            st = PublicState(obs)
            stop_val, _ = expected_terminal(scene, st)
            best = stop_val
            if len(obs) >= scene.max_reads:
                return best
            read = {i for i, _ in obs}
            ma, mb, _ = posterior(scene, st)
            for i, src in enumerate(sources):
                if i in read or not feasible_after(scene, st, i):
                    continue
                m = ma if src.role == "A" else mb if src.role == "B" else 0.0
                pp = 0.5 * (1.0 + (2.0 * src.reliability - 1.0) * m)
                q = -src.cost
                if pp > 0:
                    q += pp * v(tuple(sorted((*obs, (i, +1)))))
                if pp < 1:
                    q += (1 - pp) * v(tuple(sorted((*obs, (i, -1)))))
                if q > best + TIE_EPSILON:
                    best = q
            return best

        exit_val, exit_action = expected_terminal(scene, state)
        read = {i for i, _ in state.observations}
        candidates = []
        if len(read) < scene.max_reads:
            for i, src in enumerate(sources):
                if i in read or not feasible_after(scene, state, i):
                    continue
                p = predictive_sign_probability(scene, state, i)
                next_pos = state.append(scene, i, +1)
                next_neg = state.append(scene, i, -1)
                q = -src.cost + (p * v(next_pos.observations) if p else 0.0) + ((1-p) * v(next_neg.observations) if p < 1 else 0.0)
                candidates.append((i, q))
        best_v, best_choice = exit_val, exit_action
        for i, q in candidates:
            if q > best_v + TIE_EPSILON:
                best_v, best_choice = q, f"READ({i})"
        return ExactDecision(best_v, best_choice, exit_val, exit_action, tuple(candidates), self.nodes)
