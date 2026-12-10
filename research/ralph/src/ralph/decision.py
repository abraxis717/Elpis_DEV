"""Shared finite-horizon Bellman operator for RALPH (R9D).

    Q(a | b) = -C(a) + sum_o P(o | b, a) V(b (+) o)
    V(b)     = max( terminal(b), max_a Q(a | b) )

This is the recursion of the frozen RALPH phases AE, AG and AJ (``exact_plan``), which are
discrete, finite-state Bayesian problems, and of the BunnyNet acquisition controller, whose
beliefs are continuous linear-Gaussian sufficient states. Only the operator is shared. Each
problem supplies its own beliefs, action-outcome model, costs and terminal values; this
module knows nothing about worlds, Gaussian models or BunnyNet.

Problem protocol (duck-typed):

    key(b)          -> hashable memoization key
    terminal(b)     -> (value, label)      value of stopping now and the stop action's label
    actions(b)      -> sequence            feasible actions, in a deterministic order
    cost(b, a)      -> value               C(a)
    outcomes(b, a)  -> ((p, b'), ...)      the explicit action-outcome model, p > 0, sum p = 1
    label(a)        -> str

Values may be Fractions (exact) or floats. The operator performs the phase references'
operations in their order (q = -cost; q += p * V(b') per outcome; a candidate replaces the
incumbent only if q > best + tie_eps), so float problems reproduce them bit for bit and
Fraction problems are exact.

The myopic value J(a | b) = E[terminal(b (+) o)] - terminal(b) - C(a) is E[L(b) - L(b')] - C(a)
with L = -terminal. Its sign cannot see complementary actions (each useless alone, valuable
together); depth-k lookahead and the full recursion can. Both are provided, and so is exact
evaluation of a fixed policy, so baselines can be compared with the optimum exactly.

Budget: each memoized evaluation is one node. Exceeding ``max_nodes`` raises
PlanningExhausted. Callers report that as RESOURCE_EXHAUSTED, never as "nothing is worth doing".
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction

MAX_NODES = 20000
FLOAT_PROBABILITY_TOLERANCE = 1e-9


class PlanningExhausted(Exception):
    """The node budget ran out. This is resource exhaustion, not a decision."""

    def __init__(self, limit: int, observed: int):
        super().__init__(f"planning node budget {limit} exceeded ({observed})")
        self.limit, self.observed = limit, observed


class InvalidOutcomeModel(ValueError):
    """An action-outcome model whose probabilities are negative or do not sum to one."""


@dataclass(frozen=True)
class Plan:
    value: object
    action: str  # label of the chosen action, or of the terminal action when stopping is best
    choice: object | None  # the chosen action object; None means stop
    root_q: tuple  # ((action, Q), ...) for every feasible root action, in problem order
    terminal_value: object
    nodes: int
    depth: int | None  # None: full recursion; k: k-step lookahead


def _check_outcomes(outcomes) -> tuple:
    outcomes = tuple(outcomes)
    if not outcomes:
        raise InvalidOutcomeModel("an action must have at least one outcome")
    total = 0
    exact = True
    for p, _ in outcomes:
        if isinstance(p, bool) or not isinstance(p, (int, Fraction, float)):
            raise InvalidOutcomeModel(f"probability {p!r} is not a number")
        if p <= 0:
            raise InvalidOutcomeModel("outcome probabilities must be positive (drop impossible outcomes)")
        exact = exact and isinstance(p, (int, Fraction))
        total += p
    if exact and total != 1:
        raise InvalidOutcomeModel(f"probabilities sum to {total}, not 1")
    if not exact and abs(total - 1) > FLOAT_PROBABILITY_TOLERANCE:
        raise InvalidOutcomeModel(f"probabilities sum to {total!r}, not 1 within {FLOAT_PROBABILITY_TOLERANCE}")
    return outcomes


class _Recursion:
    def __init__(self, problem, max_nodes: int, tie_eps):
        if type(max_nodes) is not int or max_nodes < 1:
            raise ValueError("max_nodes must be a positive int")
        self.problem, self.max_nodes, self.tie_eps = problem, max_nodes, tie_eps
        self.memo: dict = {}
        self.nodes = 0

    def value(self, b, depth):
        k = (self.problem.key(b), depth)
        if k in self.memo:
            return self.memo[k]
        self.nodes += 1
        if self.nodes > self.max_nodes:
            raise PlanningExhausted(self.max_nodes, self.nodes)
        best = self.problem.terminal(b)[0]
        if depth is None or depth > 0:
            for a in self.problem.actions(b):
                q = self.q(b, a, None if depth is None else depth - 1)
                if q > best + self.tie_eps:
                    best = q
        self.memo[k] = best
        return best

    def q(self, b, a, depth):
        out = -self.problem.cost(b, a)
        for p, nb in _check_outcomes(self.problem.outcomes(b, a)):
            out += p * self.value(nb, depth)
        return out


def plan(problem, belief, *, max_nodes: int = MAX_NODES, tie_eps=0, depth: int | None = None) -> Plan:
    """Optimal action at ``belief`` by the full recursion (depth None) or k-step lookahead."""
    if depth is not None and (type(depth) is not int or depth < 0):
        raise ValueError("depth must be None or a nonnegative int")
    rec = _Recursion(problem, max_nodes, tie_eps)
    best, label = problem.terminal(belief)
    terminal_value = best
    choice = None
    root = []
    if depth is None or depth > 0:
        for a in problem.actions(belief):
            q = rec.q(belief, a, None if depth is None else depth - 1)
            root.append((a, q))
            if q > best + tie_eps:
                best, label, choice = q, problem.label(a), a
    return Plan(best, label, choice, tuple(root), terminal_value, rec.nodes, depth)


def one_step_values(problem, belief) -> tuple:
    """((a, J(a | b)), ...) with J = E[terminal(b')] - terminal(b) - C(a): the myopic criterion."""
    base = problem.terminal(belief)[0]
    out = []
    for a in problem.actions(belief):
        j = -problem.cost(belief, a)
        for p, nb in _check_outcomes(problem.outcomes(belief, a)):
            j += p * problem.terminal(nb)[0]
        out.append((a, j - base))
    return tuple(out)


def evaluate_policy(problem, belief, choose, *, max_nodes: int = MAX_NODES):
    """Exact expected value of a fixed policy under the problem's outcome model.

    ``choose(problem, b)`` returns an action from ``problem.actions(b)`` or None (stop and
    take the terminal action). Returns (value, nodes). Comparing this with ``plan(...).value``
    gives the exact optimality gap of a baseline under the declared model.
    """
    memo: dict = {}
    count = [0]

    def v(b):
        k = problem.key(b)
        if k in memo:
            return memo[k]
        count[0] += 1
        if count[0] > max_nodes:
            raise PlanningExhausted(max_nodes, count[0])
        a = choose(problem, b)
        if a is None:
            out = problem.terminal(b)[0]
        else:
            if a not in tuple(problem.actions(b)):
                raise ValueError(f"policy chose infeasible action {a!r}")
            out = -problem.cost(b, a)
            for p, nb in _check_outcomes(problem.outcomes(b, a)):
                out += p * v(nb)
        memo[k] = out
        return out

    return v(belief), count[0]
