"""Discriminative acquisition under a declared family of explanations (R10D).

Coordinates. A task has a target theta. Instruments on one shared calibration chain (the GROUP)
all carry the chain's common offset c. An independent reference does not: its own chain's offset is
covered by its declared bias bound. A reference standard of known value, measured on the chain,
carries c but not theta (the known value is subtracted at intake). In coordinates (theta, c) a
reading's design row is (1, 1), (1, 0) or (0, 1).

Competing explanations. The declared family (``explanations``) is the R10C family F1_cm written in
these coordinates:

* NC: no common offset (the restricted model c = 0) and every declaration holds.
* NC-s: no common offset, and field instrument s may violate its declaration arbitrarily.
* CM: the chain carries one unknown common offset, and every instrument's own declaration holds
  relative to it.

Under CM, readings that share the offset carry no information about theta unless something pins c:
an independent reference or a reference standard. Absolute common-mode bias is not identifiable
from observations that share it, however many there are. BunnyNet certifies this with a nullspace
witness.

Design-determined loss. There is no justified probability for which explanation holds. The biases
are known only up to their bounds, and the noise only through its declared variance. So the loss of
a design takes the worst case over all three. An explanation is *pinned* when its target is
identifiable and its alpha-interval's worst-case half-width (the bias bound plus the Chebyshev term)
is at most u_max. Then

    L(S) = the abstain loss   if some explanation is not pinned,
           the commit loss    if every explanation is pinned.

If some explanation is not pinned, no data outcome can certify the robust hull, because the hull
contains that explanation's interval. So the first case is exact. The second case is the best case
over the data: the explanations may still disagree. Discrimination between them happens at the
single data look, by BunnyNet's robust hull and its elimination test. Planning never reads values.
``DesignEvaluator.indistinguishable`` names the pairs of explanations that no test links: data on
which both survive can push their answers apart without limit.

J(a | S) = E[L(S) - L(S')] - C(a). The explicit outcome model is each instrument's declared success
probability. An instrument whose availability is not declared has no justified probability. Its
worst case is a failure (or a success that hurts), so under minimax it has no planning value. It is
excluded from planning, with a recorded reason.

The shared R9D operator (``ralph.decision``) gives the exact plan, depth-k lookahead (depth 1 is the
myopic J rule) and exact policy evaluation. The myopic rule cannot see complementary acquisitions,
each useless alone and sufficient together. The exact recursion can.

Entropy reduction is not task utility. ``EntropyPolicy`` maximizes Gaussian information gain under
a declared prior, about theta under NC (which ignores the common offset) or about (theta, c)
jointly. Neither sees the tolerance, the explanations that remain unpinned, or the cost.

Declaration ledger (``declaration_ledger``). After the final assessment every declaration gets one
status:

* CALLER_DECLARED: no evidence bears on it. It rests on the caller's word.
* UNVERIFIED: evidence exists, but no test in a surviving explanation could check it (no testable
  partner, not testable alone, or contested by a contradiction the family does not resolve).
* EVIDENCE_BACKED: tested without contradiction, but only against instruments on its own chain.
  Agreement within a chain cannot reveal an offset the chain shares, and it is never promoted.
* EXTERNALLY_CALIBRATED: tested without contradiction, at the declared level, against an instrument
  on another chain. For a chain: its offset is identifiable (an independent reference or a reference
  standard is in the evidence) and the certified interval of the offset contains zero. This is not a
  proof of correctness.
* REFUTED: every explanation that relies on the instrument was eliminated. For a chain: the
  certified interval of its offset excludes zero, so the chain's declarations (no common offset, every
  member within its own bound) are jointly contradicted. The test does not say which one failed.

``availability_ledger`` audits the outcome model after an episode: a declared success probability that
the attempts contradict (exact one-sided binomial tail at a stated level) is REFUTED. It is a
diagnostic. No policy reads it, and the planner stays exact only under the declared model.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from fractions import Fraction

from .bunnynet.contracts import (BOUNDED_SYSTEMATIC_PERTURBATION, INDEPENDENT_BLOCKS, KNOWN_COVARIANCE,
                                 LINEAR_MODEL, NO_SYSTEMATIC_PERTURBATION, ZERO_MEAN_NOISE, BiasModel,
                                 Disposition)
from .bunnynet.exact import ONE, ZERO, SpecificationError, q
from .bunnynet.governor import (AddEvidence, AddPartition, AdmissionQuery, BunnyNet, BunnyNetState,
                                EpistemicGovernor, ReviseModel, RevokeSource)
from .bunnynet.provenance import BlockProvenance
from .bunnynet.resources import Meter
from .bunnynet.robust import WIDE, Hypothesis, ModelFamily, RobustReport, derive_states, single_partition_stats
from .bunnynet.sufficient_state import EvidenceBlock
from .bunnynet.uncertainty import CoverageSpec
from .contracts import TerminalRewards
from .decision import PlanningExhausted

D = Disposition
SHARED_CHAIN = "GROUP"
SHARED_FIELD, INDEPENDENT_FIELD, STANDARD = (1, 1), (1, 0), (0, 1)
ROWS = (SHARED_FIELD, INDEPENDENT_FIELD, STANDARD)
NC_MODEL, NC_MAP, NC_TARGET = "no_common_offset", ((1,), (0,)), (1,)  # theta = gamma, c = 0
CM_MODEL, CM_TARGET, OFFSET_TARGET = "identity", (1, 0), (0, 1)
ASSUMPTIONS = (LINEAR_MODEL, KNOWN_COVARIANCE, ZERO_MEAN_NOISE, INDEPENDENT_BLOCKS, NO_SYSTEMATIC_PERTURBATION,
               BOUNDED_SYSTEMATIC_PERTURBATION)
FAMILY_KINDS = {  # kind: scope (what the family assumes about the world)
    "F1_CM": "NO_COMMON_OFFSET_AND_AT_MOST_ONE_VIOLATOR_OR_A_COMMON_OFFSET_AND_NO_VIOLATOR",
    "F1": "NO_COMMON_OFFSET_AND_AT_MOST_ONE_VIOLATOR",
    "NC_CM": "EVERY_DECLARATION_HOLDS_WITH_OR_WITHOUT_A_COMMON_OFFSET",
}
STATUSES = ("CALLER_DECLARED", "UNVERIFIED", "EVIDENCE_BACKED", "EXTERNALLY_CALIBRATED", "REFUTED")
VALUE_SCOPE = ("DESIGN_NECESSARY_LOSS: a design gets the commit reward when every explanation of the declared "
               "family is pinned (identifiable, with worst-case half-width within u_max over its bias bounds and "
               "every noise distribution with the declared variance), and the abstain reward otherwise. The second "
               "case is exact (no data outcome can certify). The first is the best case over the data (the "
               "explanations may still disagree). Values are exact under the declared rewards, costs and success "
               "probabilities, and they are model-relative")
EXCLUDED_UNDECLARED = ("AVAILABILITY_UNDECLARED: no justified success probability; under minimax the worst case "
                       "(a failure, or a success that does not help) gives the acquisition no planning value")


# --------------------------------------------------------------------------- declarations

@dataclass(frozen=True)
class Instrument:
    """A declared instrument. One reading has design row ``row`` on (theta, c), the declared variance
    and a bias within ``bias_bound`` (None: declared clean). ``success`` is the declared probability
    that an acquisition attempt delivers a reading. None means it is not declared."""

    name: str
    row: tuple
    chain: str
    variance: Fraction
    bias_bound: Fraction | None
    cost: Fraction
    success: Fraction | None
    justification: str = ""

    def __post_init__(self):
        if not isinstance(self.name, str) or not re.fullmatch(r"[A-Z]{2}", self.name):
            raise SpecificationError("instrument.name", "two uppercase letters")
        row = tuple(self.row)
        if row not in ROWS:
            raise SpecificationError("instrument.row", "(1, 1) shared-chain field, (1, 0) independent field "
                                                       "or (0, 1) reference standard")
        object.__setattr__(self, "row", row)
        if not isinstance(self.chain, str) or not self.chain:
            raise SpecificationError("instrument.chain", "non-empty str")
        if (row[1] == 1) != (self.chain == SHARED_CHAIN):
            raise SpecificationError("instrument.chain", f"rows that carry the common offset are on {SHARED_CHAIN}, "
                                                         "and only they are")
        v = q(self.variance, "instrument.variance")
        if v <= 0:
            raise SpecificationError("instrument.variance", "positive")
        object.__setattr__(self, "variance", v)
        if self.bias_bound is not None:
            b = q(self.bias_bound, "instrument.bias_bound")
            if b < 0:
                raise SpecificationError("instrument.bias_bound", "nonnegative or None")
            object.__setattr__(self, "bias_bound", b)
        c = q(self.cost, "instrument.cost")
        if c <= 0:
            raise SpecificationError("instrument.cost", "positive (a free acquisition could be repeated forever)")
        object.__setattr__(self, "cost", c)
        if self.success is not None:
            p = q(self.success, "instrument.success")
            if not ZERO < p <= ONE:
                raise SpecificationError("instrument.success", "in (0, 1], or None when not declared")
            object.__setattr__(self, "success", p)

    @property
    def field(self) -> bool:
        return self.row[0] == 1

    @property
    def bound(self) -> Fraction:
        return ZERO if self.bias_bound is None else self.bias_bound

    def provenance(self) -> BlockProvenance:
        if self.bias_bound is None:
            return BlockProvenance(clean=True)
        return BlockProvenance(bias=BiasModel(((1,),), self.bias_bound, self.justification or f"{self.name} declaration"))


def _check_instruments(instruments) -> tuple:
    instruments = tuple(instruments)
    if not instruments or any(not isinstance(i, Instrument) for i in instruments):
        raise SpecificationError("instruments", "a non-empty tuple of Instrument")
    names = [i.name for i in instruments]
    if len(set(names)) != len(names):
        raise SpecificationError("instruments", "duplicate instrument name")
    chains = [i.chain for i in instruments if i.chain != SHARED_CHAIN]
    if len(set(chains)) != len(chains):
        raise SpecificationError("instruments", "independent instruments need distinct chains (a second shared "
                                                "chain would carry an offset the model does not represent)")
    return instruments


# --------------------------------------------------------------------------- explanations

@dataclass(frozen=True)
class Explanation:
    name: str
    offset: str  # "ZERO": no common offset (restricted model); "FREE": the chain's offset is unknown
    revoked: tuple = ()  # instruments whose declarations the explanation does not rely on
    statement: str = ""

    def __post_init__(self):
        if self.offset not in ("ZERO", "FREE"):
            raise SpecificationError("explanation.offset", "ZERO or FREE")
        object.__setattr__(self, "revoked", tuple(self.revoked))

    @property
    def model(self) -> str:
        return NC_MODEL if self.offset == "ZERO" else CM_MODEL

    @property
    def target(self) -> tuple:
        return NC_TARGET if self.offset == "ZERO" else CM_TARGET

    def hypothesis(self) -> Hypothesis:
        return Hypothesis(self.name, tuple(RevokeSource(s) for s in self.revoked), self.statement, self.model,
                          self.target)


def explanations(kind: str, present, instruments) -> tuple:
    """The declared family for the instruments present in a design: a function of the design only."""
    if kind not in FAMILY_KINDS:
        raise SpecificationError("family.kind", f"one of {sorted(FAMILY_KINDS)}")
    instruments = _check_instruments(instruments)
    present = set(present)
    unknown = present - {i.name for i in instruments}
    if unknown:
        raise SpecificationError("family.present", f"undeclared instruments {sorted(unknown)}")
    out = [Explanation("NC", "ZERO", (), "no common offset; every declaration holds")]
    if kind in ("F1_CM", "F1"):
        out += [Explanation(f"NC-{i.name}", "ZERO", (i.name,),
                            f"no common offset; {i.name} may violate its declaration arbitrarily; the rest hold")
                for i in instruments if i.name in present and i.field]
    if kind in ("F1_CM", "NC_CM"):
        out.append(Explanation("CM", "FREE", (), "the shared chain carries one unknown common offset; every "
                                                 "instrument's own declaration holds relative to it"))
    return tuple(out)


def present_sources(state: BunnyNetState) -> tuple:
    return tuple(sorted({s for p in state.partitions if p.stream.block_ids() for s in p.sources}))


def build_family(state: BunnyNetState, kind: str, instruments, delta) -> ModelFamily:
    """The family of explanations for the evidence in ``state``, bound to that state."""
    present = present_sources(state)
    hyps = tuple(e.hypothesis() for e in explanations(kind, present, instruments))
    return ModelFamily(f"{kind}:{','.join(present)}", FAMILY_KINDS[kind], state.digest(), hyps, delta)


def design_state(readings, instruments, *, assumptions=ASSUMPTIONS) -> BunnyNet:
    """A live BunnyNet over (theta, c) holding ``readings`` ((instrument, index, value), ...). The restricted
    model "no_common_offset" (c = 0) is registered beside the identity model. Readings enter in declared
    instrument order, then index order, so the state does not depend on delivery order."""
    instruments = _check_instruments(instruments)
    by = {i.name: i for i in instruments}
    rank = {i.name: k for k, i in enumerate(instruments)}
    readings = tuple(readings)
    for r in readings:
        if r[0] not in by:
            raise SpecificationError("reading.source", f"undeclared instrument {r[0]!r}")
    bn = BunnyNet(2, assumptions=assumptions)
    out = bn.apply(ReviseModel(NC_MODEL, NC_MAP))
    if out.disposition is not D.COMMITTED:
        raise SpecificationError("design_state", f"model registration: {out.disposition.value}: {out.obligation}")
    for s in sorted({r[0] for r in readings}, key=rank.__getitem__):
        out = bn.apply(AddPartition(s))
        if out.disposition is not D.COMMITTED:
            raise SpecificationError("design_state", f"partition {s}: {out.disposition.value}: {out.obligation}")
    for s, idx, value in sorted(readings, key=lambda r: (rank[r[0]], r[1])):
        inst = by[s]
        block = EvidenceBlock(f"{s}:{idx}", s, (inst.row,), ((inst.variance,),), (q(value, "reading.value"),))
        out = bn.apply(AddEvidence(s, block, inst.provenance()))
        if out.disposition is not D.COMMITTED:
            raise SpecificationError("reading", f"{s}:{idx}: {out.disposition.value}: {out.obligation}")
    return bn


# --------------------------------------------------------------------------- design evaluator

@dataclass(frozen=True)
class ExplanationView:
    name: str
    identifiable: bool
    variance: Fraction | None = None
    bias: Fraction | None = None  # certified bound of the estimator's bias under the explanation's declarations
    pinned: bool = False
    weights: tuple = ()  # ((instrument, weight on its mean reading), ...) for the instruments the estimator uses
    testable: tuple = ()  # instruments whose evidence alone identifies the target: the elimination test's partitions
    offset: str = ""  # the explanation's offset assumption: ZERO or FREE


class DesignEvaluator:
    """Exact design-level view of every explanation of a design. It is a specialization of BunnyNet's
    assessment for instruments with one design row each on (theta, c), and general BunnyNet is its
    oracle in the tests. Pure. It receives counts per instrument, never values."""

    def __init__(self, instruments, kind: str, *, alpha, u_max, delta):
        self.instruments = _check_instruments(instruments)
        if kind not in FAMILY_KINDS:
            raise SpecificationError("family.kind", f"one of {sorted(FAMILY_KINDS)}")
        self.alpha, self.u_max, self.delta = q(alpha, "alpha"), q(u_max, "u_max"), q(delta, "delta")
        if not ZERO < self.alpha < ONE or not ZERO <= self.delta < ONE or self.alpha + self.delta >= ONE:
            raise SpecificationError("levels", "need 0 < alpha, 0 <= delta and alpha + delta < 1")
        if self.u_max < 0:
            raise SpecificationError("u_max", "nonnegative")
        self.kind = kind
        self.names = tuple(i.name for i in self.instruments)
        self._by = {i.name: i for i in self.instruments}
        self._cache: dict = {}

    def counts(self, mapping) -> tuple:
        """Counts aligned with the declared instruments, from {instrument: count}."""
        mapping = dict(mapping)
        unknown = set(mapping) - set(self.names)
        if unknown:
            raise SpecificationError("counts", f"undeclared instruments {sorted(unknown)}")
        out = tuple(mapping.get(s, 0) for s in self.names)
        if any(type(n) is not int or n < 0 for n in out):
            raise SpecificationError("counts", "nonnegative ints")
        return out

    def explain(self, counts) -> tuple:
        key = tuple(counts)
        if key not in self._cache:
            if len(key) != len(self.names) or any(type(n) is not int or n < 0 for n in key):
                raise SpecificationError("counts", "one nonnegative int per declared instrument")
            n = dict(zip(self.names, key))
            present = [s for s in self.names if n[s] > 0]
            self._cache[key] = tuple(self._view(e, n) for e in explanations(self.kind, present, self.instruments))
        return self._cache[key]

    def pinned(self, counts) -> bool:
        return all(v.pinned for v in self.explain(counts))

    def unpinned(self, counts) -> tuple:
        return tuple(v.name for v in self.explain(counts) if not v.pinned)

    def _view(self, e: Explanation, n: dict) -> ExplanationView:
        by = self._by
        kept = [s for s in self.names if n[s] > 0 and s not in e.revoked]
        lam = {s: Fraction(n[s]) / by[s].variance for s in kept}
        if e.offset == "ZERO":
            use = [s for s in kept if by[s].field]
            total = sum((lam[s] for s in use), ZERO)
            if total == 0:
                return ExplanationView(e.name, False, offset=e.offset)
            weights = {s: lam[s] / total for s in use}
            variance = ONE / total
            testable = tuple(use)
        else:
            g = sum((lam[s] for s in kept if by[s].row == SHARED_FIELD), ZERO)
            a = sum((lam[s] for s in kept if by[s].row == INDEPENDENT_FIELD), ZERO)
            t = sum((lam[s] for s in kept if by[s].row == STANDARD), ZERO)
            det = g * t + a * g + a * t  # det of the information matrix [[g + a, g], [g, g + t]]
            if det > 0:
                variance = (g + t) / det
                coef = {SHARED_FIELD: t / det, INDEPENDENT_FIELD: (g + t) / det, STANDARD: -g / det}
            elif a > 0:  # independent references only: theta identifiable, the offset is not
                variance = ONE / a
                coef = {SHARED_FIELD: ZERO, INDEPENDENT_FIELD: ONE / a, STANDARD: ZERO}
            else:
                return ExplanationView(e.name, False, offset=e.offset)
            weights = {s: lam[s] * coef[by[s].row] for s in kept}
            testable = tuple(s for s in kept if by[s].row == INDEPENDENT_FIELD)
        weights = tuple((s, w) for s, w in weights.items() if w != 0)
        bias = sum((abs(w) * by[s].bound for s, w in weights), ZERO)
        pinned = bias <= self.u_max and variance / self.alpha <= (self.u_max - bias) ** 2
        return ExplanationView(e.name, True, variance, bias, pinned, weights, testable, e.offset)

    def indistinguishable(self, counts) -> tuple:
        """Pairs of identifiable explanations that no elimination test links. Their answers differ by a
        functional of the data that is unbounded on the data where both survive, so the robust hull
        over them has no data-independent width. (The elimination test needs delta > 0 and the
        independence declaration, which ``ASSUMPTIONS`` makes.)"""
        views = [v for v in self.explain(counts) if v.identifiable]
        return tuple((a.name, b.name) for i, a in enumerate(views) for b in views[i + 1:] if not self._linked(a, b))

    def _linked(self, va: ExplanationView, vb: ExplanationView) -> bool:
        wa, wb = dict(va.weights), dict(vb.weights)
        nodes = set(wa) | set(wb) | set(va.testable) | set(vb.testable)
        parent = {x: x for x in nodes}

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        if self.delta > 0:
            for tested in (va.testable, vb.testable):
                for x in tested[1:]:
                    parent[find(x)] = find(tested[0])
        sums: dict = {}
        for x in nodes:
            r = find(x)
            sums[r] = sums.get(r, ZERO) + wa.get(x, ZERO) - wb.get(x, ZERO)
        return all(v == 0 for v in sums.values())


def information(instruments, counts, view: str, prior) -> Fraction:
    """det of the Gaussian posterior precision under a declared prior precision: about theta under the
    no-common-offset view ("NC"), or about (theta, c) jointly ("JOINT")."""
    g = a = t = ZERO
    for inst, n in zip(instruments, counts):
        lam = Fraction(n) / inst.variance
        if inst.row == SHARED_FIELD:
            g += lam
        elif inst.row == INDEPENDENT_FIELD:
            a += lam
        else:
            t += lam
    if view == "NC":
        return prior + g + a
    if view == "JOINT":
        return (prior + g + a) * (prior + g + t) - g * g
    raise SpecificationError("information.view", "NC or JOINT")


# --------------------------------------------------------------------------- decision problem

@dataclass(frozen=True)
class DesignBelief:
    counts: tuple  # readings per declared instrument
    spent: Fraction = ZERO
    attempts: int = 0  # recorded for reporting and round robin; the value does not depend on it


class CalibrationProblem:
    """``ralph.decision`` protocol over designs. Terminal values follow ``VALUE_SCOPE``; the outcome
    model is the declared success probabilities; values never enter."""

    def __init__(self, evaluator: DesignEvaluator, rewards: TerminalRewards, budget):
        if not isinstance(evaluator, DesignEvaluator):
            raise SpecificationError("evaluator", "DesignEvaluator required")
        if not isinstance(rewards, TerminalRewards):
            raise SpecificationError("rewards", "TerminalRewards required")
        self.budget = q(budget, "budget")
        if self.budget < 0:
            raise SpecificationError("budget", "nonnegative")
        self.evaluator, self.rewards = evaluator, rewards
        self.instruments = evaluator.instruments
        self.names = evaluator.names
        self._by = {i.name: i for i in self.instruments}
        self.plannable = tuple(i.name for i in self.instruments if i.success is not None)
        self.excluded = tuple((i.name, EXCLUDED_UNDECLARED) for i in self.instruments if i.success is None)

    def start(self, counts) -> DesignBelief:
        return DesignBelief(self.evaluator.counts(counts) if isinstance(counts, dict) else tuple(counts))

    def key(self, b: DesignBelief):
        return (b.counts, b.spent)

    def terminal(self, b: DesignBelief):
        if self.evaluator.pinned(b.counts):
            return self.rewards.commit, "ATTEMPT_CERTIFICATION"
        return self.rewards.abstain, "ABSTAIN"

    def actions(self, b: DesignBelief) -> tuple:
        return tuple(s for s in self.plannable if b.spent + self._by[s].cost <= self.budget)

    def cost(self, b: DesignBelief, s: str) -> Fraction:
        return self._by[s].cost

    def advance(self, b: DesignBelief, s: str, succeeded: bool) -> DesignBelief:
        counts = tuple(n + 1 if succeeded and name == s else n for name, n in zip(self.names, b.counts))
        return DesignBelief(counts, b.spent + self._by[s].cost, b.attempts + 1)

    def outcomes(self, b: DesignBelief, s: str) -> tuple:
        p = self._by[s].success
        if p is None:
            raise SpecificationError("outcomes", f"{s}: {EXCLUDED_UNDECLARED}")
        out = [(p, self.advance(b, s, True))]
        if p < 1:
            out.append((ONE - p, self.advance(b, s, False)))
        return tuple(out)

    @staticmethod
    def label(s: str) -> str:
        return f"ACQUIRE({s})"


def bundle_value(problem: CalibrationProblem, b: DesignBelief, bundle) -> tuple:
    """(VOI, J) of acquiring ``bundle`` (instrument names) without looking in between:
    VOI = E[terminal(after)] - terminal(b) and J = VOI - total cost, under the declared success model.
    The budget is not applied: this compares bundles, it is not a plan."""
    states = {b.counts: (ONE, b)}
    for s in bundle:
        nxt: dict = {}
        for w, x in states.values():
            for p, y in problem.outcomes(x, s):
                old = nxt.get(y.counts)
                nxt[y.counts] = (w * p + (old[0] if old else ZERO), y)
        states = nxt
    expected = sum((w * problem.terminal(x)[0] for w, x in states.values()), ZERO)
    voi = expected - problem.terminal(b)[0]
    return voi, voi - sum((problem.cost(b, s) for s in bundle), ZERO)


# --------------------------------------------------------------------------- baseline policies

class RoundRobinPolicy:
    """Fixed-order baseline: cycle through the plannable instruments in declared order while the budget allows."""
    name = "round_robin"

    def __init__(self):
        self.nodes = 0

    def choose(self, problem: CalibrationProblem, b: DesignBelief):
        acts = problem.actions(b)
        order = problem.plannable
        for j in range(len(order)):
            s = order[(b.attempts + j) % len(order)]
            if s in acts:
                return s
        return None

    def __call__(self, problem, b):
        return self.choose(problem, b)


class EntropyPolicy:
    """Uncertainty-only baseline: the largest Gaussian information gain det(P') / det(P) under a declared
    prior precision, about theta under NC ("NC") or about (theta, c) ("JOINT"). It ignores the tolerance,
    the explanations, the costs and the success probabilities, and acquires while the budget allows.
    Entropy reduction is not task value."""

    def __init__(self, view: str, prior_precision):
        if view not in ("NC", "JOINT"):
            raise SpecificationError("view", "NC or JOINT")
        self.view, self.prior = view, q(prior_precision, "prior_precision")
        if self.prior <= 0:
            raise SpecificationError("prior_precision", "positive")
        self.name = f"entropy_{view.lower()}"
        self.nodes = 0

    def choose(self, problem: CalibrationProblem, b: DesignBelief):
        base = information(problem.instruments, b.counts, self.view, self.prior)
        best, ratio = None, None
        for s in problem.actions(b):
            r = information(problem.instruments, problem.advance(b, s, True).counts, self.view, self.prior) / base
            if ratio is None or r > ratio:
                best, ratio = s, r
        return best

    def __call__(self, problem, b):
        return self.choose(problem, b)


@dataclass(frozen=True)
class DesignEpisode:
    policy: str
    steps: tuple  # ((instrument, succeeded), ...)
    final: DesignBelief
    stop: str  # STOPPED, NO_AFFORDABLE_ACTION or RESOURCE_EXHAUSTED: ...
    planning_nodes: int


def run_design_episode(problem: CalibrationProblem, policy, start: DesignBelief, acquire) -> DesignEpisode:
    """Run a policy. ``acquire(instrument) -> bool`` performs one attempt and reports only whether a reading
    arrived; the caller keeps the values. The policy sees beliefs (counts and spending) only."""
    b, steps, nodes0 = start, [], getattr(policy, "nodes", 0)
    while True:
        try:
            choice = policy.choose(problem, b)
        except PlanningExhausted as e:
            stop = f"RESOURCE_EXHAUSTED: {e}"
            break
        if choice is None:
            stop = "STOPPED" if problem.actions(b) else "NO_AFFORDABLE_ACTION"
            break
        if choice not in problem.actions(b):
            raise SpecificationError("policy", f"{policy.name} chose infeasible action {choice!r}")
        ok = bool(acquire(choice))
        steps.append((choice, ok))
        b = problem.advance(b, choice, ok)
    return DesignEpisode(policy.name, tuple(steps), b, stop, getattr(policy, "nodes", 0) - nodes0)


# --------------------------------------------------------------------------- declaration ledger

@dataclass(frozen=True)
class DeclarationStatus:
    subject: str  # an instrument, or "CHAIN:" + chain
    status: str
    basis: str
    partners: tuple = ()  # instruments it was tested against in surviving explanations (chains: the references)
    interval: tuple | None = None  # chains: the certified interval of the offset
    witness: tuple | None = None  # chains: BunnyNet's nullspace witness when the offset is not identifiable


def declaration_ledger(state: BunnyNetState, family: ModelFamily, report: RobustReport, instruments, *,
                       alpha) -> tuple:
    """One status per declared instrument and one for the shared chain, from the final evidence and its robust
    report. Pure. Values enter only through BunnyNet's assessments and the report's tests."""
    if not isinstance(state, BunnyNetState) or not isinstance(family, ModelFamily) or \
            not isinstance(report, RobustReport):
        raise SpecificationError("ledger", "BunnyNetState, ModelFamily and RobustReport required")
    if report.family_digest != family.digest() or report.base_digest != state.digest():
        raise SpecificationError("ledger", "the report was not issued for this state and family")
    if report.disposition in ("INVALID_SPECIFICATION", "REJECTED_STALE"):
        raise SpecificationError("ledger", f"no ledger for a {report.disposition} report")
    instruments = _check_instruments(instruments)
    by = {i.name: i for i in instruments}
    states, failures = derive_states(state, family)
    if failures:
        raise SpecificationError("ledger", "; ".join(failures))
    pid_sources = {p.pid: tuple(sorted(p.sources)) for p in state.partitions if p.stream.block_ids()}
    present = {s for ss in pid_sources.values() for s in ss}
    if present - set(by):
        raise SpecificationError("ledger", f"undeclared sources {sorted(present - set(by))}")
    results = {r.name: r for r in report.results}
    survivors = {name for name, r in results.items() if not r.eliminated}
    test_on = family.delta > 0 and INDEPENDENT_BLOCKS in state.assumptions
    cache, tested = {}, {}
    for h in family.hypotheses:
        pids = tuple(sorted(single_partition_stats(states[h.name], h.model, h.target, cache))) if test_on else ()
        tested[h.name] = pids if len(pids) >= 2 else ()
    keeps = {s: tuple(h.name for h in family.hypotheses if states[h.name].source_partition(s) is not None)
             for s in present}
    refuted = {s for s in present if survivors and keeps[s] and not set(keeps[s]) & survivors}
    contested = set()
    for r in report.results:
        for p1, p2 in r.edges:
            a, b = set(pid_sources.get(p1, ())), set(pid_sources.get(p2, ()))
            if not b <= refuted:
                contested |= a
            if not a <= refuted:
                contested |= b
    out = []
    for inst in instruments:
        s = inst.name
        if s not in present:
            out.append(DeclarationStatus(s, "CALLER_DECLARED", "no evidence from this instrument; the declaration "
                                                               "rests on the caller"))
            continue
        if s in refuted:
            out.append(DeclarationStatus(s, "REFUTED", f"every explanation that relies on it was eliminated at level "
                                                       f"delta={family.delta}: {','.join(keeps[s])}"))
            continue
        pid = state.source_partition(s)
        partners = tuple(sorted({x for name in survivors if pid in tested[name]
                                 for p in tested[name] if p != pid for x in pid_sources[p]}))
        if not survivors:
            status, basis = "UNVERIFIED", "FAMILY_REFUTED: every explanation was eliminated; the scope is in doubt"
        elif s in contested:
            status, basis = "UNVERIFIED", "CONTESTED: involved in a contradiction that the family does not resolve"
        elif not partners:
            status, basis = "UNVERIFIED", ("NOT_TESTED: no surviving explanation tests it against a partner (it is "
                                           "not testable alone, or it has no testable partner)")
        elif any(by[x].chain != inst.chain for x in partners):
            ext = ",".join(x for x in partners if by[x].chain != inst.chain)
            status, basis = "EXTERNALLY_CALIBRATED", (f"tested without contradiction at level delta={family.delta} "
                                                      f"against instruments on other chains: {ext}; not a proof of "
                                                      "correctness")
        else:
            status, basis = "EVIDENCE_BACKED", (f"tested without contradiction only within its own chain "
                                                f"({inst.chain}); agreement within a chain cannot reveal an offset "
                                                "the chain shares")
        out.append(DeclarationStatus(s, status, basis, partners))
    out.extend(_chain_status(state, instruments, present, alpha))
    return tuple(out)


def _chain_status(state: BunnyNetState, instruments, present, alpha) -> tuple:
    members = [i for i in instruments if i.chain == SHARED_CHAIN]
    if not members:
        return ()
    subject = "CHAIN:" + SHARED_CHAIN
    if not any(i.name in present for i in members):
        return (DeclarationStatus(subject, "CALLER_DECLARED", "no evidence from the chain; its calibration rests on "
                                                              "the caller"),)
    refs = tuple(i.name for i in instruments if i.name in present and i.row in (INDEPENDENT_FIELD, STANDARD))
    alpha = q(alpha, "alpha")
    rep = EpistemicGovernor().assess(state, AdmissionQuery(CM_MODEL, OFFSET_TARGET, WIDE,
                                                           CoverageSpec("CHEBYSHEV", alpha)), Meter(state.policy))
    if rep.disposition is D.NONIDENTIFIABLE_CERTIFIED:
        return (DeclarationStatus(subject, "UNVERIFIED", "the common offset is not identifiable: every observation "
                                  "that carries it shares it, and no independent reference or reference standard is "
                                  "in the evidence", refs, None, tuple(rep.witness or ())),)
    if rep.disposition is not D.ADMITTED or rep.estimate is None:
        return (DeclarationStatus(subject, "UNVERIFIED", f"the offset could not be bounded: "
                                                         f"{rep.disposition.value}: {rep.obligation}", refs),)
    lo, hi = rep.estimate - rep.radius_upper, rep.estimate + rep.radius_upper
    if lo <= 0 <= hi:
        return (DeclarationStatus(subject, "EXTERNALLY_CALIBRATED",
                                  f"offset bounded against {','.join(refs)} at level alpha={alpha}: |c| <= "
                                  f"{max(-lo, hi)}; consistent with no common offset, conditional on the "
                                  "references' own declarations", refs, (lo, hi)),)
    return (DeclarationStatus(subject, "REFUTED", f"the chain's declarations (no common offset, every member within its "
                                                  f"own bound) are jointly contradicted at level alpha={alpha} against "
                                                  f"{','.join(refs)}: a common offset or a member outside its bound; "
                                                  "conditional on the references' own declarations", refs, (lo, hi)),)


def statuses(ledger) -> dict:
    return {d.subject: d.status for d in ledger}


def binomial_tail(n: int, f: int, p_fail) -> Fraction:
    """P(at least f failures in n independent attempts that each fail with probability p_fail), exact."""
    p_fail = q(p_fail, "p_fail")
    if type(n) is not int or type(f) is not int or not 0 <= f <= n or not ZERO <= p_fail <= ONE:
        raise SpecificationError("binomial_tail", "0 <= f <= n ints and p_fail in [0, 1]")
    out, coef = ZERO, 1
    for k in range(n + 1):
        if k >= f:
            out += coef * p_fail ** k * (ONE - p_fail) ** (n - k)
        coef = coef * (n - k) // (k + 1)
    return out


def availability_ledger(steps, instruments, *, level) -> tuple:
    """One status per declared instrument for its declared availability, from the attempts of an episode
    ((instrument, delivered), ...). Diagnostic: no policy reads it. The test is the exact one-sided binomial
    tail: REFUTED when P(at least the observed failures | the declared success probability) <= level. A
    declaration that the attempts did not contradict is EVIDENCE_BACKED, which is consistency, not verification."""
    instruments = _check_instruments(instruments)
    level = q(level, "level")
    if not ZERO < level < ONE:
        raise SpecificationError("level", "in (0, 1)")
    names = {i.name for i in instruments}
    tried, failed = {}, {}
    for s, ok in steps:
        if s not in names:
            raise SpecificationError("steps", f"undeclared instrument {s!r}")
        tried[s] = tried.get(s, 0) + 1
        failed[s] = failed.get(s, 0) + (not ok)
    out = []
    for inst in instruments:
        s, n, f = inst.name, tried.get(inst.name, 0), failed.get(inst.name, 0)
        subject = "AVAILABILITY:" + s
        if inst.success is None:
            out.append(DeclarationStatus(subject, "UNVERIFIED", f"availability not declared; excluded from planning; "
                                                                f"{n - f} of {n} attempts delivered"))
        elif n == 0:
            out.append(DeclarationStatus(subject, "CALLER_DECLARED", "no attempt; the declared availability rests on "
                                                                     "the caller"))
        else:
            tail = binomial_tail(n, f, ONE - inst.success)
            if tail <= level:
                out.append(DeclarationStatus(subject, "REFUTED", f"{f} failures in {n} attempts; P(at least {f} | "
                                                                 f"success {inst.success}) = {tail} <= {level}"))
            else:
                out.append(DeclarationStatus(subject, "EVIDENCE_BACKED", f"{f} failures in {n} attempts; P(at least "
                                                                         f"{f} | success {inst.success}) = {tail} > "
                                                                         f"{level}; consistent, not verified"))
    return tuple(out)


__all__ = ["ASSUMPTIONS", "CM_MODEL", "CM_TARGET", "CalibrationProblem", "DeclarationStatus", "DesignBelief",
           "DesignEpisode", "DesignEvaluator", "EXCLUDED_UNDECLARED", "EntropyPolicy", "Explanation",
           "ExplanationView", "FAMILY_KINDS", "INDEPENDENT_FIELD", "Instrument", "NC_MAP", "NC_MODEL", "NC_TARGET",
           "OFFSET_TARGET", "ROWS", "RoundRobinPolicy", "SHARED_CHAIN", "SHARED_FIELD", "STANDARD", "STATUSES",
           "VALUE_SCOPE", "availability_ledger", "binomial_tail", "build_family", "bundle_value", "declaration_ledger",
           "design_state", "explanations",
           "information", "present_sources", "run_design_episode", "statuses"]
