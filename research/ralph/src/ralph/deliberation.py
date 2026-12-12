"""R11D: outcome-conditioned deliberation over an explicit reasoning state.

R10D planned over designs (counts per instrument) with a design-necessary loss: the commit reward when
every explanation of the declared family is pinned, the abstain reward otherwise. The second case is
exact; the first is the best case over the data, because the explanations may still disagree, and the
robust hull then fails. On held-out tasks at u_max 3 the exact plan under that loss lost 5.51 per task
against doing nothing. This module plans over what is actually observed and scores each leaf with the
actual BunnyNet admission. It does not add search depth to the R10D loss.

Reasoning state (``ReasoningState``, ``StateContract``)
--------------------------------------------------------
The primary state holds what the agent has observed and done: the task declaration, the retained
readings, the diagnostic reports, the attempts and the spending. ``contract()`` derives the brief's
eight components deterministically: task, retained_evidence, plausible_models (the declared family's
hypotheses that the reports leave), authority_state (per source: what supports its declaration, and its
availability, which separates UNKNOWN from KNOWN_UNAVAILABLE), uncertainty (BunnyNet's robust admission
of the retained evidence), outstanding_obligations, available_actions (with the reason for every masked
action) and remaining_budget. There is no simulator truth in it. ``transition(S, a, o)`` is the only way
to a successor; it checks the action against the mask and the observation against the action, and it
raises ``TransitionRejected`` otherwise (states are immutable, so the old state survives a rejection).
Evidence reaches BunnyNet only through its own transitions (AddPartition, AddEvidence, RevokeSource),
and a commitment only through ``robust_assess`` followed by ``verify_robust``.

Declared outcome model (``DeclaredModel``)
-------------------------------------------
A reading from source s is y = theta + b_z(s) + e. The noise e has a declared discrete, zero-mean pmf
(part of the task, like R10D's declared success probabilities). The scenario z is drawn from a finite
declared set: no violator, or one suspect s off by a fault f from the declared fault set (b_z(s) = f).
Diagnostics report the violator among their subjects, or NONE; the declared model makes them exact.
Delivery is transient (each attempt delivers with the declared probability) or persistent (the source is
up or down for the whole episode, and the first attempt reveals which).

There is no prior on theta. The problem is invariant under translating theta and every reading by the
same integer, and every policy here acts on the translation-invariant configuration (the readings
relative to the smallest one). Conditional on the configuration, the distribution of theta minus any
reading is the flat-prior posterior (Pitman's conditional argument for location families), and it does
not depend on theta. So the outcome probabilities and P(theta in the hull | configuration) are exact
frequentist quantities under the declared noise and scenario model. The first reading carries no
information and fixes the frame (canonical value 0).

The scenario probabilities are declared per task (``TaskSpec.prior``). The Bayes planner uses them. The
robust planner does not: it treats the declared scenario set as an ambiguity set. The evaluation
generator lives in the bench and is a different object. In the well-specified worlds it draws from the
declared model; in the misspecified worlds it does not.

Terminal utility
----------------
U_stop(S) = max(U_commit(S), R_a) if BunnyNet's robust admission of S's evidence under S's plausible family
certifies the hull at the policy's level, and R_a otherwise. U_commit = R_c P - L_w (1 - P), where P is the
probability that theta lies in the certified hull: the exact posterior mixture (Bayes), the minimum over
the scenarios consistent with S (robust), or the certificate's nominal 1 - (alpha + delta) when no declared
scenario is consistent (the outcome model is refuted; the planner then stops acquiring). So the leaf value
carries delivery, the measured outcomes, agreement or disagreement of the explanations, elimination, the
tolerance, the remaining costs and the risk of a false commitment. A policy may abstain where BunnyNet
certifies (the risk is too high). It can never commit where BunnyNet does not.

Bellman recursion
-----------------
V(S) = max(U_stop(S), max_a [-C(a) + E_o V(T(S, a, o))]) (Bayes), the R9D operator's recursion
(``ralph.decision``; its ``plan`` is the oracle for the root value in the tests).

Robust objective and rectangularity
-----------------------------------
Q_R(S, a) = -C(a) + min over z consistent with S of E_{o ~ P(. | S, a, z)} V_R(T(S, a, o)). This recursion
lets nature choose a scenario again at every step among those still consistent with the history (an
s-rectangular ambiguity set). The world fixes one scenario per episode, which is not rectangular. Nature
with re-choice can imitate any fixed scenario, so V_R is a lower bound on the fixed-scenario max-min value
max_pi min_z V_z^pi (deterministic policies). It is not claimed to equal it. ``pareto_maxmin`` computes the
fixed-scenario value exactly on small instances (Pareto sets of per-scenario value vectors), and the gap is
reported. For any declared prior q, V_Bayes(q) >= max_pi min_z V_z^pi >= V_R.

Adaptivity allocation
---------------------
R9 and R10 kept acquisition decisions value-blind (design-determined, placeholder zeros), so a fixed-time
interval stayed valid at the single data look. An outcome-conditioned policy reads values, and then the
final design depends on the noise. Couple each source's readings to an independent stream (the k-th
delivered reading of s is the k-th element of its stream; delivery and reports are independent of the
noise given the scenario). Every committing leaf uses stream prefixes, so the event "commit and miss" lies
in the union, over the (design, family) pairs at which the policy can commit, of the event that the
fixed-design robust procedure certifies and misses; each has probability at most alpha_d + delta_d. A
value-adaptive policy therefore plans and certifies at (alpha/K, delta/K) and is valid only if its policy
tree (under the declared support) commits at no more than K distinct (design, family) pairs. The pair set
is fixed before any reading is acquired, and a commitment at a pair outside it is refused online
(ADAPTIVITY_SET_EXCEEDED). A value-blind policy (decisions on delivery and reports only) has one
committing design per realization of the delivery and report streams and certifies at (alpha, delta). The
whole-tree count used here is conservative.

Planners and baselines (``POLICIES``)
------------------------------------
Value-blind, at (alpha, delta): no_acquisition; direct_threshold (the first available acquisition in
declared order until the design is pinned, the R10 stopping rule); fixed_sequence (round robin over every
action while the budget allows); cheapest_first; entropy (largest precision gain per cost about theta
under NC, until NC alone is pinned); r10d_design_necessary (the R10D exact plan under the design-necessary
loss, with its transient availability model); design_exact (the exact value-blind plan: R10D's loss
replaced by the actual admission probability of each design, and diagnostics allowed).
Value-adaptive, with the K ladder: greedy (depth-1 lookahead under the R11D objective); oc_exact (the best
of design_exact and the exact outcome-conditioned plan at each valid K); robust (the rectangular robust
plan, likewise); bounded (depth-2 lookahead; the lower bound is the value of a feasible policy that stops
at the horizon, the upper bound uses max(U_stop, R_c - c_min) at the horizon, and the gap is reported).

Resources
---------
Every search has a node budget. Exhausting it ends the episode with RESOURCE_EXHAUSTED and an abstention;
it is never reported as an optimal decision. A plan that exhausts its budget is charged and not repeated:
every later episode of the specification abstains at once. Nodes (search expansions, and the states the
policy-tree walks visit to fix the committing set), terminal evaluations (distinct admission requests),
latency, cache sizes and retained state bytes are metered. Compute enters net utility through a declared
price per unit (one unit per node, ``ADMISSION_UNITS`` per terminal evaluation).

Claim boundaries: values are exact under the declared rewards, costs, noise, scenario and availability
model, and model-relative. The operators are deterministic and hand-specified; nothing here is learned,
and nothing touches the Tower.
"""
from __future__ import annotations

import re
import time
from collections import ChainMap
from dataclasses import dataclass
from fractions import Fraction

from .bunnynet.contracts import (INDEPENDENT_BLOCKS, KNOWN_COVARIANCE, LINEAR_MODEL, NO_SYSTEMATIC_PERTURBATION,
                                 ZERO_MEAN_NOISE)
from .bunnynet.exact import ONE, ZERO, SpecificationError, canonical, digest, q
from .bunnynet.governor import AddEvidence, AddPartition, BunnyNet, RevokeSource
from .bunnynet.provenance import BlockProvenance
from .bunnynet.robust import Hypothesis, ModelFamily, robust_assess, verify_robust
from .bunnynet.uncertainty import sqrt_interval
from .bunnynet.sufficient_state import EvidenceBlock
from .decision import InvalidOutcomeModel, PlanningExhausted

ASSUMPTIONS = (LINEAR_MODEL, KNOWN_COVARIANCE, ZERO_MEAN_NOISE, INDEPENDENT_BLOCKS, NO_SYSTEMATIC_PERTURBATION)
SCOPES = {
    "AT_MOST_ONE": "AT_MOST_ONE_SUSPECT_VIOLATES_ITS_DECLARATION_AND_EVERY_OTHER_DECLARATION_HOLDS",
    "EXACTLY_ONE": "EXACTLY_ONE_SUSPECT_VIOLATES_ITS_DECLARATION_AND_EVERY_OTHER_DECLARATION_HOLDS",
    "DECLARATIONS_ACCEPTED": "EVERY_DECLARATION_HOLDS: no source is treated as a possible violator",
}
ACQUISITION_OPS = ("ACQUIRE", "RETRIEVE")
DIAGNOSTIC_OPS = ("DIAGNOSE", "REQUEST_CALIBRATION")
NONE = "NONE"
MAX_NODES = 200000
ADMISSION_UNITS = 50  # compute units charged per terminal evaluation (about 50 planner nodes on dev timing)
_NAME = re.compile(r"[A-Z][A-Z0-9]{1,3}")


# --------------------------------------------------------------------------- declarations

@dataclass(frozen=True)
class Noise:
    """A declared discrete noise distribution on the integers with mean zero."""

    pmf: tuple  # ((value, probability), ...)

    def __post_init__(self):
        items = []
        for v, p in self.pmf:
            if type(v) is not int:
                raise SpecificationError("noise.value", "int")
            p = q(p, "noise.probability")
            if p <= 0:
                raise SpecificationError("noise.probability", "positive (drop impossible values)")
            items.append((v, p))
        items.sort()
        if not items or len({v for v, _ in items}) != len(items):
            raise SpecificationError("noise.pmf", "non-empty, distinct values")
        if sum(p for _, p in items) != 1:
            raise SpecificationError("noise.pmf", "probabilities sum to 1")
        if sum(v * p for v, p in items) != 0:
            raise SpecificationError("noise.pmf", "zero mean")
        object.__setattr__(self, "pmf", tuple(items))

    @property
    def variance(self) -> Fraction:
        return sum((v * v * p for v, p in self.pmf), ZERO)

    @property
    def support(self) -> tuple:
        return tuple(v for v, _ in self.pmf)

    def p(self, v: int) -> Fraction:
        for x, p in self.pmf:
            if x == v:
                return p
        return ZERO


PRECISE = Noise(((-1, Fraction(1, 4)), (0, Fraction(1, 2)), (1, Fraction(1, 4))))  # variance 1/2
COARSE = Noise(((-2, Fraction(1, 4)), (0, Fraction(1, 2)), (2, Fraction(1, 4))))  # variance 2


@dataclass(frozen=True)
class Source:
    """A declared evidence source. ``variance`` is what BunnyNet is told; it must bound the declared noise
    variance, so Chebyshev coverage holds under the declared model. ``success`` is the declared delivery
    probability (None: not declared, and the source is masked). ``persistent``: the source is up or down
    for the episode. ``suspect``: the declared scenario model allows this source to violate its declaration.
    ``capacity``: deliveries available (an archived record has one). ``op``: ACQUIRE (a physical measurement)
    or RETRIEVE (a computational operator that loads an archived record)."""

    name: str
    cost: Fraction
    variance: Fraction
    noise: Noise
    success: Fraction | None = ONE
    persistent: bool = False
    suspect: bool = False
    capacity: int | None = None
    op: str = "ACQUIRE"

    def __post_init__(self):
        if not isinstance(self.name, str) or not _NAME.fullmatch(self.name) or self.name == NONE:
            raise SpecificationError("source.name", "2-4 uppercase letters or digits, starting with a letter")
        c = q(self.cost, "source.cost")
        if c <= 0:
            raise SpecificationError("source.cost", "positive")
        object.__setattr__(self, "cost", c)
        v = q(self.variance, "source.variance")
        if not isinstance(self.noise, Noise):
            raise SpecificationError("source.noise", "Noise")
        if v < self.noise.variance:
            raise SpecificationError("source.variance", "must bound the declared noise variance")
        object.__setattr__(self, "variance", v)
        if self.success is not None:
            p = q(self.success, "source.success")
            if not ZERO < p <= ONE:
                raise SpecificationError("source.success", "in (0, 1], or None")
            object.__setattr__(self, "success", p)
        if type(self.persistent) is not bool or type(self.suspect) is not bool:
            raise SpecificationError("source.flags", "bool")
        if self.capacity is not None and (type(self.capacity) is not int or self.capacity < 1):
            raise SpecificationError("source.capacity", "positive int or None")
        if self.op not in ACQUISITION_OPS:
            raise SpecificationError("source.op", " or ".join(ACQUISITION_OPS))


@dataclass(frozen=True)
class Diagnostic:
    """A declared check that reports which of its subjects violates its declaration, or NONE.
    DIAGNOSE is a physical check; REQUEST_CALIBRATION asks an authority about one source."""

    name: str
    cost: Fraction
    subjects: tuple
    op: str = "DIAGNOSE"

    def __post_init__(self):
        if not isinstance(self.name, str) or not _NAME.fullmatch(self.name) or self.name == NONE:
            raise SpecificationError("diagnostic.name", "2-4 uppercase letters or digits")
        c = q(self.cost, "diagnostic.cost")
        if c <= 0:
            raise SpecificationError("diagnostic.cost", "positive")
        object.__setattr__(self, "cost", c)
        object.__setattr__(self, "subjects", tuple(self.subjects))
        if not self.subjects:
            raise SpecificationError("diagnostic.subjects", "non-empty")
        if self.op not in DIAGNOSTIC_OPS:
            raise SpecificationError("diagnostic.op", " or ".join(DIAGNOSTIC_OPS))


@dataclass(frozen=True)
class Scenario:
    violator: str | None
    fault: int = 0

    def offset(self, source: str) -> int:
        return self.fault if source == self.violator else 0

    def report(self, diagnostic: Diagnostic) -> str:
        return self.violator if self.violator in diagnostic.subjects else NONE

    @property
    def label(self) -> str:
        return NONE if self.violator is None else f"{self.violator}{self.fault:+d}"


@dataclass(frozen=True)
class TaskSpec:
    """One declared task. ``prior``: ((violator or NONE, probability), ...) over the possible violators;
    the fault is uniform over ``faults`` given a violator. ``loss`` is the loss of a false commitment
    (utility -loss). ``initial``: the sources of the readings delivered at the start, one entry each."""

    name: str
    family: str
    sources: tuple
    diagnostics: tuple
    scope: str
    faults: tuple
    prior: tuple
    alpha: Fraction
    delta: Fraction
    u_max: Fraction
    reward: Fraction
    loss: Fraction
    abstain: Fraction
    budget: Fraction
    initial: tuple = ()
    ladder: tuple = (1, 2, 4)

    def __post_init__(self):
        object.__setattr__(self, "sources", tuple(self.sources))
        object.__setattr__(self, "diagnostics", tuple(self.diagnostics))
        if not self.sources or any(not isinstance(s, Source) for s in self.sources):
            raise SpecificationError("task.sources", "non-empty tuple of Source")
        if any(not isinstance(d, Diagnostic) for d in self.diagnostics):
            raise SpecificationError("task.diagnostics", "tuple of Diagnostic")
        names = [s.name for s in self.sources] + [d.name for d in self.diagnostics]
        if len(set(names)) != len(names):
            raise SpecificationError("task", "duplicate source or diagnostic name")
        if self.scope not in SCOPES:
            raise SpecificationError("task.scope", f"one of {sorted(SCOPES)}")
        suspects = self.suspects
        for d in self.diagnostics:
            if not set(d.subjects) <= set(suspects):
                raise SpecificationError("diagnostic.subjects", "suspects only")
        faults = tuple(self.faults)
        if any(type(f) is not int or f == 0 for f in faults) or len(set(faults)) != len(faults):
            raise SpecificationError("task.faults", "distinct nonzero ints")
        if suspects and not faults:
            raise SpecificationError("task.faults", "needed when there are suspects")
        object.__setattr__(self, "faults", faults)
        prior = tuple((v, q(p, "task.prior")) for v, p in self.prior)
        if tuple(v for v, _ in prior) != self.possible_violators():
            raise SpecificationError("task.prior", f"one entry per possible violator, in order {self.possible_violators()}")
        if any(p < 0 for _, p in prior) or sum(p for _, p in prior) != 1:
            raise SpecificationError("task.prior", "nonnegative, sum 1")
        object.__setattr__(self, "prior", prior)
        for f in ("alpha", "delta", "u_max", "reward", "loss", "abstain", "budget"):
            object.__setattr__(self, f, q(getattr(self, f), f"task.{f}"))
        if not ZERO < self.alpha < ONE or not ZERO <= self.delta < ONE or self.alpha + self.delta >= ONE:
            raise SpecificationError("task.levels", "0 < alpha, 0 <= delta, alpha + delta < 1")
        if self.u_max <= 0 or self.budget < 0 or self.loss < 0:
            raise SpecificationError("task", "u_max > 0, budget >= 0, loss >= 0")
        if self.reward <= self.abstain:
            raise SpecificationError("task.reward", "must exceed the abstain reward")
        object.__setattr__(self, "initial", tuple(self.initial))
        if not set(self.initial) <= {s.name for s in self.sources}:
            raise SpecificationError("task.initial", "declared sources only")
        ladder = tuple(self.ladder)
        if not ladder or ladder[0] != 1 or any(type(k) is not int or k < 1 for k in ladder) or \
                list(ladder) != sorted(set(ladder)):
            raise SpecificationError("task.ladder", "increasing positive ints starting at 1")
        object.__setattr__(self, "ladder", ladder)

    @property
    def suspects(self) -> tuple:
        return tuple(s.name for s in self.sources if s.suspect)

    def possible_violators(self) -> tuple:
        if self.scope == "EXACTLY_ONE":
            return self.suspects
        return (NONE,) + self.suspects

    def source(self, name: str) -> Source:
        for s in self.sources:
            if s.name == name:
                return s
        raise KeyError(name)

    def diagnostic(self, name: str) -> Diagnostic:
        for d in self.diagnostics:
            if d.name == name:
                return d
        raise KeyError(name)

    def scenarios(self) -> tuple:
        out = []
        for v, _ in self.prior:
            if v == NONE:
                out.append(Scenario(None, 0))
            else:
                out.extend(Scenario(v, f) for f in self.faults)
        return tuple(out)

    def scenario_prior(self) -> dict:
        w = dict(self.prior)
        return {z: (w[NONE] if z.violator is None else w[z.violator] / len(self.faults)) for z in self.scenarios()}

    def canonical(self) -> str:
        return "R11DTask" + canonical((self.name, self.family, tuple(_source_key(s) for s in self.sources),
                                       tuple((d.name, d.cost, d.subjects, d.op) for d in self.diagnostics), self.scope,
                                       self.faults, self.prior, self.alpha, self.delta, self.u_max, self.reward,
                                       self.loss, self.abstain, self.budget, self.initial, self.ladder))

    def digest(self) -> str:
        return digest(self)


def _source_key(s: Source) -> tuple:
    return (s.name, s.cost, s.variance, s.noise.pmf, s.success, s.persistent, s.suspect, s.capacity, s.op)


# --------------------------------------------------------------------------- actions, observations, state

@dataclass(frozen=True)
class Action:
    op: str
    target: str

    @property
    def label(self) -> str:
        return f"{self.op}({self.target})"


@dataclass(frozen=True)
class Observation:
    kind: str  # DELIVERED, FAILED or REPORT
    value: object = None  # int for DELIVERED, a report (subject or NONE) for REPORT


class TransitionRejected(Exception):
    """An action outside the mask, or an observation that does not belong to the action. The state is
    unchanged (states are immutable)."""


@dataclass(frozen=True)
class StateContract:
    task: str
    retained_evidence: tuple
    plausible_models: tuple
    authority_state: tuple
    uncertainty: tuple
    outstanding_obligations: tuple
    available_actions: tuple
    remaining_budget: Fraction


@dataclass(frozen=True)
class ReasoningState:
    """What the agent has observed and done. ``readings``: ((source, value), ...) in arrival order;
    ``reports``: ((diagnostic, report), ...); ``attempts``: ((label, outcome kind), ...)."""

    task: TaskSpec
    readings: tuple = ()
    reports: tuple = ()
    attempts: tuple = ()
    spent: Fraction = ZERO

    def __post_init__(self):
        object.__setattr__(self, "_m", {})  # memo of derived views (the state is immutable); not a field

    # derived views (memoized; treat the returned objects as read-only) ----
    def counts(self) -> dict:
        out = self._m.get("counts")
        if out is None:
            out = {}
            for s, _ in self.readings:
                out[s] = out.get(s, 0) + 1
            self._m["counts"] = out
        return out

    def design(self) -> tuple:
        out = self._m.get("design")
        if out is None:
            c = self.counts()
            out = self._m["design"] = tuple((s.name, c[s.name]) for s in self.task.sources if c.get(s.name))
        return out

    def availability(self, name: str) -> str:
        """UNKNOWN (never attempted), AVAILABLE (delivered at least once), KNOWN_UNAVAILABLE (a persistent
        source failed: it is down for the episode), FAILED_TRANSIENT (the last attempt of a transient source
        failed; it may be retried), EXHAUSTED (no record left)."""
        memo = self._m.setdefault("availability", {})
        hit = memo.get(name)
        if hit is None:
            hit = memo[name] = self._availability(name)
        return hit

    def _availability(self, name: str) -> str:
        src = self.task.source(name)
        label = Action(src.op, name).label
        tried = [k for lab, k in self.attempts if lab == label]
        n = self.counts().get(name, 0)
        if src.capacity is not None and n >= src.capacity:
            return "EXHAUSTED"
        if not tried:
            return "UNKNOWN"
        if src.persistent:
            return "AVAILABLE" if tried[0] == "DELIVERED" else "KNOWN_UNAVAILABLE"
        return "FAILED_TRANSIENT" if tried[-1] == "FAILED" else "AVAILABLE"

    def possible_violators(self) -> tuple:
        """The violators the declared scope and the reports leave (declared accuracy: exact)."""
        out = self._m.get("violators")
        if out is None:
            vs = list(self.task.possible_violators())
            for d, r in self.reports:
                subjects = self.task.diagnostic(d).subjects
                vs = [v for v in vs if v not in subjects] if r == NONE else [v for v in vs if v == r]
            out = self._m["violators"] = tuple(vs)
        return out

    def family_members(self) -> tuple:
        """((name, revoked sources), ...): the BunnyNet hypotheses of the plausible family. Violators whose
        evidence is absent give the same state as no violation and are merged into one hypothesis."""
        out = self._m.get("family")
        if out is None:
            out = self._m["family"] = self._family_members()
        return out

    def _family_members(self) -> tuple:
        if self.task.scope == "DECLARATIONS_ACCEPTED":
            return (("NC", ()),)
        present = set(self.counts())
        groups: dict = {}
        for v in self.possible_violators():
            revoked = () if v == NONE or v not in present else (v,)
            groups.setdefault(revoked, []).append("NC" if v == NONE else f"NC-{v}")
        return tuple(("|".join(names), revoked) for revoked, names in groups.items())

    def masked(self) -> tuple:
        """((action, allowed, reason), ...) for every declared action, in declared order."""
        out = self._m.get("masked")
        if out is None:
            out = self._m["masked"] = self._masked()
        return out

    def _masked(self) -> tuple:
        out = []
        left = self.task.budget - self.spent
        for s in self.task.sources:
            a = Action(s.op, s.name)
            status = self.availability(s.name)
            if s.success is None:
                out.append((a, False, "AVAILABILITY_UNDECLARED"))
            elif status == "KNOWN_UNAVAILABLE":
                out.append((a, False, "KNOWN_UNAVAILABLE"))
            elif status == "EXHAUSTED":
                out.append((a, False, "EXHAUSTED"))
            elif s.cost > left:
                out.append((a, False, "OVER_BUDGET"))
            else:
                out.append((a, True, ""))
        done = {d for d, _ in self.reports}
        for d in self.task.diagnostics:
            a = Action(d.op, d.name)
            if d.name in done:
                out.append((a, False, "ALREADY_REPORTED"))
            elif d.cost > left:
                out.append((a, False, "OVER_BUDGET"))
            else:
                out.append((a, True, ""))
        return tuple(out)

    def actions(self) -> tuple:
        out = self._m.get("actions")
        if out is None:
            out = self._m["actions"] = tuple(a for a, ok, _ in self.masked() if ok)
        return out

    def canonical_readings(self) -> tuple:
        out = self._m.get("canonical")
        if out is None:
            out = self._m["canonical"] = canonical_readings(self.readings)
        return out

    def stats(self) -> tuple:
        """((source, n, sum of canonical readings), ...) in source-name order: the admission's sufficient statistics."""
        out = self._m.get("stats")
        if out is None:
            acc: dict = {}
            for s, y in self.canonical_readings():
                n, t = acc.get(s, (0, 0))
                acc[s] = (n + 1, t + y)
            out = self._m["stats"] = tuple((s, n, t) for s, (n, t) in sorted(acc.items()))
        return out

    def key(self) -> tuple:
        """Translation-invariant memo key: everything the future depends on under the declared model."""
        out = self._m.get("key")
        if out is None:
            avail = tuple(self.availability(s.name) for s in self.task.sources if s.persistent or s.capacity is not None)
            out = self._m["key"] = (self.canonical_readings(), tuple(sorted(self.reports)), avail, self.spent)
        return out

    def retained_bytes(self) -> int:
        return len(canonical((self.readings, self.reports, tuple(self.attempts), self.spent)).encode())

    def contract(self, admission: "Admission | None" = None) -> StateContract:
        """The brief's explicit state S_t. ``uncertainty`` and the obligations come from BunnyNet."""
        adm = admission or Admission(self.task)
        view = adm.assess(self, 1)
        obligations = []
        if not self.readings:
            obligations.append("NO_EVIDENCE")
        elif not view.certified:
            obligations.append(f"ADMISSION:{view.disposition}")
        if not self.possible_violators():
            obligations.append("FAMILY_EMPTY: the reports contradict the declared scope")
        authority = []
        for s in self.task.sources:
            if not s.suspect:
                basis = "DECLARED_NON_SUSPECT"
            elif self.task.scope == "DECLARATIONS_ACCEPTED":
                basis = "CALLER_DECLARED_ACCEPTED"
            else:
                vs = self.possible_violators()
                basis = ("REPORTED_VIOLATOR" if vs == (s.name,) else
                         "REPORTED_CLEAN" if s.name not in vs else "SUSPECT_UNRESOLVED")
            authority.append((s.name, basis, self.availability(s.name)))
        return StateContract(
            self.task.digest(), tuple(self.readings), tuple(name for name, _ in self.family_members()),
            tuple(authority),
            (view.disposition, view.consistency, view.lower, view.upper),
            tuple(obligations) or ("NONE",),
            tuple((a.label, ok, reason) for a, ok, reason in self.masked()),
            self.task.budget - self.spent)


def initial_state(task: TaskSpec, values) -> ReasoningState:
    """The start state: the initial readings (values delivered by the host for ``task.initial``)."""
    values = tuple(values)
    if len(values) != len(task.initial) or any(type(v) is not int for v in values):
        raise SpecificationError("initial", "one int per initial reading")
    return ReasoningState(task, tuple(zip(task.initial, values)))


def transition(state: ReasoningState, action: Action, obs: Observation) -> ReasoningState:
    """S' = T(S, a, o). Raises TransitionRejected for an action outside the mask or a mismatched observation."""
    if not isinstance(state, ReasoningState) or not isinstance(action, Action) or not isinstance(obs, Observation):
        raise TransitionRejected("ReasoningState, Action and Observation required")
    if action not in state.actions():
        reason = next((r for a, ok, r in state.masked() if a == action), "UNDECLARED_ACTION")
        raise TransitionRejected(f"{action.label} is not available: {reason}")
    if action.op in ACQUISITION_OPS:
        cost = state.task.source(action.target).cost
        if obs.kind == "DELIVERED":
            if type(obs.value) is not int:
                raise TransitionRejected("a delivered reading is an int")
            return ReasoningState(state.task, state.readings + ((action.target, obs.value),), state.reports,
                                  state.attempts + ((action.label, "DELIVERED"),), state.spent + cost)
        if obs.kind == "FAILED" and obs.value is None:
            return ReasoningState(state.task, state.readings, state.reports,
                                  state.attempts + ((action.label, "FAILED"),), state.spent + cost)
        raise TransitionRejected(f"{action.label} yields DELIVERED(int) or FAILED")
    d = state.task.diagnostic(action.target)
    if obs.kind != "REPORT" or obs.value not in d.subjects + (NONE,):
        raise TransitionRejected(f"{action.label} yields REPORT(subject or NONE)")
    return ReasoningState(state.task, state.readings, state.reports + ((d.name, obs.value),),
                          state.attempts + ((action.label, "REPORTED"),), state.spent + d.cost)


def canonical_readings(readings) -> tuple:
    if not readings:
        return ()
    m = min(v for _, v in readings)
    return tuple(sorted((s, v - m) for s, v in readings))


def delivery_probability(state: ReasoningState, src: Source) -> Fraction:
    """Declared probability that the next attempt delivers (a persistent source that delivered is up)."""
    if src.persistent and state.availability(src.name) == "AVAILABLE":
        return ONE
    return src.success


# --------------------------------------------------------------------------- declared outcome model

class DeclaredModel:
    """Exact outcome probabilities under the task's declared noise, scenario and availability model.
    Readings are canonical (translation-reduced); theta has no prior (see the module docstring)."""

    def __init__(self, task: TaskSpec):
        self.task = task
        self.by = {s.name: s for s in task.sources}
        self.scenarios = task.scenarios()
        self.prior = task.scenario_prior()
        self._theta: dict = {}
        self._post: dict = {}
        self._pred: dict = {}
        self._cons: dict = {}
        self.transitions: dict = {}  # (state key, action) -> ((p, canonical child), ...); key-sufficient
        self.scenario_transitions: dict = {}

    def theta_weights(self, readings: tuple, z: Scenario) -> dict:
        """{theta: prod_i p_s(y_i - theta - b_z(s_i))} over the thetas with positive weight."""
        key = (readings, z)
        hit = self._theta.get(key)
        if hit is None:
            if not readings:
                raise SpecificationError("theta_weights", "no readings: the flat frame is improper")
            s0, y0 = readings[0]
            hit = {}
            for e in self.by[s0].noise.support:
                th = y0 - z.offset(s0) - e
                w = ONE
                for s, y in readings:
                    w *= self.by[s].noise.p(y - th - z.offset(s))
                    if not w:
                        break
                if w:
                    hit[th] = w
            self._theta[key] = hit
        return hit

    def likelihood(self, readings: tuple, reports: tuple, z: Scenario) -> Fraction:
        for d, r in reports:
            if z.report(self.task.diagnostic(d)) != r:
                return ZERO
        if not readings:
            return ONE
        return sum(self.theta_weights(readings, z).values(), ZERO)

    def consistent(self, readings: tuple, reports: tuple) -> tuple:
        key = (readings, reports)
        hit = self._cons.get(key)
        if hit is None:
            hit = self._cons[key] = tuple(z for z in self.scenarios if self.likelihood(readings, reports, z) > 0)
        return hit

    def posterior(self, readings: tuple, reports: tuple) -> dict:
        """{z: P(z | configuration, reports)} under the declared prior; {} when nothing is consistent."""
        key = (readings, reports)
        hit = self._post.get(key)
        if hit is None:
            w = {z: self.prior[z] * self.likelihood(readings, reports, z) for z in self.scenarios}
            tot = sum(w.values(), ZERO)
            hit = {z: p / tot for z, p in w.items() if p} if tot else {}
            self._post[key] = hit
        return hit

    def predictive(self, readings: tuple, z: Scenario, source: str) -> tuple:
        """((y, P(y | configuration, z)), ...) for the next reading of ``source``, in the same frame."""
        key = (readings, z, source)
        hit = self._pred.get(key)
        if hit is None:
            if not readings:
                hit = ((0, ONE),)  # the first reading fixes the frame
            else:
                w = self.theta_weights(readings, z)
                tot = sum(w.values(), ZERO)
                if not tot:
                    raise SpecificationError("predictive", f"configuration impossible under {z.label}")
                out: dict = {}
                for th, wt in w.items():
                    for e, pe in self.by[source].noise.pmf:
                        y = th + z.offset(source) + e
                        out[y] = out.get(y, ZERO) + wt * pe
                hit = tuple(sorted((y, p / tot) for y, p in out.items()))
            self._pred[key] = hit
        return hit

    def p_in(self, readings: tuple, z: Scenario, lower, upper) -> Fraction:
        """P(lower <= theta <= upper | configuration, z), in the configuration's frame."""
        w = self.theta_weights(readings, z)
        tot = sum(w.values(), ZERO)
        return sum((p for th, p in w.items() if lower <= th <= upper), ZERO) / tot

    def outcomes(self, state: ReasoningState, action: Action, z: Scenario | None = None) -> tuple:
        """((p, Observation), ...) for ``action`` at a canonical state: the posterior mixture (z None) or
        the distribution under scenario z. Values are in the state's frame."""
        readings, reports = state.readings, tuple(sorted(state.reports))
        if action.op in ACQUISITION_OPS:
            src = self.by[action.target]
            p_del = delivery_probability(state, src)
            if z is None:
                mix: dict = {}
                for zz, pz in self.posterior(readings, reports).items():
                    for y, py in self.predictive(readings, zz, src.name):
                        mix[y] = mix.get(y, ZERO) + pz * py
            else:
                mix = dict(self.predictive(readings, z, src.name))
            out = [(p_del * p, Observation("DELIVERED", y)) for y, p in sorted(mix.items()) if p]
            if p_del < 1:
                out.append((ONE - p_del, Observation("FAILED")))
            return tuple(out)
        d = self.task.diagnostic(action.target)
        if z is not None:
            return ((ONE, Observation("REPORT", z.report(d))),)
        dist: dict = {}
        for zz, pz in self.posterior(readings, reports).items():
            r = zz.report(d)
            dist[r] = dist.get(r, ZERO) + pz
        order = d.subjects + (NONE,)
        return tuple((dist[r], Observation("REPORT", r)) for r in order if dist.get(r))

    def configurations(self, counts: tuple, z: Scenario) -> dict:
        """{canonical readings: P} for a design ((source, n), ...) under scenario z."""
        dist = {(): ONE}
        for s, n in counts:
            for _ in range(n):
                nxt: dict = {}
                for cfg, p in dist.items():
                    for y, py in self.predictive(cfg, z, s):
                        c2 = canonical_readings(cfg + ((s, y),))
                        nxt[c2] = nxt.get(c2, ZERO) + p * py
                dist = nxt
        return dist


def canonical_state(state: ReasoningState) -> ReasoningState:
    return ReasoningState(state.task, canonical_readings(state.readings), tuple(sorted(state.reports)),
                          state.attempts, state.spent)


# --------------------------------------------------------------------------- BunnyNet admission

@dataclass(frozen=True)
class AdmissionView:
    disposition: str
    consistency: str
    lower: Fraction | None = None
    upper: Fraction | None = None
    survivors: tuple = ()
    eliminated: tuple = ()

    @property
    def certified(self) -> bool:
        return self.disposition == "CERTIFIED_UNDER_BOUNDED_FAMILY"


def evidence_state(task: TaskSpec, readings) -> BunnyNet:
    """A live BunnyNet (d = 1) holding ``readings`` ((source, value), ...), every block declared clean with
    the source's declared variance. Partitions and blocks enter in declared source order, then arrival order."""
    rank = {s.name: k for k, s in enumerate(task.sources)}
    by = {s.name: s for s in task.sources}
    bn = BunnyNet(1, assumptions=ASSUMPTIONS)
    for s in sorted({s for s, _ in readings}, key=rank.__getitem__):
        out = bn.apply(AddPartition(s))
        if out.disposition.value != "COMMITTED":
            raise SpecificationError("evidence_state", f"partition {s}: {out.disposition.value}")
    ordered = sorted(enumerate(readings), key=lambda t: (rank[t[1][0]], t[0]))
    for i, (s, y) in ordered:
        block = EvidenceBlock(f"{s}:{i}", s, ((1,),), ((by[s].variance,),), (Fraction(y),))
        out = bn.apply(AddEvidence(s, block, BlockProvenance(clean=True)))
        if out.disposition.value != "COMMITTED":
            raise SpecificationError("evidence_state", f"block {s}:{i}: {out.disposition.value}: {out.obligation}")
    return bn


def family_for(state: ReasoningState, base_digest: str, K: int) -> ModelFamily:
    task = state.task
    members = state.family_members()
    hyps = tuple(Hypothesis(name, tuple(RevokeSource(s) for s in revoked),
                            "no violator" if not revoked else f"{revoked[0]} may violate its declaration arbitrarily")
                 for name, revoked in members)
    scope = SCOPES[task.scope]
    if state.reports:
        scope += "; NARROWED_BY_REPORTS[" + ",".join(f"{d}={r}" for d, r in sorted(state.reports)) + \
                 "] (diagnostic reports taken as exact, as declared)"
    return ModelFamily(f"R11D:{task.name}:{','.join(n for n, _ in members)}", scope, base_digest, hyps, task.delta / K)


RADIUS_BITS = 32  # BunnyNet's admit_radius bounds sqrt(k^2 V) with sqrt_interval(., 32) when there is no bias term
_RADIUS: dict = {}  # V / alpha -> the upper end of sqrt_interval(V / alpha, RADIUS_BITS) (a pure function: memoized)


def _radius(x: Fraction) -> Fraction:
    hit = _RADIUS.get(x)
    if hit is None:
        hit = _RADIUS[x] = sqrt_interval(x, RADIUS_BITS)[1]
    return hit


def scalar_robust(task: TaskSpec, stats: tuple, members: tuple, K: int) -> AdmissionView:
    """Exact specialization of ``robust_assess`` for this domain (d = 1, one design row per reading, every block
    declared clean, INDEPENDENT_BLOCKS declared): the same estimates, the same rational radius bound
    (``sqrt_interval(V / alpha, 32)``), the same pairwise Chebyshev elimination at k^2 = pairs / delta and the same
    order of dispositions. ``stats``: ((source, n, sum of readings), ...); ``members``: the family's (name,
    revoked). BunnyNet is its oracle in the tests and in the qualification's leaf audit, and every actual
    commitment is BunnyNet's own (``Admission.certify``)."""
    alpha, delta = task.alpha / K, task.delta / K
    var = {s.name: s.variance for s in task.sources}
    results, tested_any = [], False
    for name, revoked in members:
        kept = [(src, n, t) for src, n, t in stats if src not in revoked and n > 0]
        lam = sum((Fraction(n) / var[src] for src, n, _ in kept), ZERO)
        if lam == 0:
            est = rad = None
        else:
            V = ONE / lam
            est = sum((Fraction(t) / var[src] for src, _, t in kept), ZERO) * V
            rad = _radius(V / alpha)
        eliminated = False
        if delta > 0 and len(kept) >= 2:
            tested_any = True
            pairs = [(a, b) for i, a in enumerate(kept) for b in kept[i + 1:]]
            k2 = Fraction(len(pairs)) / delta
            for (sa, na, ta), (sb, nb, tb) in pairs:
                dev = abs(Fraction(ta, na) - Fraction(tb, nb))
                if dev > 0 and dev * dev > k2 * (var[sa] / na + var[sb] / nb):
                    eliminated = True
                    break
        results.append((name, est, rad, eliminated))
    alive = [r for r in results if not r[3]]
    eliminated = tuple(r[0] for r in results if r[3])
    if not tested_any:
        consistency = "NOT_TESTED"
    elif not alive:
        consistency = "FAMILY_REFUTED"
    else:
        consistency = "INCONSISTENT" if eliminated else "CONSISTENT"
    survivors = tuple(r[0] for r in alive)
    if not alive:
        return AdmissionView("FAMILY_REFUTED", consistency, None, None, survivors, eliminated)
    if any(r[1] is None for r in alive):
        return AdmissionView("UNIDENTIFIABLE", consistency, None, None, survivors, eliminated)
    lower = min(r[1] - r[2] for r in alive)
    upper = max(r[1] + r[2] for r in alive)
    disp = "INSUFFICIENT_EVIDENCE" if (upper - lower) / 2 > task.u_max else "CERTIFIED_UNDER_BOUNDED_FAMILY"
    return AdmissionView(disp, consistency, lower, upper, survivors, eliminated)


class Admission:
    """Robust admission (R10C) of a state's evidence under its plausible family at level (alpha/K, delta/K),
    cached by the per-source sufficient statistics of the canonical readings. The planner scores leaves with
    ``scalar_robust`` (engine REPLICA) or with BunnyNet's ``robust_assess`` itself (engine BUNNYNET: the
    oracle, used by the tests and the leaf audit); ``certify`` always runs BunnyNet on the actual values and
    verifies the report."""

    def __init__(self, task: TaskSpec, engine: str = "REPLICA"):
        if engine not in ("REPLICA", "BUNNYNET"):
            raise SpecificationError("admission.engine", "REPLICA or BUNNYNET")
        self.task, self.engine = task, engine
        self.cache: dict = {}
        self.bunnynet_calls = 0

    def key(self, state: ReasoningState, K: int) -> tuple:
        return (state.stats(), state.family_members(), K)

    def assess(self, state: ReasoningState, K: int, requests: set | None = None) -> AdmissionView:
        k = self.key(state, K)
        if requests is not None:
            requests.add(k)
        hit = self.cache.get(k)
        if hit is None:
            hit = self._assess(state, K)
            self.cache[k] = hit
        return hit

    def _assess(self, state: ReasoningState, K: int) -> AdmissionView:
        if not state.possible_violators():
            return AdmissionView("FAMILY_EMPTY", "NOT_TESTED")
        if not state.readings:
            return AdmissionView("NO_EVIDENCE", "NOT_TESTED")
        if self.engine == "REPLICA":
            return scalar_robust(self.task, state.stats(), state.family_members(), K)
        return self.oracle(state, K)

    def oracle(self, state: ReasoningState, K: int) -> AdmissionView:
        """BunnyNet's own robust_assess on the canonical readings."""
        self.bunnynet_calls += 1
        rep = self._report(state, canonical_readings(state.readings), K)[0]
        return AdmissionView(rep.disposition, rep.consistency, rep.lower, rep.upper, rep.surviving(), rep.eliminated())

    def _report(self, state: ReasoningState, readings, K: int):
        bn = evidence_state(self.task, readings)
        family = family_for(state, bn.state.digest(), K)
        rep = robust_assess(bn.state, family, alpha=self.task.alpha / K, u_max=self.task.u_max)
        return rep, bn, family

    def certify(self, state: ReasoningState, K: int) -> tuple:
        """(view, report, problems) on the actual readings; problems from ``verify_robust`` (empty = verified)."""
        if not state.possible_violators():
            return AdmissionView("FAMILY_EMPTY", "NOT_TESTED"), None, ("FAMILY_EMPTY",)
        if not state.readings:
            return AdmissionView("NO_EVIDENCE", "NOT_TESTED"), None, ("NO_EVIDENCE",)
        rep, bn, family = self._report(state, tuple(state.readings), K)
        problems = tuple(verify_robust(rep, bn.state, family, alpha=self.task.alpha / K, u_max=self.task.u_max)) \
            if rep.certified else ()
        view = AdmissionView(rep.disposition, rep.consistency, rep.lower, rep.upper, rep.surviving(), rep.eliminated())
        return view, rep, problems


def pinned(state: ReasoningState, K: int = 1) -> bool:
    """R10D's design criterion: every hypothesis of the plausible family identifies theta with a Chebyshev
    half-width sqrt(V / alpha_K) <= u_max (the sources are declared clean, so there is no bias term).
    Depends on the design only. It says nothing about whether the hypotheses agree."""
    task, counts = state.task, state.counts()
    if not state.possible_violators():
        return False
    alpha = task.alpha / K
    for _, revoked in state.family_members():
        lam = sum((Fraction(n) / task.source(s).variance for s, n in counts.items() if s not in revoked), ZERO)
        if lam == 0 or ONE / lam > alpha * task.u_max * task.u_max:
            return False
    return True


# --------------------------------------------------------------------------- objective

class Objective:
    """Terminal utility at adaptivity level K under a risk mode: BAYES (declared prior), ROBUST (minimum over
    consistent scenarios) or NOMINAL (the certificate's 1 - (alpha + delta), used when the model is refuted)."""

    def __init__(self, task: TaskSpec, model: DeclaredModel, admission: Admission, K: int, mode: str,
                 requests: set | None = None):
        if mode not in ("BAYES", "ROBUST"):
            raise SpecificationError("objective.mode", "BAYES or ROBUST")
        self.task, self.model, self.admission, self.K, self.mode = task, model, admission, K, mode
        self.requests = requests
        self._cache: dict = {}

    def commit_value(self, p: Fraction) -> Fraction:
        return self.task.reward * p - self.task.loss * (ONE - p)

    def nominal(self) -> Fraction:
        return self.commit_value(ONE - self.task.alpha - self.task.delta)

    def commit_vector(self, state: ReasoningState, view: AdmissionView) -> dict:
        """{z: U_commit under z} over the consistent scenarios ({} if none)."""
        cs = canonical_state(state)
        lo, hi = view.lower, view.upper  # the view is computed on the canonical readings: same frame as cs
        out = {}
        for z in self.model.consistent(cs.readings, cs.reports):
            out[z] = self.commit_value(self.model.p_in(cs.readings, z, lo, hi))
        return out

    def terminal(self, state: ReasoningState) -> tuple:
        """(U_stop, label) with label COMMIT or ABSTAIN."""
        k = state.key()
        hit = self._cache.get(k)
        if hit is not None:
            if self.requests is not None:
                self.admission.assess(state, self.K, self.requests)
            return hit
        view = self.admission.assess(state, self.K, self.requests)
        out = (self.task.abstain, "ABSTAIN")
        if view.certified:
            cs = canonical_state(state)
            lo, hi = view.lower, view.upper  # canonical frame, like cs.readings
            if self.mode == "BAYES":
                post = self.model.posterior(cs.readings, cs.reports)
                u = (sum((pz * self.commit_value(self.model.p_in(cs.readings, z, lo, hi)) for z, pz in post.items()),
                         ZERO) if post else self.nominal())
            else:
                vec = self.commit_vector(state, view)
                u = min(vec.values()) if vec else self.nominal()
            if u > self.task.abstain:
                out = (u, "COMMIT")
        self._cache[k] = out
        return out


class RestrictedObjective(Objective):
    """An objective that may commit only at the declared (design, family) pairs ``allowed``: elsewhere the leaf
    abstains. A plan under it commits at no other pair, so its allocation over ``allowed`` is valid."""

    def __init__(self, task, model, admission, K, mode, allowed: frozenset, requests: set | None = None):
        super().__init__(task, model, admission, K, mode, requests)
        self.allowed = frozenset(allowed)

    def terminal(self, state: ReasoningState) -> tuple:
        value, label = super().terminal(state)
        if label == "COMMIT" and commit_pair(state) not in self.allowed:
            return self.task.abstain, "ABSTAIN"
        return value, label


# --------------------------------------------------------------------------- planning problems

def _checked(outcomes) -> tuple:
    outcomes = tuple(outcomes)
    if not outcomes:
        raise InvalidOutcomeModel("an action must have at least one outcome")
    if any(not isinstance(p, Fraction) or p <= 0 for p, _ in outcomes) or sum(p for p, _ in outcomes) != 1:
        raise InvalidOutcomeModel("outcome probabilities must be positive Fractions summing to 1")
    return outcomes


def action_cost(task: TaskSpec, a: Action) -> Fraction:
    return task.source(a.target).cost if a.op in ACQUISITION_OPS else task.diagnostic(a.target).cost


class OutcomeProblem:
    """``ralph.decision`` protocol over canonical reasoning states: the value-adaptive, outcome-conditioned
    problem at the objective's level K. ``scenario_outcomes`` gives the per-scenario models (robust planning,
    the Pareto oracle and the support traversal)."""

    def __init__(self, objective: Objective):
        self.objective, self.task, self.model = objective, objective.task, objective.model

    def key(self, b: ReasoningState):
        return b.key()

    def terminal(self, b: ReasoningState) -> tuple:
        return self.objective.terminal(b)

    def refuted(self, b: ReasoningState) -> bool:
        return bool(b.readings) and not self.model.consistent(b.readings, b.reports)

    def actions(self, b: ReasoningState) -> tuple:
        return () if self.refuted(b) else b.actions()

    def cost(self, b: ReasoningState, a: Action) -> Fraction:
        return action_cost(self.task, a)

    def outcomes(self, b: ReasoningState, a: Action) -> tuple:
        k = (b.key(), a)
        hit = self.model.transitions.get(k)
        if hit is None:  # children of an equivalent state (same key) have the same futures
            hit = tuple((p, canonical_state(transition(b, a, o))) for p, o in self.model.outcomes(b, a))
            self.model.transitions[k] = hit
        return hit

    def scenario_outcomes(self, b: ReasoningState, a: Action) -> dict:
        k = (b.key(), a)
        hit = self.model.scenario_transitions.get(k)
        if hit is None:
            hit = {z: tuple((p, canonical_state(transition(b, a, o))) for p, o in self.model.outcomes(b, a, z))
                   for z in self.model.consistent(b.readings, b.reports)}
            self.model.scenario_transitions[k] = hit
        return hit

    @staticmethod
    def label(a: Action) -> str:
        return a.label


def design_belief(state: ReasoningState) -> ReasoningState:
    """The value-blind view of a state: every reading replaced by a placeholder zero (the R10A convention)."""
    return ReasoningState(state.task, tuple(sorted((s, 0) for s, _ in state.readings)), tuple(sorted(state.reports)),
                          state.attempts, state.spent)


class DesignProblem:
    """Value-blind exact problem. Beliefs are designs (placeholder zero readings), outcomes are deliveries and
    reports, and the leaf value is the expected U_stop over the design's configurations under the declared
    model: R10D's design-necessary loss replaced by the actual admission probability. Bayes, or robust (the
    minimum over the scenarios the reports leave)."""

    def __init__(self, objective: Objective, robust: bool = False):
        self.objective, self.task, self.model, self.robust = objective, objective.task, objective.model, robust
        self._leaf: dict = {}

    def key(self, b: ReasoningState):
        return b.key()

    def scenario_leaf(self, counts: tuple, reports: tuple, z: Scenario) -> Fraction:
        """E_z[utility of the value-time decision] at a design under scenario z."""
        out = ZERO
        for cfg, p in self.model.configurations(counts, z).items():
            st = ReasoningState(self.task, cfg, reports)
            value, label = self.objective.terminal(st)
            if label == "COMMIT":
                view = self.objective.admission.assess(st, self.objective.K, self.objective.requests)
                value = self.objective.commit_value(self.model.p_in(cfg, z, view.lower, view.upper))
            out += p * value
        return out

    def terminal(self, b: ReasoningState) -> tuple:
        counts, reports = b.design(), tuple(sorted(b.reports))
        k = (counts, reports)
        hit = self._leaf.get(k)
        if hit is None:
            zs = self.model.consistent((), reports)
            if self.robust:
                hit = min(self.scenario_leaf(counts, reports, z) for z in zs) if zs else self.task.abstain
            else:
                post = self.model.posterior((), reports)
                hit = sum((pz * self.scenario_leaf(counts, reports, z) for z, pz in post.items()), ZERO) \
                    if post else self.task.abstain
            self._leaf[k] = hit
        return hit, "STOP_AND_DECIDE_ON_VALUES"

    def actions(self, b: ReasoningState) -> tuple:
        return b.actions()

    def cost(self, b: ReasoningState, a: Action) -> Fraction:
        return action_cost(self.task, a)

    def _delivery(self, b: ReasoningState, a: Action) -> tuple:
        p = delivery_probability(b, self.task.source(a.target))
        out = [(p, design_belief(transition(b, a, Observation("DELIVERED", 0))))]
        if p < 1:
            out.append((ONE - p, design_belief(transition(b, a, Observation("FAILED")))))
        return tuple(out)

    def outcomes(self, b: ReasoningState, a: Action) -> tuple:
        if a.op in ACQUISITION_OPS:
            return self._delivery(b, a)
        d = self.task.diagnostic(a.target)
        dist: dict = {}
        for z, pz in self.model.posterior((), tuple(sorted(b.reports))).items():
            dist[z.report(d)] = dist.get(z.report(d), ZERO) + pz
        return tuple((p, design_belief(transition(b, a, Observation("REPORT", r)))) for r, p in sorted(dist.items()))

    def scenario_outcomes(self, b: ReasoningState, a: Action) -> dict:
        zs = self.model.consistent((), tuple(sorted(b.reports)))
        if a.op in ACQUISITION_OPS:
            out = self._delivery(b, a)
            return {z: out for z in zs}
        d = self.task.diagnostic(a.target)
        return {z: ((ONE, design_belief(transition(b, a, Observation("REPORT", z.report(d))))),) for z in zs}

    @staticmethod
    def label(a: Action) -> str:
        return a.label


class DesignNecessaryProblem:
    """R10D's problem in this domain: designs, the declared per-attempt success probability (no persistence and
    no diagnostics: R10D's model has neither) and the design-necessary loss: R_c if every explanation of the
    family is pinned, R_a otherwise. Beliefs: (counts aligned with the sources, spent)."""

    def __init__(self, task: TaskSpec):
        self.task = task
        self.names = tuple(s.name for s in task.sources)
        self.excluded = tuple((d.name, "NOT_REPRESENTABLE_IN_R10D_DESIGN_MODEL") for d in task.diagnostics)

    def start(self, state: ReasoningState) -> tuple:
        c = state.counts()
        return tuple(c.get(n, 0) for n in self.names), state.spent

    def key(self, b):
        return b

    def as_state(self, b) -> ReasoningState:
        return ReasoningState(self.task, tuple((n, 0) for n, k in zip(self.names, b[0]) for _ in range(k)))

    def terminal(self, b) -> tuple:
        if pinned(self.as_state(b)):
            return self.task.reward, "ATTEMPT_CERTIFICATION"
        return self.task.abstain, "ABSTAIN"

    def actions(self, b) -> tuple:
        out = []
        for s, n in zip(self.task.sources, b[0]):
            if s.success is not None and b[1] + s.cost <= self.task.budget and (s.capacity is None or n < s.capacity):
                out.append(Action(s.op, s.name))
        return tuple(out)

    def cost(self, b, a: Action) -> Fraction:
        return self.task.source(a.target).cost

    def outcomes(self, b, a: Action) -> tuple:
        s = self.task.source(a.target)
        i = self.names.index(a.target)
        up = tuple(n + 1 if j == i else n for j, n in enumerate(b[0]))
        out = [(s.success, (up, b[1] + s.cost))]
        if s.success < 1:
            out.append((ONE - s.success, (b[0], b[1] + s.cost)))
        return tuple(out)

    @staticmethod
    def label(a: Action) -> str:
        return a.label


# --------------------------------------------------------------------------- search

class Search:
    """The R9D recursion with an argmax table: expectation (Bayes) or the rectangular minimum over the
    consistent scenarios (``robust``). depth None is the full recursion; depth k scores the horizon's leaves by
    U_stop (``leaf`` LOWER: the value of a feasible policy that stops there) or by max(U_stop, R_c - c_min)
    (UPPER: an upper bound on V*). Ties keep the incumbent (stop first, then declared order)."""

    def __init__(self, problem, *, robust: bool = False, max_nodes: int = MAX_NODES, leaf: str = "LOWER"):
        if type(max_nodes) is not int or max_nodes < 1 or leaf not in ("LOWER", "UPPER"):
            raise SpecificationError("search", "positive int max_nodes; leaf LOWER or UPPER")
        self.problem, self.robust, self.max_nodes, self.leaf = problem, robust, max_nodes, leaf
        self.memo: dict = {}
        self.nodes = 0

    def value(self, b, depth: int | None = None):
        k = (self.problem.key(b), depth)
        hit = self.memo.get(k)
        if hit is not None:
            return hit[0]
        self.nodes += 1
        if self.nodes > self.max_nodes:
            raise PlanningExhausted(self.max_nodes, self.nodes)
        best, choice = self.problem.terminal(b)[0], None
        acts = self.problem.actions(b)
        if depth == 0:
            if acts and self.leaf == "UPPER":
                best = max(best, self.problem.task.reward - min(self.problem.cost(b, a) for a in acts))
        else:
            for a in acts:
                qa = self.q(b, a, None if depth is None else depth - 1)
                if qa > best:
                    best, choice = qa, a
        self.memo[k] = (best, choice)
        return best

    def q(self, b, a, depth):
        c = self.problem.cost(b, a)
        if not self.robust:
            out = -c
            for p, nb in _checked(self.problem.outcomes(b, a)):
                out += p * self.value(nb, depth)
            return out
        worst = None
        for outs in self.problem.scenario_outcomes(b, a).values():
            v = -c
            for p, nb in _checked(outs):
                v += p * self.value(nb, depth)
            worst = v if worst is None or v < worst else worst
        if worst is None:
            raise InvalidOutcomeModel("no consistent scenario: the action has no robust value")
        return worst

    def choice(self, b, depth: int | None = None):
        self.value(b, depth)
        return self.memo[(self.problem.key(b), depth)][1]

    def freeze(self) -> None:
        """End of planning: later work goes to a per-episode overlay (``episode``), so the plan is reused
        across tasks of one declared specification and each episode's online nodes are counted alone."""
        self.base = dict(self.memo)
        self.episode()

    def episode(self) -> None:
        self.memo = ChainMap({}, getattr(self, "base", {}))
        self.nodes = 0


class RequestLog:
    """Distinct admission requests: those of the plan (frozen) and those an episode adds."""

    def __init__(self):
        self.frozen, self.live = frozenset(), set()

    def add(self, key) -> None:
        self.live.add(key)

    def __len__(self) -> int:
        return len(self.live - self.frozen)

    def freeze(self) -> None:
        self.frozen = frozenset(self.live | self.frozen)
        self.live = set()


def commit_pair(state: ReasoningState) -> tuple:
    return state.design(), state.family_members()


def committing_pairs(problem: OutcomeProblem, policy, roots, *, max_nodes: int = MAX_NODES,
                     meter: list | None = None) -> frozenset:
    """The (design, family) pairs at which ``policy`` (canonical state -> Action or None) commits, over every
    state it reaches from ``roots`` (a state or a sequence of states) under the declared support (the union over
    the consistent scenarios). Fixed before any value is read; the allocation is valid if there are at most K.
    ``meter[0]`` (if given) is increased by the number of states visited."""
    roots = [roots] if isinstance(roots, ReasoningState) else list(roots)
    seen, pairs, stack = set(), set(), roots
    try:
        while stack:
            b = stack.pop()
            k = problem.key(b)
            if k in seen:
                continue
            seen.add(k)
            if len(seen) > max_nodes:
                raise PlanningExhausted(max_nodes, len(seen))
            a = policy(b)
            if a is None:
                if problem.terminal(b)[1] == "COMMIT":
                    pairs.add(commit_pair(b))
                continue
            for outs in problem.scenario_outcomes(b, a).values():
                stack.extend(nb for _, nb in outs)
    finally:
        if meter is not None:
            meter[0] += len(seen)
    return frozenset(pairs)


def reach_probabilities(problem: OutcomeProblem, policy, starts, *, scenario: Scenario | None = None,
                        max_nodes: int = MAX_NODES, meter: list | None = None) -> dict:
    """{pair: probability that ``policy`` commits at it} from ``starts`` ((p, state), ...): under the posterior
    mixture (scenario None) or under one scenario. Every action has positive cost, so ordering states by
    (spent, attempts) processes each state after all of its parents."""
    import heapq
    mass, states, heap, out, n = {}, {}, [], {}, 0
    try:
        for p, st in starts:
            k = problem.key(st)
            if k not in mass:
                states[k] = st
                heapq.heappush(heap, (st.spent, len(st.attempts), n, k))
                n += 1
            mass[k] = mass.get(k, ZERO) + p
        while heap:
            _, _, _, k = heapq.heappop(heap)
            b, m = states[k], mass[k]
            if len(states) > max_nodes:
                raise PlanningExhausted(max_nodes, len(states))
            a = policy(b)
            if a is None:
                if problem.terminal(b)[1] == "COMMIT":
                    pair = commit_pair(b)
                    out[pair] = out.get(pair, ZERO) + m
                continue
            outs = problem.outcomes(b, a) if scenario is None else problem.scenario_outcomes(b, a).get(scenario, ())
            for p, nb in outs:
                nk = problem.key(nb)
                if nk not in mass:
                    states[nk] = nb
                    heapq.heappush(heap, (nb.spent, len(nb.attempts), n, nk))
                    n += 1
                    mass[nk] = ZERO
                mass[nk] += m * p
    finally:
        if meter is not None:
            meter[0] += len(states)
    return out


def evaluate_policy(problem: OutcomeProblem, policy, root: ReasoningState, *, max_nodes: int = MAX_NODES) -> Fraction:
    """Exact Bayes value of a fixed policy (canonical state -> Action or None) under the declared model."""
    memo: dict = {}
    count = [0]

    def v(b):
        k = problem.key(b)
        if k in memo:
            return memo[k]
        count[0] += 1
        if count[0] > max_nodes:
            raise PlanningExhausted(max_nodes, count[0])
        a = policy(b)
        if a is None:
            out = problem.terminal(b)[0]
        else:
            out = -problem.cost(b, a)
            for p, nb in _checked(problem.outcomes(b, a)):
                out += p * v(nb)
        memo[k] = out
        return out

    return v(root)


def initial_support(task: TaskSpec, model: "DeclaredModel") -> dict:
    """{z: ((P(configuration | z), start state), ...)} for the task's initial readings under the declared model."""
    counts = ReasoningState(task, tuple((s, 0) for s in task.initial)).design()
    return {z: tuple((p, ReasoningState(task, cfg)) for cfg, p in sorted(model.configurations(counts, z).items()))
            for z in model.scenarios}


def pareto_maxmin(problem: OutcomeProblem, root: ReasoningState | None = None, *, support: dict | None = None,
                  max_nodes: int = 5000, max_front: int = 2000) -> tuple:
    """Exact fixed-scenario robust value max over deterministic policies of min over z of V_z^pi (the
    non-rectangular oracle), by Pareto sets of per-scenario value vectors. The start is a state (``root``) or
    nature's draw of the initial configuration given the scenario (``support``, as ``initial_support``). Returns
    (value, root front size, nodes). Small instances only: the budgets raise PlanningExhausted."""
    objective, model = problem.objective, problem.model
    if (root is None) == (support is None):
        raise SpecificationError("pareto_maxmin", "a root state or a support, not both")
    Z = model.consistent(root.readings, root.reports) if root is not None else tuple(z for z in model.scenarios
                                                                                     if support.get(z))
    if not Z:
        raise InvalidOutcomeModel("no consistent scenario at the root")
    memo: dict = {}
    count = [0]

    def prune(vectors):
        vectors = sorted(set(vectors), reverse=True)
        out = []
        for v in vectors:
            if not any(all(a is None or a >= b for a, b in zip(w, v)) for w in out):
                out.append(v)
        if len(out) > max_front:
            raise PlanningExhausted(max_front, len(out))
        return out

    def front(b):
        k = problem.key(b)
        if k in memo:
            return memo[k]
        count[0] += 1
        if count[0] > max_nodes:
            raise PlanningExhausted(max_nodes, count[0])
        live = set(model.consistent(b.readings, b.reports))
        options = [tuple(objective.task.abstain if z in live else None for z in Z)]
        view = objective.admission.assess(b, objective.K, objective.requests)
        if view.certified and live:
            vec = objective.commit_vector(b, view)
            options.append(tuple(vec[z] if z in live else None for z in Z))
        for a in problem.actions(b):
            per = problem.scenario_outcomes(b, a)
            children: dict = {}
            for z, outs in per.items():
                for p, nb in outs:  # distinct observations can share a canonical child: add, never overwrite
                    probs = children.setdefault(problem.key(nb), [nb, {}])[1]
                    probs[z] = probs.get(z, ZERO) + p
            partial = [tuple(-problem.cost(b, a) if z in live else None for z in Z)]
            for nb, probs in children.values():
                child = front(nb)
                partial = prune(tuple(None if s is None else s + probs.get(z, ZERO) * (0 if c is None else c)
                                      for z, s, c in zip(Z, base, cv))
                                for base in partial for cv in child)
            options.extend(partial)
        out = prune(options)
        memo[k] = out
        return out

    if root is not None:
        root_front = front(root)
    else:  # nature draws the initial configuration given the (fixed) scenario
        starts: dict = {}
        for z, items in support.items():
            for p, st in items:
                entry = starts.setdefault(problem.key(st), [st, {}])
                entry[1][z] = entry[1].get(z, ZERO) + p
        root_front = [tuple(ZERO for _ in Z)]
        for st, probs in starts.values():
            child = front(st)
            root_front = prune(tuple(s + probs.get(z, ZERO) * (0 if c is None else c) for z, s, c in zip(Z, base, cv))
                               for base in root_front for cv in child)
    best = max(min(x for x in v if x is not None) for v in root_front)
    return best, len(root_front), count[0]


def rectangularity_check(task: TaskSpec, K: int = 1, *, max_nodes: int = 5000, max_front: int = 2000) -> dict:
    """The robust chain at the start of ``task`` (level K, unrestricted objective): V_R (the rectangular recursion,
    nature re-chooses), V_P (the fixed-scenario max-min, Pareto oracle) and V_B (Bayes, declared prior). For every
    prior V_B >= V_P >= V_R. Returns the three values and the gaps, or RESOURCE_EXHAUSTED."""
    model, adm = DeclaredModel(task), Admission(task)
    support = initial_support(task, model)
    out: dict = {"task": task.name, "K": K}
    try:
        rob = Search(OutcomeProblem(Objective(task, model, adm, K, "ROBUST")), robust=True, max_nodes=max_nodes)
        bay = Search(OutcomeProblem(Objective(task, model, adm, K, "BAYES")), max_nodes=max_nodes)
        v_r = min(sum((p * rob.value(st) for p, st in items), ZERO) for z, items in support.items())
        v_b = sum((model.prior[z] * sum((p * bay.value(st) for p, st in items), ZERO) for z, items in support.items()),
                  ZERO)
        v_p, front_size, nodes = pareto_maxmin(OutcomeProblem(Objective(task, model, adm, K, "BAYES")),
                                               support=support, max_nodes=max_nodes, max_front=max_front)
    except PlanningExhausted as e:
        out["status"] = f"RESOURCE_EXHAUSTED: {e}"
        return out
    out.update(status="EXACT", v_rectangular=v_r, v_pareto=v_p, v_bayes=v_b, front=front_size, nodes=nodes,
               rectangular_gap=v_p - v_r, bayes_gap=v_b - v_p, chain_holds=v_r <= v_p <= v_b)
    return out


# --------------------------------------------------------------------------- policies

class Context:
    """Per-task shared caches. Caches change latency, never decisions or the metered counts."""

    def __init__(self, task: TaskSpec):
        self.task = task
        self.model = DeclaredModel(task)
        self.admission = Admission(task)


class Policy:
    """A policy over reasoning states. ``choose`` returns an available Action or None (stop). At the stop, the
    runner certifies through BunnyNet at level K and commits only if ``wants_commit`` and, for a value-adaptive
    policy, only at a (design, family) pair of ``pairs``."""

    name = "policy"
    adaptive = False

    def __init__(self, ctx: Context, *, max_nodes: int = MAX_NODES):
        self.ctx, self.task, self.max_nodes = ctx, ctx.task, max_nodes
        self.K, self.pairs, self.planned, self.bounds = 1, None, None, None
        self.requests = RequestLog()
        self.searches: list = []
        self.notes: dict = {}
        self.episode_notes: dict = {}
        self.ready = False
        self.exhausted: PlanningExhausted | None = None  # the specification's plan ran out of its budget
        self.walks = [0]  # states visited by committing_pairs and reach_probabilities (metered as nodes)
        self.plan_nodes = self.plan_requests = 0
        self.plan_seconds = 0.0

    @property
    def nodes(self) -> int:
        """Search expansions plus the states visited by the policy-tree walks that fix the committing set."""
        return sum(s.nodes for s in self.searches) + self.walks[0]

    def objective(self, K: int, mode: str = "BAYES") -> Objective:
        return Objective(self.task, self.ctx.model, self.ctx.admission, K, mode, self.requests)

    def plan(self, state: ReasoningState) -> None:
        """Specification-level planning: it may use the task and the initial design, never a value."""

    def begin(self, state: ReasoningState) -> None:
        """Episode-level preparation on the observed start state."""

    def prepare(self, state: ReasoningState) -> None:
        """Plan once per declared specification (metered as plan units); each later call starts an episode. A plan
        that exhausts its budget is charged as plan units and is not repeated: every episode of the specification
        then ends RESOURCE_EXHAUSTED."""
        self.episode_notes = {}
        if self.exhausted is not None:
            raise self.exhausted
        if not self.ready:
            t0 = time.perf_counter()
            try:
                self.plan(design_belief(state))
            except PlanningExhausted as e:
                self.exhausted = e
                raise
            finally:
                self.plan_seconds = time.perf_counter() - t0
                self.plan_nodes, self.plan_requests = self.nodes, len(self.requests)
                for s in self.searches:
                    s.freeze()
                self.requests.freeze()
                self.walks[0] = 0
            self.ready = True
        else:
            for s in self.searches:
                s.episode()
            self.requests.live = set()
            self.walks[0] = 0
        self.begin(state)

    def choose(self, state: ReasoningState):
        return None

    def wants_commit(self, state: ReasoningState, view: AdmissionView) -> bool:
        return view.certified


class NoAcquisition(Policy):
    name = "no_acquisition"


def _evidence_actions(state: ReasoningState) -> tuple:
    return tuple(a for a in state.actions() if a.op in ACQUISITION_OPS)


class DirectThreshold(Policy):
    """R11A's direct policy with the R10 design stopping rule: the first available acquisition in declared
    order until the design is pinned. Value-blind."""

    name = "direct_threshold"

    def choose(self, state):
        if pinned(state):
            return None
        acts = _evidence_actions(state)
        return acts[0] if acts else None


class CheapestFirst(Policy):
    name = "cheapest_first"

    def choose(self, state):
        if pinned(state):
            return None
        acts = _evidence_actions(state)
        return min(acts, key=lambda a: action_cost(self.task, a)) if acts else None


class FixedSequence(Policy):
    """Round robin over every declared action (sources, then diagnostics) while the budget allows. Value-blind."""

    name = "fixed_sequence"

    def choose(self, state):
        order = [Action(s.op, s.name) for s in self.task.sources] + [Action(d.op, d.name) for d in self.task.diagnostics]
        avail = state.actions()
        start = len(state.attempts)
        for j in range(len(order)):
            a = order[(start + j) % len(order)]
            if a in avail:
                return a
        return None


class EntropyPolicy(Policy):
    """Uncertainty-only: the acquisition with the largest precision gain about theta per unit cost, ignoring the
    explanations, the diagnostics and the risk, until the pooled precision alone would meet the tolerance."""

    name = "entropy"

    def choose(self, state):
        lam = sum((Fraction(n) / self.task.source(s).variance for s, n in state.counts().items()), ZERO)
        if lam > 0 and ONE / lam <= self.task.alpha * self.task.u_max * self.task.u_max:
            return None
        acts = _evidence_actions(state)
        if not acts:
            return None
        return max(acts, key=lambda a: (ONE / self.task.source(a.target).variance) / action_cost(self.task, a))


class R10DDesignNecessary(Policy):
    """The R10D exact plan under the design-necessary loss (C14). It commits whenever BunnyNet certifies."""

    name = "r10d_design_necessary"

    def plan(self, state):
        self.problem = DesignNecessaryProblem(self.task)
        self.search = Search(self.problem, max_nodes=self.max_nodes)
        self.searches = [self.search]
        self.planned = self.search.value(self.problem.start(state))
        self.notes["excluded"] = self.problem.excluded

    def choose(self, state):
        return self.search.choice(self.problem.start(state))


class DesignExact(Policy):
    """The exact value-blind plan (decisions on deliveries and reports only), certified at (alpha, delta)."""

    name = "design_exact"
    mode = "BAYES"

    def plan(self, state):
        self.obj = self.objective(1, self.mode)
        self.problem = DesignProblem(self.obj, robust=self.mode == "ROBUST")
        self.search = Search(self.problem, robust=self.mode == "ROBUST", max_nodes=self.max_nodes)
        self.searches = [self.search]
        self.planned = self.search.value(design_belief(state))

    def choose(self, state):
        return self.search.choice(design_belief(state))

    def wants_commit(self, state, view):
        return view.certified and self.obj.terminal(canonical_state(state))[1] == "COMMIT"


class _Adaptive(Policy):
    """Value-adaptive planning with the adaptivity ladder. The allocation K and the committing set are fixed
    before any certifying value is read, the initial readings included: the planner values each K by the
    expectation over the initial configurations (``initial_support``) and collects the committing pairs over
    all of them. The episode then acts on the observed configuration with the chosen K."""

    adaptive = True
    mode = "BAYES"
    depth: int | None = None
    pick = "BEST_VALUE"  # or SMALLEST_VALID_K

    def initial_support(self) -> dict:
        return initial_support(self.task, self.ctx.model)

    def pre_value(self, search, support: dict):
        vals = {z: sum((p * search.value(st, self.depth) for p, st in items), ZERO) for z, items in support.items()}
        if self.mode == "ROBUST":
            return min(vals.values())
        return sum((self.ctx.model.prior[z] * v for z, v in vals.items()), ZERO)

    def _plan(self, obj, support):
        problem = OutcomeProblem(obj)
        search = Search(problem, robust=self.mode == "ROBUST", max_nodes=self.max_nodes)
        self.searches.append(search)
        value = self.pre_value(search, support)
        policy = (lambda b, s=search, d=self.depth: s.choice(b, d))
        roots = [st for items in support.values() for _, st in items]
        pairs = committing_pairs(problem, policy, roots, max_nodes=self.max_nodes, meter=self.walks)
        return value, obj, problem, search, policy, pairs

    def plan_at(self, K: int, support: dict):
        """The unrestricted plan at level K; if it commits at more than K pairs, the plan restricted to its K most
        probable committing pairs (Bayes: under the declared prior; robust: the largest probability under any one
        scenario). The restricted plan is a valid allocation, not the constrained optimum."""
        out = self._plan(self.objective(K, self.mode), support)
        if len(out[5]) <= K:
            return out + ("UNRESTRICTED",)
        problem, policy = out[2], out[4]
        if self.mode == "BAYES":
            starts = [(self.ctx.model.prior[z] * p, st) for z, items in support.items() for p, st in items]
            reach = reach_probabilities(problem, policy, starts, max_nodes=self.max_nodes, meter=self.walks)
        else:
            reach = {}
            for z, items in support.items():
                for pair, p in reach_probabilities(problem, policy, items, scenario=z, max_nodes=self.max_nodes,
                                                   meter=self.walks).items():
                    reach[pair] = max(reach.get(pair, ZERO), p)
        allowed = frozenset(sorted(reach, key=lambda x: (-reach[x], canonical(x)))[:K])
        obj = RestrictedObjective(self.task, self.ctx.model, self.ctx.admission, K, self.mode, allowed, self.requests)
        return self._plan(obj, support) + ("RESTRICTED",)

    def blind_candidate(self, state):
        return None

    def plan(self, state):
        support = self.initial_support()
        cands = []
        blind = self.blind_candidate(state)
        if blind is not None:
            cands.append(blind)
        for K in self.task.ladder:
            value, obj, problem, search, policy, pairs, kind = self.plan_at(K, support)
            self.notes.setdefault("ladder", []).append((K, value, len(pairs), len(pairs) <= K, kind))
            if len(pairs) <= K:
                cands.append((value, K, ("ADAPTIVE", obj, problem, search, policy, pairs)))
                if self.pick == "SMALLEST_VALID_K":
                    break
        if self.pick == "SMALLEST_VALID_K":
            adaptive = [c for c in cands if c[2][0] == "ADAPTIVE"]
            chosen = adaptive[0] if adaptive else None
        else:
            chosen = None
            for c in cands:  # strict improvement keeps the earlier (value-blind, then smaller K) candidate on ties
                if chosen is None or c[0] > chosen[0]:
                    chosen = c
        if chosen is None:  # no allocation on the ladder is valid: stop now (value-blind, K = 1)
            obj = self.objective(1, self.mode)
            chosen = (None, 1, ("NONE", obj))
            self.notes["fallback"] = "NO_VALID_ADAPTIVITY_ALLOCATION"
        self.planned, self.K, self.route = chosen[0], chosen[1], chosen[2]
        if self.route[0] == "ADAPTIVE":
            self.pairs = self.route[5]
        self.notes["route"] = self.route[0]

    def begin(self, state):
        if self.route[0] == "ADAPTIVE":
            self.episode_notes["conditional_value"] = self.route[3].value(canonical_state(state), self.depth)

    def choose(self, state):
        if self.route[0] == "NONE":
            return None
        if self.route[0] == "BLIND":
            return self.route[2].choice(design_belief(state))
        return self.route[4](canonical_state(state))

    def wants_commit(self, state, view):
        obj = self.route[1]
        return view.certified and obj.terminal(canonical_state(state))[1] == "COMMIT"


class OutcomeConditioned(_Adaptive):
    """The exact outcome-conditioned plan: the best of the exact value-blind plan and the exact value-adaptive
    plan at each valid K of the ladder (Bayes, under the declared prior)."""

    name = "oc_exact"

    def blind_candidate(self, state):
        obj = self.objective(1, self.mode)
        problem = DesignProblem(obj, robust=self.mode == "ROBUST")
        search = Search(problem, robust=self.mode == "ROBUST", max_nodes=self.max_nodes)
        self.searches.append(search)
        value = search.value(design_belief(state))
        self.notes["blind_value"] = value
        return value, 1, ("BLIND", obj, search)


class RobustPlanner(OutcomeConditioned):
    """The rectangular robust plan (no scenario probabilities): value-blind and value-adaptive candidates."""

    name = "robust"
    mode = "ROBUST"


class Greedy(_Adaptive):
    """Depth-1 lookahead under the R11D objective (the myopic task-value rule), at the valid K of the ladder with
    the best depth-1 value."""

    name = "greedy"
    depth = 1


class Bounded(_Adaptive):
    """Depth-2 lookahead (receding horizon), at the valid K with the best depth-2 value. Reports certified root
    bounds [lower, upper] on
    V* at its level: lower is the value of a feasible policy that stops at the horizon; upper scores the
    horizon by max(U_stop, R_c - c_min). A positive gap is reported as such, never as optimality."""

    name = "bounded"
    depth = 2

    def plan(self, state):
        super().plan(state)
        self.upper = Search(OutcomeProblem(self.objective(self.K, self.mode)), max_nodes=self.max_nodes, leaf="UPPER")
        self.searches.append(self.upper)

    def begin(self, state):
        super().begin(state)
        root = canonical_state(state)
        lo = self.route[3].value(root, self.depth) if self.route[0] == "ADAPTIVE" else self.route[1].terminal(root)[0]
        hi = self.upper.value(root, self.depth)
        self.bounds = (lo, hi)
        self.episode_notes["gap"] = hi - lo
        self.episode_notes["claim"] = "EXACT" if hi == lo else "APPROXIMATE_WITH_CERTIFIED_BOUNDS"


POLICIES = ("no_acquisition", "direct_threshold", "fixed_sequence", "cheapest_first", "entropy", "greedy",
            "r10d_design_necessary", "design_exact", "oc_exact", "robust", "bounded")
_CLASSES = {c.name: c for c in (NoAcquisition, DirectThreshold, FixedSequence, CheapestFirst, EntropyPolicy, Greedy,
                                R10DDesignNecessary, DesignExact, OutcomeConditioned, RobustPlanner, Bounded)}


def make_policy(name: str, ctx: Context, *, max_nodes: int = MAX_NODES) -> Policy:
    if name not in _CLASSES:
        raise SpecificationError("policy", f"one of {POLICIES}")
    return _CLASSES[name](ctx, max_nodes=max_nodes)


# --------------------------------------------------------------------------- episodes

@dataclass(frozen=True)
class EpisodeResult:
    policy: str
    decision: str  # COMMIT or ABSTAIN
    reason: str
    lower: Fraction | None
    upper: Fraction | None
    final: ReasoningState
    steps: tuple  # ((action label, observation kind, value), ...)
    K: int
    planned: Fraction | None
    bounds: tuple | None
    nodes: int  # online nodes of this episode
    requests: int  # online admission requests of this episode (beyond the plan's)
    seconds: float  # online latency of this episode
    plan_nodes: int  # the declared specification's plan (constant per policy and specification)
    plan_requests: int
    plan_seconds: float
    notes: tuple
    survivors: tuple = ()  # the surviving hypotheses of the final certification

    @property
    def spent(self) -> Fraction:
        return self.final.spent

    @property
    def online_units(self) -> int:
        return self.nodes + ADMISSION_UNITS * self.requests

    @property
    def plan_units(self) -> int:
        return self.plan_nodes + ADMISSION_UNITS * self.plan_requests

    @property
    def compute_units(self) -> int:
        """Charged per task as if the plan were made for this task alone (no amortization)."""
        return self.plan_units + self.online_units


def run_episode(task: TaskSpec, policy: Policy, host) -> EpisodeResult:
    """Run a policy. ``host`` supplies ``initial_values()`` and ``execute(action) -> Observation``; the policy
    sees reasoning states only. A commitment needs BunnyNet's certificate at the policy's level, its
    verification, the policy's own commit rule and, for a value-adaptive policy, a declared pair."""
    state = initial_state(task, host.initial_values())
    steps, reason = [], ""
    try:
        policy.prepare(state)
    except PlanningExhausted as e:
        reason = f"RESOURCE_EXHAUSTED: {e}"
    t0 = time.perf_counter()
    try:
        while not reason:
            a = policy.choose(state)
            if a is None:
                break
            if a not in state.actions():
                reason = "MASK_REFUSED:" + next((r for x, ok, r in state.masked() if x == a), "UNDECLARED")
                break
            obs = host.execute(a)
            state = transition(state, a, obs)
            steps.append((a.label, obs.kind, obs.value))
    except PlanningExhausted as e:
        reason = f"RESOURCE_EXHAUSTED: {e}"
    seconds = time.perf_counter() - t0
    decision, lower, upper, survivors = "ABSTAIN", None, None, ()
    if not reason.startswith("RESOURCE_EXHAUSTED"):
        view, rep, problems = policy.ctx.admission.certify(state, policy.K)
        survivors = view.survivors
        if not view.certified:
            reason = reason or f"NOT_CERTIFIED:{view.disposition}"
        elif problems:
            reason = "VERIFY_FAILED:" + ";".join(problems)
        elif not policy.wants_commit(state, view):
            reason = reason or "RISK_EXCEEDS_REWARD"
        elif policy.adaptive and policy.pairs is not None and commit_pair(state) not in policy.pairs:
            reason = "ADAPTIVITY_SET_EXCEEDED"
        else:
            decision, lower, upper = "COMMIT", view.lower, view.upper
            reason = reason or "CERTIFIED"
    notes = {**policy.notes, **policy.episode_notes}
    return EpisodeResult(policy.name, decision, reason, lower, upper, state, tuple(steps), policy.K, policy.planned,
                         policy.bounds, policy.nodes, len(policy.requests), seconds, policy.plan_nodes,
                         policy.plan_requests, policy.plan_seconds, tuple(sorted((k, str(v)) for k, v in notes.items())),
                         survivors)


__all__ = ["ACQUISITION_OPS", "ADMISSION_UNITS", "ASSUMPTIONS", "Action", "Admission", "AdmissionView", "COARSE",
           "Context", "DIAGNOSTIC_OPS", "DeclaredModel", "DesignNecessaryProblem", "DesignProblem", "Diagnostic",
           "EpisodeResult", "MAX_NODES", "NONE", "Noise", "Objective", "Observation", "OutcomeProblem", "POLICIES",
           "PRECISE", "Policy", "RADIUS_BITS", "ReasoningState", "RequestLog", "RestrictedObjective", "SCOPES",
           "Scenario", "Search", "Source", "StateContract", "TaskSpec", "TransitionRejected", "action_cost",
           "canonical_readings", "canonical_state", "commit_pair", "committing_pairs", "delivery_probability",
           "design_belief", "evaluate_policy", "evidence_state", "family_for", "initial_state", "initial_support",
           "make_policy", "pareto_maxmin", "pinned", "reach_probabilities", "rectangularity_check", "run_episode",
           "scalar_robust", "transition"]
