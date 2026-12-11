"""Model-family robustness (R10C): intervals certified under a bounded declared family of models.

A *hypothesis* is one model of the world: which declarations hold. It is expressed as the evidence
state that is valid under it, derived from one base state (the delivered evidence) by declared
transitions. "Source s may violate its declaration arbitrarily", for example, is the base state with
s revoked. A *model family* is a bounded set of hypotheses, fixed before the data look, plus its
*scope*: the assumption that at least one hypothesis is valid (its remaining declarations hold). The
scope is an assumption, not a result.

For each hypothesis M, BunnyNet gives the interval I_M at level alpha (fixed-time, under M's own
declarations). The robust interval is the hull

    I_robust = hull(union over M of I_M).

If M* is valid, I_robust contains I_{M*}, which covers the target with probability at least
1 - alpha. Only one fixed valid hypothesis has to cover, and which one is fixed by the world, not by
the data. So there is no multiplicity penalty, whether the hypotheses are mutually exclusive or
nested (if no source violates, every leave-out hypothesis is valid too).

Elimination is a separate statistical decision with its own budget delta. A hypothesis is
eliminated when its own evidence contradicts its own declarations. The test is an exact pairwise
Chebyshev test between the single-partition estimates of its partitions, Bonferroni over its
testable pairs at delta. The testable pairs depend on designs only. Under a valid hypothesis a false
elimination has probability at most delta. So the hull over the surviving hypotheses covers with
probability at least 1 - alpha - delta, and the answer budget alpha is never spent on elimination.
Elimination needs INDEPENDENT_BLOCKS (Var(t_i - t_j) = V_i + V_j), and without it nothing is
eliminated. Surviving the test certifies nothing. A hypothesis that is not refuted is not thereby
reliable, and graph consistency is never turned into a reliability certificate: sources that share
a common-mode error agree with each other and with a falsehood.

Dispositions (``RobustReport.disposition``):

* ``CERTIFIED_UNDER_BOUNDED_FAMILY``: every surviving hypothesis has a bounded interval, and the
  hull's half-width is at most u_max. The claim is conditional on the scope.
* ``INSUFFICIENT_EVIDENCE``: the hull is bounded but wider than the tolerance.
* ``UNIDENTIFIABLE``: some surviving hypothesis leaves the target unidentifiable (certified by
  BunnyNet with a witness). Under the family the target cannot be pinned down. This is a correct
  impossibility result, not a failure.
* ``UNRESOLVED``: some surviving hypothesis could not be assessed (influential evidence without a
  bias bound, an unsupported assumption, resource exhaustion, an unresolved interval search).
* ``FAMILY_REFUTED``: every hypothesis was eliminated. No member of the declared family is
  consistent with the data at level delta, so the scope itself is in doubt.
* ``REJECTED_STALE``: the base state is not the family's.
* ``INVALID_SPECIFICATION``: the family is malformed, a hypothesis cannot be derived, or two
  hypotheses name one state, model and target (an identity collision).

Consistency (``RobustReport.consistency``) is reported separately:

* ``CONSISTENT``: nothing was eliminated.
* ``INCONSISTENT``: some hypotheses were eliminated.
* ``FAMILY_REFUTED``: all of them were.
* ``NOT_TESTED``: no hypothesis had a testable pair (no elimination budget, no independence
  declaration, or fewer than two partitions that identify the target alone).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, replace
from fractions import Fraction

from .contracts import INDEPENDENT_BLOCKS, Disposition
from .exact import ONE, ZERO, SpecificationError, canonical, digest, q
from .governor import AdmissionQuery, BunnyNetState, EpistemicGovernor, Rejection, StructuralGovernor
from .resources import Meter, ResourceExhausted
from .sufficient_state import UnsupportedCorrelation
from .uncertainty import CoverageSpec, sqrt_interval
from .verification import VERIFIER_VERSION

D = Disposition
WIDE = Fraction(10) ** 12  # tolerance used only to obtain each hypothesis's certified radius
TEST_BITS = 64
DISPOSITIONS = ("CERTIFIED_UNDER_BOUNDED_FAMILY", "INSUFFICIENT_EVIDENCE", "UNIDENTIFIABLE", "UNRESOLVED",
                "FAMILY_REFUTED", "REJECTED_STALE", "INVALID_SPECIFICATION")
CONSISTENCY = ("CONSISTENT", "INCONSISTENT", "FAMILY_REFUTED", "NOT_TESTED")


@dataclass(frozen=True)
class Hypothesis:
    name: str
    transitions: tuple = ()  # derivation of the hypothesis's evidence state from the family's base state
    statement: str = ""  # what the hypothesis says about the world (declared, not checked)
    model: str = "identity"
    target: tuple = (1,)

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name:
            raise SpecificationError("hypothesis.name", "non-empty str")
        object.__setattr__(self, "transitions", tuple(self.transitions))
        object.__setattr__(self, "target", tuple(q(x, "hypothesis.target") for x in self.target))

    def canonical(self) -> str:
        return "Hypothesis" + canonical((self.name, tuple(t.canonical() for t in self.transitions), self.statement,
                                         self.model, self.target))


@dataclass(frozen=True)
class ModelFamily:
    name: str
    scope: str  # the declared assumption: at least one hypothesis is valid
    base_digest: str  # the delivered evidence every hypothesis is derived from
    hypotheses: tuple
    delta: Fraction = ZERO  # elimination budget; zero means no elimination
    verifier_version: str = VERIFIER_VERSION

    def __post_init__(self):
        object.__setattr__(self, "delta", q(self.delta, "family.delta"))
        object.__setattr__(self, "hypotheses", tuple(self.hypotheses))

    def canonical(self) -> str:
        return "ModelFamily" + canonical((self.name, self.scope, self.base_digest, self.hypotheses, self.delta,
                                          self.verifier_version))

    def digest(self) -> str:
        return digest(self)

    def violations(self) -> tuple:
        out = []
        if not self.hypotheses:
            out.append("a family needs at least one hypothesis")
        if any(not isinstance(h, Hypothesis) for h in self.hypotheses):
            return tuple(out + ["Hypothesis objects required"])
        names = [h.name for h in self.hypotheses]
        if len(set(names)) != len(names):
            out.append("hypothesis names must be unique")
        if not ZERO <= self.delta < ONE:
            out.append("delta must lie in [0, 1)")
        if not isinstance(self.scope, str) or not self.scope.strip():
            out.append("the scope (what the family assumes about the world) must be declared")
        if not isinstance(self.base_digest, str) or not re.fullmatch(r"[0-9a-f]{64}", self.base_digest):
            out.append("base_digest must be a sha256 hex digest")
        if self.verifier_version != VERIFIER_VERSION:
            out.append(f"family issued for verifier {self.verifier_version!r}, not {VERIFIER_VERSION!r}")
        return tuple(out)


@dataclass(frozen=True)
class HypothesisResult:
    name: str
    state_digest: str
    status: str  # BOUNDED, UNIDENTIFIABLE, or the BunnyNet disposition that left it unassessed
    estimate: Fraction | None = None
    radius: Fraction | None = None  # certified upper bound of the radius at the answer level alpha
    eliminated: bool = False
    tested_pairs: int = 0
    edges: tuple = ()
    detail: str = ""

    @property
    def interval(self) -> tuple | None:
        return None if self.estimate is None else (self.estimate - self.radius, self.estimate + self.radius)

    def canonical(self) -> str:
        return "HypothesisResult" + canonical((self.name, self.state_digest, self.status, self.estimate, self.radius,
                                               self.eliminated, self.tested_pairs, self.edges, self.detail))


@dataclass(frozen=True)
class RobustReport:
    disposition: str
    consistency: str
    alpha: Fraction
    delta: Fraction
    u_max: Fraction
    family_digest: str
    base_digest: str
    results: tuple = ()
    lower: Fraction | None = None
    upper: Fraction | None = None
    claim: str = ""
    detail: str = ""

    @property
    def estimate(self) -> Fraction | None:
        return None if self.lower is None else (self.lower + self.upper) / 2

    @property
    def radius(self) -> Fraction | None:
        return None if self.lower is None else (self.upper - self.lower) / 2

    @property
    def certified(self) -> bool:
        return self.disposition == "CERTIFIED_UNDER_BOUNDED_FAMILY"

    def surviving(self) -> tuple:
        return tuple(r.name for r in self.results if not r.eliminated)

    def eliminated(self) -> tuple:
        return tuple(r.name for r in self.results if r.eliminated)

    def result(self, name: str) -> HypothesisResult | None:
        return next((r for r in self.results if r.name == name), None)

    def canonical(self) -> str:
        return "RobustReport" + canonical((self.disposition, self.consistency, self.alpha, self.delta, self.u_max,
                                           self.family_digest, self.base_digest, self.results, self.lower, self.upper,
                                           self.claim, self.detail))

    def digest(self) -> str:
        return digest(self)


def derive_states(base: BunnyNetState, family: ModelFamily) -> tuple:
    """({name: state}, failures). Pure: applies each hypothesis's transitions to the base state."""
    structural, states, failures = StructuralGovernor(), {}, []
    for h in family.hypotheses:
        st = base
        try:
            for t in h.transitions:
                st = structural.apply(st, t, Meter(st.policy))[0]
        except Rejection as r:
            failures.append(f"{h.name}: {r.disposition.value}: {r.obligation}")
            continue
        except (UnsupportedCorrelation, ResourceExhausted, SpecificationError) as e:
            failures.append(f"{h.name}: {type(e).__name__}: {e}")
            continue
        states[h.name] = st
    return states, tuple(failures)


def _bias_upper(rep) -> Fraction:
    b = rep.bias_rational or ZERO
    for s in rep.bias_sqrt_terms:
        b += sqrt_interval(s, TEST_BITS)[1]
    return b


def single_partition_stats(state: BunnyNetState, model: str, target: tuple, cache: dict | None = None) -> dict:
    """{pid: (estimate, V, certified upper bound of the bias bound)} for each partition whose evidence
    alone identifies the target with every influential block bounded. Pure."""
    cache = {} if cache is None else cache
    out, governor = {}, EpistemicGovernor()
    for part in state.partitions:
        key = (part.canonical(), model, target, state.d, state.models, state.assumptions, state.policy)
        if key not in cache:
            alone = replace(state, partitions=(part,))
            rep = governor.assess(alone, AdmissionQuery(model, target, WIDE, CoverageSpec("CHEBYSHEV", Fraction(1, 2))),
                                  Meter(alone.policy))
            ok = (rep.identifiability is D.IDENTIFIABLE_CERTIFIED and rep.estimate is not None
                  and rep.disposition is not D.UNCERTIFIED_EVIDENCE)
            cache[key] = (rep.estimate, rep.variance, _bias_upper(rep)) if ok else None
        if cache[key] is not None:
            out[part.pid] = cache[key]
    return out


def elimination_test(state: BunnyNetState, model: str, target: tuple, delta, cache: dict | None = None) -> tuple:
    """(eliminated, tested pairs, edges). For partitions i, j whose declarations hold,
    |t_i - t_j| - B_i - B_j <= |noise_i - noise_j|, and Chebyshev bounds each pair's false edge at
    1/k^2. With k^2 = pairs/delta the chance of any false edge is at most delta (Bonferroni)."""
    delta = q(delta, "delta")
    if delta <= 0:
        return False, 0, ()
    stats = single_partition_stats(state, model, target, cache)
    pids = sorted(stats)
    pairs = [(a, b) for i, a in enumerate(pids) for b in pids[i + 1:]]
    if not pairs:
        return False, 0, ()
    k2 = Fraction(len(pairs)) / delta
    edges = []
    for a, b in pairs:
        (ta, va, ba), (tb, vb, bb) = stats[a], stats[b]
        dev = abs(ta - tb) - ba - bb
        if dev > 0 and dev * dev > k2 * (va + vb):
            edges.append((a, b))
    return bool(edges), len(pairs), tuple(edges)


def robust_assess(base: BunnyNetState, family: ModelFamily, *, alpha, u_max, cache: dict | None = None) -> RobustReport:
    """The hull over the hypotheses of ``family`` that survive elimination, on the base state."""
    alpha, u_max = q(alpha, "alpha"), q(u_max, "u_max")
    ok_family = isinstance(family, ModelFamily)
    common = dict(alpha=alpha, delta=family.delta if ok_family else ZERO, u_max=u_max,
                  family_digest=family.digest() if ok_family else "",
                  base_digest=base.digest() if isinstance(base, BunnyNetState) else "")
    if not ok_family or family.violations():
        detail = "; ".join(family.violations()) if ok_family else "ModelFamily required"
        return RobustReport("INVALID_SPECIFICATION", "NOT_TESTED", detail=detail, **common)
    if not isinstance(base, BunnyNetState):
        return RobustReport("INVALID_SPECIFICATION", "NOT_TESTED", detail="BunnyNetState required", **common)
    if not ZERO < alpha < ONE or alpha + family.delta >= ONE or u_max < 0:
        return RobustReport("INVALID_SPECIFICATION", "NOT_TESTED",
                            detail="need 0 < alpha, alpha + delta < 1 and u_max >= 0", **common)
    if base.digest() != family.base_digest:
        return RobustReport("REJECTED_STALE", "NOT_TESTED",
                            detail="the base state is not the family's (stale or another evidence authority)", **common)
    states, failures = derive_states(base, family)
    if failures:
        return RobustReport("INVALID_SPECIFICATION", "NOT_TESTED",
                            detail="hypotheses cannot be derived: " + "; ".join(failures), **common)
    keys = [(states[h.name].digest(), h.model, h.target) for h in family.hypotheses]
    if len(set(keys)) != len(keys):
        return RobustReport("INVALID_SPECIFICATION", "NOT_TESTED",
                            detail="identity collision: two hypotheses name one state, model and target", **common)
    governor, cache, results, tested_any = EpistemicGovernor(), {} if cache is None else cache, [], False
    for h in family.hypotheses:
        st = states[h.name]
        rep = governor.assess(st, AdmissionQuery(h.model, h.target, WIDE, CoverageSpec("CHEBYSHEV", alpha)),
                              Meter(st.policy))
        if rep.disposition is D.ADMITTED and rep.estimate is not None:
            status, est, rad, detail = "BOUNDED", rep.estimate, rep.radius_upper, ""
        elif rep.disposition is D.NONIDENTIFIABLE_CERTIFIED:
            status, est, rad, detail = "UNIDENTIFIABLE", None, None, rep.obligation
        else:
            status, est, rad, detail = rep.disposition.value, None, None, rep.obligation
        eliminated, tested, edges = False, 0, ()
        if family.delta > 0 and INDEPENDENT_BLOCKS in st.assumptions:
            eliminated, tested, edges = elimination_test(st, h.model, h.target, family.delta, cache)
            tested_any = tested_any or tested > 0
        results.append(HypothesisResult(h.name, st.digest(), status, est, rad, eliminated, tested, edges, detail))
    results = tuple(results)
    alive = [r for r in results if not r.eliminated]
    if not tested_any:
        consistency = "NOT_TESTED"
    elif not alive:
        consistency = "FAMILY_REFUTED"
    else:
        consistency = "INCONSISTENT" if len(alive) < len(results) else "CONSISTENT"
    if not alive:
        return RobustReport("FAMILY_REFUTED", consistency, results=results,
                            detail="every hypothesis was eliminated at level delta", **common)
    if any(r.status == "UNIDENTIFIABLE" for r in alive):
        names = ",".join(r.name for r in alive if r.status == "UNIDENTIFIABLE")
        return RobustReport("UNIDENTIFIABLE", consistency, results=results,
                            detail=f"surviving hypotheses leave the target unidentifiable: {names}", **common)
    if any(r.status != "BOUNDED" for r in alive):
        return RobustReport("UNRESOLVED", consistency, results=results,
                            detail=",".join(f"{r.name}={r.status}" for r in alive if r.status != "BOUNDED"), **common)
    lower = min(r.estimate - r.radius for r in alive)
    upper = max(r.estimate + r.radius for r in alive)
    if (upper - lower) / 2 > u_max:
        return RobustReport("INSUFFICIENT_EVIDENCE", consistency, results=results, lower=lower, upper=upper,
                            detail="hull half-width exceeds u_max", **common)
    claim = (f"ROBUST_HULL_UNDER_DECLARED_FAMILY:{family.name}:miscoverage<=alpha+delta={alpha}+{family.delta}:"
             f"CONDITIONAL_ON_SCOPE[{family.scope}]_AND_THE_SURVIVORS_DECLARATIONS")
    return RobustReport("CERTIFIED_UNDER_BOUNDED_FAMILY", consistency, results=results, lower=lower, upper=upper,
                        claim=claim, **common)


def verify_robust(report: RobustReport, base: BunnyNetState, family: ModelFamily, *, alpha, u_max) -> tuple:
    """Re-derive the report on ``base``; violations if anything differs (forged, stale or altered)."""
    if not isinstance(report, RobustReport):
        return ("RobustReport required",)
    again = robust_assess(base, family, alpha=alpha, u_max=u_max)
    if again.digest() == report.digest():
        return ()
    out = []
    if isinstance(base, BunnyNetState) and report.base_digest != base.digest():
        out.append("the report was issued on another base state (stale or another evidence authority)")
    if isinstance(family, ModelFamily) and report.family_digest != family.digest():
        out.append("the report was issued for another family")
    if (again.lower, again.upper, again.disposition) != (report.lower, report.upper, report.disposition):
        out.append("the hull or disposition differs on re-derivation")
    return tuple(out) or ("the report differs on re-derivation",)


__all__ = ["CONSISTENCY", "DISPOSITIONS", "Hypothesis", "HypothesisResult", "ModelFamily", "RobustReport",
           "derive_states", "elimination_test", "robust_assess", "single_partition_stats", "verify_robust"]
