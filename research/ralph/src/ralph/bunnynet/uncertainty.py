"""Combined uncertainty radius and its exact admission check.

U = B_prov + B_quant + (sum of declared square-root bias terms) + k * sqrt(V)

With only rational bias terms, U <= U_max is decided exactly, without square roots:

    D = U_max - B_prov - B_quant;   admitted  <=>  D >= 0  and  k^2 V <= D^2.

The nonnegativity of D is part of the condition: k^2 V <= D^2 alone would admit a
negative D. With one extra square-root term the comparison is still exact (two-root
identity). With several, certified rational interval bounds of each square root are
refined; an undecided comparison after the declared refinement budget is reported
as SEARCH_UNRESOLVED, never as a pass or a fail.

Coverage multipliers are justified only by declared assumptions:

* CHEBYSHEV: k^2 = 1/alpha. Needs zero-mean noise with known covariance only.
* GAUSSIAN: a declared rational k must exceed the Gaussian quantile. The quantile is
  irrational; the check is a floating-point verification with a safety margin and is
  labelled as such.

Repeated monitoring: a fixed-time interval is not valid at a data-dependent stopping
look. FIXED_TIME coverage is refused for look > 1 or a declared adaptive stop.
UNION_SCHEDULE uses alpha_t = 6 alpha / (pi_up^2 t^2) with the rational upper bound
pi_up^2 = 987/100 > pi^2, so sum_t alpha_t < alpha. That yields simultaneous
coverage over looks by the union bound, *conditional on every look's interval being
valid under its own assumptions*. It is not presented as an unconditional
anytime-valid guarantee.

FINITE_FAMILY (R10B) admits one member of a finite family of candidate estimators whose
allocations alpha_j were fixed before the data look (``family_contract.FamilyContract``):
k_j^2 = 1/alpha_j, and the union bound gives miscoverage <= sum_j alpha_j <= alpha_total for the
data-dependently selected member, conditional on that member's validity. A member with a zero
allocation can be admitted only by a zero-variance estimator (checked by the epistemic governor).
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import isqrt
from statistics import NormalDist

from .contracts import (Disposition, GAUSSIAN_NOISE, KNOWN_COVARIANCE, ZERO_MEAN_NOISE,
                        nonnegative)
from .exact import ONE, ZERO, SpecificationError, q
from .family_contract import ALLOCATED, ZERO_VARIANCE, FamilyContract
from .resources import Meter, meter_or_default

PI_SQUARED_UPPER = Fraction(987, 100)  # pi^2 = 9.8696044... < 9.87
GAUSSIAN_QUANTILE_MARGIN = 1e-9


def sqrt_interval(x: Fraction, bits: int) -> tuple[Fraction, Fraction]:
    """Rational (lo, hi) with lo^2 <= x <= hi^2 and hi - lo <= 2^-bits / denominator(x)."""
    x = q(x, "sqrt argument")
    if x < 0:
        raise SpecificationError("sqrt argument", "negative")
    if x == 0:
        return ZERO, ZERO
    scale = 1 << bits
    n, d = x.numerator, x.denominator
    target = n * d * scale * scale  # sqrt(n/d) = sqrt(n d) / d
    r = isqrt(target)
    lo = Fraction(r, d * scale)
    hi = lo if r * r == target else Fraction(r + 1, d * scale)
    assert lo * lo <= x <= hi * hi
    return lo, hi


def exact_sqrt(x: Fraction) -> Fraction | None:
    """sqrt(x) when x is the square of a rational, else None."""
    x = q(x, "sqrt argument")
    if x < 0:
        return None
    n, d = x.numerator, x.denominator
    rn, rd = isqrt(n), isqrt(d)
    if rn * rn == n and rd * rd == d:
        return Fraction(rn, rd)
    return None


def two_roots_le(s1: Fraction, s2: Fraction, D: Fraction) -> bool:
    """Exact test of sqrt(s1) + sqrt(s2) <= D for rational s1, s2 >= 0."""
    if s1 < 0 or s2 < 0:
        raise SpecificationError("two_roots_le", "negative square")
    if D < 0:
        return False
    rest = D * D - s1 - s2
    return rest >= 0 and 4 * s1 * s2 <= rest * rest


@dataclass(frozen=True)
class CoverageSpec:
    kind: str  # "CHEBYSHEV" or "GAUSSIAN"
    alpha: Fraction
    monitoring: str = "FIXED_TIME"  # or "UNION_SCHEDULE"
    look: int = 1
    adaptive: bool = False
    gaussian_k: Fraction | None = None
    family: FamilyContract | None = None  # FINITE_FAMILY only (R10B)
    member: str | None = None  # FINITE_FAMILY only: the selected member

    def __post_init__(self):
        if self.kind not in ("CHEBYSHEV", "GAUSSIAN"):
            raise SpecificationError("coverage.kind", "CHEBYSHEV or GAUSSIAN")
        a = q(self.alpha, "coverage.alpha")
        if not 0 < a < 1:
            raise SpecificationError("coverage.alpha", "must lie in (0, 1)")
        object.__setattr__(self, "alpha", a)
        if self.monitoring not in ("FIXED_TIME", "UNION_SCHEDULE", "FINITE_FAMILY"):
            raise SpecificationError("coverage.monitoring", "FIXED_TIME, UNION_SCHEDULE or FINITE_FAMILY")
        if self.monitoring == "FINITE_FAMILY":
            if not isinstance(self.family, FamilyContract) or not isinstance(self.member, str) or not self.member:
                raise SpecificationError("coverage.family", "FINITE_FAMILY needs a FamilyContract and a member name")
            if self.kind != "CHEBYSHEV":
                raise SpecificationError("coverage.kind", "finite families are implemented for CHEBYSHEV only")
            if self.alpha != self.family.alpha_total:
                raise SpecificationError("coverage.alpha", "must equal the family's alpha_total")
            if self.look != 1:
                raise SpecificationError("coverage.look", "a finite family is admitted at its single data look")
        elif self.family is not None or self.member is not None:
            raise SpecificationError("coverage.family", "only for FINITE_FAMILY")
        if type(self.look) is not int or self.look < 1:
            raise SpecificationError("coverage.look", "positive int")
        if type(self.adaptive) is not bool:
            raise SpecificationError("coverage.adaptive", "bool")
        if self.kind == "GAUSSIAN":
            if self.gaussian_k is None:
                raise SpecificationError("coverage.gaussian_k", "declared rational k required")
            k = q(self.gaussian_k, "coverage.gaussian_k")
            if k <= 0:
                raise SpecificationError("coverage.gaussian_k", "must be positive")
            object.__setattr__(self, "gaussian_k", k)
        elif self.gaussian_k is not None:
            raise SpecificationError("coverage.gaussian_k", "only for GAUSSIAN")

    def canonical(self) -> str:
        base = f"Coverage({self.kind},{self.alpha},{self.monitoring},{self.look},{self.adaptive},{self.gaussian_k}"
        if self.family is None:  # the R9 encoding, unchanged
            return base + ")"
        return base + f",{self.family.digest()},{self.member})"


def scheduled_alpha(alpha: Fraction, t: int) -> Fraction:
    """Conservative rational alpha_t = 6 alpha / (pi_up^2 t^2) <= 6 alpha / (pi^2 t^2)."""
    if type(t) is not int or t < 1:
        raise SpecificationError("look", "positive int")
    return 6 * q(alpha) / (PI_SQUARED_UPPER * t * t)


def scheduled_alpha_partial_sum(alpha: Fraction, looks: int) -> Fraction:
    return sum((scheduled_alpha(alpha, t) for t in range(1, looks + 1)), ZERO)


@dataclass(frozen=True)
class CoverageDecision:
    disposition: Disposition
    k_squared: Fraction | None = None
    alpha_look: Fraction | None = None
    claim: str = ""
    reason: str = ""


def coverage_multiplier(spec: CoverageSpec, declared: frozenset) -> CoverageDecision:
    if not isinstance(spec, CoverageSpec):
        return CoverageDecision(Disposition.INVALID_SPECIFICATION, reason="CoverageSpec required")
    if spec.monitoring == "FINITE_FAMILY":
        return _family_multiplier(spec, declared)
    if spec.monitoring == "FIXED_TIME":
        if spec.look > 1 or spec.adaptive:
            return CoverageDecision(Disposition.UNSUPPORTED_ASSUMPTION,
                                    reason="fixed-time coverage is not valid at a repeated or data-dependent stopping look")
        alpha_t = spec.alpha
        scope = "FIXED_TIME_SINGLE_LOOK"
    else:
        alpha_t = scheduled_alpha(spec.alpha, spec.look)
        scope = "UNION_BOUND_OVER_LOOKS_CONDITIONAL_ON_PER_LOOK_VALIDITY"
    if spec.kind == "CHEBYSHEV":
        missing = {ZERO_MEAN_NOISE, KNOWN_COVARIANCE} - set(declared)
        if missing:
            return CoverageDecision(Disposition.UNSUPPORTED_ASSUMPTION, reason=f"missing assumptions {sorted(missing)}")
        return CoverageDecision(Disposition.ADMITTED, ONE / alpha_t, alpha_t, "CHEBYSHEV_EXACT_RATIONAL:" + scope)
    if GAUSSIAN_NOISE not in declared or KNOWN_COVARIANCE not in declared:
        return CoverageDecision(Disposition.UNSUPPORTED_ASSUMPTION,
                                reason="Gaussian quantile requires declared GAUSSIAN_NOISE and KNOWN_COVARIANCE")
    quantile = NormalDist().inv_cdf(1.0 - float(alpha_t) / 2.0)
    if not float(spec.gaussian_k) >= quantile + GAUSSIAN_QUANTILE_MARGIN:
        return CoverageDecision(Disposition.NOT_ADMITTED, reason=f"declared k {spec.gaussian_k} below Gaussian quantile {quantile!r}")
    return CoverageDecision(Disposition.ADMITTED, spec.gaussian_k * spec.gaussian_k, alpha_t,
                            "GAUSSIAN_QUANTILE_FLOAT_VERIFIED_WITH_MARGIN:" + scope)


def _family_multiplier(spec: CoverageSpec, declared: frozenset) -> CoverageDecision:
    """k_j^2 = 1/alpha_j for the selected member of a valid finite family (R10B)."""
    bad = spec.family.violations()
    if bad:
        return CoverageDecision(Disposition.INVALID_SPECIFICATION, reason="family contract: " + "; ".join(bad))
    member = spec.family.member(spec.member)
    if member is None:
        return CoverageDecision(Disposition.INVALID_SPECIFICATION, reason=f"member {spec.member!r} is not in the family")
    missing = {ZERO_MEAN_NOISE, KNOWN_COVARIANCE} - set(declared)
    if missing:
        return CoverageDecision(Disposition.UNSUPPORTED_ASSUMPTION, reason=f"missing assumptions {sorted(missing)}")
    if member.status not in (ALLOCATED, ZERO_VARIANCE):
        return CoverageDecision(Disposition.NOT_ADMITTED, reason=f"member {member.name} is excluded: {member.status}")
    scope = f"FINITE_FAMILY_UNION_CONDITIONAL_ON_MEMBER_VALIDITY:{spec.family.allocation_rule}:{member.name}"
    if member.alpha == 0:
        return CoverageDecision(Disposition.ADMITTED, ZERO, ZERO, "EXACT_ZERO_VARIANCE_ONLY:" + scope)
    return CoverageDecision(Disposition.ADMITTED, ONE / member.alpha, member.alpha, "CHEBYSHEV_EXACT_RATIONAL:" + scope)


@dataclass(frozen=True)
class AdmissionDecision:
    disposition: Disposition
    obligation: str = ""
    radius_lower: Fraction | None = None
    radius_upper: Fraction | None = None
    method: str = ""


def radius_bounds(rational_bias: Fraction, sqrt_terms: tuple, k_squared: Fraction, variance: Fraction, bits: int):
    lo = hi = rational_bias
    for s in tuple(sqrt_terms) + (k_squared * variance,):
        a, b = sqrt_interval(s, bits)
        lo += a
        hi += b
    return lo, hi


def admit_radius(u_max, rational_bias, sqrt_terms, k_squared, variance,
                 meter: Meter | None = None) -> AdmissionDecision:
    """Decide U <= u_max exactly where possible, by certified intervals otherwise."""
    meter = meter_or_default(meter)
    u_max = nonnegative(u_max, "u_max")
    rational_bias = nonnegative(rational_bias, "rational_bias")
    k_squared = nonnegative(k_squared, "k_squared")
    variance = nonnegative(variance, "variance")
    terms = tuple(nonnegative(s, "sqrt_term") for s in sqrt_terms if s != 0)
    D = u_max - rational_bias
    lo, hi = radius_bounds(rational_bias, terms, k_squared, variance, 32)
    if not terms:
        ok = D >= 0 and k_squared * variance <= D * D
        return AdmissionDecision(Disposition.ADMITTED if ok else Disposition.NOT_ADMITTED,
                                 "" if ok else ("D >= 0" if D < 0 else "k^2 V <= D^2"), lo, hi, "EXACT_SQUARED")
    if len(terms) == 1:
        ok = two_roots_le(terms[0], k_squared * variance, D)
        return AdmissionDecision(Disposition.ADMITTED if ok else Disposition.NOT_ADMITTED,
                                 "" if ok else "sqrt(s) + k sqrt(V) <= D", lo, hi, "EXACT_TWO_ROOT")
    for step in range(meter.policy.max_sqrt_refinements):
        bits = 16 * (step + 1)
        meter.charge(len(terms) * bits)
        s_lo = s_hi = ZERO
        for s in terms:
            a, b = sqrt_interval(s, bits)
            s_lo += a
            s_hi += b
        d_hi = D - s_hi  # conservative slack
        if d_hi >= 0 and k_squared * variance <= d_hi * d_hi:
            lo, hi = radius_bounds(rational_bias, terms, k_squared, variance, bits)
            return AdmissionDecision(Disposition.ADMITTED, "", lo, hi, f"CERTIFIED_INTERVAL_{bits}_BITS")
        d_lo = D - s_lo  # optimistic slack
        if d_lo < 0 or k_squared * variance > d_lo * d_lo:
            lo, hi = radius_bounds(rational_bias, terms, k_squared, variance, bits)
            return AdmissionDecision(Disposition.NOT_ADMITTED, "U <= u_max", lo, hi, f"CERTIFIED_INTERVAL_{bits}_BITS")
    return AdmissionDecision(Disposition.SEARCH_UNRESOLVED, "interval refinement budget", lo, hi, "UNRESOLVED")
