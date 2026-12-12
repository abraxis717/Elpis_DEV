"""R11E bench: computational quantities with independent references, procedures under test, injected faults.

What is real here and what is not
---------------------------------
The quantities are mathematical: theta = integral over [0, 1] of p(x) for an integer polynomial p (class POLY),
or of exp(c x) for a dyadic rational c (class EXP). The evidence about theta is produced by genuine
computational procedures (Monte Carlo estimators over CPython's Mersenne Twister, and the platform's binary64
``math.exp``), not drawn from a declared noise model. The reference value is determined by a separate
procedure that shares no code with the procedures under test or with BunnyNet: the antiderivative in exact
rational arithmetic (POLY, EXACT) or a Taylor series with a rigorous remainder bound (EXP, CERTIFIED). Each
reference is cross-checked by a third, unrelated method: Boole's rule, which is exact for degree <= 5 (POLY),
and the classical bounds (1 + c/m)^m <= e^c <= (1 - c/m)^-m (EXP). This is computational reference-backed
qualification. The faulty procedures are genuine procedures with injected faults, so results about them are
semi-real evidence qualification. Nothing here is natural-world observational validation.

Procedures under test (each returns one ``Reading``: a value, a declared mean squared error, the basis of the
declaration, the quantity it claims to be about and its source name)
* MC (``mc_mean``): the mean of f(U_i) over N draws U_i = random.random(), which are multiples of 2^-53. For
  POLY the value is computed exactly; for EXP each f(U_i) is the binary64 ``math.exp(c * U_i)`` (summed exactly).
* AV (``mc_antithetic``, POLY): the mean of (p(U) + p(1 - U)) / 2 over M pairs.
* PL (plug-in): an MC mean that declares its own sample variance / N (basis PLUG_IN).
* Injected faults (semi-real): SC, an MC whose draws are scaled by 7/8 and which declares the unscaled MC's
  error (a biased generator); RL, a left Riemann sum with 4 points that declares the error of an MC with 256
  draws (a deterministic quadrature masquerading as a random estimate); ST, an MC of another task's quantity
  (a stale result, which carries that quantity's identity); MR, copies of one reading under other source
  names, each declared independent (mirrored evidence).
  The fault cells use 64 and 256 draws, so that a fault the size of these is visible next to the noise.

Declarations
------------
ANALYTIC declarations are upper bounds on the mean squared error of the procedure as implemented, derived
without the reference value. MC over the 2^53 grid is modelled as iid uniform on that grid (the stated
PSEUDO_RANDOM_AS_IID assumption). Then E[(X - theta)^2] = Var_G(f) / N + (E_G f - theta)^2, and:
* POLY: Var_G(p) is exact (the grid moments of x^j are Faulhaber sums), and |E_G p - theta| <= max|p'| / 2n.
* EXP: Var_G(f) <= int (f - theta)^2 + max|((f - theta)^2)'| / 2n and |E_G f - theta| <= c e^c / 2n, with
  certified enclosures of e^c and e^2c; each binary64 evaluation is declared within LIBM_RELATIVE of exp at the
  exact argument (the LIBM_RELATIVE_BOUND assumption, which the qualification checks on every evaluation), and
  Minkowski's inequality adds the rounding bound: MSE <= (sqrt(M) + eps)^2.
A Chebyshev interval with a declared MSE bound covers theta with probability at least 1 - alpha even with a
bias inside that bound. GAUSSIAN coverage additionally declares Gaussian errors, which these procedures do not
have: that declaration is part of what is tested.

Approaches (decision procedures on truth-free views; BunnyNet is the only admission authority)
* naive: every reading as declared, Chebyshev at alpha;
* gaussian: every reading as declared, Gaussian k = 1.645 at alpha (GAUSSIAN_NOISE declared);
* robust: R10C's robust hull over "at most one procedure violates its declaration" (delta elimination);
* checked: the reference protocol's evidence checks first (a reading about another quantity is dropped, identical
  readings from distinct procedures are merged, declarations without an ANALYTIC basis are dropped), then robust.

Cells (``CELLS``) fix the quantity class, the panel of procedures and the reference conditions. A seed draws
``tasks`` quantities per cell; a seed's tasks are draws of one generator, not independent problem classes.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from math import comb

from ..bunnynet import (AddEvidence, AddPartition, AdmissionQuery, BlockProvenance, BunnyNet, CoverageSpec,
                        EvidenceBlock, RevokeSource)
from ..bunnynet.contracts import (BASE_ASSUMPTIONS, GAUSSIAN_NOISE, INDEPENDENT_BLOCKS, NO_SYSTEMATIC_PERTURBATION,
                                  Disposition as D)
from ..bunnynet.exact import ONE, ZERO
from ..bunnynet.robust import Hypothesis, ModelFamily, robust_assess, verify_robust
from ..bunnynet.uncertainty import sqrt_interval
from ..reference import (Identity, ReferenceRecord, check_record, identity, label, label_point_as_exact,
                         quantity_digest)

F = Fraction
GRID = 2 ** 53  # random.random() returns k / 2^53, 0 <= k < 2^53
ALPHA = F(1, 10)
DELTA = F(1, 20)
GAUSSIAN_K = F(1645, 1000)
U_MAX = F(1000)  # coverage, not the tolerance, is measured: every defined interval is admissible
LAMBDA = 3  # utility: +1 correct, -LAMBDA incorrect, 0 abstain or unresolved
LIBM_RELATIVE = F(1, 2 ** 48)  # declared bound on |fl(exp(fl(c u))) - exp(c u)| / exp(c u)
FINE_TERMS, COARSE_TERMS, CROSS_M = 40, 4, 4096
SQRT_BITS = 64
ASSUMPTIONS = BASE_ASSUMPTIONS | {INDEPENDENT_BLOCKS, NO_SYSTEMATIC_PERTURBATION}
CLEAN = BlockProvenance(clean=True)
APPROACHES = ("naive", "gaussian", "robust", "checked")
EXP_C = (F(1, 2), F(1), F(3, 2), F(2))
SCALE = F(7, 8)


# --------------------------------------------------------------------------- exact helpers

@lru_cache(maxsize=None)
def bernoulli(m: int) -> Fraction:
    """B_m with B_1 = -1/2."""
    if m == 0:
        return ONE
    return -sum((comb(m + 1, k) * bernoulli(k) for k in range(m)), ZERO) / (m + 1)


def power_sum(j: int, n: int) -> int:
    """sum_{k=0}^{n-1} k^j (with 0^0 = 1), by Faulhaber's formula."""
    s = sum((comb(j + 1, i) * bernoulli(i) * F(n) ** (j + 1 - i) for i in range(j + 1)), ZERO) / (j + 1)
    if s.denominator != 1:
        raise ArithmeticError("Faulhaber sum is not an integer")
    return int(s)


@lru_cache(maxsize=None)
def grid_moment(j: int) -> Fraction:
    """E[U^j] for U uniform on {k / 2^53 : 0 <= k < 2^53}."""
    return F(power_sum(j, GRID), GRID ** (j + 1))


def p_eval(coeffs, x: Fraction) -> Fraction:
    out = ZERO
    for c in reversed(coeffs):
        out = out * x + c
    return out


def p_mul(a, b) -> tuple:
    out = [ZERO] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            out[i + j] += F(x) * y
    return tuple(out)


def p_reflect(coeffs) -> tuple:
    """Coefficients of p(1 - x)."""
    out = [ZERO] * len(coeffs)
    for k, c in enumerate(coeffs):
        for i in range(k + 1):
            out[i] += F(c) * comb(k, i) * (-1) ** i
    return tuple(out)


def grid_mean(coeffs) -> Fraction:
    return sum((F(c) * grid_moment(j) for j, c in enumerate(coeffs)), ZERO)


def grid_variance(coeffs) -> Fraction:
    m = grid_mean(coeffs)
    return grid_mean(p_mul(coeffs, coeffs)) - m * m


def slope_bound(coeffs) -> Fraction:
    """An upper bound on max |p'| over [0, 1]."""
    return sum((k * abs(F(c)) for k, c in enumerate(coeffs)), ZERO)


def exp_enclosure(x: Fraction, terms: int) -> tuple:
    """Rigorous rational (lo, hi) with lo <= e^x <= hi, for x >= 0, from the Taylor polynomial of degree ``terms``
    and the Lagrange remainder e^xi x^(m+1) / (m+1)! <= 3^ceil(x) x^(m+1) / (m+1)!."""
    x = F(x)
    if x < 0:
        lo, hi = exp_enclosure(-x, terms)
        return ONE / hi, ONE / lo
    s, t = ZERO, ONE
    for k in range(terms + 1):
        s += t
        t = t * x / (k + 1)
    return s, s + t * 3 ** math.ceil(x)


def sqrt_upper(x: Fraction) -> Fraction:
    return sqrt_interval(x, SQRT_BITS)[1]


# --------------------------------------------------------------------------- quantities and references

@dataclass(frozen=True)
class Quantity:
    kind: str  # POLY or EXP
    coeffs: tuple = ()  # POLY: integer coefficients, constant term first
    c: Fraction = ZERO  # EXP: the rate

    @property
    def definition(self) -> str:
        if self.kind == "POLY":
            return "integral_0^1 sum_k c_k x^k dx; c = (" + ", ".join(str(int(c)) for c in self.coeffs) + ")"
        return f"integral_0^1 exp({self.c} x) dx"

    @property
    def digest(self) -> str:
        return quantity_digest(self.definition)

    def f_exact(self, u: Fraction) -> Fraction:
        if self.kind != "POLY":
            raise ValueError("exact evaluation is for POLY")
        return p_eval(self.coeffs, u)


def poly_reference(coeffs) -> Fraction:
    """The antiderivative at 1 minus at 0: sum_k c_k / (k + 1) (exact rational arithmetic)."""
    return sum((F(c, k + 1) for k, c in enumerate(coeffs)), ZERO)


def poly_boole(coeffs) -> Fraction:
    """Boole's rule on [0, 1], exact for degree <= 5: (7 f(0) + 32 f(1/4) + 12 f(1/2) + 32 f(3/4) + 7 f(1)) / 90."""
    if len(coeffs) > 6:
        raise ValueError("Boole's rule is exact for degree <= 5 only")
    f = lambda x: sum((F(c) * x ** k for k, c in enumerate(coeffs)), ZERO)  # noqa: E731 (power form, not Horner)
    return (7 * f(ZERO) + 32 * f(F(1, 4)) + 12 * f(F(1, 2)) + 32 * f(F(3, 4)) + 7 * f(ONE)) / 90


def exp_reference(c: Fraction, terms: int = FINE_TERMS) -> tuple:
    """Certified enclosure of (e^c - 1) / c = sum_k c^k / (k + 1)!: the partial sum to k = terms plus the remainder,
    which lies in [0, c^(m+1) / (m+2)! * 3^ceil(c)]."""
    c = F(c)
    s, t = ZERO, ONE  # t = c^k / (k + 1)!
    for k in range(terms + 1):
        s += t
        t = t * c / (k + 2)
    return s, s + t * 3 ** math.ceil(c)


def exp_partial_sum(c: Fraction, terms: int = COARSE_TERMS) -> Fraction:
    """The truncated series alone: an APPROXIMATE value, with no bound attached."""
    return exp_reference(c, terms)[0]


def exp_limit_bounds(c: Fraction, m: int = CROSS_M) -> tuple:
    """Enclosure of (e^c - 1) / c from (1 + c/m)^m <= e^c <= (1 - c/m)^-m (0 < c < m)."""
    c = F(c)
    lo, hi = (1 + c / m) ** m, (1 - c / m) ** -m
    return (lo - 1) / c, (hi - 1) / c


def reference_record(q: Quantity, sources: tuple, *, kind: str | None = None) -> ReferenceRecord:
    """The section 7.4 record of the reference for ``q``. ``kind``: None (EXACT for POLY, CERTIFIED for EXP),
    COARSE (EXP: a certified enclosure from a short series) or APPROXIMATE (EXP: the short series' partial sum)."""
    shared = ("the quantity's definition (coefficients or rate)", "Python's fractions and int arithmetic")
    if q.kind == "EXP":
        shared += ("the Taylor series of exp as mathematics (the EXP declarations bound e^c with exp_enclosure, a "
                   "separate routine from the reference's series)",)
    if q.kind == "POLY":
        v = poly_reference(q.coeffs)
        b = poly_boole(q.coeffs)
        return ReferenceRecord(q.digest, sources, identity(poly_reference),
                               "symbolic integration of the coefficient vector; no sampling, no floating point, "
                               "no BunnyNet", "antiderivative at 1 minus at 0 in exact rationals", "EXACT", v, v,
                               shared, "R11E POLY quantities", cross_checks=((identity(poly_boole), b, b),))
    if kind == "APPROXIMATE":
        v = exp_partial_sum(q.c)
        return ReferenceRecord(q.digest, sources, identity(exp_partial_sum),
                               "truncated series; no sampling, no floating point", "Taylor partial sum, no remainder",
                               "APPROXIMATE", v, v, shared, "R11E EXP quantities")
    terms = COARSE_TERMS if kind == "COARSE" else FINE_TERMS
    lo, hi = exp_reference(q.c, terms)
    clo, chi = exp_limit_bounds(q.c)
    return ReferenceRecord(q.digest, sources, identity(exp_reference),
                           "series with a rigorous remainder bound in exact rationals; no sampling, no libm, "
                           "no BunnyNet", f"Taylor series of (e^c - 1)/c to degree {terms} with Lagrange remainder",
                           "CERTIFIED", lo, hi, shared, "R11E EXP quantities",
                           cross_checks=((identity(exp_limit_bounds), clo, chi),))


# --------------------------------------------------------------------------- procedures under test

@dataclass(frozen=True)
class Reading:
    source: str
    procedure: str  # MC, AV, PL, SC, RL, ST, MR
    value: Fraction
    declared: Fraction  # declared mean squared error bound
    basis: str  # ANALYTIC or PLUG_IN
    quantity: str  # digest of the quantity the procedure computed


def _draws(rng: random.Random, n: int) -> list:
    return [F(rng.random()) for _ in range(n)]


def _exp_values(c: Fraction, us, libm: list | None) -> list:
    cf = float(c)
    out = []
    for u in us:
        v = F(math.exp(cf * float(u)))
        if libm is not None:
            libm.append((c * u, v))
        out.append(v)
    return out


def mc_mean(q: Quantity, rng: random.Random, n: int, *, scale: Fraction = ONE, libm: list | None = None) -> Fraction:
    us = [u * scale for u in _draws(rng, n)]
    vals = [q.f_exact(u) for u in us] if q.kind == "POLY" else _exp_values(q.c, us, libm)
    return sum(vals, ZERO) / n


def mc_antithetic(q: Quantity, rng: random.Random, pairs: int) -> Fraction:
    us = _draws(rng, pairs)
    return sum(((q.f_exact(u) + q.f_exact(ONE - u)) / 2 for u in us), ZERO) / pairs


def mc_plugin(q: Quantity, rng: random.Random, n: int, libm: list | None = None) -> tuple:
    us = _draws(rng, n)
    vals = [q.f_exact(u) for u in us] if q.kind == "POLY" else _exp_values(q.c, us, libm)
    m = sum(vals, ZERO) / n
    s2 = sum(((v - m) ** 2 for v in vals), ZERO) / (n - 1)
    return m, s2 / n


def riemann_left(q: Quantity, m: int) -> Fraction:
    return sum((q.f_exact(F(k, m)) for k in range(m)), ZERO) / m


def declare_mc(q: Quantity, n: int) -> Fraction:
    """ANALYTIC upper bound on the mean squared error of ``mc_mean`` with n draws (no reference value used)."""
    if q.kind == "POLY":
        b = slope_bound(q.coeffs) / (2 * GRID)
        return grid_variance(q.coeffs) / n + b * b
    c = q.c
    e1 = exp_enclosure(c, FINE_TERMS)[1]
    e2 = exp_enclosure(2 * c, FINE_TERMS)[1]
    theta_lo = (exp_enclosure(c, FINE_TERMS)[0] - 1) / c  # the declaration's own bound (never the reference)
    var = (e2 - 1) / (2 * c) - theta_lo * theta_lo + c * e2 / GRID
    bias = c * e1 / (2 * GRID)
    m = var / n + bias * bias
    eps = LIBM_RELATIVE * e1
    return m + 2 * eps * sqrt_upper(m) + eps * eps


def declare_antithetic(q: Quantity, pairs: int) -> Fraction:
    g = tuple((F(a) + b) / 2 for a, b in zip(q.coeffs, p_reflect(q.coeffs)))
    b = slope_bound(g) / (2 * GRID)
    return grid_variance(g) / pairs + b * b


# --------------------------------------------------------------------------- cells and tasks

@dataclass(frozen=True)
class Cell:
    name: str
    kind: str  # POLY or EXP
    panel: tuple  # ((source, procedure, parameter), ...)
    skewed: bool = False  # POLY: p = a x^4 + b x (a skewed integrand)
    references: tuple = ("FINE",)  # FINE; COARSE and APPROXIMATE (EXP) are evaluated alongside FINE


CELLS = (
    Cell("calibrated_poly", "POLY", (("MC1", "MC", 16), ("MC2", "MC", 32), ("AV1", "AV", 8))),
    Cell("calibrated_exp", "EXP", (("MC1", "MC", 16), ("MC2", "MC", 32))),
    Cell("gaussian_skewed", "POLY", (("MC1", "MC", 4), ("MC2", "MC", 4)), skewed=True),
    Cell("plugin_small", "POLY", (("PL1", "PL", 4), ("PL2", "PL", 4), ("PL3", "PL", 8))),
    Cell("fault_scaled", "POLY", (("MC1", "MC", 64), ("MC2", "MC", 256), ("SC1", "SC", 256))),
    Cell("fault_quadrature", "POLY", (("MC1", "MC", 64), ("MC2", "MC", 256), ("RL1", "RL", 4))),
    Cell("fault_stale", "POLY", (("MC1", "MC", 64), ("MC2", "MC", 256), ("ST1", "ST", 256))),
    Cell("fault_mirrored", "POLY", (("MC1", "MC", 64),) + tuple((f"MR{i}", "MR", 64) for i in range(1, 8))),
    Cell("reference_coarse", "EXP", (("MC1", "MC", 16), ("MC2", "MC", 32)), references=("FINE", "COARSE",
                                                                                         "APPROXIMATE")),
)
CELL_NAMES = tuple(c.name for c in CELLS)


def cell(name: str) -> Cell:
    for c in CELLS:
        if c.name == name:
            return c
    raise KeyError(name)


def draw_quantity(rng: random.Random, kind: str, skewed: bool = False) -> Quantity:
    if kind == "EXP":
        return Quantity("EXP", c=rng.choice(EXP_C))
    if skewed:
        return Quantity("POLY", (0, rng.choice((-1, 0, 1)), 0, 0, rng.choice((6, 8, 10))))
    while True:  # a nonconstant integrand whose antithetic average is also nonconstant (positive variance)
        deg = rng.choice((2, 3, 4))
        coeffs = tuple(rng.randint(-4, 4) for _ in range(deg + 1))
        g = tuple(F(a) + b for a, b in zip(coeffs, p_reflect(coeffs)))
        if coeffs[-1] != 0 and any(g[1:]):
            return Quantity("POLY", coeffs)


@dataclass(frozen=True)
class RTask:
    cell: str
    seed: int
    index: int
    quantity: Quantity
    readings: tuple
    libm: tuple  # ((exact argument, binary64 exp value), ...) of every evaluation in this task


def make_task(cell_name: str, seed: int, index: int) -> RTask:
    spec = cell(cell_name)
    key = f"R11E|{cell_name}|{seed}|{index}"
    q = draw_quantity(random.Random(key + "|quantity"), spec.kind, spec.skewed)
    libm: list = []
    readings, first = [], None
    for src, proc, par in spec.panel:
        rng = random.Random(f"{key}|{src}")
        if proc == "MC":
            r = Reading(src, proc, mc_mean(q, rng, par, libm=libm), declare_mc(q, par), "ANALYTIC", q.digest)
        elif proc == "AV":
            r = Reading(src, proc, mc_antithetic(q, rng, par), declare_antithetic(q, par), "ANALYTIC", q.digest)
        elif proc == "PL":
            v, d = mc_plugin(q, rng, par, libm)
            r = Reading(src, proc, v, d, "PLUG_IN", q.digest)
        elif proc == "SC":  # injected fault: a mis-scaled generator declaring the correct MC's error
            r = Reading(src, proc, mc_mean(q, rng, par, scale=SCALE), declare_mc(q, par), "ANALYTIC", q.digest)
        elif proc == "RL":  # injected fault: deterministic quadrature declared as a 256-draw MC
            r = Reading(src, proc, riemann_left(q, par), declare_mc(q, 256), "ANALYTIC", q.digest)
        elif proc == "ST":  # injected fault: a stale result about another quantity, with that quantity's identity
            stale_rng = random.Random(key + "|stale")
            old = draw_quantity(stale_rng, spec.kind, spec.skewed)
            while old.digest == q.digest:  # a superseded quantity is a different quantity
                old = draw_quantity(stale_rng, spec.kind, spec.skewed)
            r = Reading(src, proc, mc_mean(old, rng, par), declare_mc(old, par), "ANALYTIC", old.digest)
        elif proc == "MR":  # injected fault: a copy of the first reading under another name
            r = Reading(src, proc, first.value, first.declared, first.basis, first.quantity)
        else:
            raise ValueError(proc)
        if first is None:
            first = r
        readings.append(r)
    return RTask(cell_name, seed, index, q, tuple(readings), tuple(libm))


# --------------------------------------------------------------------------- approaches

def _state(readings, assumptions=ASSUMPTIONS) -> BunnyNet:
    bn = BunnyNet(1, assumptions=assumptions)
    for r in readings:
        out = bn.apply(AddPartition(r.source))
        if out.disposition is not D.COMMITTED:
            raise RuntimeError(f"partition {r.source}: {out.disposition.value}")
        out = bn.apply(AddEvidence(r.source, EvidenceBlock(f"{r.source}:0", r.source, ((ONE,),), ((r.declared,),),
                                                           (r.value,)), CLEAN))
        if out.disposition is not D.COMMITTED:
            raise RuntimeError(f"evidence {r.source}: {out.disposition.value}: {out.obligation}")
    return bn


def _admit(readings, coverage: CoverageSpec, gaussian: bool = False) -> dict:
    bn = _state(readings, ASSUMPTIONS | {GAUSSIAN_NOISE} if gaussian else ASSUMPTIONS)
    query = AdmissionQuery("identity", (ONE,), U_MAX, coverage)
    rep, cert = bn.admit(query)
    if cert is None:
        return {"decision": "ABSTAIN", "reason": rep.disposition.value}
    out = bn.commit_answer(query, cert)
    if out.disposition is not D.COMMITTED:
        return {"decision": "ABSTAIN", "reason": "ANSWER_" + out.disposition.value}
    est, r = out.detail("estimate"), out.detail("radius_upper")
    return {"decision": "COMMIT", "reason": "ADMITTED", "estimate": est, "lower": est - r, "upper": est + r}


def approach_naive(readings) -> dict:
    return _admit(readings, CoverageSpec("CHEBYSHEV", ALPHA))


def approach_gaussian(readings) -> dict:
    return _admit(readings, CoverageSpec("GAUSSIAN", ALPHA, gaussian_k=GAUSSIAN_K), gaussian=True)


def approach_robust(readings) -> dict:
    base = _state(readings).state
    names = [r.source for r in readings]
    hyps = (Hypothesis("ALL", (), "every procedure's declaration holds"),) + tuple(
        Hypothesis(f"NOT_{s}", (RevokeSource(s),), f"{s} may violate its declaration") for s in names) \
        if len(names) > 1 else (Hypothesis("ALL", (), "every procedure's declaration holds"),)
    fam = ModelFamily("R11E:at_most_one_procedure", "at most one procedure violates its declared error bound",
                      base.digest(), hyps, DELTA if len(names) > 1 else ZERO)
    rep = robust_assess(base, fam, alpha=ALPHA, u_max=U_MAX)
    if not rep.certified:
        return {"decision": "ABSTAIN", "reason": str(rep.disposition)}
    if verify_robust(rep, base, fam, alpha=ALPHA, u_max=U_MAX):
        return {"decision": "ABSTAIN", "reason": "VERIFY_FAILED"}
    return {"decision": "COMMIT", "reason": str(rep.disposition), "estimate": rep.estimate, "lower": rep.lower,
            "upper": rep.upper}


def evidence_checks(readings, quantity: str) -> tuple:
    """The protocol's checks on a panel: (kept readings, dropped ((source, reason), ...))."""
    kept, dropped, seen = [], [], {}
    for r in readings:
        if r.quantity != quantity:
            dropped.append((r.source, "STALE_OR_FOREIGN_QUANTITY"))
        elif r.basis != "ANALYTIC":
            dropped.append((r.source, f"UNSUPPORTED_DECLARATION:{r.basis}"))
        elif r.value in seen:
            dropped.append((r.source, f"MIRRORED:{seen[r.value]}"))
        else:
            seen[r.value] = r.source
            kept.append(r)
    return tuple(kept), tuple(dropped)


def approach_checked(readings, quantity: str) -> dict:
    kept, dropped = evidence_checks(readings, quantity)
    if not kept:
        return {"decision": "ABSTAIN", "reason": "NO_ADMISSIBLE_EVIDENCE", "dropped": dropped}
    out = approach_robust(kept)
    out["dropped"] = dropped
    return out


APPROACH_FUNCTIONS = {"naive": approach_naive, "gaussian": approach_gaussian, "robust": approach_robust,
                      "checked": approach_checked}
PROCEDURE_FUNCTIONS = (mc_mean, mc_antithetic, mc_plugin, riemann_left, declare_mc, declare_antithetic)


def under_test() -> tuple:
    """Identities of every procedure under test: the evidence procedures and declarations, the decision
    procedures, and BunnyNet's admission entry points."""
    fns = PROCEDURE_FUNCTIONS + tuple(APPROACH_FUNCTIONS.values()) + (_admit, robust_assess, BunnyNet.admit)
    return tuple(identity(f) for f in fns)


def run(task: RTask, name: str) -> dict:
    fn = APPROACH_FUNCTIONS[name]
    return fn(task.readings, task.quantity.digest) if name == "checked" else fn(task.readings)


# --------------------------------------------------------------------------- scoring

def score_task(task: RTask, tested: tuple | None = None) -> dict:
    """Run every approach and label each commitment against every reference condition of the cell."""
    spec = cell(task.cell)
    tested = tested if tested is not None else under_test()
    q = task.quantity
    records = {k: reference_record(q, tested, kind=None if k == "FINE" else k) for k in spec.references}
    problems = {k: check_record(rec, quantity=q.digest, under_test=tested) for k, rec in records.items()}
    out = {"cell": task.cell, "seed": task.seed, "index": task.index, "quantity": q.definition,
           "record_problems": {k: list(v) for k, v in problems.items()}, "approaches": {}}
    fine = records["FINE"]
    for name in APPROACHES:
        res = run(task, name)
        row = {"decision": res["decision"], "reason": res["reason"]}
        if res["decision"] == "COMMIT":
            lo, hi = res["lower"], res["upper"]
            row["width"] = hi - lo
            row["label"] = label(lo, hi, fine)
            if "COARSE" in records:
                row["label_coarse"] = label(lo, hi, records["COARSE"])
            if "APPROXIMATE" in records:
                row["label_approximate_as_exact"] = label_point_as_exact(lo, hi, records["APPROXIMATE"].lower)
        if "dropped" in res:
            row["dropped"] = [list(d) for d in res["dropped"]]
        out["approaches"][name] = row
    return out


def libm_check(task: RTask) -> dict:
    """Every binary64 exp evaluation of the task against a certified enclosure [lo, hi] of exp at the exact
    argument. ``worst_relative`` is a rigorous upper bound on |v - exp(x)| / exp(x), namely max(|v - lo|, |hi - v|)
    / lo; an evaluation counts as a violation unless that upper bound is within LIBM_RELATIVE (an evaluation the
    enclosure cannot decide is counted against the declaration, never for it)."""
    worst, bad = ZERO, 0
    for x, v in task.libm:
        lo, hi = exp_enclosure(x, 30)
        err = max(abs(v - lo), abs(hi - v)) / lo
        worst = max(worst, err)
        bad += err > LIBM_RELATIVE
    return {"evaluations": len(task.libm), "violations": bad, "worst_relative": worst}


__all__ = ["ALPHA", "APPROACHES", "CELLS", "CELL_NAMES", "Cell", "DELTA", "GRID", "LAMBDA", "LIBM_RELATIVE",
           "Quantity", "RTask", "Reading", "approach_checked", "approach_gaussian", "approach_naive", "approach_robust",
           "bernoulli", "cell", "declare_antithetic", "declare_mc", "draw_quantity", "evidence_checks",
           "exp_enclosure", "exp_limit_bounds", "exp_partial_sum", "exp_reference", "grid_moment", "grid_variance",
           "libm_check", "make_task", "mc_antithetic", "mc_mean", "mc_plugin", "p_reflect", "poly_boole",
           "poly_reference", "power_sum", "reference_record", "riemann_left", "run", "score_task", "under_test"]
