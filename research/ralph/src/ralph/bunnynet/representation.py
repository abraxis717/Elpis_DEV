"""Shared retained representations s = P z and their admission for several tasks.

All tasks use the SAME P. Task k's estimator is w_k = P^T u_k and is admissible when

    X_k^T w_k = a_k,   w_k^T Sigma_k w_k <= V_max,k,   c_max,k ||G_b,k^T w_k||_1 <= B_max,k

hold *for the same w_k*. For the witness U = [u_1..u_K], W = P^T U satisfies
rank(W) <= rank(P) <= m, which this module checks explicitly.

Authority of results:

* a verified (P, U) is an upper bound m* <= rows(P);
* a failed search is NOT a lower bound;
* lower bounds come only from certificates: exact rank arguments, the rank-one
  reduction below, or an S-lemma multiplier that is checked exactly.

No general nonconvex rank optimizer and no SDP solver is used.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from itertools import product

from .contracts import BiasModel, Disposition, nonnegative, positive, validate_covariance
from .exact import (ONE, ZERO, Mat, SpecificationError, Vec, as_mat, as_vec, column,
                    column_basis, det, dot, from_columns, is_zero_vec, l1, matmul, matvec,
                    nullspace, quad, rank, solve, solve_pd_matrix, transpose, vec_add, vec_scale,
                    zeros)
from .identifiability import linear_identifiability
from .resources import Meter, ResourceExhausted, meter_or_default


@dataclass(frozen=True)
class RepresentationTask:
    name: str
    design: Mat  # n x p_k, all tasks observe the same z in R^n
    target: Vec
    covariance: Mat
    variance_limit: Fraction
    bias: BiasModel | None = None
    bias_limit: Fraction | None = None

    def __post_init__(self):
        X = as_mat(self.design, f"{self.name}.design")
        n = len(X)
        object.__setattr__(self, "design", X)
        object.__setattr__(self, "target", as_vec(self.target, f"{self.name}.target", length=len(X[0])))
        object.__setattr__(self, "covariance", validate_covariance(as_mat(self.covariance, f"{self.name}.covariance", shape=(n, n))))
        object.__setattr__(self, "variance_limit", positive(self.variance_limit, f"{self.name}.variance_limit"))
        if (self.bias is None) != (self.bias_limit is None):
            raise SpecificationError(f"{self.name}.bias", "bias model and bias limit must be declared together")
        if self.bias is not None:
            if not isinstance(self.bias, BiasModel) or len(self.bias.directions) != n:
                raise SpecificationError(f"{self.name}.bias", "BiasModel over the same n observations required")
            object.__setattr__(self, "bias_limit", nonnegative(self.bias_limit, f"{self.name}.bias_limit"))

    @property
    def n(self) -> int:
        return len(self.design)


def task_obligations(task: RepresentationTask, w: Vec, meter: Meter | None = None) -> dict:
    unbiased = matvec(transpose(task.design), tuple(w), meter) == task.target
    variance = quad(tuple(w), task.covariance, meter)
    bias = ZERO if task.bias is None else task.bias.radius * l1(matvec(transpose(task.bias.directions), tuple(w), meter))
    return {"unbiased": unbiased, "variance": variance, "variance_ok": variance <= task.variance_limit,
            "bias": bias, "bias_ok": task.bias is None or bias <= task.bias_limit,
            "admissible": unbiased and variance <= task.variance_limit and (task.bias is None or bias <= task.bias_limit)}


@dataclass(frozen=True)
class SharedVerdict:
    disposition: Disposition
    stored_rows: int
    effective_rank: int
    estimator_rank: int
    feasible_tasks: tuple
    failed: tuple  # ((task, obligation), ...)
    representation_bytes: int
    obligations: tuple


def verify_shared_representation(tasks, P, U, *, bytes_per_coordinate: int = 8,
                                 meter: Meter | None = None) -> SharedVerdict:
    """Exact joint verification of one shared P with per-task coefficients U = [u_k].

    A failure of this witness is NOT_ADMITTED for this witness only; it is never reported
    as infeasibility of the task family.
    """
    meter = meter_or_default(meter)
    tasks = tuple(tasks)
    if not tasks:
        raise SpecificationError("tasks", "at least one task")
    n = tasks[0].n
    if any(t.n != n for t in tasks):
        raise SpecificationError("tasks", "all tasks must observe the same z")
    P = as_mat(P, "P", shape=(None, n))
    m = len(P)
    if len(U) != len(tasks):
        raise SpecificationError("U", "one coefficient vector per task")
    W = []
    obligations = []
    failed = []
    feasible = []
    for t, u in zip(tasks, U):
        u = as_vec(u, f"{t.name}.u", length=m)
        w = matvec(transpose(P), u, meter)
        W.append(w)
        ob = task_obligations(t, w, meter)
        obligations.append((t.name, ob))
        if ob["admissible"]:
            feasible.append(t.name)
        else:
            for key in ("unbiased", "variance_ok", "bias_ok"):
                if not ob[key]:
                    failed.append((t.name, key))
    r_P = rank(P, meter)
    r_W = rank(from_columns(W), meter)
    if not r_W <= r_P <= m:
        raise AssertionError("internal: rank(P^T U) <= rank(P) <= m violated")
    disp = Disposition.FEASIBLE_CERTIFIED if not failed else Disposition.NOT_ADMITTED
    return SharedVerdict(disp, m, r_P, r_W, tuple(feasible), tuple(failed), m * bytes_per_coordinate, tuple(obligations))


def verify_claimed_rank(estimators, claimed_rows: int, meter: Meter | None = None) -> tuple[bool, int]:
    """Reject a claimed shared dimension below the rank of the estimators actually used.

    Applies to claims where each task carried its own compression: whatever the
    per-task matrices, a shared representation needs rows >= rank([w_1..w_K]).
    """
    r = rank(from_columns([tuple(w) for w in estimators]), meter)
    return r <= claimed_rows, r


def compressed_blue(P: Mat, task: RepresentationTask, meter: Meter | None = None):
    """Minimum-variance unbiased u for s = P z (compressed covariance may be singular).

    Solves the KKT system [[P Sigma P^T, P X],[(P X)^T, 0]] [u; mu] = [0; a] by exact row
    reduction. Returns (Disposition, u | witness, variance | None).
    """
    meter = meter_or_default(meter)
    P = as_mat(P, "P", shape=(None, task.n))
    m = len(P)
    PX = matmul(P, task.design, meter)
    ident = linear_identifiability(PX, task.target, meter)
    if ident.disposition is not Disposition.IDENTIFIABLE_CERTIFIED:
        return ident.disposition, ident.witness, None
    Q = matmul(matmul(P, task.covariance, meter), transpose(P), meter)
    p = len(task.target)
    top = tuple(tuple(Q[i]) + tuple(PX[i]) for i in range(m))
    bottom = tuple(tuple(PX[i][j] for i in range(m)) + tuple(ZERO for _ in range(p)) for j in range(p))
    sol = solve(top + bottom, tuple(ZERO for _ in range(m)) + task.target, meter)
    if sol is None:
        raise AssertionError("internal: KKT inconsistent for an identifiable compressed target")
    u = sol[:m]
    return Disposition.IDENTIFIABLE_CERTIFIED, u, quad(u, Q, meter)


def unbiased_family(P: Mat, task: RepresentationTask, meter: Meter | None = None):
    """Affine set {u : (P X)^T u = a} as (particular solution, direction basis), or None."""
    PX = matmul(as_mat(P, "P"), task.design, meter)
    A = transpose(PX)
    u0 = solve(A, task.target, meter)
    if u0 is None:
        return None
    return u0, nullspace(A, meter)


def _l1_sublevel(g: Vec, h: Vec, radius: Fraction, limit: Fraction):
    """Exact {s : radius * sum_i |g_i + s h_i| <= limit} as (lo, hi), None for empty; lo/hi None = unbounded."""
    if radius == 0:
        return (None, None)
    f = lambda s: radius * sum((abs(gi + s * hi) for gi, hi in zip(g, h)), ZERO)
    slope = radius * sum((abs(x) for x in h), ZERO)
    if slope == 0:
        return (None, None) if f(ZERO) <= limit else None
    bps = sorted({-gi / hi for gi, hi in zip(g, h) if hi != 0})
    vals = [f(b) for b in bps]
    k = min(range(len(bps)), key=lambda i: vals[i])
    if vals[k] > limit:
        return None
    lo = None
    for i in range(k, 0, -1):
        if vals[i - 1] > limit:
            a, b, fa, fb = bps[i - 1], bps[i], vals[i - 1], vals[i]
            lo = a + (limit - fa) * (b - a) / (fb - fa)
            break
    else:
        lo = bps[0] - (limit - vals[0]) / slope
    hi = None
    for i in range(k, len(bps) - 1):
        if vals[i + 1] > limit:
            a, b, fa, fb = bps[i], bps[i + 1], vals[i], vals[i + 1]
            hi = a + (limit - fa) * (b - a) / (fb - fa)
            break
    else:
        hi = bps[-1] + (limit - vals[-1]) / slope
    return lo, hi


@dataclass(frozen=True)
class LineFeasibility:
    disposition: Disposition
    parameter: Fraction | None = None
    bias_interval: tuple | None = None
    min_variance_on_interval: Fraction | None = None
    unconstrained_min_variance: Fraction | None = None
    unconstrained_min_bias: Fraction | None = None


def line_joint_feasibility(Q: Mat, u0: Vec, d: Vec, *, variance_limit, bias_rows: Mat | None = None,
                           radius=ZERO, bias_limit=None, meter: Meter | None = None) -> LineFeasibility:
    """Exact joint feasibility on the one-parameter family u(s) = u0 + s d.

    var(s) = A s^2 + 2 B s + C (A >= 0) and bias(s) = radius sum_i |g_i + s h_i| with
    g = R u0, h = R d for bias rows R. The bias sublevel set is an interval with rational
    endpoints; the minimum of the quadratic over it is attained at a rational point. The
    family is jointly feasible iff that minimum is <= variance_limit. Both directions are
    certified; the separately minimized objectives are reported for comparison only.
    """
    meter = meter_or_default(meter)
    variance_limit = positive(variance_limit, "variance_limit")
    A = quad(d, Q, meter)
    B = dot(u0, matvec(Q, d, meter), meter)
    C = quad(u0, Q, meter)
    var = lambda s: A * s * s + 2 * B * s + C
    s_var = -B / A if A > 0 else ZERO
    free_min_var = var(s_var) if A > 0 else (C if B == 0 else None)
    if bias_rows is None:
        interval = (None, None)
        free_min_bias = ZERO
    else:
        radius = nonnegative(radius, "radius")
        bias_limit = nonnegative(bias_limit, "bias_limit")
        g = matvec(bias_rows, u0, meter)
        h = matvec(bias_rows, d, meter)
        interval = _l1_sublevel(g, h, radius, bias_limit)
        bps = [-gi / hi for gi, hi in zip(g, h) if hi != 0] or [ZERO]
        free_min_bias = min(radius * sum((abs(gi + b * hi) for gi, hi in zip(g, h)), ZERO) for b in bps)
    if interval is None:
        return LineFeasibility(Disposition.INFEASIBLE_CERTIFIED, None, None, None, free_min_var, free_min_bias)
    lo, hi = interval
    if A > 0:
        s = s_var
        if lo is not None and s < lo:
            s = lo
        if hi is not None and s > hi:
            s = hi
    else:
        if B == 0:
            s = lo if lo is not None else (hi if hi is not None else ZERO)
        elif B > 0:
            if lo is None:
                return LineFeasibility(Disposition.FEASIBLE_CERTIFIED, None, interval, None, free_min_var, free_min_bias)
            s = lo
        else:
            if hi is None:
                return LineFeasibility(Disposition.FEASIBLE_CERTIFIED, None, interval, None, free_min_var, free_min_bias)
            s = hi
    v = var(s)
    disp = Disposition.FEASIBLE_CERTIFIED if v <= variance_limit else Disposition.INFEASIBLE_CERTIFIED
    return LineFeasibility(disp, s if disp is Disposition.FEASIBLE_CERTIFIED else None, interval, v, free_min_var, free_min_bias)


def task_line_feasibility(P: Mat, task: RepresentationTask, meter: Meter | None = None) -> LineFeasibility:
    """Exact joint (variance, bias) feasibility for a task whose unbiased family under P is a line or a point."""
    meter = meter_or_default(meter)
    fam = unbiased_family(P, task, meter)
    if fam is None:
        return LineFeasibility(Disposition.INFEASIBLE_CERTIFIED)
    u0, dirs = fam
    if len(dirs) > 1:
        return LineFeasibility(Disposition.SEARCH_UNRESOLVED)
    Q = matmul(matmul(P, task.covariance, meter), transpose(P), meter)
    R = None if task.bias is None else transpose(matmul(P, task.bias.directions, meter))
    d = dirs[0] if dirs else tuple(ZERO for _ in u0)
    return line_joint_feasibility(Q, u0, d, variance_limit=task.variance_limit, bias_rows=R,
                                  radius=ZERO if task.bias is None else task.bias.radius,
                                  bias_limit=task.bias_limit, meter=meter)


@dataclass(frozen=True)
class RankOneReduction:
    """S = {p : X_k^T p parallel to a_k for all k}; c_k(p) the scale with X_k^T p = c_k(p) a_k."""
    basis: tuple  # columns spanning S
    functionals: tuple  # c_k as vectors in R^n
    feasible: bool  # some p in S with every c_k(p) != 0
    witness: Vec | None


def rank_one_reduction(tasks, meter: Meter | None = None) -> RankOneReduction:
    meter = meter_or_default(meter)
    tasks = tuple(tasks)
    n = tasks[0].n
    rows, functionals = [], []
    for t in tasks:
        a = t.target
        i0 = next((i for i, x in enumerate(a) if x != 0), None)
        if i0 is None:
            raise SpecificationError(t.name, "zero target needs no retained dimension")
        XT = transpose(t.design)  # p_k x n
        for j in range(len(a)):
            if j != i0:
                rows.append(tuple(a[i0] * XT[j][r] - a[j] * XT[i0][r] for r in range(n)))
        functionals.append(tuple(x / a[i0] for x in XT[i0]))
    basis = nullspace(tuple(rows), meter) if rows else tuple(tuple(ONE if r == c else ZERO for r in range(n)) for c in range(n))
    if not basis:
        return RankOneReduction((), tuple(functionals), False, None)
    for c in functionals:
        if all(dot(c, b, meter) == 0 for b in basis):
            return RankOneReduction(tuple(basis), tuple(functionals), False, None)
    k = len(basis)
    for coeffs in product(range(len(functionals) + 1), repeat=k):  # a nonzero integer point exists in this box
        if not any(coeffs):
            continue
        p = tuple(sum((Fraction(cf) * b[i] for cf, b in zip(coeffs, basis)), ZERO) for i in range(n))
        if all(dot(c, p, meter) != 0 for c in functionals):
            return RankOneReduction(tuple(basis), tuple(functionals), True, p)
    raise AssertionError("internal: product of nonzero linear forms vanished on the search box")


def rank_one_estimators(red: RankOneReduction, p: Vec, meter: Meter | None = None):
    """For p in S with c_k(p) != 0: the forced estimators w_k = p / c_k(p)."""
    return tuple(vec_scale(p, ONE / dot(c, p, meter)) for c in red.functionals)


def _pd2(M) -> bool:
    return M[0][0] > 0 and M[0][0] * M[1][1] - M[0][1] * M[1][0] > 0


@dataclass(frozen=True)
class RankOneLowerBound:
    disposition: Disposition  # INFEASIBLE_CERTIFIED (rank one excluded) or SEARCH_UNRESOLVED
    multipliers: tuple = ()
    forms: tuple = ()
    reason: str = ""


def rank_one_variance_forms(tasks, red: RankOneReduction, limits=None, meter: Meter | None = None):
    """F_k(x) = x^T (B^T Sigma_k B) x - V_k (c_k^T B x)^2 on S = span(B); V_k <= limit iff F_k <= 0."""
    B = from_columns(red.basis)
    forms = []
    for t, c, lim in zip(tasks, red.functionals, limits or [t.variance_limit for t in tasks]):
        S = matmul(matmul(transpose(B), t.covariance, meter), B, meter)
        cb = matvec(transpose(B), c, meter)
        forms.append(tuple(tuple(S[i][j] - lim * cb[i] * cb[j] for j in range(len(cb))) for i in range(len(cb))))
    return tuple(forms)


def verify_rank_one_exclusion(forms, multipliers) -> bool:
    """Exact S-lemma style certificate: sum_k lam_k F_k positive definite with lam_k >= 0.

    If every V_k <= limit held at some admissible p != 0, then every F_k(x) <= 0 and so
    sum_k lam_k F_k(x) <= 0, contradicting positive definiteness. Hence no rank-one
    shared representation meets the variance limits (bias limits only shrink the set).
    """
    if len(forms) != len(multipliers) or any(l < 0 for l in multipliers):
        return False
    k = len(forms[0])
    M = tuple(tuple(sum((l * F[i][j] for l, F in zip(multipliers, forms)), ZERO) for j in range(k)) for i in range(k))
    from .exact import is_positive_definite
    return is_positive_definite(M)


def rank_one_lower_bound(tasks, meter: Meter | None = None) -> RankOneLowerBound:
    """Certify that no rank-one shared representation exists (m* >= 2), or report unresolved."""
    meter = meter_or_default(meter)
    tasks = tuple(tasks)
    red = rank_one_reduction(tasks, meter)
    if not red.feasible:
        return RankOneLowerBound(Disposition.INFEASIBLE_CERTIFIED, reason="no common direction is unbiased for every task")
    forms = rank_one_variance_forms(tasks, red, meter=meter)
    k = len(red.basis)
    if k == 1:
        p = red.basis[0]
        ws = rank_one_estimators(red, p, meter)
        if all(quad(w, t.covariance, meter) <= t.variance_limit for w, t in zip(ws, tasks)):
            return RankOneLowerBound(Disposition.SEARCH_UNRESOLVED, forms=forms, reason="the unique rank-one direction meets the variance limits")
        return RankOneLowerBound(Disposition.INFEASIBLE_CERTIFIED, forms=forms, reason="unique rank-one direction violates a variance limit")
    candidates = [Fraction(a, b) for a in range(0, 9) for b in (1, 2, 4)]
    if len(tasks) == 2 and k == 2:
        F1, F2 = forms
        a2 = F2[0][0] * F2[1][1] - F2[0][1] * F2[1][0]
        b1 = F1[0][0] * F2[1][1] + F1[1][1] * F2[0][0] - 2 * F1[0][1] * F2[0][1]
        if a2 != 0:
            candidates.insert(0, -b1 / (2 * a2))  # vertex of det(F1 + lam F2)
    for lam in candidates:
        if lam < 0:
            continue
        mult = (ONE, lam) + tuple(ZERO for _ in range(len(tasks) - 2))
        if verify_rank_one_exclusion(forms, mult):
            return RankOneLowerBound(Disposition.INFEASIBLE_CERTIFIED, mult, forms, "S-lemma multiplier")
    return RankOneLowerBound(Disposition.SEARCH_UNRESOLVED, forms=forms, reason="no multiplier found in the bounded search")


def blue_span(tasks, meter: Meter | None = None):
    """(rank, basis rows) of span{w*_k}: the minimum rows that keep every task's BLUE exactly."""
    from .contracts import LinearModel
    from .estimators import blue
    ws = []
    for t in tasks:
        r = blue(LinearModel(t.design, t.covariance), t.target, meter)
        if r.disposition is not Disposition.IDENTIFIABLE_CERTIFIED:
            raise SpecificationError(t.name, f"BLUE unavailable: {r.disposition.value}")
        ws.append(r.weights)
    basis = column_basis(from_columns(ws), meter)
    return len(basis[0]) if basis else 0, transpose(basis) if basis else (), tuple(ws)


def score_span(tasks, meter: Meter | None = None):
    """(rank, basis rows) of span{columns of Sigma_k^{-1} X_k}: preserves every full-model score."""
    cols = []
    for t in tasks:
        cols.extend(transpose(solve_pd_matrix(t.covariance, t.design, meter)))
    basis = column_basis(from_columns(cols), meter)
    return len(basis[0]) if basis else 0, transpose(basis) if basis else ()
