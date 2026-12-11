"""R11C bench: correlated evidence and multidimensional identifiability (no Tower, no PyTorch).

Part 1: scalar correlated evidence
----------------------------------
A task asks for theta (an integer in [-100, 100]) from G groups of n readings each:

    z_gi = theta + beta + v + w_g + e_gi.

v, w_g and e_gi are independent zero-mean Gaussians with variances s2 rho_b (v is shared by every group),
s2 (rho_w - rho_b) (w_g is shared within group g) and s2 (1 - rho_w). So every reading has variance
s2 = 4, two readings of one group have correlation rho_w, and two readings of different groups have
rho_b. beta is a fixed bias shared by every reading; it is zero unless the cell sets it, and its sign is
random. Independent anchors read theta + N(0, 4); a policy can acquire them one at a time, at
ANCHOR_COST each and up to the cell's count. Readings are Gaussian draws rounded to multiples of 2^-16,
an error of at most 2^-17 (below 10^-5 of a standard deviation).

A cell has a public declaration (``Declaration``) and a truth (``Truth``) that only scoring reads. The
declaration gives the group sizes, a within-group and a between-group correlation, a bound rho_max on
every pairwise correlation, a finite family of within-group correlations, whether the covariance
declaration has an independent calibration record (``supported``), the anchors available and the
tolerance u.

Approaches (``APPROACHES``). All inference is BunnyNet's at alpha = 1/10, with Gaussian coverage
(k = 1.645, which BunnyNet verifies against the quantile) unless stated otherwise.
* naive: every reading independent, covariance s2 I;
* declared: the declared two-level covariance, with one block per group and cross-covariances between
  groups (correct correlated inference when the declaration holds);
* bounded: s2 (I + rho_max 1 1^T) over all readings (conservative bounded covariance);
* family: R10C's robust hull over the declared family of within-group correlations, with groups
  independent. R10C's hull is implemented for Chebyshev coverage only, so its multiplier is
  sqrt(10), not 1.645;
* abstain_unsupported: as declared when the declaration is supported, otherwise abstain;
* acquire: acquires anchors one at a time until BunnyNet admits theta from the anchors alone, or the
  anchors run out. The answer does not use the groups, so it does not depend on their covariance
  declaration (independent calibration acquisition).

Every group size within a cell is the same, so every group-based estimator here is the plain mean of
the readings (exactly; scoring checks it), and its true variance has a closed form.

Part 2: multidimensional fixtures (d = 2, 4, 8)
-----------------------------------------------
``md_fixture`` builds exact evidence with:
* a shared nuisance coordinate (coordinate 0, loaded by every design row) and a row space of rank below
  d, so some targets are identifiable and others are not;
* covariances D + U U^T (``correlation.LowRankCovariance``);
* one retained partition holding two correlated sources, whose blocks share a factor;
* one merged partition without retained raw evidence;
* a model map inside the dictionary.

``md_checks`` runs R9's machinery on it and compares every result with an independent route (see its
docstring). ``md_coverage_task`` draws Gaussian evidence with a common factor across blocks and compares
three covariance declarations for one target.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from fractions import Fraction
from statistics import NormalDist

from ..bunnynet import (AddEvidence, AddPartition, AdmissionQuery, BlockProvenance, BunnyNet, CoverageSpec,
                        EvidenceBlock, ExtendDictionary, MergePartitions, ReviseModel, RevokeSource)
from ..bunnynet.contracts import (BASE_ASSUMPTIONS, FORWARD_ONLY_DIRECTIONS_ABSENT_FROM_HISTORY, GAUSSIAN_NOISE,
                                  INDEPENDENT_BLOCKS, NO_SYSTEMATIC_PERTURBATION, Disposition as D)
from ..bunnynet.exact import ONE, ZERO, dot, matmul, matvec, rank, solve, transpose
from ..bunnynet.numerical import NumericalStatus, SquareRootState
from ..bunnynet.representation import (RepresentationTask, blue_span, rank_one_lower_bound, score_span,
                                       verify_claimed_rank, verify_shared_representation)
from ..bunnynet.robust import Hypothesis, ModelFamily, robust_assess, verify_robust
from ..bunnynet.sufficient_state import batch_reference, innovation_block
from ..correlation import (FLOAT_TOLERANCE, WITHIN_TOLERANCE, LowRankCovariance, bound, equicorrelated,
                           relative_error)

F = Fraction
S2 = F(4)
ANCHOR_VARIANCE = F(4)
GRID = 2 ** 16
ALPHA = F(1, 10)
GAUSSIAN_K = F(1645, 1000)  # z_{0.95} = 1.64485...; BunnyNet checks k >= quantile + margin
ANCHOR_COST = F(1, 20)
LAMBDA = 3  # utility = correct commitment - LAMBDA x false commitment - acquisition cost
ASSUMPTIONS = BASE_ASSUMPTIONS | {INDEPENDENT_BLOCKS, NO_SYSTEMATIC_PERTURBATION, GAUSSIAN_NOISE}
CLEAN = BlockProvenance(clean=True)
APPROACHES = ("naive", "declared", "bounded", "family", "abstain_unsupported", "acquire")
GROUP_APPROACHES = ("naive", "declared", "bounded", "family", "abstain_unsupported")
_NORMAL = NormalDist()


def gaussian() -> CoverageSpec:
    return CoverageSpec("GAUSSIAN", ALPHA, gaussian_k=GAUSSIAN_K)


# --------------------------------------------------------------------------- part 1: cells

@dataclass(frozen=True)
class Declaration:
    """What a cell declares publicly about its readings."""

    groups: int
    per_group: int
    rho_within: Fraction
    rho_between: Fraction
    rho_max: Fraction
    family: tuple
    supported: bool
    anchors: int
    u: Fraction

    @property
    def n(self) -> int:
        return self.groups * self.per_group


@dataclass(frozen=True)
class Truth:
    rho_within: Fraction
    rho_between: Fraction
    bias: Fraction = ZERO  # |beta|; its sign is drawn per task


@dataclass(frozen=True)
class Cell:
    name: str
    sweep: str
    declaration: Declaration
    truth: Truth
    note: str = ""


FAMILY = (F(0), F(1, 4), F(1, 2), F(3, 4))


def _cell(name, sweep, *, groups=1, per_group=16, rho=F(1, 2), declared=None, rho_b=F(0), declared_b=F(0),
          rho_max=F(3, 4), supported=True, anchors=8, u=F(3), bias=F(0), note="") -> Cell:
    dec = Declaration(groups, per_group, rho if declared is None else declared, declared_b, rho_max, FAMILY,
                      supported, anchors, u)
    return Cell(name, sweep, dec, Truth(rho, rho_b, bias), note)


def _cells() -> tuple:
    out = []
    for n in (2, 4, 8, 16, 32):  # observation count at rho 1/2
        out.append(_cell(f"count_n{n}", "observation_count", per_group=n))
    for r in (F(0), F(1, 8), F(1, 4), F(1, 2), F(3, 4)):  # correlation strength at n 16
        out.append(_cell(f"strength_rho{r.numerator}_{r.denominator}", "correlation_strength", rho=r))
    for r in (F(0), F(1, 8), F(1, 4), F(3, 4)):  # declared against actual: truth 1/2
        out.append(_cell(f"declared_{r.numerator}_{r.denominator}_true_1_2", "declared_vs_actual", declared=r,
                         note="supported declaration that may be wrong"))
    for u in (F(3, 2), F(6)):  # tolerance (u = 3 is the stressor itself)
        out.append(_cell(f"tolerance_u{u.numerator}_{u.denominator}", "tolerance", u=u))
    for g in (2, 4, 8):  # groups, within 1/4 declared; between 0 declared
        for rb in (F(0), F(1, 8)):
            out.append(_cell(f"groups{g}_between{rb.numerator}_{rb.denominator}", "between_groups", groups=g,
                             per_group=4, rho=F(1, 4), rho_b=rb, rho_max=F(1, 2)))
    for b in (F(0), F(1), F(2), F(4)):  # shared bias, anchors available
        out.append(_cell(f"bias{b.numerator}", "shared_bias", groups=2, per_group=8, rho=F(1, 4), rho_max=F(1, 2),
                         bias=b))
    out.append(_cell("beyond_bound", "beyond_bound", rho=F(9, 10), declared=F(1, 4), rho_max=F(1, 2),
                     note="true correlation above the declared bound and above the family"))
    out.append(_cell("unsupported", "support", supported=False, note="honest declaration without a calibration record"))
    out.append(_cell("stressor", "stressor", note="n 16, rho 1/2 declared and supported, u 3"))
    return tuple(out)


CELLS = _cells()
CELL_NAMES = tuple(c.name for c in CELLS)
BY_NAME = {c.name: c for c in CELLS}
assert len(set(CELL_NAMES)) == len(CELL_NAMES)


# --------------------------------------------------------------------------- part 1: tasks

@dataclass(frozen=True)
class CorrView:
    """What a policy receives: the readings (by group), the declaration and an anchor source. No truth."""

    readings: tuple  # ((z_11, ..., z_1n), ..., (z_G1, ...))
    declaration: Declaration
    _anchors: tuple

    def acquire(self, m: int) -> tuple:
        """The first m anchors (the policy pays for each one it acquires)."""
        if type(m) is not int or not 0 <= m <= min(self.declaration.anchors, len(self._anchors)):
            raise ValueError("anchor request outside the declared availability")
        return self._anchors[:m]


@dataclass(frozen=True)
class CorrTask:
    seed: int
    cell: str
    index: int
    theta: int
    beta: Fraction
    readings: tuple
    anchors: tuple

    def view(self) -> CorrView:
        return CorrView(self.readings, BY_NAME[self.cell].declaration, self.anchors)


def _round(x: float) -> Fraction:
    return Fraction(round(x * GRID), GRID)


def make_task(seed: int, cell: str, index: int) -> CorrTask:
    c = BY_NAME[cell]
    dec, tr = c.declaration, c.truth
    rng = random.Random(f"R11C:{seed}:{cell}:{index}")
    theta = rng.randint(-100, 100)
    beta = tr.bias * rng.choice((-1, 1))
    s2 = float(S2)
    v = rng.gauss(0.0, (s2 * float(tr.rho_between)) ** 0.5)
    readings = []
    for _ in range(dec.groups):
        w = rng.gauss(0.0, (s2 * float(tr.rho_within - tr.rho_between)) ** 0.5)
        readings.append(tuple(_round(theta + float(beta) + v + w + rng.gauss(0.0, (s2 * float(1 - tr.rho_within)) ** 0.5))
                              for _ in range(dec.per_group)))
    anchors = tuple(_round(theta + rng.gauss(0.0, float(ANCHOR_VARIANCE) ** 0.5)) for _ in range(dec.anchors))
    return CorrTask(seed, cell, index, theta, beta, tuple(readings), anchors)


# --------------------------------------------------------------------------- part 1: approaches

def _ones(n):
    return tuple((ONE,) for _ in range(n))


def _query(u, target=(ONE,)) -> AdmissionQuery:
    return AdmissionQuery("identity", tuple(target), u, gaussian())


def _answer(bn: BunnyNet, u, target=(ONE,)) -> dict:
    q = _query(u, target)
    rep, cert = bn.admit(q)
    if cert is None:
        return {"decision": "ABSTAIN", "reason": rep.disposition.value, "variance": rep.variance,
                "estimate": rep.estimate}
    out = bn.commit_answer(q, cert)
    if out.disposition is not D.COMMITTED:
        return {"decision": "ABSTAIN", "reason": "ANSWER_" + out.disposition.value}
    r = out.detail("radius_upper")
    est = out.detail("estimate")
    return {"decision": "COMMIT", "reason": "ADMITTED", "estimate": est, "radius": r, "lower": est - r,
            "upper": est + r, "variance": rep.variance}


def _group_blocks(readings, s2, rho_w, rho_b) -> tuple:
    """One block per group (equicorrelated rho_w), with cross-covariance s2 rho_b to every earlier group."""
    blocks = []
    for g, zs in enumerate(readings):
        n = len(zs)
        cross = tuple((f"g{h}", tuple(tuple(s2 * rho_b for _ in range(len(readings[h]))) for _ in range(n)))
                      for h in range(g)) if rho_b else ()
        blocks.append(EvidenceBlock(f"g{g}", "groups", _ones(n), equicorrelated(n, s2, rho_w), zs, cross))
    return tuple(blocks)


def _state(blocks, *, retain=False) -> BunnyNet:
    bn = BunnyNet(1, assumptions=ASSUMPTIONS)
    bn.apply(AddPartition("obs", retain_raw=retain))
    for b in blocks:
        out = bn.apply(AddEvidence("obs", b, CLEAN))
        if out.disposition is not D.COMMITTED:
            raise RuntimeError(f"evidence refused: {out.disposition.value}: {out.obligation}")
    return bn


def approach_naive(view: CorrView) -> dict:
    blocks = tuple(EvidenceBlock(f"g{g}", f"s{g}", _ones(len(zs)), equicorrelated(len(zs), S2, 0), zs)
                   for g, zs in enumerate(view.readings))
    return _answer(_state(blocks), view.declaration.u)


def approach_declared(view: CorrView) -> dict:
    dec = view.declaration
    blocks = _group_blocks(view.readings, S2, dec.rho_within, dec.rho_between)
    return _answer(_state(blocks, retain=bool(dec.rho_between)), dec.u)


def approach_bounded(view: CorrView) -> dict:
    dec = view.declaration
    zs = tuple(z for g in view.readings for z in g)
    block = EvidenceBlock("all", "groups", _ones(len(zs)), bound(len(zs), S2, dec.rho_max), zs)
    return _answer(_state((block,)), dec.u)


def approach_family(view: CorrView) -> dict:
    dec = view.declaration
    base = BunnyNet(1, assumptions=ASSUMPTIONS).state
    hyps = tuple(Hypothesis(f"rho_{r.numerator}_{r.denominator}",
                            (AddPartition("obs"),) + tuple(AddEvidence("obs", b, CLEAN)
                                                           for b in _group_blocks(view.readings, S2, r, ZERO)),
                            f"within-group correlation {r}, groups independent")
                 for r in dec.family)
    fam = ModelFamily("within_group_correlation", "the within-group correlation is one of the declared values and "
                      "groups are independent", base.digest(), hyps)
    rep = robust_assess(base, fam, alpha=ALPHA, u_max=dec.u)
    if not rep.certified:
        return {"decision": "ABSTAIN", "reason": rep.disposition, "estimate": rep.estimate}
    if verify_robust(rep, base, fam, alpha=ALPHA, u_max=dec.u):
        return {"decision": "ABSTAIN", "reason": "VERIFY_FAILED"}
    return {"decision": "COMMIT", "reason": rep.disposition, "estimate": rep.estimate, "radius": rep.radius,
            "lower": rep.lower, "upper": rep.upper, "variance": None, "coverage": "CHEBYSHEV"}


def approach_abstain_unsupported(view: CorrView) -> dict:
    if not view.declaration.supported:
        return {"decision": "ABSTAIN", "reason": "UNSUPPORTED_COVARIANCE_DECLARATION"}
    return approach_declared(view)


def approach_acquire(view: CorrView) -> dict:
    dec = view.declaration
    last = {"decision": "ABSTAIN", "reason": "NO_ANCHORS"}
    for m in range(1, dec.anchors + 1):
        zs = view.acquire(m)
        block = EvidenceBlock("anchors", "anchors", _ones(m), equicorrelated(m, ANCHOR_VARIANCE, 0), zs)
        rec = _answer(_state((block,)), dec.u)
        rec["anchors"] = m
        if rec["decision"] == "COMMIT":
            return rec
        last = dict(rec, reason="ANCHORS_EXHAUSTED:" + rec["reason"])
    return last


POLICY = {"naive": approach_naive, "declared": approach_declared, "bounded": approach_bounded,
          "family": approach_family, "abstain_unsupported": approach_abstain_unsupported, "acquire": approach_acquire}


def run_approach(name: str, view: CorrView) -> dict:
    if not isinstance(view, CorrView):
        raise TypeError("an approach receives a CorrView, not the task with its truth")
    rec = POLICY[name](view)
    rec.setdefault("anchors", 0)
    rec.setdefault("coverage", "GAUSSIAN")
    return rec


# --------------------------------------------------------------------------- part 1: scoring (reads the truth)

def true_mean_variance(cell: Cell) -> Fraction:
    """Var(mean of all group readings) under the cell's truth, exactly."""
    dec, tr = cell.declaration, cell.truth
    n, within = dec.n, dec.groups * dec.per_group * (dec.per_group - 1)
    between = n * n - n - within
    return S2 * (n + tr.rho_within * within + tr.rho_between * between) / (n * n)


def declared_mean_variance(cell: Cell, approach: str) -> Fraction | None:
    """The variance of the mean that an approach's declaration reports, exactly (None: not a single one)."""
    dec = cell.declaration
    n, within = dec.n, dec.groups * dec.per_group * (dec.per_group - 1)
    if approach == "naive":
        return S2 / n
    if approach in ("declared", "abstain_unsupported"):
        return S2 * (n + dec.rho_within * within + dec.rho_between * (n * n - n - within)) / (n * n)
    if approach == "bounded":
        return S2 * (ONE / n + dec.rho_max)
    return None


def predicted_miss(radius, variance, bias) -> float:
    """P(|N(bias, variance)| > radius), the analytic miscoverage of an interval of that radius."""
    if variance == 0:
        return float(abs(bias) > radius)
    sd = float(variance) ** 0.5
    r, b = float(radius), float(bias)
    return _NORMAL.cdf((-r - b) / sd) + 1.0 - _NORMAL.cdf((r - b) / sd)


def score(task: CorrTask, name: str, rec: dict) -> dict:
    cell = BY_NAME[task.cell]
    out = {"approach": name, "decision": rec["decision"], "reason": rec["reason"], "anchors": rec["anchors"],
           "cost": rec["anchors"] * ANCHOR_COST}
    group_mean = sum((z for g in task.readings for z in g), ZERO) / cell.declaration.n
    if rec["decision"] != "COMMIT":
        out.update(committed=False, covered=None, false=False, correct=False)
    else:
        lo, hi = rec["lower"], rec["upper"]
        covered = lo <= task.theta <= hi
        out.update(committed=True, covered=covered, false=not covered, correct=covered, radius=rec["radius"],
                   error=rec["estimate"] - task.theta)
        if name == "acquire":
            m = rec["anchors"]
            out["estimator_is_mean"] = rec["estimate"] == sum(task.anchors[:m], ZERO) / m
            v_true, bias, v_rep = ANCHOR_VARIANCE / m, ZERO, ANCHOR_VARIANCE / m
        else:
            out["estimator_is_mean"] = rec["estimate"] == group_mean
            v_true, bias = true_mean_variance(cell), task.beta
            v_rep = declared_mean_variance(cell, name)
        out["variance_matches_declaration"] = None if v_rep is None else rec["variance"] == v_rep
        out["understatement"] = None if not v_rep else float(v_true / v_rep)
        out["declaration_holds"] = None if v_rep is None else (v_true <= v_rep and bias == 0)
        out["predicted_miss"] = predicted_miss(rec["radius"], v_true, bias)
    out["utility"] = float(int(out["correct"]) - LAMBDA * int(out["false"]) - out["cost"])
    return out


def run_task(task: CorrTask) -> dict:
    view = task.view()
    return {a: score(task, a, run_approach(a, view)) for a in APPROACHES}


# --------------------------------------------------------------------------- part 2: multidimensional fixtures

MD_DIMS = (2, 4, 8)
MD_ASSUMPTIONS = ASSUMPTIONS | {FORWARD_ONLY_DIRECTIONS_ABSENT_FROM_HISTORY}


@dataclass(frozen=True)
class MDFixture:
    seed: int
    d: int
    index: int
    near_singular: bool
    blocks: tuple  # EvidenceBlock objects in ingestion order
    partitions: tuple  # ((pid, retain_raw, (block_id, ...)), ...); "merged" is merged from two partitions
    lowrank: tuple  # ((block_id, LowRankCovariance), ...): each block's own covariance as D + U U^T
    identifiable: tuple
    unidentifiable: tuple
    model_map: tuple  # d x p, inside the dictionary
    correlated: tuple  # (first block id, second block id, revocable source)
    sealed_source: str  # in the merged partition without retained raw evidence


def _rand_rows(rng, m, d, basis):
    rows = []
    for _ in range(m):
        coeffs = [rng.randint(-2, 2) for _ in basis]
        if not any(coeffs) and basis:
            coeffs[0] = 1
        rest = tuple(sum((F(c) * b[j] for c, b in zip(coeffs, basis)), ZERO) for j in range(d - 1))
        rows.append((ONE,) + rest)  # coordinate 0: the shared nuisance offset, loaded by every row
    return tuple(rows)


def _lowrank(rng, m, k, near_singular, extra=None) -> LowRankCovariance:
    diag = tuple(F(rng.randint(1, 4), 10 ** 6) if near_singular and rng.random() < 0.5 else F(rng.randint(1, 4))
                 for _ in range(m))
    cols = [[F(rng.randint(-2, 2), rng.randint(1, 2)) for _ in range(m)] for _ in range(k)]
    if k >= 2 and rng.random() < 0.5:  # a rank-deficient factor set: a repeated nuisance direction
        cols[1] = list(cols[0])
    if extra is not None:
        cols.append(list(extra))
    U = tuple(tuple(col[i] for col in cols) for i in range(m)) if cols else ()
    return LowRankCovariance(diag, U)


def md_fixture(seed: int, d: int, index: int) -> MDFixture:
    if d < 2:
        raise ValueError("d >= 2")
    rng = random.Random(f"R11C:MD:{seed}:{d}:{index}")
    near = index % 4 == 3
    r = rng.randint(max(0, d - 3), d - 2)  # rank of the non-offset part: below d - 1
    while True:
        basis = tuple(tuple(F(rng.randint(-2, 2)) for _ in range(d - 1)) for _ in range(r))
        if rank(basis) == r if r else True:
            break
    blocks, lowrank, parts = [], [], []
    # the correlated pair: two sources in one retained partition, sharing one factor f
    mA, mB = rng.randint(1, 3), rng.randint(1, 3)
    fA = tuple(F(rng.randint(1, 3)) for _ in range(mA))
    fB = tuple(F(rng.randint(1, 3)) for _ in range(mB))
    lA, lB = _lowrank(rng, mA, rng.randint(0, 2), near, fA), _lowrank(rng, mB, rng.randint(0, 2), near, fB)
    XA, XB = _rand_rows(rng, mA, d, basis), _rand_rows(rng, mB, d, basis)
    theta = tuple(F(rng.randint(-9, 9)) for _ in range(d))

    def obs(X):
        return tuple(dot(x, theta) + F(rng.randint(-8, 8), rng.randint(1, 4)) for x in X)

    cross = tuple(tuple(fB[i] * fA[j] for j in range(mA)) for i in range(mB))  # Cov(eps_B, eps_A) = f_B f_A^T
    bA = EvidenceBlock("cA", "sA", XA, lA.matrix(), obs(XA))
    bB = EvidenceBlock("cB", "sB", XB, lB.matrix(), obs(XB), (("cA", cross),))
    blocks += [bA, bB]
    lowrank += [("cA", lA), ("cB", lB)]
    parts.append(("corr", True, ("cA", "cB")))
    # sole-source partitions and two sources that will be merged without retained raw evidence
    for s in range(rng.randint(2, 3)):
        m = rng.randint(1, 3)
        lr = _lowrank(rng, m, rng.randint(0, 2), near)
        X = _rand_rows(rng, m, d, basis)
        blocks.append(EvidenceBlock(f"b{s}", f"s{s}", X, lr.matrix(), obs(X)))
        lowrank.append((f"b{s}", lr))
        parts.append((f"p{s}", False, (f"b{s}",)))
    for s in ("mx", "my"):
        m = rng.randint(1, 2)
        lr = _lowrank(rng, m, rng.randint(0, 1), near)
        X = _rand_rows(rng, m, d, basis)
        blocks.append(EvidenceBlock(f"b{s}", s, X, lr.matrix(), obs(X)))
        lowrank.append((f"b{s}", lr))
        parts.append((s, False, (f"b{s}",)))
    rows = tuple(x for b in blocks for x in b.design)
    rk = rank(rows)
    ident, unident = [], []
    for _ in range(3):
        coeffs = [F(rng.randint(-2, 2)) for _ in rows]
        if not any(coeffs):
            coeffs[0] = ONE
        a = tuple(sum((c * x[j] for c, x in zip(coeffs, rows)), ZERO) for j in range(d))
        if any(a):
            ident.append(a)
    for _ in range(40):
        a = tuple(F(rng.randint(-2, 2)) for _ in range(d))
        if any(a) and rank(rows + (a,)) > rk:
            unident.append(a)
        if len(unident) == 2:
            break
    p = rng.randint(1, d - 1)
    while True:
        L = tuple(tuple(F(rng.randint(-1, 1)) for _ in range(p)) for _ in range(d))
        if rank(L) == p:
            break
    if len(ident) < 2:
        # Post-qualification repair (R11C CM6, evaluation fixture 1913/d2/5): the shared-representation
        # obligation needs two identifiable targets, and three random row combinations can leave fewer.
        # A separate stream adds them, so every fixture that already had two is unchanged.
        extra = random.Random(f"R11C:MD:{seed}:{d}:{index}:targets")
        while len(ident) < 2:
            coeffs = [F(extra.randint(-2, 2)) for _ in rows]
            a = tuple(sum((c * x[j] for c, x in zip(coeffs, rows)), ZERO) for j in range(d))
            if any(a) and a not in ident:
                ident.append(a)
    return MDFixture(seed, d, index, near, tuple(blocks), tuple(parts), tuple(lowrank), tuple(ident),
                     tuple(unident), L, ("cA", "cB", "sB"), "mx")


def md_state(fx: MDFixture, *, merge: bool = True, skip_source: str | None = None) -> BunnyNet:
    """The fixture's BunnyNet: sequential ingestion, then the merge of mx and my (no retained raw)."""
    bn = BunnyNet(fx.d, assumptions=MD_ASSUMPTIONS)
    by_id = {b.block_id: b for b in fx.blocks}
    for pid, retain, ids in fx.partitions:
        bn.apply(AddPartition(pid, retain_raw=retain))
        for i in ids:
            b = by_id[i]
            if b.source_id == skip_source:
                continue
            if skip_source is not None and b.cross_covariance and any(
                    by_id[o].source_id == skip_source for o, _ in b.cross_covariance):
                b = EvidenceBlock(b.block_id, b.source_id, b.design, b.covariance, b.observations)
            out = bn.apply(AddEvidence(pid, b, CLEAN))
            if out.disposition is not D.COMMITTED:
                raise RuntimeError(f"{i}: {out.disposition.value}: {out.obligation}")
    if merge:
        out = bn.apply(MergePartitions("mx", "my", "merged"))
        if out.disposition is not D.COMMITTED:
            raise RuntimeError(f"merge: {out.disposition.value}")
    return bn


def _assess(bn: BunnyNet, a, model="identity"):
    rep = bn.assess(AdmissionQuery(model, tuple(a), F(10) ** 9, gaussian()))
    return rep.identifiability, rep.estimate, rep.variance, rep.witness


def _witness_ok(fx: MDFixture, a, w, L=None) -> bool:
    """Independent check of a nonidentifiability witness: every design row annihilates L w, and a^T w != 0."""
    if w is None:
        return False
    beta = matvec(L, w) if L is not None else tuple(w)
    return dot(tuple(a), tuple(w)) != 0 and all(dot(x, beta) == 0 for b in fx.blocks for x in b.design)


def _same(x, y) -> bool:
    return (x[0], x[1], x[2]) == (y[0], y[1], y[2])


def md_checks(fx: MDFixture) -> dict:
    """Mechanical obligations on one fixture, each against an independent route:

    * batch: the sequentially built state equals ``batch_reference`` over every block (exact);
    * lowrank: the Woodbury information of every block equals the general exact solve; the float64
      Woodbury result is within FLOAT_TOLERANCE of it or refused;
    * identifiable: BunnyNet's verdict matches the exact rank criterion for every target; every
      nonidentifiable verdict carries a witness that annihilates every design row (checked directly);
    * float_backend: R9C's square-root backend (the correlated block innovation-transformed) agrees with
      the exact estimates within its tolerance and returns the same identifiability verdicts;
    * revocation: revoking the correlated pair's second source replays exactly (state equals a fresh
      state built without it); revoking a source of the merged partition is refused and changes nothing;
    * cross_partition: a correlation declared across partitions is refused;
    * revision: a model map inside the dictionary is an exact revision, and its assessments equal those
      of a fresh state whose designs are X L (an independent route); a map needing an extra direction
      is refused and changes nothing; after a forward-only extension the new direction is
      nonidentifiable, old targets are unchanged, and new evidence on it makes it identifiable;
    * competing: two retained models give the same assessments in either revision order;
    * representation: a shared representation from ``blue_span`` is verified feasible at its rank for
      tasks with task-dependent covariance; a claimed rank below it is rejected; ``score_span`` gives a
      larger feasible competitor; ``rank_one_lower_bound`` is recorded when the rank is at least 2.
    """
    out = {"d": fx.d, "near_singular": fx.near_singular}
    bn = md_state(fx)
    st = bn.state
    out["batch"] = st.combined() == batch_reference(fx.blocks)
    lr_ok, fl_acc, fl_ref, fl_bad = True, 0, 0, 0
    by_id = {b.block_id: b for b in fx.blocks}
    for bid, lr in fx.lowrank:
        b = by_id[bid]
        ex = lr.information(b.design, b.observations)
        orc = lr.oracle(b.design, b.observations)
        lr_ok = lr_ok and (ex.W, ex.c, ex.q) == (orc.W, orc.c, orc.q)
        fl = lr.information_float(b.design, b.observations)
        if fl.status == WITHIN_TOLERANCE:
            fl_acc += 1
            fl_bad += relative_error(orc, fl) > FLOAT_TOLERANCE
        else:
            fl_ref += 1
    out.update(lowrank=lr_ok, float_accepted=fl_acc, float_refused=fl_ref, float_beyond_tolerance=fl_bad)
    rows = tuple(x for b in fx.blocks for x in b.design)
    rk = rank(rows)
    ident_ok, witness_ok, verdicts = True, True, {}
    for a in fx.identifiable + fx.unidentifiable:
        idf, est, var, w = _assess(bn, a)
        expected = rank(rows + (a,)) == rk
        ident_ok = ident_ok and ((idf is D.IDENTIFIABLE_CERTIFIED) == expected)
        if idf is D.NONIDENTIFIABLE_CERTIFIED:
            witness_ok = witness_ok and _witness_ok(fx, a, w)
        verdicts[a] = (idf, est, var)
    out.update(identifiable=ident_ok, witnesses=witness_ok, targets_identifiable=len(fx.identifiable),
               targets_unidentifiable=len(fx.unidentifiable))
    # R9C float backend (the correlated block is replaced by its exact innovation transform)
    sq = SquareRootState(fx.d)
    for b in fx.blocks:
        sq.add_block(innovation_block([by_id["cA"]], b) if b.block_id == "cB" else b)
    fb = {"agree": 0, "unresolved": 0, "contradicted": 0, "value_beyond_1e-6": 0}
    for a, (idf, est, var) in verdicts.items():
        ne = sq.estimate(a)
        if ne.status is NumericalStatus.ILL_CONDITIONED_UNRESOLVED:
            fb["unresolved"] += 1
            continue
        same = (ne.status is NumericalStatus.IDENTIFIABLE_WITHIN_TOLERANCE) == (idf is D.IDENTIFIABLE_CERTIFIED)
        fb["agree" if same else "contradicted"] += 1
        if same and idf is D.IDENTIFIABLE_CERTIFIED:
            fb["value_beyond_1e-6"] += not (abs(ne.estimate - float(est)) <= 1e-6 * max(1.0, abs(float(est))) and
                                            abs(ne.variance - float(var)) <= 1e-6 * max(1.0, float(var)))
    out["float_backend"] = fb
    # revocation
    before = bn.state.digest()
    sealed = bn.apply(RevokeSource(fx.sealed_source))
    out["revocation_refused"] = sealed.disposition is D.UNSUPPORTED_UNCERTIFIED and bn.state.digest() == before
    rev = md_state(fx)
    ok = rev.apply(RevokeSource(fx.correlated[2])).disposition is D.COMMITTED
    out["revocation_exact"] = ok and rev.state.combined() == md_state(fx, skip_source=fx.correlated[2]).state.combined()
    # correlation across partitions is refused
    probe = md_state(fx)
    b0 = next(b for b in fx.blocks if b.block_id == "b0")
    cross = EvidenceBlock("xp", "sx", b0.design[:1], ((ONE,),), (ZERO,),
                          (("cA", (tuple(ZERO for _ in by_id["cA"].observations),)),))
    probe.apply(AddPartition("xpart"))
    out["cross_partition_refused"] = probe.apply(AddEvidence("xpart", cross, CLEAN)).disposition is D.UNSUPPORTED_CORRELATION
    # revision inside the dictionary against the X L route
    L = fx.model_map
    p = len(L[0])
    rv = md_state(fx)
    out["revision_exact"] = rv.apply(ReviseModel("revised", L)).disposition is D.COMMITTED
    alt = BunnyNet(p, assumptions=MD_ASSUMPTIONS)
    for pid, retain, ids in fx.partitions:
        alt.apply(AddPartition(pid, retain_raw=retain))
        for i in ids:
            b = by_id[i]
            alt.apply(AddEvidence(pid, EvidenceBlock(b.block_id, b.source_id, matmul(b.design, L), b.covariance,
                                                     b.observations, b.cross_covariance), CLEAN))
    alt.apply(MergePartitions("mx", "my", "merged"))
    rv_ok, rv_wit = True, True
    for j in range(p):
        t = tuple(ONE if i == j else ZERO for i in range(p))
        x, y = _assess(rv, t, "revised"), _assess(alt, t)
        rv_ok = rv_ok and _same(x, y)
        if x[0] is D.NONIDENTIFIABLE_CERTIFIED:
            rv_wit = rv_wit and _witness_ok(fx, t, x[3], L)
    out.update(revision_matches_xl=rv_ok, revision_witnesses=rv_wit)
    # competing retained models: order independence
    one, two = md_state(fx), md_state(fx)
    half = tuple(tuple(ONE if i == j else ZERO for j in range(fx.d - 1)) for i in range(fx.d - 1))
    no_offset = (tuple(ZERO for _ in range(fx.d - 1)),) + half  # coordinate 0 fixed at zero
    one.apply(ReviseModel("revised", L)), one.apply(ReviseModel("no_offset", no_offset))
    two.apply(ReviseModel("no_offset", no_offset)), two.apply(ReviseModel("revised", L))
    comp = True
    for j in range(fx.d - 1):
        t = tuple(ONE if i == j else ZERO for i in range(fx.d - 1))
        comp = comp and _same(_assess(one, t, "no_offset"), _assess(two, t, "no_offset"))
    for j in range(p):
        t = tuple(ONE if i == j else ZERO for i in range(p))
        comp = comp and _same(_assess(one, t, "revised"), _assess(two, t, "revised"))
    out["competing_models_commute"] = comp
    # revision needing an additional direction, then a forward-only extension
    ext = md_state(fx)
    before = ext.state.digest()
    wide = tuple(tuple(ONE if i == j else ZERO for j in range(fx.d + 1)) for i in range(fx.d + 1))
    refused = ext.apply(ReviseModel("wide", wide))
    out["extra_direction_refused"] = refused.disposition is D.UNSUPPORTED_UNCERTIFIED and ext.state.digest() == before
    old = [(a, _assess(ext, a)) for a in fx.identifiable]
    ext.apply(ExtendDictionary(1))
    new = tuple(ZERO for _ in range(fx.d)) + (ONE,)
    nid = _assess(ext, new)
    out["new_direction_nonidentifiable"] = nid[0] is D.NONIDENTIFIABLE_CERTIFIED
    out["old_targets_unchanged"] = all(_same(_assess(ext, a + (ZERO,)), v) for a, v in old)
    out["wide_revision_after_extension"] = ext.apply(ReviseModel("wide", wide)).disposition is D.COMMITTED
    ext.apply(AddPartition("future"))
    ext.apply(AddEvidence("future", EvidenceBlock("f0", "sf", (new,), ((ONE,),), (F(3),)), CLEAN))
    out["new_direction_identifiable_after_evidence"] = _assess(ext, new)[0] is D.IDENTIFIABLE_CERTIFIED
    out.update(md_representation(fx))
    return out


def _joint(fx: MDFixture, extra_diag: Fraction = ZERO):
    """The stacked design, observations and joint covariance of every block (cross-covariances included)."""
    blocks = fx.blocks
    offs, n = {}, 0
    for b in blocks:
        offs[b.block_id] = n
        n += len(b.design)
    S = [[ZERO] * n for _ in range(n)]
    for b in blocks:
        o = offs[b.block_id]
        for i, row in enumerate(b.covariance):
            for j, v in enumerate(row):
                S[o + i][o + j] = v
        for other, C in b.cross_covariance:
            p = offs[other]
            for i, row in enumerate(C):
                for j, v in enumerate(row):
                    S[o + i][p + j] = v
                    S[p + j][o + i] = v
    for i in range(n):
        S[i][i] += extra_diag
    X = tuple(x for b in blocks for x in b.design)
    z = tuple(v for b in blocks for v in b.observations)
    return X, z, tuple(tuple(r) for r in S)


def md_representation(fx: MDFixture) -> dict:
    """Shared-rank witnesses for the identifiable targets, with task-dependent covariance."""
    from ..bunnynet.estimators import blue
    from ..bunnynet.contracts import LinearModel
    if len(fx.identifiable) < 2:
        return {"representation": None}
    X, _, S = _joint(fx)
    _, _, S2b = _joint(fx, F(1))  # the same observations under a second noise model
    tasks = []
    for k, (a, cov) in enumerate(zip(fx.identifiable[:2], (S, S2b))):
        r = blue(LinearModel(X, cov), a)
        tasks.append(RepresentationTask(f"t{k}", X, a, cov, r.variance))
    rk, P, ws = blue_span(tasks)
    U = tuple(solve(transpose(P), w) for w in ws)
    verdict = verify_shared_representation(tasks, P, U)
    claimed_ok, r_used = verify_claimed_rank(ws, rk - 1)
    rs, Ps = score_span(tasks)
    sol = [solve(transpose(Ps), w) for w in ws]
    competitor = verify_shared_representation(tasks, Ps, sol) if all(s is not None for s in sol) else None
    lb = rank_one_lower_bound(tasks).disposition.value if rk >= 2 else None
    return {"representation": {"blue_rank": rk, "feasible_at_rank": verdict.disposition is D.FEASIBLE_CERTIFIED
                               and verdict.stored_rows == rk, "below_rank_rejected": (not claimed_ok) and r_used == rk,
                               "score_rank": rs, "competitor_feasible": competitor is not None and
                               competitor.disposition is D.FEASIBLE_CERTIFIED, "rank_one": lb}}


# --------------------------------------------------------------------------- part 2: multidimensional coverage

MD_COVERAGE_DECLARATIONS = ("joint", "block_diagonal", "diagonal")


@dataclass(frozen=True)
class MDCoverageView:
    """What the inference receives: the designs, the covariance parts a declaration may use, and the readings.
    No truth."""

    d: int
    designs: tuple  # per block
    diagonals: tuple  # per block: independent variances
    within: tuple  # per block: loading of the block's own factor (one per row)
    common: tuple  # per block: loading of the factor shared by every block (one per row)
    observations: tuple


@dataclass(frozen=True)
class MDCoverageTask:
    seed: int
    d: int
    index: int
    theta: tuple
    designs: tuple  # per block
    diagonals: tuple  # per block: independent variances
    within: tuple  # per block: loading of the block's own factor (one per row)
    common: tuple  # per block: loading of the factor shared by every block (one per row)
    observations: tuple

    def view(self) -> MDCoverageView:
        return MDCoverageView(self.d, self.designs, self.diagonals, self.within, self.common, self.observations)


def md_coverage_task(seed: int, d: int, index: int, blocks: int = 4, rows: int = 3) -> MDCoverageTask:
    """Gaussian evidence for theta in R^d. Every design row loads 1 on coordinate 0, and every reading carries
    a factor shared by every block, so declaring blocks independent understates the variance of target e_0."""
    rng = random.Random(f"R11C:MDCOV:{seed}:{d}:{index}")
    while True:
        designs = tuple(tuple((ONE,) + tuple(F(rng.randint(-2, 2)) for _ in range(d - 1)) for _ in range(rows))
                        for _ in range(blocks))
        if rank(tuple(x for b in designs for x in b)) == d:
            break
    theta = tuple(F(rng.randint(-20, 20)) for _ in range(d))
    diagonals = tuple(tuple(F(rng.randint(1, 2)) for _ in range(rows)) for _ in range(blocks))
    within = tuple(tuple(F(1) for _ in range(rows)) for _ in range(blocks))
    common = tuple(tuple(F(1) for _ in range(rows)) for _ in range(blocks))
    h = rng.gauss(0.0, 1.0)
    obs = []
    for b in range(blocks):
        g = rng.gauss(0.0, 1.0)
        obs.append(tuple(_round(float(dot(designs[b][i], theta)) + float(diagonals[b][i]) ** 0.5 * rng.gauss(0.0, 1.0)
                                + float(within[b][i]) * g + float(common[b][i]) * h) for i in range(rows)))
    return MDCoverageTask(seed, d, index, theta, designs, diagonals, within, common, tuple(obs))


def md_coverage_answer(view: MDCoverageView, declaration: str) -> dict:
    """BunnyNet's answer for target e_0 under one covariance declaration (u large: coverage only):
    * joint: each block's own factor and the factor shared by every block, with the cross-block covariance;
    * block_diagonal: the same blocks, declared independent of each other;
    * diagonal: the independent variances alone."""
    if not isinstance(view, MDCoverageView):
        raise TypeError("the inference receives an MDCoverageView, not the task with its truth")
    if declaration not in MD_COVERAGE_DECLARATIONS:
        raise ValueError(f"unknown declaration {declaration!r}")
    nb = len(view.designs)
    bn = BunnyNet(view.d, assumptions=ASSUMPTIONS)
    bn.apply(AddPartition("obs", retain_raw=True))
    for b in range(nb):
        m = len(view.designs[b])
        own = tuple(tuple((view.diagonals[b][i] if i == j else ZERO)
                          + (view.within[b][i] * view.within[b][j] if declaration != "diagonal" else ZERO)
                          + (view.common[b][i] * view.common[b][j] if declaration != "diagonal" else ZERO)
                          for j in range(m)) for i in range(m))
        cross = ()
        if declaration == "joint":
            cross = tuple((f"k{c}", tuple(tuple(view.common[b][i] * view.common[c][j] for j in range(len(view.designs[c])))
                                          for i in range(m))) for c in range(b))
        out = bn.apply(AddEvidence("obs", EvidenceBlock(f"k{b}", "src", view.designs[b], own, view.observations[b],
                                                        cross), CLEAN))
        if out.disposition is not D.COMMITTED:
            raise RuntimeError(f"{declaration}: {out.disposition.value}: {out.obligation}")
    target = (ONE,) + tuple(ZERO for _ in range(view.d - 1))
    return dict(_answer(bn, F(10) ** 6, target), target=target)


def md_coverage_run(task: MDCoverageTask, declaration: str) -> dict:
    """Score one declaration's answer against the generator's truth."""
    rec = md_coverage_answer(task.view(), declaration)
    if rec["decision"] != "COMMIT":
        return {"declaration": declaration, "committed": False, "reason": rec["reason"]}
    covered = rec["lower"] <= task.theta[0] <= rec["upper"]
    return {"declaration": declaration, "committed": True, "covered": covered, "radius": rec["radius"],
            "variance": rec["variance"], "target": rec["target"]}


__all__ = ["ALPHA", "ANCHOR_COST", "APPROACHES", "BY_NAME", "CELLS", "CELL_NAMES", "Cell", "CorrTask", "CorrView",
           "Declaration", "GAUSSIAN_K", "GROUP_APPROACHES", "LAMBDA", "MDCoverageTask", "MDCoverageView", "MDFixture",
           "MD_DIMS", "MD_COVERAGE_DECLARATIONS", "Truth", "declared_mean_variance", "make_task", "md_checks",
           "md_coverage_answer", "md_coverage_run", "md_coverage_task", "md_fixture", "md_representation", "md_state", "predicted_miss",
           "run_approach", "run_task", "score", "true_mean_variance"]
