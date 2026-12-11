"""R11C qualification: correlated evidence and multidimensional identifiability.

Run from research/ralph with an explicit PYTHONPATH (the script never changes sys.path):

    ENV="PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src"
    # development: every cell on the development seeds (stressor adequacy before the freeze)
    env $ENV python -B qualification/r11c_correlation_matrix.py --dev --out /tmp/r11c_dev.json
    # evaluation (seeds 1900-1919)
    env $ENV python -B qualification/r11c_correlation_matrix.py --jobs 4 \\
        --out docs/receipts/r11c_correlation_matrix.json --markdown docs/receipts/r11c_correlation_matrix.md

Seed banks: development 1000-1004; evaluation 1900-1919, fixed before the evaluation ran. The cells, the
approaches and the multidimensional fixtures are in ``ralph.integration.correlation_bench``, and the
covariance algebra is in ``ralph.correlation``. All inference is BunnyNet's.

Stressor adequacy was established on the development seeds before the freeze (R11C brief, §5.2).

Preregistered hypotheses
------------------------
Mechanical. Each is checked on every instance:

CM1  Analytic exactness (C07), over n in {1, 2, 3, 4, 8, 16, 32, 64}, rho in {0, 1/8, 1/4, 1/2, 3/4,
     9/10} and s2 = 4:
     * BunnyNet's variance of the mean under Sigma(n, s2, rho) equals s2 [1 + (n - 1) rho] / n;
     * under s2 I it equals s2 / n, and the ratio of the two equals 1 + (n - 1) rho;
     * n_eff = n / [1 + (n - 1) rho] increases with n and stays below 1 / rho for rho > 0.
CM2  Bound dominance. For rho_max in {1/4, 1/2, 3/4} and the same grid, s2 (I + rho_max 1 1^T) dominates
     Sigma(n, s2, rho) (exact positive semidefiniteness of the difference) exactly when
     rho <= rho_max or rho + n (rho_max - rho) >= 0.
CM3  The singular limit is separate:
     * rho = 1 is refused as a covariance;
     * BunnyNet refuses evidence with the singular covariance s2 1 1^T (n >= 2) and its state does
       not change;
     * identical readings collapse to one reading, and differing readings refute the declaration.
CM4  Low-rank exactness. For every (n, rho) of the grid with s2 rho a rational square, the Woodbury
     information of Sigma(n, s2, rho) = D + U U^T equals the general exact solve. Otherwise the
     structure is refused, never approximated.
CM5  Every scalar commitment's estimate is exactly the plain mean of the readings it used (the group
     readings, or the acquired anchors). For naive, declared, bounded, abstain_unsupported and acquire,
     the variance BunnyNet reports equals the closed form of the approach's declaration.
CM6  Multidimensional (C10, C11). Every fixture (d = 2, 4, 8) passes every check of
     ``correlation_bench.md_checks``:
     * batch equality, low-rank exactness, and identifiability matching the exact rank criterion, with
       every witness verified directly;
     * exact revocation, refused revocation that changes nothing, and refused cross-partition
       correlation;
     * an exact revision equal to the X L route, a refused extra direction, and forward-only extension
       semantics;
     * commuting competing models;
     * shared-rank witnesses: feasible at the BLUE rank, a lower claimed rank rejected, and a feasible
       competitor.
CM7  Numerical tolerance (§5.5):
     * every float64 Woodbury result that was accepted is within FLOAT_TOLERANCE of the exact result;
     * R9C's float backend never contradicts an exact identifiability verdict, and its values agree
       within 1e-6 wherever it answers.
     Refusals (ILL_CONDITIONED_UNRESOLVED) are counted, not failed.

Empirical, on held-out seeds. Every interval is a 95% percentile seed bootstrap (2,000 resamples) of
per-seed values, and alpha = 1/10. Miscoverage is counted among commitments: the truth lies outside the
committed interval.

CE1  Stressor adequacy (C08; repairs R10F's G1). In the stressor cell, naive miscoverage has a CI95
     lower bound above alpha, and naive false claims per task are at least 0.10. The cell has n = 16,
     rho = 1/2 and u = 3, an understatement factor of 8.5 and a predicted miscoverage of 0.573.
CE2  Correctly declared covariance keeps the guarantee (C09). The honest cells are those whose
     declaration equals their truth, with no bias. Pooled over them, declared miscoverage has a CI95
     upper bound below alpha + 0.02. Pooled over the honest cells and the cells whose truth lies within
     the declared bound (rho_max >= rho_w >= rho_b, no bias), bounded miscoverage has a CI95 upper bound
     below alpha + 0.02.
CE3  Misspecification is measured, not absorbed (C16):
     * in each declared_vs_actual cell that declares less correlation than the truth (0, 1/8, 1/4
       against 1/2), declared miscoverage has a CI95 lower bound above alpha;
     * in beyond_bound, bounded miscoverage has a CI95 lower bound above alpha: conservative
       inference fails once its bound is violated.
CE4  Between-group dependence. In groups8_between1_8, declared miscoverage (between-group independence
     declared; the truth is 1/8) has a CI95 lower bound above alpha, and bounded miscoverage (rho_max 1/2
     over every pair) has a CI95 upper bound below alpha + 0.02.
CE5  Shared bias and acquisition. In bias2 and bias4:
     * every group approach with at least 20 commitments (naive, declared, bounded, family,
       abstain_unsupported) has miscoverage with a CI95 lower bound above alpha;
     * acquire's miscoverage, pooled over bias2 and bias4, has a CI95 upper bound below alpha + 0.03
       (ACQUIRE_MARGIN). The per-cell intervals are reported.
CE6  Invalid cross-block independence in d dimensions. For each d in {2, 4, 8}, block-diagonal
     miscoverage has a CI95 lower bound above alpha. Pooled over d, the joint declaration's miscoverage
     has a CI95 upper bound below alpha + 0.03.
CE7  Analytic agreement (stochastic analytic control). Pooled over every scalar commitment of naive,
     declared, bounded, abstain_unsupported and acquire in every cell, the per-seed mean of
     (miss - predicted miss) has a CI95 that contains 0. The predicted miss is the exact Gaussian
     probability given the true variance and bias.

Pre-freeze changes (development seeds only, before any evaluation seed ran)
----------------------------------------------------------------------------
1. The float64 Woodbury path of ``ralph.correlation`` first used numpy. RALPH's boundary test admits
   numpy only in R9C's numerical backend, so the path was rewritten in plain binary64 Python arithmetic,
   with a first-order running-error estimate (Cholesky solve, cond_1). On the development fixtures it
   accepted 557 results and refused 30, none beyond FLOAT_TOLERANCE. A development stress test (2,000
   random structures, seed 1000) accepted 1,452 and refused 548. None of the accepted results was beyond
   tolerance: the worst error was 6.2e-12, and no error exceeded 0.5% of its estimate.
2. CE5's acquisition arm was first written per cell with margin 0.02. Acquire answers from independent,
   unbiased Gaussian anchors, and it stops at the first anchor count whose variance is admitted, a rule
   that does not look at the readings. Its miscoverage is therefore at most 2(1 - Phi(1.645)) = 0.09997 by
   construction (the committed radius rounds 1.645 standard deviations up), so the arm is a
   non-inferiority test at the nominal rate. With 40 tasks per seed and 20 seeds (800 commitments per
   cell), the CI95 half-width is about 0.021. A per-cell upper bound below alpha + 0.02 would then hold
   with probability about 0.47 per cell even at exact calibration (about 0.22 for both cells).
   The development run (seeds 1000-1004) showed exactly this: acquire's point estimates were 0.090 and
   0.105, with CI95 upper bounds of 0.135 and 0.130. Pooling the two cells (1,600 commitments) with margin
   0.03 gives a CI95 half-width of about 0.015 and a pass probability of about 0.98 at exact calibration.
   No other hypothesis, cell, threshold or seed changed. The same development run failed CE6's pooled joint
   arm (0.120, CI95 upper 0.149 on 375 tasks). A further 1,500 development tasks of the joint declaration
   gave 0.095 (z = -0.69), so the arm is calibrated. With 1,500 held-out tasks its pass probability at
   exact calibration is about 0.97, and CE6 is unchanged. A development run at the held-out commitment
   counts (seeds 1000-1004, 160 tasks in bias2 and bias4, 100 coverage tasks per d) passed both arms:
   acquire pooled 0.105 [0.090, 0.120], joint pooled 0.103 [0.085, 0.127]. At that size a per-cell test
   would still have failed in bias4 (upper bound 0.129).

Reported, not hypotheses:
* every cell and approach;
* the family approach, which uses R10C's Chebyshev hull, so its multiplier is sqrt(10), not 1.645;
* abstain_unsupported's answer rate;
* the acquisition cost and the utility (correct - 3 x false - cost per task);
* the float refusals;
* the rank-one lower-bound outcomes.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction

DEV_SEEDS = (1000, 1001, 1002, 1003, 1004)
EVAL_SEEDS = tuple(range(1900, 1920))
TASKS = 40  # per scalar cell and seed
MD_FIXTURES = 6  # per d and seed
MD_COVERAGE = 25  # per d and seed
ALPHA = 0.1
MARGIN = 0.02
MD_MARGIN = 0.03
ACQUIRE_MARGIN = 0.03  # CE5's acquisition arm, pooled over bias2 and bias4 (pre-freeze change)
CE5_MIN_COMMITS = 20
N_GRID = (1, 2, 3, 4, 8, 16, 32, 64)
RHO_GRID = (Fraction(0), Fraction(1, 8), Fraction(1, 4), Fraction(1, 2), Fraction(3, 4), Fraction(9, 10))
RHO_MAX_GRID = (Fraction(1, 4), Fraction(1, 2), Fraction(3, 4))

PREREGISTRATION = {
    "CM1": "analytic grid: BunnyNet variance of the mean = s2[1+(n-1)rho]/n; naive s2/n; ratio 1+(n-1)rho; n_eff "
           "increasing in n and < 1/rho",
    "CM2": "bound s2(I + rho_max 11^T) dominates Sigma(rho) exactly when rho <= rho_max or rho + n(rho_max - rho) >= 0",
    "CM3": "singular limit: rho = 1 refused; BunnyNet refuses s2 11^T and keeps its state; collapse_singular semantics",
    "CM4": "Woodbury information of Sigma(n, s2, rho) = general exact solve where s2 rho is a rational square; "
           "otherwise refused",
    "CM5": "every scalar commitment: estimate = plain mean of the readings used; reported variance = the "
           "declaration's closed form",
    "CM6": "every multidimensional fixture passes every md_checks obligation",
    "CM7": "accepted float64 Woodbury results within FLOAT_TOLERANCE; R9C float backend never contradicts an exact "
           "verdict and agrees within 1e-6",
    "CE1": "stressor: naive miscoverage CI95 lower > alpha and naive false claims per task >= 0.10",
    "CE2": "honest cells: declared miscoverage CI95 upper < alpha + 0.02; cells within the bound: bounded "
           "miscoverage CI95 upper < alpha + 0.02",
    "CE3": "declared_vs_actual with declared < truth: declared miscoverage CI95 lower > alpha; beyond_bound: bounded "
           "miscoverage CI95 lower > alpha",
    "CE4": "groups8_between1_8: declared miscoverage CI95 lower > alpha; bounded CI95 upper < alpha + 0.02",
    "CE5": "bias2, bias4: group approaches with >= 20 commitments miscoverage CI95 lower > alpha; acquire pooled "
           "over bias2 and bias4 CI95 upper < alpha + 0.03",
    "CE6": "each d: block-diagonal miscoverage CI95 lower > alpha; joint pooled over d CI95 upper < alpha + 0.03",
    "CE7": "pooled scalar commitments: per-seed mean (miss - predicted miss) CI95 contains 0",
}


def _bootstrap(values):
    from ralph.integration.fair_bench import bootstrap_mean_ci
    return bootstrap_mean_ci(values)


# --------------------------------------------------------------------------- analytic (seed-free)

def analytic() -> dict:
    """CM1-CM4 on the exact grid."""
    from ralph.bunnynet import AddEvidence, AddPartition, AdmissionQuery, BunnyNet, CoverageSpec, EvidenceBlock
    from ralph.bunnynet.contracts import Disposition as D
    from ralph.bunnynet.exact import SpecificationError
    from ralph.bunnynet.sufficient_state import contribution
    from ralph.correlation import (bound, collapse_singular, dominates, effective_count, effective_limit,
                                   equicorrelated, equicorrelated_lowrank, mean_variance, understatement)
    from ralph.integration.correlation_bench import ASSUMPTIONS, CLEAN, S2
    q = AdmissionQuery("identity", (1,), Fraction(10) ** 9, CoverageSpec("GAUSSIAN", Fraction(1, 10),
                                                                          gaussian_k=Fraction(1645, 1000)))

    def bn_variance(cov, n):
        bn = BunnyNet(1, assumptions=ASSUMPTIONS)
        bn.apply(AddPartition("p"))
        out = bn.apply(AddEvidence("p", EvidenceBlock("b", "s", tuple((1,) for _ in range(n)), cov,
                                                      tuple(Fraction(i) for i in range(n))), CLEAN))
        if out.disposition is not D.COMMITTED:
            return None
        return bn.assess(q).variance

    cm1, cm2, cm4, rows = [], [], [], []
    for rho in RHO_GRID:
        prev = None
        for n in N_GRID:
            v = bn_variance(equicorrelated(n, S2, rho), n)
            v0 = bn_variance(equicorrelated(n, S2, 0), n)
            f = understatement(n, rho)
            ne = effective_count(n, rho)
            ok = v == mean_variance(n, S2, rho) == S2 * (1 + (n - 1) * rho) / n and v0 == S2 / n and v / v0 == f
            ok = ok and ne == Fraction(n) / f and (prev is None or ne > prev or rho == 1) and \
                (rho == 0 or ne < effective_limit(rho))
            if not ok:
                cm1.append({"n": n, "rho": str(rho)})
            prev = ne
            from statistics import NormalDist
            k = 1.645
            rows.append({"n": n, "rho": str(rho), "variance_of_mean": str(v), "naive_variance": str(v0),
                         "understatement": str(f), "n_eff": str(ne), "n_eff_limit": str(effective_limit(rho)),
                         "predicted_naive_miscoverage": round(2 * (1 - NormalDist().cdf(k / float(f) ** 0.5)), 4)})
            for rm in RHO_MAX_GRID:
                dom = dominates(bound(n, S2, rm), equicorrelated(n, S2, rho))
                expected = rho <= rm or rho + n * (rm - rho) >= 0
                if dom != expected:
                    cm2.append({"n": n, "rho": str(rho), "rho_max": str(rm), "dominates": dom})
            try:
                lr = equicorrelated_lowrank(n, S2, rho)
            except SpecificationError:
                square = (S2 * rho).numerator ** 0.5 % 1 == 0 and (S2 * rho).denominator ** 0.5 % 1 == 0
                if square:
                    cm4.append({"n": n, "rho": str(rho), "refused_a_square": True})
                continue
            X = tuple((Fraction(1),) for _ in range(n))
            z = tuple(Fraction(i * i, 7) for i in range(n))
            a, b = lr.information(X, z), contribution(X, equicorrelated(n, S2, rho), z)
            if (a.W, a.c, a.q) != (b.W, b.c, b.q):
                cm4.append({"n": n, "rho": str(rho)})
    cm3 = []
    try:
        equicorrelated(3, S2, 1)
        cm3.append("rho = 1 accepted")
    except SpecificationError:
        pass
    bn = BunnyNet(1, assumptions=ASSUMPTIONS)
    bn.apply(AddPartition("p"))
    before = bn.state.digest()
    sing = tuple(tuple(S2 for _ in range(3)) for _ in range(3))
    try:  # the evidence contract refuses it before BunnyNet can receive it
        block = EvidenceBlock("b", "s", ((1,), (1,), (1,)), sing, (1, 1, 1))
        out = bn.apply(AddEvidence("p", block, CLEAN))
        singular = out.disposition.value
        if out.disposition is D.COMMITTED:
            cm3.append(f"singular covariance: {singular}")
    except SpecificationError as e:
        singular = f"SpecificationError at the evidence contract: {e}"
    if bn.state.digest() != before:
        cm3.append("state changed")
    if collapse_singular([2, 2, 2]) != ("ONE_READING", 2) or collapse_singular([2, 3])[0] != "REFUTED":
        cm3.append("collapse_singular")
    return {"cm1_failures": cm1, "cm2_failures": cm2, "cm3_failures": cm3, "cm4_failures": cm4,
            "singular_disposition": singular, "grid": rows}


# --------------------------------------------------------------------------- workers

def scalar_worker(job) -> dict:
    seed, cell, tasks = job
    from ralph.integration.correlation_bench import make_task, run_task
    out = []
    t0 = time.perf_counter()
    for i in range(tasks):
        res = run_task(make_task(seed, cell, i))
        out.append({a: {k: (str(v) if isinstance(v, Fraction) else v) for k, v in r.items()} for a, r in res.items()})
    return {"seed": seed, "cell": cell, "records": out, "seconds": round(time.perf_counter() - t0, 2)}


def md_worker(job) -> dict:
    seed, d, fixtures, coverage = job
    from ralph.integration.correlation_bench import (MD_COVERAGE_DECLARATIONS, md_checks, md_coverage_run,
                                                     md_coverage_task, md_fixture)
    checks, cov = [], []
    for i in range(fixtures):
        r = md_checks(md_fixture(seed, d, i))
        checks.append(r)
    for i in range(coverage):
        task = md_coverage_task(seed, d, i)
        cov.append({dec: {k: (str(v) if isinstance(v, Fraction) else v) for k, v in md_coverage_run(task, dec).items()
                          if k != "target"} for dec in MD_COVERAGE_DECLARATIONS})
    return {"seed": seed, "d": d, "checks": checks, "coverage": cov}


# --------------------------------------------------------------------------- aggregation

def _rate(records, approach, key):
    xs = [r[approach] for r in records if r[approach]["committed"]]
    return (sum(bool(x[key]) for x in xs) / len(xs)) if xs else None


def cell_table(results: list) -> dict:
    """Per cell and approach: pooled counts and rates."""
    from ralph.integration.correlation_bench import APPROACHES
    by_cell: dict = {}
    for res in results:
        by_cell.setdefault(res["cell"], []).extend(res["records"])
    out = {}
    for cell, recs in by_cell.items():
        out[cell] = {}
        for a in APPROACHES:
            rows = [r[a] for r in recs]
            com = [x for x in rows if x["committed"]]
            miss = sum(1 for x in com if not x["covered"])
            und = [x["understatement"] for x in com if x.get("understatement") is not None]
            pred = [x["predicted_miss"] for x in com if x.get("predicted_miss") is not None]
            out[cell][a] = {
                "tasks": len(rows), "commits": len(com), "misses": miss,
                "miscoverage": round(miss / len(com), 4) if com else None,
                "predicted_miscoverage": round(sum(pred) / len(pred), 4) if pred else None,
                "false_per_task": round(miss / len(rows), 4), "correct_per_task": round((len(com) - miss) / len(rows), 4),
                "utility_per_task": round(sum(x["utility"] for x in rows) / len(rows), 4),
                "cost_per_task": round(sum(float(Fraction(x["cost"])) for x in rows) / len(rows), 4),
                "understatement": round(sum(und) / len(und), 4) if und else None,
                "declaration_holds": sum(1 for x in com if x.get("declaration_holds")) if com else 0,
                "reasons": _count(x["reason"] for x in rows if not x["committed"])}
    return out


def _count(xs) -> dict:
    out: dict = {}
    for x in xs:
        out[x] = out.get(x, 0) + 1
    return dict(sorted(out.items()))


def _per_seed_miscoverage(results, cells, approach) -> list:
    """One value per seed: misses / commitments pooled over ``cells`` (seeds without commitments skipped)."""
    by_seed: dict = {}
    for res in results:
        if res["cell"] not in cells:
            continue
        m, c = by_seed.get(res["seed"], (0, 0))
        for r in res["records"]:
            x = r[approach]
            if x["committed"]:
                c += 1
                m += not x["covered"]
        by_seed[res["seed"]] = (m, c)
    return [m / c for s, (m, c) in sorted(by_seed.items()) if c]


def _commits(results, cells, approach) -> int:
    return sum(1 for res in results if res["cell"] in cells for r in res["records"] if r[approach]["committed"])


def hypotheses(analytic_rep: dict, scalar: list, md: list) -> dict:
    from ralph.integration.correlation_bench import BY_NAME, GROUP_APPROACHES
    from ralph.correlation import FLOAT_TOLERANCE
    H = {}
    H["CM1"] = {"pass": not analytic_rep["cm1_failures"], "failures": analytic_rep["cm1_failures"][:20],
                "grid_points": len(N_GRID) * len(RHO_GRID)}
    H["CM2"] = {"pass": not analytic_rep["cm2_failures"], "failures": analytic_rep["cm2_failures"][:20]}
    H["CM3"] = {"pass": not analytic_rep["cm3_failures"], "failures": analytic_rep["cm3_failures"],
                "singular_disposition": analytic_rep["singular_disposition"]}
    H["CM4"] = {"pass": not analytic_rep["cm4_failures"], "failures": analytic_rep["cm4_failures"][:20]}
    bad5, n5 = [], 0
    for res in scalar:
        for i, r in enumerate(res["records"]):
            for a, x in r.items():
                if not x["committed"]:
                    continue
                n5 += 1
                if not x.get("estimator_is_mean") or x.get("variance_matches_declaration") is False:
                    bad5.append((res["seed"], res["cell"], i, a))
                if a != "family" and x.get("variance_matches_declaration") is None:
                    bad5.append((res["seed"], res["cell"], i, a, "no declared variance"))
    H["CM5"] = {"pass": not bad5 and n5 > 0, "failures": bad5[:20], "commitments": n5}
    keys = ("batch", "lowrank", "identifiable", "witnesses", "revocation_refused", "revocation_exact",
            "cross_partition_refused", "revision_exact", "revision_matches_xl", "revision_witnesses",
            "competing_models_commute", "extra_direction_refused", "new_direction_nonidentifiable",
            "old_targets_unchanged", "wide_revision_after_extension", "new_direction_identifiable_after_evidence")
    bad6, n6, rank_one, unresolved_fb, refused_fl, accepted_fl, bad7 = [], 0, {}, 0, 0, 0, []
    for res in md:
        for i, c in enumerate(res["checks"]):
            n6 += 1
            failed = [k for k in keys if c.get(k) is not True]
            rep = c.get("representation")
            if rep is None or not (rep["feasible_at_rank"] and rep["below_rank_rejected"] and rep["competitor_feasible"]):
                failed.append("representation")
            if rep:
                rank_one[str(rep["rank_one"])] = rank_one.get(str(rep["rank_one"]), 0) + 1
            if failed:
                bad6.append((res["seed"], res["d"], i, failed))
            fb = c["float_backend"]
            unresolved_fb += fb["unresolved"]
            refused_fl += c["float_refused"]
            accepted_fl += c["float_accepted"]
            if c["float_beyond_tolerance"] or fb["contradicted"] or fb["value_beyond_1e-6"]:
                bad7.append((res["seed"], res["d"], i, c["float_beyond_tolerance"], fb))
    H["CM6"] = {"pass": not bad6 and n6 > 0, "failures": bad6[:20], "fixtures": n6, "rank_one_lower_bound": rank_one}
    H["CM7"] = {"pass": not bad7 and n6 > 0, "failures": bad7[:20], "float_woodbury_accepted": accepted_fl,
                "float_woodbury_refused": refused_fl, "float_tolerance": FLOAT_TOLERANCE,
                "float_backend_unresolved": unresolved_fb}
    a = ALPHA
    ci = _bootstrap(_per_seed_miscoverage(scalar, {"stressor"}, "naive"))
    fpt = [sum(not x["naive"]["covered"] for x in res["records"] if x["naive"]["committed"]) / len(res["records"])
           for res in scalar if res["cell"] == "stressor"]
    fpt_mean = sum(fpt) / len(fpt) if fpt else None
    H["CE1"] = {"pass": ci[1] is not None and ci[1] > a and fpt_mean is not None and fpt_mean >= 0.10,
                "naive_miscoverage": ci, "naive_false_per_task": None if fpt_mean is None else round(fpt_mean, 4),
                "understatement": 8.5, "predicted": 0.573}
    honest = {c.name for c in BY_NAME.values()
              if c.declaration.rho_within == c.truth.rho_within and c.declaration.rho_between == c.truth.rho_between
              and c.truth.bias == 0}
    within = honest | {c.name for c in BY_NAME.values() if c.truth.bias == 0 and
                       c.declaration.rho_max >= c.truth.rho_within >= c.truth.rho_between}
    d_ci = _bootstrap(_per_seed_miscoverage(scalar, honest, "declared"))
    b_ci = _bootstrap(_per_seed_miscoverage(scalar, within, "bounded"))
    H["CE2"] = {"pass": d_ci[2] is not None and d_ci[2] < a + MARGIN and b_ci[2] is not None and b_ci[2] < a + MARGIN,
                "declared_honest": d_ci, "bounded_within_bound": b_ci, "honest_cells": sorted(honest),
                "within_bound_cells": sorted(within)}
    ce3 = {}
    for name in ("declared_0_1_true_1_2", "declared_1_8_true_1_2", "declared_1_4_true_1_2"):
        ce3[name] = _bootstrap(_per_seed_miscoverage(scalar, {name}, "declared"))
    ce3["beyond_bound|bounded"] = _bootstrap(_per_seed_miscoverage(scalar, {"beyond_bound"}, "bounded"))
    H["CE3"] = {"pass": all(v[1] is not None and v[1] > a for v in ce3.values()), "miscoverage": ce3}
    d4 = _bootstrap(_per_seed_miscoverage(scalar, {"groups8_between1_8"}, "declared"))
    b4 = _bootstrap(_per_seed_miscoverage(scalar, {"groups8_between1_8"}, "bounded"))
    H["CE4"] = {"pass": d4[1] is not None and d4[1] > a and b4[2] is not None and b4[2] < a + MARGIN,
                "declared": d4, "bounded": b4}
    ce5, ok5 = {}, True
    for cell in ("bias2", "bias4"):
        for ap in GROUP_APPROACHES:
            n = _commits(scalar, {cell}, ap)
            if n < CE5_MIN_COMMITS:
                ce5[f"{cell}|{ap}"] = {"commits": n, "tested": False}
                continue
            v = _bootstrap(_per_seed_miscoverage(scalar, {cell}, ap))
            ce5[f"{cell}|{ap}"] = {"commits": n, "ci": v}
            ok5 = ok5 and v[1] is not None and v[1] > a
        v = _bootstrap(_per_seed_miscoverage(scalar, {cell}, "acquire"))
        ce5[f"{cell}|acquire"] = {"commits": _commits(scalar, {cell}, "acquire"), "ci": v, "tested": False}
    v = _bootstrap(_per_seed_miscoverage(scalar, {"bias2", "bias4"}, "acquire"))
    ce5["bias2+bias4|acquire"] = {"commits": _commits(scalar, {"bias2", "bias4"}, "acquire"), "ci": v}
    ok5 = ok5 and v[2] is not None and v[2] < a + ACQUIRE_MARGIN
    H["CE5"] = {"pass": ok5, "miscoverage": ce5}
    ce6, ok6 = {}, True
    joint = {}
    for res in md:
        for t in res["coverage"]:
            for dec, r in t.items():
                key = (res["d"], dec)
                joint.setdefault(key, {}).setdefault(res["seed"], []).append(0 if r["covered"] else 1)
    for d in sorted({k[0] for k in joint}):
        v = _bootstrap([sum(x) / len(x) for _, x in sorted(joint[(d, "block_diagonal")].items())])
        ce6[f"d{d}|block_diagonal"] = v
        ce6[f"d{d}|diagonal"] = _bootstrap([sum(x) / len(x) for _, x in sorted(joint[(d, "diagonal")].items())])
        ce6[f"d{d}|joint"] = _bootstrap([sum(x) / len(x) for _, x in sorted(joint[(d, "joint")].items())])
        ok6 = ok6 and v[1] is not None and v[1] > a
    seeds = sorted({s for (d, dec), per in joint.items() if dec == "joint" for s in per})
    pooled = []
    for s in seeds:
        xs = [m for (d, dec), per in joint.items() if dec == "joint" for m in per.get(s, [])]
        pooled.append(sum(xs) / len(xs))
    jp = _bootstrap(pooled)
    ce6["joint_pooled"] = jp
    H["CE6"] = {"pass": ok6 and jp[2] is not None and jp[2] < a + MD_MARGIN, "miscoverage": ce6}
    diffs: dict = {}
    for res in scalar:
        for r in res["records"]:
            for ap in ("naive", "declared", "bounded", "abstain_unsupported", "acquire"):
                x = r[ap]
                if x["committed"] and x.get("predicted_miss") is not None:
                    diffs.setdefault(res["seed"], []).append((0 if x["covered"] else 1) - x["predicted_miss"])
    vals = [sum(v) / len(v) for _, v in sorted(diffs.items())]
    c7 = _bootstrap(vals)
    H["CE7"] = {"pass": c7[1] is not None and c7[1] <= 0 <= c7[2], "miss_minus_predicted": c7,
                "commitments": sum(len(v) for v in diffs.values())}
    return H


def md_table(md: list) -> dict:
    out: dict = {}
    for res in md:
        d = res["d"]
        t = out.setdefault(str(d), {"fixtures": 0, "near_singular": 0, "targets_identifiable": 0,
                                    "targets_unidentifiable": 0, "float_woodbury_accepted": 0,
                                    "float_woodbury_refused": 0, "float_backend": {}, "blue_rank": {},
                                    "score_rank": {}, "coverage": {}})
        for c in res["checks"]:
            t["fixtures"] += 1
            t["near_singular"] += c["near_singular"]
            t["targets_identifiable"] += c["targets_identifiable"]
            t["targets_unidentifiable"] += c["targets_unidentifiable"]
            t["float_woodbury_accepted"] += c["float_accepted"]
            t["float_woodbury_refused"] += c["float_refused"]
            for k, v in c["float_backend"].items():
                t["float_backend"][k] = t["float_backend"].get(k, 0) + v
            rep = c.get("representation")
            if rep:
                t["blue_rank"][str(rep["blue_rank"])] = t["blue_rank"].get(str(rep["blue_rank"]), 0) + 1
                t["score_rank"][str(rep["score_rank"])] = t["score_rank"].get(str(rep["score_rank"]), 0) + 1
        for task in res["coverage"]:
            for dec, r in task.items():
                cv = t["coverage"].setdefault(dec, {"tasks": 0, "misses": 0, "radius_sum": 0.0})
                cv["tasks"] += 1
                cv["misses"] += 0 if r["covered"] else 1
                cv["radius_sum"] += float(Fraction(r["radius"]))
    for t in out.values():
        for dec, cv in t["coverage"].items():
            cv["miscoverage"] = round(cv["misses"] / cv["tasks"], 4)
            cv["mean_radius"] = round(cv.pop("radius_sum") / cv["tasks"], 4)
    return out


def environment() -> dict:
    env = {"python": sys.version.split()[0], "platform": platform.platform(), "machine": platform.machine(),
           "cpus": os.cpu_count()}
    try:
        env["git_head"] = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                                         check=True).stdout.strip()
    except Exception:
        env["git_head"] = None
    return env


def driver(args) -> dict:
    from ralph.integration.correlation_bench import CELL_NAMES, MD_DIMS
    seeds = args.seeds or (list(DEV_SEEDS) if args.dev else list(EVAL_SEEDS))
    cells = args.cells or list(CELL_NAMES)
    t0 = time.perf_counter()
    an = analytic()
    scalar_jobs = [(s, c, args.tasks) for c in cells for s in seeds]
    md_jobs = [(s, d, args.md_fixtures, args.md_coverage) for d in MD_DIMS for s in seeds]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        md = list(pool.map(md_worker, md_jobs))
        scalar = list(pool.map(scalar_worker, scalar_jobs))
    wall = time.perf_counter() - t0
    return {"phase": "R11C", "script": "research/ralph/qualification/r11c_correlation_matrix.py",
            "mode": "development" if args.dev else "evaluation", "seeds": seeds, "dev_seeds": list(DEV_SEEDS),
            "eval_seeds": list(EVAL_SEEDS), "cells": cells, "tasks_per_cell_and_seed": args.tasks,
            "md_fixtures_per_d_and_seed": args.md_fixtures, "md_coverage_per_d_and_seed": args.md_coverage,
            "preregistration": PREREGISTRATION, "hypotheses": hypotheses(an, scalar, md),
            "analytic_grid": an["grid"], "cells_table": cell_table(scalar), "md_table": md_table(md),
            "timing": {"wall_seconds": round(wall, 1),
                       "scalar_seconds_by_cell": _seconds(scalar)}, "environment": environment()}


def _seconds(scalar) -> dict:
    out: dict = {}
    for res in scalar:
        out[res["cell"]] = round(out.get(res["cell"], 0) + res["seconds"], 1)
    return out


def markdown(rep: dict) -> str:
    from ralph.integration.correlation_bench import APPROACHES, BY_NAME
    lines = [f"# R11C correlation matrix ({rep['mode']})", "",
             f"Seeds {rep['seeds'][0]}-{rep['seeds'][-1]} ({len(rep['seeds'])}); {rep['tasks_per_cell_and_seed']} tasks "
             f"per scalar cell and seed; {rep['md_fixtures_per_d_and_seed']} multidimensional fixtures and "
             f"{rep['md_coverage_per_d_and_seed']} coverage tasks per d and seed; alpha 1/10 (Gaussian k 1.645; the "
             "family approach is R10C's Chebyshev hull). Generated by "
             "`research/ralph/qualification/r11c_correlation_matrix.py`.", "",
             "## Hypotheses", "", "| id | preregistered | result |", "|---|---|---|"]
    for k, v in rep["preregistration"].items():
        h = rep["hypotheses"].get(k)
        lines.append(f"| {k} | {v} | {'not run' if h is None else ('PASS' if h['pass'] else 'FAIL')} |")
    lines.append("")
    for k, h in rep["hypotheses"].items():
        detail = {x: y for x, y in h.items() if x not in ("pass",)}
        lines.append(f"* {k}: {json.dumps(detail, default=str)[:1200]}")
    lines += ["", "## Scalar cells", "",
              "Per approach: commits / tasks; miscoverage among commitments (predicted from the exact true variance "
              "and bias); false claims per task; correct per task; utility (correct - 3 x false - cost) per task; mean "
              "understatement factor (true / reported variance).", ""]
    for cell, t in rep["cells_table"].items():
        c = BY_NAME[cell]
        dec, tr = c.declaration, c.truth
        lines += [f"### {cell} ({c.sweep})", "",
                  f"Declared: {dec.groups} x {dec.per_group} readings, rho_w {dec.rho_within}, rho_b {dec.rho_between}, "
                  f"rho_max {dec.rho_max}, supported {dec.supported}, anchors {dec.anchors}, u {dec.u}. Truth: rho_w "
                  f"{tr.rho_within}, rho_b {tr.rho_between}, |bias| {tr.bias}. {c.note}", "",
                  "| approach | commits | miscoverage (predicted) | false/task | correct/task | utility | cost/task | "
                  "understatement |", "|---|---|---|---|---|---|---|---|"]
        for a in APPROACHES:
            x = t[a]
            lines.append(f"| {a} | {x['commits']}/{x['tasks']} | {x['miscoverage']} ({x['predicted_miscoverage']}) | "
                         f"{x['false_per_task']} | {x['correct_per_task']} | {x['utility_per_task']} | "
                         f"{x['cost_per_task']} | {x['understatement']} |")
        lines.append("")
    lines += ["## Multidimensional fixtures and coverage", "", "```", json.dumps(rep["md_table"], indent=1), "```", "",
              "## Analytic grid", "", "| n | rho | Var(mean) | naive | understatement | n_eff | limit | predicted naive "
              "miscoverage |", "|---|---|---|---|---|---|---|---|"]
    for r in rep["analytic_grid"]:
        lines.append(f"| {r['n']} | {r['rho']} | {r['variance_of_mean']} | {r['naive_variance']} | {r['understatement']} "
                     f"| {r['n_eff']} | {r['n_eff_limit']} | {r['predicted_naive_miscoverage']} |")
    lines += ["", f"Timing: {rep['timing']}. Environment: {rep['environment']}.", ""]
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dev", action="store_true", help="every cell on the development seeds")
    ap.add_argument("--seeds", type=int, nargs="+")
    ap.add_argument("--cells", nargs="+")
    ap.add_argument("--tasks", type=int, default=TASKS)
    ap.add_argument("--md-fixtures", type=int, default=MD_FIXTURES)
    ap.add_argument("--md-coverage", type=int, default=MD_COVERAGE)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out")
    ap.add_argument("--markdown")
    args = ap.parse_args(argv)
    if not args.dev and args.seeds and set(args.seeds) & set(DEV_SEEDS):
        raise SystemExit("evaluation mode does not take development seeds")
    rep = driver(args)
    text = json.dumps(rep, indent=1, sort_keys=False, default=str)
    if args.out:
        with open(args.out, "w") as fh:
            fh.write(text)
    if args.markdown:
        with open(args.markdown, "w") as fh:
            fh.write(markdown(rep))
    for k, v in rep["hypotheses"].items():
        print(k, "PASS" if v["pass"] else "FAIL")
    failed = [k for k, v in rep["hypotheses"].items() if k.startswith("CM") and not v["pass"]]
    if failed:
        print("mechanical hypotheses failed: " + ", ".join(failed), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
