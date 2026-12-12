"""R11E qualification: reference-backed evidence (independent computational references, injected faults).

Run from research/ralph with an explicit PYTHONPATH (the script never changes sys.path):

    ENV="PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src"
    # development: every cell on the development seeds
    env $ENV python -B qualification/r11e_reference_matrix.py --dev --out /tmp/r11e_dev.json
    # evaluation (seeds 2100-2119)
    env $ENV python -B qualification/r11e_reference_matrix.py --jobs 4 \\
        --out docs/receipts/r11e_reference_matrix.json --markdown docs/receipts/r11e_reference_matrix.md

Seed banks: development 1000-1004; evaluation 2100-2119, fixed before the evaluation ran. The quantities,
procedures, faults, references and approaches are in ``ralph.integration.reference_bench``; the reference
protocol (records, refusals, labels, ingestion contract) is in ``ralph.reference``. All admission is BunnyNet's.

What this qualification is
--------------------------
Computational reference-backed qualification. The quantities are integrals with references determined by
procedures that share no code with the procedures under test: exact antiderivatives cross-checked by Boole's
rule (POLY), and certified Taylor enclosures cross-checked by the classical limit bounds (EXP). The evidence
comes from genuine Monte Carlo procedures over CPython's Mersenne Twister and the platform's ``math.exp``. The
faulty procedures are genuine procedures with injected faults, so results about them are semi-real evidence
qualification. It is not natural-world observational validation: the repository holds no independently
sourced measured quantity, and the real-evidence obligation is HOLD (``ralph.reference.REAL_EVIDENCE_STATUS``;
the ingestion contract and the dataset specification are in docs/R11E_REFERENCE_CONTRACT.md).

Labels: a commitment is CORRECT if the reference enclosure lies inside the committed interval, INCORRECT if
they are disjoint, UNRESOLVED_BY_REFERENCE otherwise. A miss is an INCORRECT commitment, counted per task
(abstentions are not misses). Utility: +1 correct, -3 incorrect, 0 abstention or unresolved.

Development record (seeds 1000-1004, before the freeze)
-------------------------------------------------------
Exploration with 40 tasks per cell and seed showed two faults that naive Chebyshev did not notice (miss
0.005): a 7/8-scaled generator and an 8-point Riemann sum, both next to 16- and 32-draw honest procedures. The
fault cells were changed to honest procedures with 64 and 256 draws, the scaled generator to 256 draws and the
Riemann sum to 4 points declared as a 256-draw MC (naive miss 0.275 and 0.80 on dev). The stale fault now
always refers to a different quantity, and the libm check uses a rigorous upper bound on the relative error.
A development run of this script (40 tasks per cell and seed) passed RE1-RE5, RE7 and RE8 and failed RE6(b):
robust missed 0.225 in fault_mirrored with a seed-bootstrap CI95 of [0.115, 0.335] over five seeds. Robust's
half-width there is 1.195 true standard deviations of the mirrored procedure's error in every task, so its
expected miss is about 0.23; the per-seed spread on the development seeds (3 to 15 misses in 40) was checked
against the random streams: 20,000 streams per seed and the first 400-task block of 100 fresh seeds behave as
independent draws, so the spread was sampling variation. Tasks per cell and seed were raised from 40 to 100
for power (the run is cheap); no cell, approach or threshold was changed after that run.

Preregistered hypotheses
------------------------
Mechanical, on every task:

RE1  Protocol (C19, C25). The FINE reference record of every task is admissible (``check_record`` finds no
     problem) against the identities of every procedure under test; the COARSE record is admissible; the
     APPROXIMATE record is refused with exactly APPROXIMATE_REFERENCE_IS_NOT_A_LABEL. Planted records are
     refused: the decision procedure as its own reference (REFERENCE_IS_UNDER_TEST), BunnyNet's admission as
     the cross-check (CROSS_CHECK_IS_UNDER_TEST), and the record checked against a superseded definition of the
     quantity (STALE_OR_FOREIGN_QUANTITY).
RE2  Reference agreement and resolution. Every cross-check agrees with its reference: Boole's rule equals the
     antiderivative exactly (POLY), the limit bounds intersect the certified enclosure (EXP); and the FINE
     reference resolves every commitment (no UNRESOLVED_BY_REFERENCE label).
RE3  The libm declaration: every binary64 exp evaluation in the EXP cells is within LIBM_RELATIVE = 2^-48 of
     exp at the exact argument, by a rigorous enclosure (zero violations).

Empirical, on the held-out seeds. Every interval is a 95% percentile seed bootstrap (2,000 resamples) of
per-seed values; alpha = 1/10, delta = 1/20.

RE4  Valid declarations hold. In calibrated_poly, calibrated_exp and gaussian_skewed: naive miss CI95 upper
     < alpha; robust and checked miss CI95 upper < alpha + delta; checked commits on at least 99% of tasks.
RE5  Stressor adequacy. In fault_scaled, fault_quadrature, fault_stale, fault_mirrored and plugin_small,
     naive miss CI95 lower > alpha.
RE6  Protection and its scope. (a) robust miss CI95 upper < alpha + delta in fault_scaled, fault_quadrature
     and fault_stale (one violating procedure, inside robust's at-most-one scope); (b) robust miss CI95 lower
     > alpha + delta in fault_mirrored (seven violating copies, outside that scope); (c) checked miss CI95
     upper < alpha + delta in every fault cell and in plugin_small.
RE7  Reference uncertainty. In reference_coarse: (a) no commitment gets resolved COARSE and FINE labels that
     differ; (b) the APPROXIMATE partial sum used as if exact labels at least one commitment differently from
     the FINE reference.
RE8  Utility. In each fault cell, checked's paired utility minus that of the stronger of naive and gaussian
     (chosen per cell after the fact) has CI95 lower > 0.

Reported without a decision rule: the Gaussian approach in every cell (GAUSSIAN_NOISE is a declaration these
procedures cannot support), widths and width ratios, commit and abstention reasons, the evidence checks'
drops, the COARSE-unresolved counts, utilities in every cell, the reference records and timing.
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
from dataclasses import replace

DEV_SEEDS = (1000, 1001, 1002, 1003, 1004)
EVAL_SEEDS = tuple(range(2100, 2120))
TASKS = 100  # per cell and seed
ALPHA = 0.1
DELTA = 0.05
COMMIT_FLOOR = 0.99
CALIBRATED = ("calibrated_poly", "calibrated_exp", "gaussian_skewed")
FAULTS = ("fault_scaled", "fault_quadrature", "fault_stale", "fault_mirrored")
SINGLE_VIOLATOR = ("fault_scaled", "fault_quadrature", "fault_stale")
BASELINES = ("naive", "gaussian")

PREREGISTRATION = {
    "RE1": "every FINE and COARSE record admissible against the procedures under test; APPROXIMATE refused with "
           "exactly APPROXIMATE_REFERENCE_IS_NOT_A_LABEL; planted records refused: decision procedure as reference "
           "(REFERENCE_IS_UNDER_TEST), BunnyNet admission as cross-check (CROSS_CHECK_IS_UNDER_TEST), superseded "
           "quantity (STALE_OR_FOREIGN_QUANTITY)",
    "RE2": "cross-checks agree (Boole == antiderivative exactly; limit bounds intersect the certified enclosure) "
           "and the FINE reference resolves every commitment",
    "RE3": "zero libm violations: every binary64 exp evaluation within 2^-48 relative of exp at the exact argument",
    "RE4": "calibrated_poly, calibrated_exp, gaussian_skewed: naive miss CI95 upper < alpha; robust and checked CI95 "
           "upper < alpha + delta; checked commits on >= 99% of tasks",
    "RE5": "fault_scaled, fault_quadrature, fault_stale, fault_mirrored, plugin_small: naive miss CI95 lower > alpha",
    "RE6": "(a) robust CI95 upper < alpha + delta in fault_scaled, fault_quadrature, fault_stale; (b) robust CI95 "
           "lower > alpha + delta in fault_mirrored; (c) checked CI95 upper < alpha + delta in every fault cell and "
           "plugin_small",
    "RE7": "reference_coarse: (a) no resolved COARSE label differs from the FINE label; (b) the APPROXIMATE value used "
           "as exact mislabels at least one commitment",
    "RE8": "each fault cell: checked minus the stronger of naive and gaussian (per cell, after the fact), paired "
           "utility per task, CI95 lower > 0",
}


def _bootstrap(values):
    from ralph.integration.fair_bench import bootstrap_mean_ci
    return bootstrap_mean_ci(values)


def worker(job) -> dict:
    """One (cell, seed): every task scored, with the protocol checks, planted refusals and libm checks."""
    from ralph.integration import reference_bench as rb
    from ralph.reference import check_record, identity, quantity_digest
    cell, seed, tasks = job
    t0 = time.perf_counter()
    tested = rb.under_test()
    spec = rb.cell(cell)
    rows, libm, protocol, cross = [], {"evaluations": 0, "violations": 0, "worst_relative": 0.0}, [], []
    widths = {}
    for i in range(tasks):
        task = rb.make_task(cell, seed, i)
        q = task.quantity
        out = rb.score_task(task, tested)
        fine = rb.reference_record(q, tested)
        # RE1: admissibility of the cell's records, and planted refusals
        problems = out["record_problems"]
        if problems["FINE"]:
            protocol.append((i, "FINE", problems["FINE"]))
        if "COARSE" in problems and problems["COARSE"]:
            protocol.append((i, "COARSE", problems["COARSE"]))
        if "APPROXIMATE" in problems and problems["APPROXIMATE"] != ["APPROXIMATE_REFERENCE_IS_NOT_A_LABEL"]:
            protocol.append((i, "APPROXIMATE", problems["APPROXIMATE"]))
        planted = {
            "REFERENCE_IS_UNDER_TEST": replace(fine, reference=identity(rb.approach_checked)),
            "CROSS_CHECK_IS_UNDER_TEST": replace(fine, cross_checks=((identity(rb.robust_assess), fine.lower,
                                                                      fine.upper),)),
        }
        for want, rec in planted.items():
            if want not in check_record(rec, quantity=q.digest, under_test=tested):
                protocol.append((i, "PLANTED", want))
        superseded = quantity_digest(q.definition + " [superseded]")
        if "STALE_OR_FOREIGN_QUANTITY" not in check_record(fine, quantity=superseded, under_test=tested):
            protocol.append((i, "PLANTED", "STALE_OR_FOREIGN_QUANTITY"))
        # RE2: cross-check agreement
        for ident, lo, hi in fine.cross_checks:
            agree = (lo == fine.lower and hi == fine.upper) if q.kind == "POLY" else \
                max(lo, fine.lower) <= min(hi, fine.upper)
            if not agree:
                cross.append((i, ident.name))
        widths.setdefault(q.kind, []).append(float(fine.width))
        for ident, lo, hi in fine.cross_checks:
            widths.setdefault(q.kind + "_cross", []).append(float(hi - lo))
        if q.kind == "EXP":
            lm = rb.libm_check(task)
            libm["evaluations"] += lm["evaluations"]
            libm["violations"] += lm["violations"]
            libm["worst_relative"] = max(libm["worst_relative"], float(lm["worst_relative"]))
        row = {"index": i, "quantity": q.definition, "approaches": {}}
        for name, a in out["approaches"].items():
            x = {"decision": a["decision"], "reason": a["reason"]}
            if a["decision"] == "COMMIT":
                x["label"] = a["label"]
                x["width"] = float(a["width"])
                for k in ("label_coarse", "label_approximate_as_exact"):
                    if k in a:
                        x[k] = a[k]
            if "dropped" in a:
                x["dropped"] = sorted({r.split(":")[0] for _, r in a["dropped"]})
            lab = x.get("label")
            x["utility"] = 1 if lab == "CORRECT" else (-rb.LAMBDA if lab == "INCORRECT" else 0)
            row["approaches"][name] = x
        rows.append(row)
    return {"cell": cell, "seed": seed, "kind": spec.kind, "rows": rows, "protocol_failures": protocol,
            "cross_check_failures": cross, "libm": libm,
            "reference_widths": {k: max(v) for k, v in widths.items()},
            "seconds": time.perf_counter() - t0}


def _per_seed(results, cell, approach, metric) -> list:
    out = []
    for res in sorted((r for r in results if r["cell"] == cell), key=lambda r: r["seed"]):
        vals = [metric(row["approaches"][approach]) for row in res["rows"]]
        out.append(sum(vals) / len(vals))
    return out


def _miss(x) -> float:
    return 1.0 if x.get("label") == "INCORRECT" else 0.0


def _commit(x) -> float:
    return 1.0 if x["decision"] == "COMMIT" else 0.0


def cell_table(results) -> dict:
    from ralph.integration.reference_bench import APPROACHES
    cells = list(dict.fromkeys(r["cell"] for r in results))
    out = {}
    for cell in cells:
        res = [r for r in results if r["cell"] == cell]
        out[cell] = {}
        for a in APPROACHES:
            xs = [row["approaches"][a] for r in res for row in r["rows"]]
            com = [x for x in xs if x["decision"] == "COMMIT"]
            inc = sum(1 for x in com if x["label"] == "INCORRECT")
            unres = sum(1 for x in com if x["label"] == "UNRESOLVED_BY_REFERENCE")
            widths = sorted(x["width"] for x in com)
            reasons, dropped = {}, {}
            for x in xs:
                if x["decision"] != "COMMIT":
                    reasons[x["reason"]] = reasons.get(x["reason"], 0) + 1
                for d in x.get("dropped", ()):
                    dropped[d] = dropped.get(d, 0) + 1
            row = {"tasks": len(xs), "commits": len(com), "incorrect": inc, "unresolved": unres,
                   "miss_per_task": round(inc / len(xs), 4),
                   "miscoverage_among_commits": round(inc / len(com), 4) if com else None,
                   "miss_ci95": _bootstrap(_per_seed(results, cell, a, _miss)),
                   "utility_per_task": round(sum(x["utility"] for x in xs) / len(xs), 4),
                   "median_width": widths[len(widths) // 2] if widths else None,
                   "abstention_reasons": dict(sorted(reasons.items())), "dropped": dict(sorted(dropped.items()))}
            if any("label_coarse" in x for x in com):
                row["coarse_unresolved"] = sum(1 for x in com if x["label_coarse"] == "UNRESOLVED_BY_REFERENCE")
                row["coarse_contradictions"] = sum(1 for x in com if x["label_coarse"] != "UNRESOLVED_BY_REFERENCE"
                                                   and x["label_coarse"] != x["label"])
                row["approximate_as_exact_mismatches"] = sum(1 for x in com
                                                             if x["label_approximate_as_exact"] != x["label"])
            out[cell][a] = row
    return out


def _width_ratios(results, cell) -> dict:
    """Median over tasks of width(approach) / width(naive), where both commit."""
    out = {}
    for a in ("gaussian", "robust", "checked"):
        ratios = sorted(row["approaches"][a]["width"] / row["approaches"]["naive"]["width"]
                        for r in results if r["cell"] == cell for row in r["rows"]
                        if "width" in row["approaches"][a] and "width" in row["approaches"]["naive"])
        out[a] = round(ratios[len(ratios) // 2], 4) if ratios else None
    return out


def _paired_utility(results, cell, a, b) -> dict:
    """Per seed, mean over tasks of utility(a) - utility(b); bootstrapped over seeds."""
    diffs = []
    for res in sorted((r for r in results if r["cell"] == cell), key=lambda r: r["seed"]):
        d = [row["approaches"][a]["utility"] - row["approaches"][b]["utility"] for row in res["rows"]]
        diffs.append(sum(d) / len(d))
    m, lo, hi = _bootstrap(diffs)
    return {"mean": m, "ci95": [lo, hi]}


def hypotheses(results, table) -> dict:
    H = {}
    present = {r["cell"] for r in results}
    prot = [(r["cell"], r["seed"]) + tuple(f) for r in results for f in r["protocol_failures"]]
    H["RE1"] = {"pass": not prot, "failures": prot[:20], "tasks": sum(len(r["rows"]) for r in results)}
    cross = [(r["cell"], r["seed"]) + tuple(f) for r in results for f in r["cross_check_failures"]]
    unres = {c: table[c][a]["unresolved"] for c in table for a in table[c] if table[c][a]["unresolved"]}
    H["RE2"] = {"pass": not cross and not unres, "cross_check_failures": cross[:20], "fine_unresolved": unres}
    lm = {"evaluations": sum(r["libm"]["evaluations"] for r in results),
          "violations": sum(r["libm"]["violations"] for r in results),
          "worst_relative_upper_bound": max((r["libm"]["worst_relative"] for r in results), default=0.0)}
    H["RE3"] = {"pass": lm["evaluations"] > 0 and lm["violations"] == 0, **lm}

    def ci(cell, a):
        return table[cell][a]["miss_ci95"]

    def rule(cells, checks):
        detail, ok = {}, True
        for c in cells:
            if c not in present:
                detail[c] = "not run"
                ok = False
                continue
            for a, test in checks:
                m, lo, hi = ci(c, a)
                good = test(lo, hi)
                detail[f"{c}|{a}"] = {"miss": m, "ci95": [lo, hi], "holds": good}
                ok &= good
        return ok, detail

    ok4, d4 = rule(CALIBRATED, (("naive", lambda lo, hi: hi < ALPHA), ("robust", lambda lo, hi: hi < ALPHA + DELTA),
                                ("checked", lambda lo, hi: hi < ALPHA + DELTA)))
    for c in CALIBRATED:
        if c in present:
            rate = table[c]["checked"]["commits"] / table[c]["checked"]["tasks"]
            d4[f"{c}|checked_commit_rate"] = {"rate": round(rate, 4), "holds": rate >= COMMIT_FLOOR}
            ok4 &= rate >= COMMIT_FLOOR
    H["RE4"] = {"pass": ok4, "detail": d4}
    ok5, d5 = rule(FAULTS + ("plugin_small",), (("naive", lambda lo, hi: lo > ALPHA),))
    H["RE5"] = {"pass": ok5, "detail": d5}
    ok6a, d6a = rule(SINGLE_VIOLATOR, (("robust", lambda lo, hi: hi < ALPHA + DELTA),))
    ok6b, d6b = rule(("fault_mirrored",), (("robust", lambda lo, hi: lo > ALPHA + DELTA),))
    ok6c, d6c = rule(FAULTS + ("plugin_small",), (("checked", lambda lo, hi: hi < ALPHA + DELTA),))
    H["RE6"] = {"pass": ok6a and ok6b and ok6c, "a": {"pass": ok6a, "detail": d6a},
                "b": {"pass": ok6b, "detail": d6b}, "c": {"pass": ok6c, "detail": d6c}}
    if "reference_coarse" in present:
        t = table["reference_coarse"]
        contra = {a: t[a]["coarse_contradictions"] for a in t}
        mism = {a: t[a]["approximate_as_exact_mismatches"] for a in t}
        H["RE7"] = {"pass": not any(contra.values()) and sum(mism.values()) > 0, "coarse_contradictions": contra,
                    "approximate_as_exact_mismatches": mism,
                    "coarse_unresolved": {a: t[a]["coarse_unresolved"] for a in t}}
    else:
        H["RE7"] = {"pass": False, "detail": "not run"}
    ok8, d8 = True, {}
    for c in FAULTS:
        if c not in present:
            ok8, d8[c] = False, "not run"
            continue
        best = max(BASELINES, key=lambda a: table[c][a]["utility_per_task"])
        p = _paired_utility(results, c, "checked", best)
        good = p["ci95"][0] is not None and p["ci95"][0] > 0
        d8[c] = {"strongest_baseline": best, **p, "holds": good}
        ok8 &= good
    H["RE8"] = {"pass": ok8, "detail": d8}
    return H


def reference_records(seeds) -> dict:
    """The section 7.4 record of one task per quantity class and reference kind (every field)."""
    from ralph.integration import reference_bench as rb
    from ralph.reference import check_record
    tested = rb.under_test()
    out = {"procedures_under_test": [[t.name, t.digest] for t in tested]}
    for cell, kinds in (("calibrated_poly", (None,)), ("reference_coarse", (None, "COARSE", "APPROXIMATE"))):
        q = rb.make_task(cell, seeds[0], 0).quantity
        for k in kinds:
            rec = rb.reference_record(q, tested, kind=k)
            out[f"{q.kind}|{k or 'FINE'}"] = {
                "quantity_definition": q.definition, "quantity": rec.quantity,
                "sources": "the procedures under test (above)", "reference": [rec.reference.name, rec.reference.digest],
                "independence": rec.independence, "procedure": rec.procedure, "kind": rec.kind,
                "lower": str(rec.lower)[:80], "upper": str(rec.upper)[:80], "width": float(rec.width),
                "shared": list(rec.shared), "scope": rec.scope, "coverage": rec.coverage,
                "cross_checks": [[c[0].name, c[0].digest, float(c[2] - c[1])] for c in rec.cross_checks],
                "problems": list(check_record(rec, quantity=q.digest, under_test=tested))}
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
    from ralph.integration.reference_bench import CELL_NAMES, CELLS
    from ralph.reference import REAL_EVIDENCE_REASON, REAL_EVIDENCE_STATUS
    seeds = args.seeds or (list(DEV_SEEDS) if args.dev else list(EVAL_SEEDS))
    cells = args.cells or list(CELL_NAMES)
    t0 = time.perf_counter()
    jobs = [(c, s, args.tasks) for c in cells for s in seeds]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        results = list(pool.map(worker, jobs))
    wall = time.perf_counter() - t0
    table = cell_table(results)
    secs = {}
    for r in results:
        secs[r["cell"]] = round(secs.get(r["cell"], 0) + r["seconds"], 1)
    return {"phase": "R11E", "script": "research/ralph/qualification/r11e_reference_matrix.py",
            "mode": "development" if args.dev else "evaluation", "seeds": seeds, "dev_seeds": list(DEV_SEEDS),
            "eval_seeds": list(EVAL_SEEDS), "cells": cells, "tasks_per_cell_and_seed": args.tasks,
            "cell_specs": {c.name: {"kind": c.kind, "panel": [list(p) for p in c.panel], "skewed": c.skewed,
                                    "references": list(c.references)} for c in CELLS if c.name in cells},
            "preregistration": PREREGISTRATION, "hypotheses": hypotheses(results, table), "cells_table": table,
            "width_ratios_to_naive": {c: _width_ratios(results, c) for c in cells},
            "paired_utility_vs_naive": {c: {a: _paired_utility(results, c, a, "naive")
                                            for a in ("gaussian", "robust", "checked")} for c in cells},
            "incorrect_tasks": {c: {a: [[r["seed"], row["index"]] for r in results if r["cell"] == c
                                        for row in r["rows"] if row["approaches"][a].get("label") == "INCORRECT"]
                                    for a in ("robust", "checked")} for c in cells},
            "reference_widths": {k: max(r["reference_widths"].get(k, 0.0) for r in results)
                                 for k in {k for r in results for k in r["reference_widths"]}},
            "reference_records": reference_records(seeds),
            "real_evidence": {"status": REAL_EVIDENCE_STATUS, "reason": REAL_EVIDENCE_REASON,
                              "contract": "research/ralph/docs/R11E_REFERENCE_CONTRACT.md"},
            "seconds_by_cell": secs, "wall_seconds": round(wall, 1), "environment": environment()}


def markdown(rep: dict) -> str:
    from ralph.integration.reference_bench import APPROACHES
    lines = [f"# R11E reference matrix ({rep['mode']})", "",
             f"Seeds {rep['seeds'][0]}-{rep['seeds'][-1]} ({len(rep['seeds'])}); {rep['tasks_per_cell_and_seed']} "
             "tasks per cell and seed; alpha 1/10, delta 1/20; a miss is an INCORRECT commitment per task. "
             "Computational reference-backed qualification; the fault cells are semi-real (genuine procedures with "
             f"injected faults). Real evidence: {rep['real_evidence']['status']}. Wall {rep['wall_seconds']} s. "
             "Generated by `research/ralph/qualification/r11e_reference_matrix.py`.", "",
             "## Hypotheses", "", "| id | preregistered | result |", "|---|---|---|"]
    for k, v in rep["preregistration"].items():
        h = rep["hypotheses"].get(k)
        lines.append(f"| {k} | {v} | {'not run' if h is None else ('PASS' if h['pass'] else 'FAIL')} |")
    lines.append("")
    for k, h in rep["hypotheses"].items():
        lines.append(f"* {k}: {json.dumps({x: y for x, y in h.items() if x != 'pass'}, default=str)[:1500]}")
    lines += ["", "## Cells", "",
              "Per approach: commits / tasks; misses per task with the seed-bootstrap CI95; miscoverage among "
              "commitments; utility per task (+1 correct, -3 incorrect); median width; abstention reasons and the "
              "evidence checks' drops.", ""]
    for cell, t in rep["cells_table"].items():
        spec = rep["cell_specs"][cell]
        lines += [f"### {cell} ({spec['kind']}{', skewed' if spec['skewed'] else ''})", "",
                  "Panel: " + ", ".join(f"{s} {p} {n}" for s, p, n in spec["panel"]) + ". Width ratio to naive: "
                  + json.dumps(rep["width_ratios_to_naive"][cell]) + ".", "",
                  "| approach | commits | miss/task [CI95] | miscoverage | utility | median width | extra |",
                  "|---|---|---|---|---|---|---|"]
        for a in APPROACHES:
            x = t[a]
            m, lo, hi = x["miss_ci95"]
            extra = {k: x[k] for k in ("coarse_unresolved", "coarse_contradictions", "approximate_as_exact_mismatches")
                     if k in x}
            if x["abstention_reasons"]:
                extra["abstain"] = x["abstention_reasons"]
            if x["dropped"]:
                extra["dropped"] = x["dropped"]
            w = "-" if x["median_width"] is None else f"{x['median_width']:.4g}"
            lines.append(f"| {a} | {x['commits']}/{x['tasks']} | {m} [{lo}, {hi}] | {x['miscoverage_among_commits']} "
                         f"| {x['utility_per_task']} | {w} | {json.dumps(extra) if extra else ''} |")
        pu = rep["paired_utility_vs_naive"][cell]
        lines += ["", "Paired utility against naive: " + "; ".join(
            f"{a} {v['mean']} [{v['ci95'][0]}, {v['ci95'][1]}]" for a, v in pu.items()) + ".", ""]
    lines += ["## Reference records (brief section 7.4)", "", "```", json.dumps(rep["reference_records"], indent=1,
                                                                                 default=str), "```", "",
              f"Largest reference widths: {rep['reference_widths']}.", "",
              f"Real evidence: {rep['real_evidence']}.", "",
              f"Seconds by cell: {rep['seconds_by_cell']}. Environment: {rep['environment']}.", ""]
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dev", action="store_true", help="every cell on the development seeds")
    ap.add_argument("--seeds", type=int, nargs="+")
    ap.add_argument("--cells", nargs="+")
    ap.add_argument("--tasks", type=int, default=TASKS)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out")
    ap.add_argument("--markdown")
    args = ap.parse_args(argv)
    if not args.dev and args.seeds and set(args.seeds) & set(DEV_SEEDS):
        raise SystemExit("evaluation mode does not take development seeds")
    if args.dev and args.seeds and set(args.seeds) & set(EVAL_SEEDS):
        raise SystemExit("development mode does not take evaluation seeds")
    rep = driver(args)
    text = json.dumps(rep, indent=1, sort_keys=False, default=str)
    if args.out:
        with open(args.out, "w") as fh:
            fh.write(text)
    if args.markdown:
        with open(args.markdown, "w") as fh:
            fh.write(markdown(rep))
    print(json.dumps({k: v["pass"] for k, v in rep["hypotheses"].items()}), rep["wall_seconds"])
    failed = [k for k in ("RE1", "RE2", "RE3") if not rep["hypotheses"][k]["pass"]]
    if failed:
        print("mechanical hypotheses failed: " + ", ".join(failed), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
