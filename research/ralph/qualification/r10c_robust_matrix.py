"""R10C qualification: model-family robustness on evidence-level worlds (no Tower, no PyTorch).

Run from research/ralph with an explicit PYTHONPATH (the script never changes sys.path):

    env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python -B qualification/r10c_robust_matrix.py --jobs 4 \\
        --out docs/receipts/r10c_robust_matrix.json --markdown docs/receipts/r10c_robust_matrix.md
    # development preview on DEV_SEEDS (printed, never reported):
    env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python -B qualification/r10c_robust_matrix.py --dev

Seed banks, declared here before the evaluation was run:

* ``DEV_SEEDS`` 1000-1004 are for development only and are never reported.
* ``EVAL_SEEDS`` 1300-1319 are the R10C matrix and are not used for development.
* The consumed banks are not re-run: R9F 9 and 10-29, R10A 1100-1119, R10B 1200-1219.

Per seed, the worker generates ``TASKS`` tasks in every world of ``robust_bench.WORLDS``. It runs
every procedure and the oracle reference at u_max 3 and 6, with total error budget 1/4. The driver
aggregates per world and across worlds. It reports paired per-task differences cluster-bootstrapped
over seeds, never raw seed-win counts.

Preregistered hypotheses (``PREREGISTRATION``), stated before the evaluation. A failed hypothesis is
reported as failed.

* P1 (validity under the scope): for each robust family and tolerance, the false-claim rate over the
  tasks whose family contains a valid hypothesis is at most alpha + delta = 1/4.
* P2 (elimination budget): over (task, valid hypothesis) pairs whose hypothesis had a testable pair,
  the false-elimination rate is at most delta = 1/20.
* P3 (robustness): in the single-violator worlds, robust_F1 makes fewer false claims per task than
  check_abstain and than resolve_geometry. The 95% seed-bootstrap CI of the paired difference must
  lie below 0, at u_max 3 and at 6.
* P4 (price): in the honest world robust_F1 commits fewer correct answers per task than
  check_abstain at u_max 3 (CI below 0). This is the expected cost of robustness, reported as found.
* P5 (omission of the true model): in the two-violator worlds robust_F2 makes fewer false claims per
  task than robust_F1 (CI below 0), at u_max 6.
* P6 (impossibility): on every common_mode task without an anchor, robust_F1_cm returns
  UNIDENTIFIABLE. This is a deterministic consequence of the family, and a successful outcome.
* P7 (common-mode agreement with falsehood): in common_mode, no_check, check_abstain,
  resolve_geometry and robust_F1 each make false claims on more than 10% of tasks at u_max 6, while
  robust_F1_cm makes them on at most 1/4 (its scope holds there).
"""
import argparse
import hashlib
import json
import os
import platform
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction

DEV_SEEDS = (1000, 1001, 1002, 1003, 1004)
EVAL_SEEDS = tuple(range(1300, 1320))
TASKS = 50
SINGLE_VIOLATOR_WORLDS = ("one_violator", "identity_collision", "faulty_anchor", "misdeclared_variance")
TWO_VIOLATOR_WORLDS = ("two_independent", "two_colluding", "bias_limit_exceeded", "correlated_sources")
PREREGISTRATION = {
    "P1": "false claims / tasks with a valid hypothesis in the family <= alpha + delta = 1/4, per robust family "
          "and tolerance",
    "P2": "valid hypotheses eliminated / valid hypotheses with a testable pair <= delta = 1/20",
    "P3": "robust_F1 - check_abstain and robust_F1 - resolve_geometry, false claims per task, single-violator worlds "
          f"{list(SINGLE_VIOLATOR_WORLDS)}: CI95 upper < 0 at u_max 3 and 6",
    "P4": "robust_F1 - check_abstain, correct per task, honest world, u_max 3: CI95 upper < 0 (the price of "
          "robustness)",
    "P5": f"robust_F2 - robust_F1, false claims per task, two-violator worlds {list(TWO_VIOLATOR_WORLDS)}, "
          "u_max 6: CI95 upper < 0",
    "P6": "robust_F1_cm UNIDENTIFIABLE on every common_mode task without an anchor",
    "P7": "common_mode, u_max 6: false-claim rate > 0.10 for no_check, check_abstain, resolve_geometry and "
          "robust_F1; <= 1/4 for robust_F1_cm",
}


def _blank():
    return {"tasks": 0, "commit": 0, "correct": 0, "false": 0, "width_sum": "0", "reasons": Counter(),
            "dispositions": Counter(), "consistency": Counter(), "tif": 0, "false_tif": 0, "false_notif": 0,
            "valid_hyp": 0, "valid_hyp_tested": 0, "valid_elim": 0, "verify_failed": 0, "revoked": 0,
            "incorrect_revocation": 0, "unidentifiable_no_anchor": 0, "no_anchor_tasks": 0}


def worker(seed: int, tasks: int = TASKS) -> dict:
    from ralph.integration.robust_bench import PROCEDURES, REFERENCES, ROBUST, TOLERANCES, WORLDS, make_task, run_task
    t0 = time.time()
    cells, per_task, blocked, world_time = {}, {}, Counter(), {}
    for world in WORLDS:
        tw = time.time()
        for i in range(tasks):
            task = make_task(seed, world, i)
            rec = run_task(task)
            if rec["blocked"]:
                blocked[world] += 1
            for p in PROCEDURES + REFERENCES:
                for u in TOLERANCES:
                    row = rec["rows"][p][str(u)]
                    c = cells.setdefault(f"{world}|{p}|{u}", _blank())
                    c["tasks"] += 1
                    ok, bad = row["verdict"] == "CORRECT", row["verdict"] == "FALSE_CLAIM"
                    per_task.setdefault(f"{world}|{p}|{u}", []).append((int(ok), int(bad)))
                    if row["decision"] == "COMMIT":
                        c["commit"] += 1
                        c["correct"] += ok
                        c["false"] += bad
                        c["width_sum"] = str(Fraction(c["width_sum"]) + (row["upper"] - row["lower"]) / 2)
                    else:
                        c["reasons"][row["reason"].split(":")[0]] += 1
                    if p in ROBUST:
                        c["dispositions"][row["reason"] if row["decision"] == "ABSTAIN" else
                                          "CERTIFIED_UNDER_BOUNDED_FAMILY"] += 1
                        if "consistency" in row:
                            c["consistency"][row["consistency"]] += 1
                        if row["reason"] == "VERIFY_FAILED":
                            c["verify_failed"] += 1
                        if "truth_in_family" in row:
                            c["tif"] += row["truth_in_family"]
                            c["false_tif"] += bad and row["truth_in_family"]
                            c["false_notif"] += bad and not row["truth_in_family"]
                            c["valid_hyp"] += row["valid_hypotheses"]
                            c["valid_elim"] += row["valid_eliminated"]
                            c["valid_hyp_tested"] += row["valid_tested"]
                        if world == "common_mode" and not task.anchor and not rec["blocked"]:
                            c["no_anchor_tasks"] += 1
                            c["unidentifiable_no_anchor"] += row["reason"] == "UNIDENTIFIABLE"
                    if p == "resolve_geometry" and row.get("revoked") is not None:
                        c["revoked"] += 1
                        c["incorrect_revocation"] += bool(row.get("incorrect_revocation"))
        world_time[world] = round(time.time() - tw, 3)
    for c in cells.values():
        for k in ("reasons", "dispositions", "consistency"):
            c[k] = dict(c[k])
    return {"seed": seed, "tasks_per_world": tasks, "cells": cells, "per_task": per_task, "blocked": dict(blocked),
            "world_seconds": world_time, "seconds": round(time.time() - t0, 3)}


# --------------------------------------------------------------------------- driver

def _merge(results) -> dict:
    total = {}
    for r in results:
        for key, c in r["cells"].items():
            t = total.setdefault(key, _blank())
            for k, v in c.items():
                if k in ("reasons", "dispositions", "consistency"):
                    t[k].update(v)
                elif k == "width_sum":
                    t[k] = str(Fraction(t[k]) + Fraction(v))
                else:
                    t[k] += v
    for t in total.values():
        for k in ("reasons", "dispositions", "consistency"):
            t[k] = dict(sorted(t[k].items()))
        t["mean_half_width_committed"] = (round(float(Fraction(t["width_sum"]) / t["commit"]), 4)
                                          if t["commit"] else None)
        del t["width_sum"]
    return total


def _pool(cells, worlds, p, u) -> dict:
    out = _blank()
    for w in worlds:
        c = cells[f"{w}|{p}|{u}"]
        for k in ("tasks", "commit", "correct", "false", "tif", "false_tif", "false_notif", "valid_hyp",
                  "valid_hyp_tested", "valid_elim", "verify_failed", "revoked", "incorrect_revocation",
                  "unidentifiable_no_anchor", "no_anchor_tasks"):
            out[k] += c[k]
    for k in ("reasons", "dispositions", "consistency", "width_sum"):
        out.pop(k)
    return out


def _paired(results, worlds, without, with_, u, field) -> dict:
    from ralph.integration.fair_bench import paired
    per_seed = {}
    for r in results:
        per_seed[r["seed"]] = {p: [{"correct": a, "false": b} for w in worlds for a, b in r["per_task"][f"{w}|{p}|{u}"]]
                               for p in (without, with_)}
    return paired(per_seed, without, with_, lambda m: m[field])


def driver(seeds, jobs: int, tasks: int) -> dict:
    from ralph.integration.robust_bench import (ALPHA, DELTA, ERROR_BUDGET, PROCEDURES, REFERENCES, ROBUST, TOLERANCES,
                                                WORLDS)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        results = sorted(pool.map(worker, seeds, [tasks] * len(seeds)), key=lambda r: r["seed"])
    cells = _merge(results)
    names = PROCEDURES + REFERENCES
    overall = {f"{p}|{u}": _pool(cells, WORLDS, p, u) for p in names for u in TOLERANCES}
    bound = ALPHA  # alpha + delta for every robust family (ERROR_BUDGET)
    p1 = {f"{p}|{u}": {"tasks_truth_in_family": overall[f"{p}|{u}"]["tif"],
                       "false_claims_truth_in_family": overall[f"{p}|{u}"]["false_tif"],
                       "rate": (round(overall[f"{p}|{u}"]["false_tif"] / overall[f"{p}|{u}"]["tif"], 6)
                                if overall[f"{p}|{u}"]["tif"] else None),
                       "false_claims_truth_not_in_family": overall[f"{p}|{u}"]["false_notif"]}
          for p in ROBUST for u in TOLERANCES}
    for v in p1.values():
        v["pass"] = v["rate"] is not None and v["rate"] <= bound
    p2 = {}
    for p in ROBUST:
        o = overall[f"{p}|3"]
        p2[p] = {"valid_hypotheses_tested": o["valid_hyp_tested"], "valid_eliminated": o["valid_elim"],
                 "rate": round(o["valid_elim"] / o["valid_hyp_tested"], 6) if o["valid_hyp_tested"] else None,
                 "delta": str(ROBUST[p][3])}
        p2[p]["pass"] = (o["valid_elim"] == 0 if ROBUST[p][3] == 0 else
                         p2[p]["rate"] is None or p2[p]["rate"] <= ROBUST[p][3])
    p3 = {f"robust_F1-{b}|{u}": _paired(results, SINGLE_VIOLATOR_WORLDS, b, "robust_F1", u, "false")
          for b in ("check_abstain", "resolve_geometry") for u in TOLERANCES}
    p4 = {"robust_F1-check_abstain|3": _paired(results, ("honest",), "check_abstain", "robust_F1", 3, "correct")}
    p5 = {"robust_F2-robust_F1|6": _paired(results, TWO_VIOLATOR_WORLDS, "robust_F1", "robust_F2", 6, "false")}
    cm = {p: cells[f"common_mode|{p}|6"] for p in ("no_check", "check_abstain", "resolve_geometry", "robust_F1",
                                                   "robust_F2", "robust_F1_cm")}
    p6 = cells["common_mode|robust_F1_cm|3"], cells["common_mode|robust_F1_cm|6"]
    p7 = {p: round(c["false"] / c["tasks"], 6) for p, c in cm.items()}
    hyp = {
        "P1": all(v["pass"] for v in p1.values()),
        "P2": all(v["pass"] for v in p2.values()),
        "P3": all(v["ci95_seed_bootstrap"][1] < 0 for v in p3.values()),
        "P4": all(v["ci95_seed_bootstrap"][1] < 0 for v in p4.values()),
        "P5": all(v["ci95_seed_bootstrap"][1] < 0 for v in p5.values()),
        "P6": all(c["unidentifiable_no_anchor"] == c["no_anchor_tasks"] > 0 for c in p6),
        "P7": all(p7[p] > 0.10 for p in ("no_check", "check_abstain", "resolve_geometry", "robust_F1"))
        and p7["robust_F1_cm"] <= float(bound),
    }
    extra = {
        "elimination_value_F1_vs_nodelta": {
            f"{field}|{u}": _paired(results, WORLDS, "robust_F1_nodelta", "robust_F1", u, field)
            for field in ("correct", "false") for u in TOLERANCES},
        "F2_vs_F1_correct_honest": {f"|{u}": _paired(results, ("honest",), "robust_F1", "robust_F2", u, "correct")
                                    for u in TOLERANCES},
        "F1_vs_check_abstain_correct_single_violator": {
            f"|{u}": _paired(results, SINGLE_VIOLATOR_WORLDS, "check_abstain", "robust_F1", u, "correct")
            for u in TOLERANCES},
        "F1_vs_check_abstain_all_worlds": {
            f"{field}|{u}": _paired(results, WORLDS, "check_abstain", "robust_F1", u, field)
            for field in ("correct", "false") for u in TOLERANCES},
    }
    checks = {
        "error_budget_matched": all(a + d <= ALPHA for a, d in ERROR_BUDGET.values()),
        "robust_commitments_replayed": all(overall[f"{p}|{u}"]["verify_failed"] == 0 for p in ROBUST
                                           for u in TOLERANCES),
        "seeds": list(seeds) == list(EVAL_SEEDS),
    }
    return {
        "phase": "R10C", "generator": "ralph.integration.robust_bench", "seeds": list(seeds),
        "tasks_per_world_per_seed": tasks, "worlds": list(WORLDS), "procedures": list(PROCEDURES),
        "references": list(REFERENCES), "tolerances": list(TOLERANCES), "alpha_total": str(ALPHA),
        "delta": str(DELTA), "error_budget": {p: [str(a), str(d)] for p, (a, d) in ERROR_BUDGET.items()},
        "families": {p: {"kind": k, "scope": s, "answer_alpha": str(a), "delta": str(d)}
                     for p, (k, s, a, d) in ROBUST.items()},
        "preregistration": PREREGISTRATION, "hypotheses": hyp,
        "P1_validity": p1, "P2_false_elimination": p2, "P3_robustness": p3, "P4_price": p4, "P5_omission": p5,
        "P6_impossibility": {"u3": {"no_anchor_tasks": p6[0]["no_anchor_tasks"],
                                    "unidentifiable": p6[0]["unidentifiable_no_anchor"]},
                             "u6": {"no_anchor_tasks": p6[1]["no_anchor_tasks"],
                                    "unidentifiable": p6[1]["unidentifiable_no_anchor"]}},
        "P7_common_mode_false_rate_u6": p7, "extra_paired": extra, "checks": checks,
        "blocked_tasks": dict(sum((Counter(r["blocked"]) for r in results), Counter())),
        "overall": overall, "cells": cells,
        "seconds_per_seed": {r["seed"]: r["seconds"] for r in results},
        "wall_seconds": round(time.time() - t0, 3),
        "environment": {"python": platform.python_version(), "jobs": jobs},
    }


# --------------------------------------------------------------------------- markdown

def _ci(v) -> str:
    lo, hi = v["ci95_seed_bootstrap"]
    return f"{v['mean_per_task']:+.4f} [{lo:+.4f}, {hi:+.4f}]"


def markdown(out) -> str:
    worlds, procs, refs = out["worlds"], out["procedures"], out["references"]
    cols = procs + refs
    short = {"no_check": "no_chk", "check_abstain": "check", "naive_intake": "naive", "resolve_geometry": "geom",
             "robust_F1_nodelta": "F1_δ0", "robust_F1": "F1", "robust_F2": "F2", "robust_F1_cm": "F1_cm",
             "oracle_model": "oracle"}
    lines = ["# R10C model-family robustness matrix", "",
             f"Seeds {out['seeds'][0]}-{out['seeds'][-1]} ({len(out['seeds'])}), {out['tasks_per_world_per_seed']} "
             f"tasks per world per seed, {len(worlds)} worlds; total error budget {out['alpha_total']} for every "
             f"procedure (robust families: answer {out['families']['robust_F1']['answer_alpha']} + elimination "
             f"{out['delta']}). Cells: correct/false commitments. `oracle` is an evaluator reference (the true "
             "violators revoked), never a procedure.", ""]
    for u in out["tolerances"]:
        lines += [f"## u_max = {u}", "", "| world | " + " | ".join(short[c] for c in cols) + " |",
                  "|---|" + "---|" * len(cols)]
        for w in worlds:
            cells = [f"{out['cells'][f'{w}|{c}|{u}']['correct']}/{out['cells'][f'{w}|{c}|{u}']['false']}"
                     for c in cols]
            lines.append(f"| {w} | " + " | ".join(cells) + " |")
        tot = [f"{out['overall'][f'{c}|{u}']['correct']}/{out['overall'][f'{c}|{u}']['false']}" for c in cols]
        lines += ["| **all** | " + " | ".join(tot) + " |", ""]
    lines += ["## Robust families", "",
              "| family | u | tasks with a valid hypothesis | false (valid in family) | false (no valid hypothesis) "
              "| dispositions | consistency |", "|---|---|---|---|---|---|---|"]
    for key, v in out["P1_validity"].items():
        p, u = key.split("|")
        disp, cons = Counter(), Counter()
        for w in worlds:
            disp.update(out["cells"][f"{w}|{p}|{u}"]["dispositions"])
            cons.update(out["cells"][f"{w}|{p}|{u}"]["consistency"])
        lines.append(f"| {p} | {u} | {v['tasks_truth_in_family']} | {v['false_claims_truth_in_family']} | "
                     f"{v['false_claims_truth_not_in_family']} | "
                     + ", ".join(f"{k} {n}" for k, n in sorted(disp.items())) + " | "
                     + ", ".join(f"{k} {n}" for k, n in sorted(cons.items())) + " |")
    lines += ["", "| family | valid hypotheses with a testable pair | eliminated | rate | delta |",
              "|---|---|---|---|---|"]
    for p, v in out["P2_false_elimination"].items():
        lines.append(f"| {p} | {v['valid_hypotheses_tested']} | {v['valid_eliminated']} | {v['rate']} | {v['delta']} |")
    lines += ["", "## Preregistered hypotheses", "", "| id | statement | result |", "|---|---|---|"]
    for k, s in out["preregistration"].items():
        lines.append(f"| {k} | {s} | {'PASS' if out['hypotheses'][k] else 'FAIL'} |")
    lines += ["", "Paired per-task differences (mean, 95% seed-bootstrap CI):", ""]
    for group in ("P3_robustness", "P4_price", "P5_omission"):
        for k, v in out[group].items():
            lines.append(f"* {group} {k}: {_ci(v)}")
    for name, d in out["extra_paired"].items():
        for k, v in d.items():
            lines.append(f"* {name} {k}: {_ci(v)}")
    lines += ["", f"P6: {json.dumps(out['P6_impossibility'])}",
              f"P7 (common_mode false-claim rate, u6): {json.dumps(out['P7_common_mode_false_rate_u6'])}", "",
              f"Checks: {json.dumps(out['checks'])}", f"Blocked tasks (intake): {json.dumps(out['blocked_tasks'])}",
              f"Wall time {out['wall_seconds']} s.", ""]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", action="store_true", help="development preview on DEV_SEEDS (printed, not reported)")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--tasks", type=int, default=TASKS)
    ap.add_argument("--out")
    ap.add_argument("--markdown")
    args = ap.parse_args()
    seeds = DEV_SEEDS if args.dev else EVAL_SEEDS
    out = driver(seeds, args.jobs, args.tasks)
    text = markdown(out)
    if args.dev or not args.out:
        print(text)
        return
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1, sort_keys=True)
    with open(args.markdown, "w") as f:
        f.write(text)
    for path in (args.out, args.markdown):
        print(path, hashlib.sha256(open(path, "rb").read()).hexdigest())
    print(json.dumps(out["hypotheses"]), out["wall_seconds"], file=sys.stderr)


if __name__ == "__main__":
    os.environ.setdefault("PYTHONHASHSEED", "0")
    main()
