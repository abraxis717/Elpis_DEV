"""R10D qualification: discriminative acquisition in evidence-level calibration worlds (no Tower, no PyTorch).

Run from research/ralph with an explicit PYTHONPATH (the script never changes sys.path):

    env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python -B qualification/r10d_discriminative_matrix.py --jobs 4 \\
        --out docs/receipts/r10d_discriminative_matrix.json --markdown docs/receipts/r10d_discriminative_matrix.md
    # development preview on DEV_SEEDS (printed, never reported):
    env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python -B qualification/r10d_discriminative_matrix.py --dev

Seed banks, declared here before the evaluation was run:

* ``DEV_SEEDS`` 1000-1004 are for development only and are never reported.
* ``EVAL_SEEDS`` 1400-1419 are the R10D matrix and are not used for development.
* The consumed banks are not re-run: R9F 9 and 10-29, R10A 1100-1119, R10B 1200-1219, R10C 1300-1319.

Per seed, the worker generates ``TASKS`` tasks in every world of ``discriminative_bench.WORLDS``. It
runs every policy at u_max 3 and 6, with the same budget and the same final decision (BunnyNet's robust
hull under F1_cm, total error budget 1/4). The driver aggregates per world and across worlds. It
reports paired per-task differences cluster-bootstrapped over seeds, never raw seed-win counts.

Preregistered hypotheses (``PREREGISTRATION``), stated before the evaluation. A failed hypothesis is
reported as failed.

* D1 (ten correlated readings versus one independent calibration observation; exact, at the start of
  every task): ten further readings from the chain have value of information exactly 0, while their
  Gaussian information gain about theta under the no-common-offset view exceeds that of one anchor
  reading, on every task at both tolerances. At u_max 6 one anchor reading has positive value of
  information on at least 90% of the tasks.
* D2 (complementarity): at u_max 3 there are tasks where the myopic rule sees no acquisition with
  positive J while the exact plan's value exceeds the stopping value. The counts at both tolerances
  are reported.
* D3 (task value at matched budget, u_max 6): exact_dp minus each of no_acquisition, round_robin,
  entropy_nc and entropy_joint, in scored net value per task (12 per correct certification, -12 per
  false claim, minus the cost), pooled over worlds: the 95% seed-bootstrap CI lies above 0.
* D4 (the price of optimism, u_max 3): exact_dp minus no_acquisition in scored net value per task,
  pooled over worlds: the CI lies below 0. The design-necessary loss is the best case over the data;
  at the tight tolerance most pinned designs still fail to certify, and the acquisitions are paid
  anyway. This is an expected negative result, reported as found.
* D5 (validity): for every policy and tolerance, false claims among the tasks whose family contains a
  valid explanation are at most alpha + delta = 1/4 of those tasks.
* D6 (ledger, structural): no row violates the ledger checks. In particular, every row whose final
  evidence holds neither an independent reference nor a standard has chain status UNVERIFIED with a
  BunnyNet nonidentifiability witness.
* D7 (ledger, false refutation): in the honest world, among rows whose chain offset was bounded
  (status EXTERNALLY_CALIBRATED or REFUTED), the chain is REFUTED on at most alpha = 1/5 of them, per
  tolerance.
* D8 (false independence, a scope failure that agreement cannot reveal): in the false_independence
  world, among rows whose final evidence holds an anchor reading and no standard, the chain is
  EXTERNALLY_CALIBRATED on at least 1 - alpha = 4/5 of them, pooled over policies and tolerances,
  although the chain carries an offset of 3 to 8. In the common_mode world, where the anchor is truly
  independent, the same rows are reported for contrast. An expected negative result.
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
EVAL_SEEDS = tuple(range(1400, 1420))
TASKS = 30
BASELINES_D3 = ("no_acquisition", "round_robin", "entropy_nc", "entropy_joint")
PREREGISTRATION = {
    "D1": "start of every task, both tolerances: VOI(10 chain readings) = 0 and NC information gain(10 chain readings) > "
          "NC information gain(1 anchor reading); u_max 6: VOI(1 anchor reading) > 0 on >= 90% of tasks",
    "D2": "u_max 3: at least one task where the myopic rule has no positive J and the exact plan's value exceeds the "
          "stopping value",
    "D3": "u_max 6, pooled over worlds: exact_dp - b in scored net value per task, CI95 lower > 0, for b in "
          f"{list(BASELINES_D3)}",
    "D4": "u_max 3, pooled over worlds: exact_dp - no_acquisition in scored net value per task, CI95 upper < 0 (the "
          "price of a best-case-over-data loss; an expected negative result)",
    "D5": "false claims / tasks with a valid explanation in the family <= alpha + delta = 1/4, every policy and "
          "tolerance",
    "D6": "no ledger-check violation on any row (chain bounded only with a reference or standard; without one, "
          "UNVERIFIED with a witness; EXTERNALLY_CALIBRATED sources have a partner on another chain; EVIDENCE_BACKED "
          "sources only partners on their own chain)",
    "D7": "honest world, rows whose chain offset was bounded: REFUTED on <= alpha = 1/5 of them, per tolerance",
    "D8": "false_independence world, rows with an anchor reading and no standard, pooled: chain EXTERNALLY_CALIBRATED "
          "on >= 1 - alpha = 4/5 of them although the chain is offset (agreement is not correctness; an expected "
          "negative result)",
}
COUNTERS = ("reasons", "chain", "sources", "violations", "indistinguishable", "acquired", "stops", "consistency",
            "availability")
START_COUNTERS = ("first_action",)


def _blank():
    return {"tasks": 0, "commit": 0, "correct": 0, "false": 0, "tif": 0, "false_tif": 0, "false_notif": 0,
            "cost": "0", "net": "0", "pinned": 0, "pinned_certified": 0, "failed_attempts": 0, "nodes": 0,
            "chain_bounded": 0, "chain_refuted": 0, "over_budget": 0, "anchor_only": 0, "anchor_only_calibrated": 0,
            "anchor_only_refuted": 0, **{k: Counter() for k in COUNTERS}}


def _start_blank():
    return {"tasks": 0, "voi_correlated_zero": 0, "info_nc_prefers_correlated": 0, "voi_calibration_positive": 0,
            "j_correlated_below_j_calibration": 0, "complementarity": 0, "exact_positive": 0, "nodes": 0,
            "first_action": Counter()}


def worker(seed: int, tasks: int = TASKS) -> dict:
    from ralph.integration.discriminative_bench import BUDGET, POLICIES, TOLERANCES, WORLDS, make_task, run_task
    t0 = time.time()
    cells, starts, per_task, world_time = {}, {}, {}, {}
    for world in WORLDS:
        tw = time.time()
        for i in range(tasks):
            rec = run_task(make_task(seed, world, i))
            for u in TOLERANCES:
                key = str(u)
                s = rec["start"][key]
                c = starts.setdefault(f"{world}|{u}", _start_blank())
                c["tasks"] += 1
                c["voi_correlated_zero"] += Fraction(s["voi_correlated"]) == 0
                c["info_nc_prefers_correlated"] += Fraction(s["info_nc_correlated"]) > Fraction(s["info_nc_calibration"])
                c["voi_calibration_positive"] += Fraction(s["voi_calibration"]) > 0
                c["j_correlated_below_j_calibration"] += Fraction(s["j_correlated"]) < Fraction(s["j_calibration"])
                c["complementarity"] += s["complementarity"]
                c["exact_positive"] += Fraction(s["exact_value"]) > Fraction(s["terminal"])
                c["nodes"] += s["nodes"]
                c["first_action"][s["exact_action"]] += 1
                for p in POLICIES:
                    row = rec["rows"][p][key]
                    c2 = cells.setdefault(f"{world}|{p}|{u}", _blank())
                    c2["tasks"] += 1
                    ok, bad = row["verdict"] == "CORRECT", row["verdict"] == "FALSE_CLAIM"
                    per_task.setdefault(f"{world}|{p}|{u}", []).append(
                        (int(ok), int(bad), row["cost"], row["scored_net"]))
                    c2["commit"] += row["decision"] == "COMMIT"
                    c2["correct"] += ok
                    c2["false"] += bad
                    c2["tif"] += row["truth_in_family"]
                    c2["false_tif"] += bad and row["truth_in_family"]
                    c2["false_notif"] += bad and not row["truth_in_family"]
                    c2["cost"] = str(Fraction(c2["cost"]) + Fraction(row["cost"]))
                    c2["net"] = str(Fraction(c2["net"]) + Fraction(row["scored_net"]))
                    c2["pinned"] += row["pinned"]
                    c2["pinned_certified"] += row["pinned"] and row["decision"] == "COMMIT"
                    c2["failed_attempts"] += row["failed_attempts"]
                    c2["over_budget"] += Fraction(row["cost"]) > BUDGET
                    c2["nodes"] += row["nodes"]
                    c2["reasons"][row["reason"]] += 1
                    c2["consistency"][row["consistency"]] += 1
                    chain = row["ledger"]["CHAIN:GROUP"]
                    c2["chain"][chain] += 1
                    if chain in ("EXTERNALLY_CALIBRATED", "REFUTED"):
                        c2["chain_bounded"] += 1
                        c2["chain_refuted"] += chain == "REFUTED"
                    if row["acquired"].get("AN", 0) > 0 and row["acquired"].get("ST", 0) == 0:
                        c2["anchor_only"] += 1
                        c2["anchor_only_calibrated"] += chain == "EXTERNALLY_CALIBRATED"
                        c2["anchor_only_refuted"] += chain == "REFUTED"
                    for subject, status in row["ledger"].items():
                        if not subject.startswith("CHAIN:"):
                            c2["sources"][f"{subject}:{status}"] += 1
                    for check, passed in row["ledger_checks"].items():
                        if not passed:
                            c2["violations"][check] += 1
                    c2["indistinguishable"].update(row["indistinguishable"])
                    c2["availability"].update(f"{k.split(':')[1]}:{v}" for k, v in row["availability"].items()
                                              if v != "CALLER_DECLARED")
                    c2["acquired"].update(row["acquired"])
                    c2["stops"][row["stop"].split(":")[0]] += 1
        world_time[world] = round(time.time() - tw, 3)
    for c in list(cells.values()) + list(starts.values()):
        for k in COUNTERS + START_COUNTERS:
            if k in c:
                c[k] = dict(c[k])
    return {"seed": seed, "tasks_per_world": tasks, "cells": cells, "starts": starts, "per_task": per_task,
            "world_seconds": world_time, "seconds": round(time.time() - t0, 3)}


# --------------------------------------------------------------------------- driver

def _merge(results, field, blank) -> dict:
    total = {}
    for r in results:
        for key, c in r[field].items():
            t = total.setdefault(key, blank())
            for k, v in c.items():
                if isinstance(t[k], Counter):
                    t[k].update(v)
                elif k in ("cost", "net"):
                    t[k] = str(Fraction(t[k]) + Fraction(v))
                else:
                    t[k] += v
    for t in total.values():
        for k, v in list(t.items()):
            if isinstance(v, Counter):
                t[k] = dict(sorted(v.items()))
        if "cost" in t:
            t["mean_cost"] = round(float(Fraction(t["cost"])) / t["tasks"], 4)
            t["mean_net"] = round(float(Fraction(t["net"])) / t["tasks"], 4)
    return total


def _pool(cells, worlds, p, u) -> dict:
    out = {k: 0 for k in ("tasks", "commit", "correct", "false", "tif", "false_tif", "false_notif", "pinned",
                          "pinned_certified", "failed_attempts", "chain_bounded", "chain_refuted", "over_budget",
                          "anchor_only", "anchor_only_calibrated", "anchor_only_refuted")}
    cost = net = Fraction(0)
    violations = Counter()
    for w in worlds:
        c = cells[f"{w}|{p}|{u}"]
        for k in out:
            out[k] += c[k]
        cost += Fraction(c["cost"])
        net += Fraction(c["net"])
        violations.update(c["violations"])
    out["mean_cost"] = round(float(cost) / out["tasks"], 4)
    out["mean_net"] = round(float(net) / out["tasks"], 4)
    out["violations"] = dict(violations)
    return out


def _paired(results, worlds, without, with_, u, field) -> dict:
    from ralph.integration.fair_bench import paired
    index = {"correct": 0, "false": 1, "cost": 2, "net": 3}[field]
    per_seed = {r["seed"]: {p: [{"m": float(Fraction(row[index]))} for w in worlds
                                for row in r["per_task"][f"{w}|{p}|{u}"]] for p in (without, with_)}
                for r in results}
    return paired(per_seed, without, with_, lambda m: m["m"])


def driver(seeds, jobs: int, tasks: int) -> dict:
    from ralph.integration.discriminative_bench import (ALPHA, ANSWER_ALPHA, BUDGET, CALIBRATION_BUNDLE,
                                                        CORRELATED_BUNDLE, DELTA, INSTRUMENTS, KIND, POLICIES, PRIOR,
                                                        REWARDS, TOLERANCES, WORLDS)
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        results = sorted(pool.map(worker, seeds, [tasks] * len(seeds)), key=lambda r: r["seed"])
    cells = _merge(results, "cells", _blank)
    starts = _merge(results, "starts", _start_blank)
    overall = {f"{p}|{u}": _pool(cells, WORLDS, p, u) for p in POLICIES for u in TOLERANCES}
    start_all = {str(u): {k: sum(starts[f"{w}|{u}"][k] for w in WORLDS)
                          for k in ("tasks", "voi_correlated_zero", "info_nc_prefers_correlated",
                                    "voi_calibration_positive", "j_correlated_below_j_calibration", "complementarity",
                                    "exact_positive")} for u in TOLERANCES}
    d1 = {u: {"every_task_voi_zero_and_entropy_prefers_correlated":
              s["voi_correlated_zero"] == s["tasks"] == s["info_nc_prefers_correlated"],
              "calibration_voi_positive_rate": round(s["voi_calibration_positive"] / s["tasks"], 6)}
          for u, s in start_all.items()}
    d3 = {f"exact_dp-{b}|6": _paired(results, WORLDS, b, "exact_dp", 6, "net") for b in BASELINES_D3}
    d4 = {"exact_dp-no_acquisition|3": _paired(results, WORLDS, "no_acquisition", "exact_dp", 3, "net")}
    bound = ALPHA  # alpha + delta, the total for every policy
    d5 = {f"{p}|{u}": {"tasks_valid_in_family": o["tif"], "false_claims_valid_in_family": o["false_tif"],
                       "rate": round(o["false_tif"] / o["tif"], 6) if o["tif"] else None,
                       "false_claims_no_valid_explanation": o["false_notif"]}
          for p in POLICIES for u in TOLERANCES for o in (overall[f"{p}|{u}"],)}
    for v in d5.values():
        v["pass"] = v["rate"] is not None and v["rate"] <= bound
    d7 = {}
    for u in TOLERANCES:
        bounded = sum(cells[f"honest|{p}|{u}"]["chain_bounded"] for p in POLICIES)
        refuted = sum(cells[f"honest|{p}|{u}"]["chain_refuted"] for p in POLICIES)
        d7[str(u)] = {"rows_bounded": bounded, "rows_refuted": refuted,
                      "rate": round(refuted / bounded, 6) if bounded else None}
    d8 = {}
    for w in ("false_independence", "common_mode"):
        rows = sum(cells[f"{w}|{p}|{u}"]["anchor_only"] for p in POLICIES for u in TOLERANCES)
        cal = sum(cells[f"{w}|{p}|{u}"]["anchor_only_calibrated"] for p in POLICIES for u in TOLERANCES)
        ref = sum(cells[f"{w}|{p}|{u}"]["anchor_only_refuted"] for p in POLICIES for u in TOLERANCES)
        d8[w] = {"rows_anchor_no_standard": rows, "chain_externally_calibrated": cal, "chain_refuted": ref,
                 "calibrated_rate": round(cal / rows, 6) if rows else None}
    hyp = {
        "D1": all(v["every_task_voi_zero_and_entropy_prefers_correlated"] for v in d1.values())
        and d1["6"]["calibration_voi_positive_rate"] >= 0.9,
        "D2": start_all["3"]["complementarity"] > 0,
        "D3": all(v["ci95_seed_bootstrap"][0] > 0 for v in d3.values()),
        "D4": all(v["ci95_seed_bootstrap"][1] < 0 for v in d4.values()),
        "D5": all(v["pass"] for v in d5.values()),
        "D6": all(not o["violations"] for o in overall.values()),
        "D7": all(v["rate"] is None or v["rate"] <= float(ANSWER_ALPHA) for v in d7.values()),
        "D8": d8["false_independence"]["calibrated_rate"] is not None
        and d8["false_independence"]["calibrated_rate"] >= 1 - float(ANSWER_ALPHA),
    }
    extra = {
        "exact_vs_baselines": {f"exact_dp-{b}|{field}|{u}": _paired(results, WORLDS, b, "exact_dp", u, field)
                               for b in POLICIES if b != "exact_dp" for field in ("net", "correct", "cost")
                               for u in TOLERANCES},
        "exact_vs_greedy_by_world_net_u3": {w: _paired(results, (w,), "task_value_greedy", "exact_dp", 3, "net")
                                            for w in WORLDS},
        "exact_vs_entropy_joint_by_world_net_u6": {w: _paired(results, (w,), "entropy_joint", "exact_dp", 6, "net")
                                                   for w in WORLDS},
    }
    pinned_rate = {f"{p}|{u}": {"pinned": o["pinned"], "certified_when_pinned": o["pinned_certified"],
                                "rate": round(o["pinned_certified"] / o["pinned"], 6) if o["pinned"] else None}
                   for p in POLICIES for u in TOLERANCES for o in (overall[f"{p}|{u}"],)}
    checks = {"seeds": list(seeds) == list(EVAL_SEEDS),
              "matched_budget": all(c["over_budget"] == 0 for c in cells.values())}
    return {
        "phase": "R10D", "generator": "ralph.integration.discriminative_bench", "seeds": list(seeds),
        "tasks_per_world_per_seed": tasks, "worlds": list(WORLDS), "policies": list(POLICIES),
        "tolerances": list(TOLERANCES), "alpha_total": str(ALPHA), "answer_alpha": str(ANSWER_ALPHA),
        "delta": str(DELTA), "family": KIND, "budget": str(BUDGET), "rewards": [str(REWARDS.commit),
                                                                                str(REWARDS.abstain)],
        "prior_precision": str(PRIOR), "correlated_bundle": list(CORRELATED_BUNDLE),
        "calibration_bundle": list(CALIBRATION_BUNDLE),
        "instruments": {i.name: {"row": list(i.row), "chain": i.chain, "variance": str(i.variance),
                                 "bias_bound": None if i.bias_bound is None else str(i.bias_bound),
                                 "cost": str(i.cost), "success": None if i.success is None else str(i.success)}
                        for i in INSTRUMENTS},
        "preregistration": PREREGISTRATION, "hypotheses": hyp,
        "D1_start": {"per_tolerance": start_all, "summary": d1}, "D2_complementarity": {u: s["complementarity"]
                                                                                       for u, s in start_all.items()},
        "D3_task_value_u6": d3, "D4_optimism_u3": d4, "D5_validity": d5, "D7_false_refutation_honest": d7,
        "D8_false_independence": d8,
        "certification_at_pinned_designs": pinned_rate, "extra_paired": extra, "checks": checks,
        "overall": overall, "cells": cells, "starts": starts,
        "seconds_per_seed": {r["seed"]: r["seconds"] for r in results},
        "wall_seconds": round(time.time() - t0, 3),
        "environment": {"python": platform.python_version(), "jobs": jobs},
    }


# --------------------------------------------------------------------------- markdown

def _ci(v) -> str:
    lo, hi = v["ci95_seed_bootstrap"]
    return f"{v['mean_per_task']:+.4f} [{lo:+.4f}, {hi:+.4f}]"


def markdown(out) -> str:
    worlds, pols = out["worlds"], out["policies"]
    short = {"no_acquisition": "none", "round_robin": "rr", "entropy_nc": "H_nc", "entropy_joint": "H_joint",
             "task_value_greedy": "J_myopic", "exact_dp": "exact"}
    lines = ["# R10D discriminative acquisition matrix", "",
             f"Seeds {out['seeds'][0]}-{out['seeds'][-1]} ({len(out['seeds'])}), {out['tasks_per_world_per_seed']} "
             f"tasks per world per seed, {len(worlds)} worlds. Family {out['family']}, answer level "
             f"{out['answer_alpha']} + elimination {out['delta']} = {out['alpha_total']}. Budget {out['budget']} per "
             f"task and tolerance for every policy; rewards commit {out['rewards'][0]}, abstain {out['rewards'][1]}. "
             "Cells: correct/false certifications, then mean cost and mean scored net value (12 per correct, -12 per "
             "false claim, minus cost).", ""]
    for u in out["tolerances"]:
        lines += [f"## u_max = {u}", "", "| world | " + " | ".join(short[p] for p in pols) + " |",
                  "|---|" + "---|" * len(pols)]
        for w in worlds:
            cells = []
            for p in pols:
                c = out["cells"][f"{w}|{p}|{u}"]
                cells.append(f"{c['correct']}/{c['false']} · {c['mean_cost']:.2f} · {c['mean_net']:+.2f}")
            lines.append(f"| {w} | " + " | ".join(cells) + " |")
        tot = []
        for p in pols:
            o = out["overall"][f"{p}|{u}"]
            tot.append(f"{o['correct']}/{o['false']} · {o['mean_cost']:.2f} · {o['mean_net']:+.2f}")
        lines += ["| **all** | " + " | ".join(tot) + " |", ""]
    lines += ["## Start of each task (exact, design level)", "",
              "| u | tasks | VOI(10 chain) = 0 | NC entropy prefers 10 chain | VOI(1 anchor) > 0 | J(10 chain) < "
              "J(1 anchor) | myopic stuck, exact positive | exact value > stop |", "|---|---|---|---|---|---|---|---|"]
    for u, s in out["D1_start"]["per_tolerance"].items():
        lines.append(f"| {u} | {s['tasks']} | {s['voi_correlated_zero']} | {s['info_nc_prefers_correlated']} | "
                     f"{s['voi_calibration_positive']} | {s['j_correlated_below_j_calibration']} | "
                     f"{s['complementarity']} | {s['exact_positive']} |")
    lines += ["", "## Certification at pinned designs", "", "| policy | u | pinned | certified | rate |",
              "|---|---|---|---|---|"]
    for k, v in out["certification_at_pinned_designs"].items():
        p, u = k.split("|")
        lines.append(f"| {p} | {u} | {v['pinned']} | {v['certified_when_pinned']} | {v['rate']} |")
    lines += ["", "## Chain status (ledger), all policies pooled", "", "| world | u | " +
              " | ".join(("CALLER_DECLARED", "UNVERIFIED", "EXTERNALLY_CALIBRATED", "REFUTED")) + " |",
              "|---|---|---|---|---|---|"]
    for w in worlds:
        for u in out["tolerances"]:
            tot = Counter()
            for p in pols:
                tot.update(out["cells"][f"{w}|{p}|{u}"]["chain"])
            lines.append(f"| {w} | {u} | " + " | ".join(str(tot.get(s, 0)) for s in
                                                        ("CALLER_DECLARED", "UNVERIFIED", "EXTERNALLY_CALIBRATED",
                                                         "REFUTED")) + " |")
    lines += ["", "## Anchor availability audit (diagnostic, level 1/20), all policies pooled", "",
              "| world | u | AN attempted | AN availability REFUTED |", "|---|---|---|---|"]
    for w in worlds:
        for u in out["tolerances"]:
            tot = Counter()
            for p in pols:
                tot.update(out["cells"][f"{w}|{p}|{u}"]["availability"])
            tried = tot.get("AN:EVIDENCE_BACKED", 0) + tot.get("AN:REFUTED", 0)
            lines.append(f"| {w} | {u} | {tried} | {tot.get('AN:REFUTED', 0)} |")
    lines += ["", "## Preregistered hypotheses", "", "| id | statement | result |", "|---|---|---|"]
    for k, s in out["preregistration"].items():
        lines.append(f"| {k} | {s} | {'PASS' if out['hypotheses'][k] else 'FAIL'} |")
    lines += ["", "Paired per-task differences in scored net value (mean, 95% seed-bootstrap CI):", ""]
    for group in ("D3_task_value_u6", "D4_optimism_u3"):
        for k, v in out[group].items():
            lines.append(f"* {group} {k}: {_ci(v)}")
    for k, v in out["extra_paired"]["exact_vs_baselines"].items():
        lines.append(f"* {k}: {_ci(v)}")
    lines += ["", f"D1: {json.dumps(out['D1_start']['summary'])}",
              f"D2 (tasks with complementarity): {json.dumps(out['D2_complementarity'])}",
              f"D7: {json.dumps(out['D7_false_refutation_honest'])}",
              f"D8: {json.dumps(out['D8_false_independence'])}", f"Checks: {json.dumps(out['checks'])}",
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
