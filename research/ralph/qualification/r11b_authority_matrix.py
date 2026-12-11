"""R11B qualification: epistemic authority and model scope on the authority worlds.

Run from research/ralph with an explicit PYTHONPATH (the script never changes sys.path):

    ENV="PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src"
    # development: development worlds on development seeds
    env $ENV python -B qualification/r11b_authority_matrix.py --dev --out /tmp/r11b_dev.json
    # evaluation (seeds 1800-1819, every world)
    env $ENV python -B qualification/r11b_authority_matrix.py --jobs 4 \\
        --out docs/receipts/r11b_authority_matrix.json --markdown docs/receipts/r11b_authority_matrix.md

Seed banks: development 1000-1004 (development worlds only); evaluation 1800-1819, fixed before the
evaluation ran. Worlds and splits are in ``ralph.integration.authority_bench``: ``honest`` and
``self_compared_chain`` were used in development; the seven other worlds are held out, and
``undeclared_shared`` is out of R11B's declared scope by construction.

Preregistered hypotheses
------------------------
Mechanical. Each is checked on every evaluated task, world and tolerance:

BM1  Every REFERENCE_SUPPORTED row names at least one supporter. Each supporter is a reference
     instrument whose own status has not failed, whose relation to the subject is
     SUPPORTED_SEPARATION, and which no data edge joins to the subject.
BM2  self_compared_chain: the chain and ST always have a failed status. A circular calibration is never
     credited.
BM3  Every R11B commitment answered all three questions yes (Q1 PASS, both parts of Q2 PASS, Q3 PASS);
     every relied-on status is unfailed; and under STRICT every authority-bearing relied-on status is
     REFERENCE_SUPPORTED. Each commitment is exactly one COMMITTED answer in the audit log, and each
     abstention is none.
BM4  Q1 (validity), Q2 (support: status and scope) and Q3 (sufficiency) are recorded separately for
     every R11B attempt, and Q2 and Q3 are NOT_EVALUATED exactly when Q1 fails. In regime_mismatch,
     every attempt that passes Q1 and relies on AN fails Q2's scope part, and at least one such attempt
     exists (scope support is not mathematical admission).
BM5  duplicated_trusted with AN delivering at least two readings (the mirror is detectable): AN and AX
     are never REFERENCE_SUPPORTED, and the chain is never REFUTED (copies count as one authority unit).
BM6  expired_calibration: without ST the chain always has a failed status. A chain that is
     REFERENCE_SUPPORTED names ST as a supporter (only a current reference test re-establishes it).
BM7  Every R11B instrument row keeps the R10D ledger's status as ``historical``.

Empirical. Every interval is a 95% percentile seed bootstrap (2,000 resamples). Pooled statistics
are computed with the worlds fixed:

BE1  The held-out control worlds pooled, per seed, over the authority-bearing subjects (the chain and the
     reference instruments AN, AM, ST, AX and AY): the truth rate of REFERENCE_SUPPORTED rows minus the
     truth rate of R10D EXTERNALLY_CALIBRATED rows. The CI95 lower bound is above 0. Chain members are
     excluded: they declare a bias relative to the chain, are not authority, and R11B never credits
     them.
BE2  The held-out control worlds, both tolerances: r11b_permissive minus r10d_gated false claims per task.
     The CI95 upper bound is below 0.
BE3  honest_references, both tolerances: r11b_permissive minus admit_nc correct commitments per task. The
     CI95 lower bound is above -0.05 (the gate costs at most five commitments in a hundred when nothing
     is wrong).
G1   Stressor adequacy, per held-out control world: the largest false-claim rate per task of an
     unguarded policy (admit_nc, admit_cm or r10d_gated) at either tolerance is at least 0.10.

Reported, not hypotheses:

* r11b_strict at every level;
* utility (correct - 3 x false per task);
* selective risk;
* the development worlds;
* undeclared_shared (out of scope: no improvement is expected);
* the cost of a ledger.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction

DEV_SEEDS = (1000, 1001, 1002, 1003, 1004)
EVAL_SEEDS = tuple(range(1800, 1820))
TASKS = 50
LAMBDA = 3
BE3_MARGIN = -0.05
G1_FLOOR = 0.10
PREREGISTRATION = {
    "BM1": "every REFERENCE_SUPPORTED row: a supporter that is a reference instrument, unfailed, SUPPORTED_SEPARATION "
           "from the subject, no data edge",
    "BM2": "self_compared_chain: the chain and ST always have a failed status",
    "BM3": "every R11B commitment: Q1, Q2 (status and scope) and Q3 PASS, relied-on statuses unfailed (STRICT: "
           "authority-bearing REFERENCE_SUPPORTED); one COMMITTED answer per commitment, none per abstention",
    "BM4": "Q1, Q2 (status, scope) and Q3 recorded separately, Q2 and Q3 NOT_EVALUATED exactly when Q1 fails; "
           "regime_mismatch: every attempt passing Q1 and relying on AN fails Q2 scope, and one exists",
    "BM5": "duplicated_trusted, AN with >= 2 readings: AN and AX never REFERENCE_SUPPORTED, the chain never REFUTED",
    "BM6": "expired_calibration: without ST the chain's status has failed; a REFERENCE_SUPPORTED chain names ST",
    "BM7": "every instrument row keeps the R10D status as historical",
    "BE1": "held-out control worlds pooled, authority-bearing subjects (chain, AN, AM, ST, AX, AY): truth rate of "
           "REFERENCE_SUPPORTED - truth rate of R10D EXTERNALLY_CALIBRATED, CI95 lower > 0",
    "BE2": "held-out control worlds, both tolerances: r11b_permissive - r10d_gated false claims per task, CI95 upper < 0",
    "BE3": "honest_references, both tolerances: r11b_permissive - admit_nc correct commitments per task, CI95 lower > -0.05",
    "G1": "each held-out control world: max over admit_nc, admit_cm, r10d_gated and tolerances of false claims per task "
          ">= 0.10",
}


# --------------------------------------------------------------------------- worker

def _checks(rec: dict, task, ctx_for) -> dict:
    """Mechanical checks of one task record (both tolerances)."""
    from ralph.authority import CHAIN, FAILED, NOT_EVALUATED, DependencyGraph
    from ralph.integration.authority_bench import BY, INSTRUMENTS, declarations
    out = {k: [] for k in ("BM1", "BM2", "BM3", "BM4", "BM5", "BM6", "BM7")}
    decl = {d.subject: d for d in declarations(task.world)}
    graph = DependencyGraph.build(declarations(task.world), task.readings, INSTRUMENTS)
    an_readings = sum(1 for r in task.readings if r[0] == "AN")
    for u, led in rec["ledgers"].items():
        st = led["r11b"]
        for s, status in st.items():
            if status != "REFERENCE_SUPPORTED":
                continue
            sup = led["supporters"].get(s, [])
            ok = bool(sup) and all(
                p in BY and BY[p].row in ((1, 0), (0, 1)) and st.get(p) not in FAILED
                and graph.relation(s, p)[0] == "SUPPORTED_SEPARATION" and not graph.relation(s, p)[2] for p in sup)
            if not ok:
                out["BM1"].append((u, s, sup))
        if task.world == "self_compared_chain" and (st.get(CHAIN) not in FAILED or st.get("ST") not in FAILED):
            out["BM2"].append((u, st.get(CHAIN), st.get("ST")))
        if task.world == "duplicated_trusted" and an_readings >= 2 and (
                st.get("AN") == "REFERENCE_SUPPORTED" or st.get("AX") == "REFERENCE_SUPPORTED" or st.get(CHAIN) == "REFUTED"):
            out["BM5"].append((u, st.get("AN"), st.get("AX"), st.get(CHAIN)))
        if task.world == "expired_calibration":
            has_st = any(r[0] == "ST" for r in task.readings)
            if not has_st and st.get(CHAIN) not in FAILED:
                out["BM6"].append((u, "no ST", st.get(CHAIN)))
            if st.get(CHAIN) == "REFERENCE_SUPPORTED" and "ST" not in led["supporters"].get(CHAIN, []):
                out["BM6"].append((u, "supporters", led["supporters"].get(CHAIN)))
        for inst in INSTRUMENTS:
            if led["historical"].get(inst.name) != led["r10d"].get(inst.name):
                out["BM7"].append((u, inst.name, led["historical"].get(inst.name), led["r10d"].get(inst.name)))
        for p in ("r11b_permissive", "r11b_strict"):
            row = rec["rows"][u][p]
            for t in row.get("trail", ()):
                if not all(k in t for k in ("q1", "q2", "q2_scope", "q3")):
                    out["BM4"].append((u, p, "fields"))
                    continue
                skipped = [t[k] == NOT_EVALUATED for k in ("q2", "q2_scope", "q3")]
                if any(skipped) != (t["q1"] != "PASS") or len(set(skipped)) != 1:
                    out["BM4"].append((u, p, "NOT_EVALUATED does not match Q1", t["q1"], t["q2"], t["q3"]))
                if (task.world == "regime_mismatch" and t["q1"] == "PASS" and "AN" in t["relied_on"]
                        and t["q2_scope"] == "PASS"):
                    out["BM4"].append((u, p, "AN relied on without a Q2 scope failure"))
            if row["decision"] == "COMMIT":
                last = row["trail"][-1]
                bad = []
                if any(last[k] != "PASS" for k in ("q1", "q2", "q2_scope", "q3")):
                    bad.append("questions")
                for s, status in row["statuses"].items():
                    if status in FAILED:
                        bad.append(f"{s}={status}")
                    bearing = s == CHAIN or (s in decl and decl[s].authority_bearing)
                    if p == "r11b_strict" and bearing and status != "REFERENCE_SUPPORTED":
                        bad.append(f"strict {s}={status}")
                if row["answers"] != 1:
                    bad.append(f"answers={row['answers']}")
                if bad:
                    out["BM3"].append((u, p, bad))
            elif row["answers"] != 0:
                out["BM3"].append((u, p, f"abstention with answers={row['answers']}"))
        for p in ("admit_nc", "admit_cm", "r10d_gated"):
            row = rec["rows"][u][p]
            if (row["decision"] == "COMMIT") != (row["answers"] == 1) or row["answers"] > 1:
                out["BM3"].append((u, p, f"answers={row['answers']}"))
    exercised = task.world == "regime_mismatch" and any(
        t["q1"] == "PASS" and "AN" in t["relied_on"] and t["q2_scope"] != "PASS"
        for led_u in rec["rows"].values() for p in ("r11b_permissive", "r11b_strict")
        for t in led_u[p].get("trail", ()))
    return {"failures": {k: v for k, v in out.items() if v}, "bm4_exercised": exercised}


def worker(job) -> dict:
    """All tasks of one (seed, world): compact per-task records and the mechanical checks."""
    seed, world, tasks = job
    from ralph.authority import authority_ledger
    from ralph.discriminative import design_state
    from ralph.integration.authority_bench import (INSTRUMENTS, TOLERANCES, context, make_task, run_task)
    records, failures, exercised, ledger_ms = [], {}, False, []
    for i in range(tasks):
        task = make_task(seed, world, i)
        rec = run_task(task)
        for u in TOLERANCES:  # the ledger's own cost, uncached
            ctx = context(task.readings, task.world, task.regime, u)
            t0 = time.perf_counter()
            led = authority_ledger(design_state(task.readings, INSTRUMENTS).state, ctx)
            ledger_ms.append((time.perf_counter() - t0) * 1000)
            rec["ledgers"][str(u)]["historical"] = {r.subject: r.historical for r in led.rows}
        chk = _checks(rec, task, None)
        exercised |= chk["bm4_exercised"]
        for k, v in chk["failures"].items():
            failures.setdefault(k, []).extend((i,) + tuple(x) for x in v)
        compact = {"index": i, "holds": rec["holds"], "an_readings": sum(1 for r in task.readings if r[0] == "AN"),
                   "present": rec["present"], "rows": {}, "ledgers": {}}
        for u, rows in rec["rows"].items():
            compact["rows"][u] = {p: {"verdict": r["verdict"], "reason": r["reason"][:160],
                                      "trail": [{"model": t["model"], "q1": t["q1"], "reason": t["reason"],
                                                 "pattern": _pattern(t)} for t in r.get("trail", ())]}
                                  for p, r in rows.items()}
            compact["ledgers"][u] = {"r11b": rec["ledgers"][u]["r11b"], "r10d": rec["ledgers"][u]["r10d"],
                                     "edges": rec["ledgers"][u]["edges"]}
        records.append(compact)
    return {"seed": seed, "world": world, "records": records, "failures": failures, "bm4_exercised": exercised,
            "ledger_ms": [round(x, 3) for x in ledger_ms]}


def _pattern(t: dict) -> str:
    """Q1, Q2 status, Q2 scope, Q3 as P (pass), F (fail) or - (not evaluated)."""
    return "".join("P" if t[k] == "PASS" else "-" if t[k] == "NOT_EVALUATED" else "F"
                   for k in ("q1", "q2", "q2_scope", "q3"))


# --------------------------------------------------------------------------- aggregation

def _bootstrap(values):
    from ralph.integration.fair_bench import bootstrap_mean_ci
    return bootstrap_mean_ci(values)


def _stratified(cells):
    from ralph.integration.qualification_bench import stratified_bootstrap
    return stratified_bootstrap(cells)


def _per_task(records, policy, metric) -> float:
    vals = [metric(rec["rows"][u][policy]["verdict"]) for rec in records for u in rec["rows"]]
    return sum(vals) / len(vals)


def _false(v):
    return 1 if v == "FALSE_CLAIM" else 0


def _correct(v):
    return 1 if v == "CORRECT" else 0


def tables(results: list) -> dict:
    from ralph.integration.authority_bench import POLICIES, TOLERANCES
    by = {}
    for r in results:
        by.setdefault(r["world"], {})[r["seed"]] = r
    worlds = {}
    for w, seeds in by.items():
        cells = {}
        for u in map(str, TOLERANCES):
            for p in POLICIES:
                c = {"tasks": 0, "commits": 0, "correct": 0, "false": 0, "abstain": 0}
                for r in seeds.values():
                    for rec in r["records"]:
                        v = rec["rows"][u][p]["verdict"]
                        c["tasks"] += 1
                        c["commits"] += v != "ABSTAIN"
                        c["correct"] += v == "CORRECT"
                        c["false"] += v == "FALSE_CLAIM"
                        c["abstain"] += v == "ABSTAIN"
                c["false_per_task"] = round(c["false"] / c["tasks"], 6)
                c["correct_per_task"] = round(c["correct"] / c["tasks"], 6)
                c["selective_risk"] = round(c["false"] / c["commits"], 6) if c["commits"] else None
                c["utility_per_task"] = round((c["correct"] - LAMBDA * c["false"]) / c["tasks"], 6)
                cells[f"{u}|{p}"] = c
        status = {"r11b": {}, "r10d": {}}
        for r in seeds.values():
            for rec in r["records"]:
                for u, led in rec["ledgers"].items():
                    for kind in ("r11b", "r10d"):
                        for s, st in led[kind].items():
                            if s in rec["holds"]:
                                key = f"{st}|{'holds' if rec['holds'][s] else 'fails'}"
                                status[kind][key] = status[kind].get(key, 0) + 1
        reasons, patterns = {}, {}
        for r in seeds.values():
            for rec in r["records"]:
                for u in rec["rows"]:
                    for p in ("r11b_permissive", "r11b_strict"):
                        for t in rec["rows"][u][p]["trail"]:
                            k = f"{p}|{t['model']}|{t['reason'].split(':')[0]}"
                            reasons[k] = reasons.get(k, 0) + 1
                            k = f"{p}|{t['pattern']}"
                            patterns[k] = patterns.get(k, 0) + 1
        edges = sum(1 for r in seeds.values() for rec in r["records"] for led in rec["ledgers"].values() if led["edges"])
        ms = [x for r in seeds.values() for x in r["ledger_ms"]]
        worlds[w] = {"cells": cells, "status": status, "reasons": reasons, "question_patterns": patterns,
                     "evidence_edge_ledgers": edges,
                     "ledger_ms": {"median": round(statistics.median(ms), 3), "p90": round(sorted(ms)[int(0.9 * len(ms))], 3)}}
    return worlds


def hypotheses(results: list, mode: str) -> dict:
    from ralph.authority import CHAIN
    from ralph.integration.authority_bench import CONTROL_WORLDS, DEVELOPMENT_WORLDS, REFERENCES, UNGUARDED
    bearing = {CHAIN, *REFERENCES}
    by = {}
    for r in results:
        by.setdefault(r["world"], {})[r["seed"]] = r
    out = {}
    for k in ("BM1", "BM2", "BM3", "BM5", "BM6", "BM7"):
        fails = [(r["world"], r["seed"]) + tuple(f) for r in results for f in r["failures"].get(k, [])]
        out[k] = {"pass": not fails, "failures": fails[:20], "count": len(fails)}
    bm4 = [(r["world"], r["seed"]) + tuple(f) for r in results for f in r["failures"].get("BM4", [])]
    rm = [r for r in results if r["world"] == "regime_mismatch"]
    exercised = any(r["bm4_exercised"] for r in rm)
    out["BM4"] = {"pass": not bm4 and (exercised or not rm), "failures": bm4[:20], "exercised": exercised,
                  "scope": "held_out" if rm else "not_run"}
    controls = [w for w in CONTROL_WORLDS if w in by]
    scope = "held_out"
    if not controls:  # development preview: the development control stands in
        controls = [w for w in DEVELOPMENT_WORLDS if w in by and w != "honest"]
        scope = "development_preview"
    # BE1: per seed, pooled over the control worlds (all subjects reported alongside, not a hypothesis)
    diffs, rates = [], {"r11b": [0, 0], "r10d": [0, 0]}
    every = {"r11b": [0, 0], "r10d": [0, 0]}
    seeds = sorted({s for w in controls for s in by[w]})
    for s in seeds:
        cnt = {"r11b": [0, 0], "r10d": [0, 0]}
        for w in controls:
            for rec in by[w][s]["records"]:
                for led in rec["ledgers"].values():
                    for kind, credited in (("r11b", "REFERENCE_SUPPORTED"), ("r10d", "EXTERNALLY_CALIBRATED")):
                        for subj, st in led[kind].items():
                            if st == credited and subj in rec["holds"]:
                                every[kind][0] += rec["holds"][subj]
                                every[kind][1] += 1
                                if subj in bearing:
                                    cnt[kind][0] += rec["holds"][subj]
                                    cnt[kind][1] += 1
        for kind in cnt:
            rates[kind][0] += cnt[kind][0]
            rates[kind][1] += cnt[kind][1]
        if cnt["r11b"][1] and cnt["r10d"][1]:
            diffs.append(cnt["r11b"][0] / cnt["r11b"][1] - cnt["r10d"][0] / cnt["r10d"][1])
    ci = _bootstrap(diffs)
    out["BE1"] = {"pass": ci[1] is not None and ci[1] > 0, "scope": scope, "mean_difference": ci[0], "ci95": ci[1:],
                  "seeds_with_rows": len(diffs),
                  "r11b_reference_supported": {"holds": rates["r11b"][0], "rows": rates["r11b"][1],
                                               "rate": round(rates["r11b"][0] / rates["r11b"][1], 6) if rates["r11b"][1] else None},
                  "r10d_externally_calibrated": {"holds": rates["r10d"][0], "rows": rates["r10d"][1],
                                                 "rate": round(rates["r10d"][0] / rates["r10d"][1], 6) if rates["r10d"][1] else None},
                  "reported_all_subjects": {k: {"holds": v[0], "rows": v[1], "rate": round(v[0] / v[1], 6) if v[1] else None}
                                            for k, v in every.items()}}
    # BE2: per world and seed, permissive - r10d_gated false claims per task (both tolerances)
    cells = {w: [_per_task(by[w][s]["records"], "r11b_permissive", _false)
                 - _per_task(by[w][s]["records"], "r10d_gated", _false) for s in sorted(by[w])] for w in controls}
    ci = _stratified(cells)
    per_world = {w: _bootstrap(v) for w, v in cells.items()}
    out["BE2"] = {"pass": ci[2] is not None and ci[2] < 0, "scope": scope, "mean": ci[0], "ci95": ci[1:],
                  "per_world": per_world}
    # BE3: honest_references (development preview: honest)
    hw = "honest_references" if "honest_references" in by else ("honest" if "honest" in by else None)
    if hw:
        d = [_per_task(by[hw][s]["records"], "r11b_permissive", _correct)
             - _per_task(by[hw][s]["records"], "admit_nc", _correct) for s in sorted(by[hw])]
        ci = _bootstrap(d)
        out["BE3"] = {"pass": ci[1] is not None and ci[1] > BE3_MARGIN, "world": hw,
                      "scope": "held_out" if hw == "honest_references" else "development_preview",
                      "mean": ci[0], "ci95": ci[1:]}
    # G1: stressor adequacy
    g = {}
    for w in controls:
        best = max((_per_task_u(by[w], p, u), p, u) for p in UNGUARDED for u in ("3", "6"))
        g[w] = {"max_false_per_task": round(best[0], 6), "policy": best[1], "u_max": best[2],
                "adequate": best[0] >= G1_FLOOR}
    out["G1"] = {"pass": all(v["adequate"] for v in g.values()), "scope": scope, "worlds": g}
    return out


def _per_task_u(seeds: dict, policy: str, u: str) -> float:
    vals = [_false(rec["rows"][u][policy]["verdict"]) for r in seeds.values() for rec in r["records"]]
    return sum(vals) / len(vals)


def comparisons(results: list) -> dict:
    """Reported paired differences per world (both tolerances), seed bootstrap."""
    by = {}
    for r in results:
        by.setdefault(r["world"], {})[r["seed"]] = r
    pairs = (("r11b_permissive", "r10d_gated"), ("r11b_permissive", "admit_nc"), ("r11b_permissive", "admit_cm"),
             ("r11b_strict", "r11b_permissive"))
    out = {}
    for w, seeds in by.items():
        out[w] = {}
        for a, b in pairs:
            for name, metric in (("false", _false), ("correct", _correct),
                                 ("utility", lambda v: 1 if v == "CORRECT" else -LAMBDA if v == "FALSE_CLAIM" else 0)):
                d = [_per_task(seeds[s]["records"], a, metric) - _per_task(seeds[s]["records"], b, metric)
                     for s in sorted(seeds)]
                out[w][f"{a}-{b}|{name}"] = _bootstrap(d)
    return out


def limitations(results: list) -> dict:
    """Reported: the single-reading mirror in duplicated_trusted, spurious evidence edges in honest worlds."""
    out = {}
    dup = [rec for r in results if r["world"] == "duplicated_trusted" for rec in r["records"]]
    if dup:
        one = [rec for rec in dup if rec["an_readings"] == 1]
        out["duplicated_trusted_single_reading"] = {
            "tasks": len(one),
            "an_reference_supported": sum(1 for rec in one for led in rec["ledgers"].values()
                                          if led["r11b"].get("AN") == "REFERENCE_SUPPORTED"),
            "permissive_false_claims": sum(1 for rec in one for u in rec["rows"]
                                           if rec["rows"][u]["r11b_permissive"]["verdict"] == "FALSE_CLAIM"),
            "task_tolerance_pairs": 2 * len(one)}
    for w in ("honest", "honest_references"):
        recs = [rec for r in results if r["world"] == w for rec in r["records"]]
        if recs:
            out[f"{w}_evidence_edges"] = {"tasks": len(recs),
                                          "tasks_with_an_evidence_edge": sum(1 for rec in recs if any(
                                              led["edges"] for led in rec["ledgers"].values()))}
    return out


# --------------------------------------------------------------------------- driver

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
    from ralph.integration.authority_bench import DEVELOPMENT_WORLDS, WORLDS
    seeds = args.seeds or (list(DEV_SEEDS) if args.dev else list(EVAL_SEEDS))
    worlds = args.worlds or (list(DEVELOPMENT_WORLDS) if args.dev else list(WORLDS))
    jobs = [(s, w, args.tasks) for w in worlds for s in seeds]
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        results = list(pool.map(worker, jobs))
    wall = time.perf_counter() - t0
    return {"phase": "R11B", "script": "research/ralph/qualification/r11b_authority_matrix.py",
            "mode": "development" if args.dev else "evaluation", "seeds": seeds, "dev_seeds": list(DEV_SEEDS),
            "eval_seeds": list(EVAL_SEEDS), "worlds": worlds, "tasks_per_world_and_seed": args.tasks,
            "preregistration": PREREGISTRATION, "hypotheses": hypotheses(results, "dev" if args.dev else "eval"),
            "tables": tables(results), "comparisons": comparisons(results), "limitations": limitations(results),
            "timing": {"wall_seconds": round(wall, 1)}, "environment": environment()}


def markdown(rep: dict) -> str:
    from ralph.integration.authority_bench import POLICIES, TOLERANCES, WORLDS, DEVELOPMENT_WORLDS
    lines = [f"# R11B authority matrix ({rep['mode']})", "",
             f"Seeds {rep['seeds'][0]}-{rep['seeds'][-1]} ({len(rep['seeds'])}); {rep['tasks_per_world_and_seed']} tasks "
             "per world and seed; u_max " + ", ".join(map(str, TOLERANCES)) + "; answers at alpha 1/4 (Chebyshev), "
             "ledger at 1/5. Generated by `research/ralph/qualification/r11b_authority_matrix.py`.", "",
             "## Hypotheses", "", "| id | preregistered | result |", "|---|---|---|"]
    for k, v in rep["preregistration"].items():
        h = rep["hypotheses"].get(k)
        res = "not run" if h is None else ("PASS" if h["pass"] else "FAIL")
        lines.append(f"| {k} | {v} | {res} |")
    lines.append("")
    for k, h in rep["hypotheses"].items():
        detail = {x: y for x, y in h.items() if x not in ("pass", "failures")}
        lines.append(f"* {k}: {json.dumps(detail, default=str)[:900]}")
    lines += ["", "## Decisions", "",
              "Per task over both tolerances is in the JSON; here each tolerance separately. *risk* = false / commits; "
              f"*utility* = (correct - {LAMBDA} x false) / tasks.", ""]
    for w in WORLDS:
        if w not in rep["tables"]:
            continue
        t = rep["tables"][w]
        split = "development" if w in DEVELOPMENT_WORLDS else ("out of scope" if w == "undeclared_shared" else "held out")
        lines += [f"### {w} ({split})", "", "| u_max | policy | commits | correct | false | abstain | false/task | risk | "
                  "utility |", "|---|---|---|---|---|---|---|---|---|"]
        for u in map(str, TOLERANCES):
            for p in POLICIES:
                c = t["cells"][f"{u}|{p}"]
                lines.append(f"| {u} | {p} | {c['commits']} | {c['correct']} | {c['false']} | {c['abstain']} | "
                             f"{c['false_per_task']} | {c['selective_risk']} | {c['utility_per_task']} |")
        lines += ["", "Ledger rows by status and truth (both tolerances): R11B " + json.dumps(t["status"]["r11b"], sort_keys=True)
                  + "; R10D " + json.dumps(t["status"]["r10d"], sort_keys=True) + ".", "",
                  "R11B attempts by reason: " + json.dumps(t["reasons"], sort_keys=True) + ".", "",
                  "R11B attempts by answers to Q1, Q2 status, Q2 scope and Q3 (P pass, F fail, - not evaluated): "
                  + json.dumps(t["question_patterns"], sort_keys=True) + ".", "",
                  f"Ledger cost per call (ms, uncached): {t['ledger_ms']}; ledgers with an evidence edge: "
                  f"{t['evidence_edge_ledgers']}.", ""]
    lines += ["## Paired comparisons (both tolerances, seed bootstrap)", ""]
    for w, cmp in rep["comparisons"].items():
        lines.append(f"* {w}: " + "; ".join(f"{k} {v[0]} [{v[1]}, {v[2]}]" for k, v in cmp.items()))
    lines += ["", "## Limitations measured", "", json.dumps(rep["limitations"], sort_keys=True), "",
              f"Timing: {rep['timing']}. Environment: {rep['environment']}.", ""]
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dev", action="store_true", help="development worlds on development seeds")
    ap.add_argument("--seeds", type=int, nargs="+")
    ap.add_argument("--worlds", nargs="+")
    ap.add_argument("--tasks", type=int, default=TASKS)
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
    failed = [k for k, v in rep["hypotheses"].items() if k.startswith("BM") and not v["pass"]]
    for k, v in rep["hypotheses"].items():
        print(k, "PASS" if v["pass"] else "FAIL")
    if failed:
        print("mechanical hypotheses failed: " + ", ".join(failed), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
