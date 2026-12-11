"""R11A qualification: execution dispatch, the planner-free direct path and its controls.

Run from research/ralph with an explicit PYTHONPATH (the script never changes sys.path):

    ENV="PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src:../pytorch/src"
    # development preview: the development world and bank on the development seeds (printed, never reported)
    env $ENV python -B qualification/r11a_dispatch_matrix.py --dev --work /tmp/r11a_dev
    # the matrix
    env $ENV python -B qualification/r11a_dispatch_matrix.py --work /tmp/r11a --jobs 4 \\
        --out docs/receipts/r11a_dispatch_matrix.json --markdown docs/receipts/r11a_dispatch_matrix.md

Seed banks, declared here before the evaluation was run:

* ``DEV_SEEDS`` 1000-1004 are for development only and are never reported.
* ``EVAL_SEEDS`` 1700-1719 are the R11A matrix (Tower worlds and the synthetic bank) and are not used
  for development.
* The consumed banks are not re-run: R9F 9 and 10-29, and R10A-R10F 1100-1619.

What is compared
----------------
Tower worlds. These are the four R10F Tower worlds (``qualification_bench.TOWER_WORLDS``, R10F suite
streams) and ``TW_r10a_default``, the R9F suite generator with its R10A defaults on an R11A stream.
Each world and seed has ``TOWER_TASKS`` tasks at u_max 3 and 6, on a real Tower Session with random
weights, used through ``Session.select`` only.

For every task:

* ``dispatch_tower`` decides the mode of each variant, at the select cost 1/20 and at the high costs
  3/5 and 4/5, with the declared tolerance epsilon = 1/2.
* The direct variants (``direct``, ``direct_check``, ``direct_resolve``) and their controller
  counterparts run against the same Session. Each world's declared yield model is the R10F (or
  R10A) table, unchanged, and each controller variant shares one warm cache per world, seed and
  tolerance, as in R10.
* ``design_threshold`` (the R9F legacy) runs for continuity.
* The controller also runs at the two high costs, with that cost's yield model.

The direct and controller traces are compared exactly (``dispatch_bench.compare_traces``): selects
in order, evidence block ids, the live state's digest, estimate, radius, reason and verification. The
first ``MEMORY_TASKS`` tasks of each world and seed (u_max 3) also run in isolation under tracemalloc:
the direct path, and the controller from a cold cache. This gives peak and retained Python memory;
Tower tensors are outside tracemalloc.

Controls. Every fixture of ``dispatch_bench.controls()`` is dispatched with diagnostics and valued
exactly under its declared model.

Synthetic bank. For each evaluation seed, ``BANK_PER_STRATUM`` instances of each stratum of
``dispatch_bench.synthetic_spec``. Each instance is dispatched without diagnostics, and gets exact
values for the planner (V*), the dispatched policy and the baselines (always-DIRECT, one-step greedy,
cheapest-first). The terminal evaluations of the dispatch and of the planner's root search are
counted. The strata belong to one generator; they are not independent problem classes.

Splits. ``TW_alias_heavy`` is the R11A development world. The other four worlds are held out for the
empirical hypotheses. The mechanical hypotheses cover every world.

Provenance. The development checks ran before this preregistration was written:

* the controls and the bank on development seed 1000;
* the direct and controller variants on TW_alias_heavy (development seeds 1000 and 1001) and on
  TW_rich_budget (development seed 1001).

They fixed nothing but the thresholds of E2 below.

Preregistered hypotheses (``PREREGISTRATION``), stated before the evaluation
---------------------------------------------------------------------------
A failed hypothesis is reported as failed. Mechanical hypotheses (M) need zero exceptions. Empirical
hypotheses (E) are evaluated on the held-out worlds.

* M1 (planner-free hot path): every direct run reports zero planning nodes and zero new design views.
* M2 (prefix): on every task, world, tolerance and variant pair, the controller's selects are a prefix
  of the direct path's.
* M3 (same-evidence commitment): every controller commitment is a direct commitment with the same
  evidence block ids, estimate and radius.
* M4 (realized regret bound): on every task, at the base cost and at both high costs, the controller's
  declared net reward exceeds the direct path's by at most cost x the direct path's extra selects.
* M5 (verification): every commitment of either path is one COMMITTED answer in its BunnyNet audit
  log.
* M6 (controls): every control gets its expected mode and certificate or diagnostic, and no negative
  control is DIRECT.
* M7 (bank bound): every bank instance dispatched DIRECT or VERIFY has
  0 <= V* - V_dispatched <= its certificate bound, and every UNRESOLVED certificate has V* = R_a.
* M8 (routing): at the select cost 1/20 every Tower task is DIRECT (``direct``) or VERIFY (check and
  resolve) under STOPPING_RULE, with bound c x B <= 1/2. At 3/5 and 4/5 every task is DELIBERATE.
* M9 (footprint): the twin sessions differ only in ``revision_checks``, by exactly 2 per select; the
  continuation is equal; every page is a typed record.
* E1 (trace identity): in each held-out world, tolerance and variant pair, the direct and controller
  traces are identical on >= 99% of tasks.
* E2 (latency): in each held-out world, tolerance and variant pair, the direct path's mean and p90
  latency are at most half the controller's.
* E3 (memory): in each held-out world, the direct path's median tracemalloc peak is at most the
  cold-cache controller's.
* E4 (value of the DELIBERATE route): pooled over the held-out worlds and both tolerances, at select
  cost 4/5, controller - direct declared net reward per task has a seed-bootstrap CI95 lower bound
  > 0.
"""
import argparse
import gc
import hashlib
import json
import os
import platform
import random
import re
import statistics
import subprocess
import sys
import time
import tracemalloc
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction

DEV_SEEDS = (1000, 1001, 1002, 1003, 1004)
EVAL_SEEDS = tuple(range(1700, 1720))
CONSUMED = "R9F 9 and 10-29; R10A 1100-1119; R10B 1200-1219; R10C 1300-1319; R10D 1400-1419; R10E 1500-1519; " \
           "R10F 1600-1619"
TOWER_TASKS = 60
TOWER_U = (3, 6)
TOWER_ALPHA = Fraction(1, 4)
SELECT_COST = Fraction(1, 20)
HIGH_COSTS = (Fraction(3, 5), Fraction(4, 5))
TOLERANCE = Fraction(1, 2)
MEMORY_TASKS = 6
BANK_PER_STRATUM = 25
DEV_WORLD = "TW_alias_heavy"
DEFAULT_WORLD = "TW_r10a_default"
PAIRS = (("direct", "controller"), ("direct_check", "controller_check"), ("direct_resolve", "controller_resolve"))
LAMBDA = 3
CHECKS = ("same_commit", "same_offers", "prefix", "same_selects", "same_evidence", "same_state", "same_reason",
          "same_answer", "commit_on_same_evidence", "verified_both", "regret_within")
PREREGISTRATION = {
    "M1": "every direct run: zero planning nodes and zero new design views",
    "M2": "every task, world, tolerance and pair: the controller's selects are a prefix of the direct path's",
    "M3": "every controller commitment is a direct commitment with the same evidence, estimate and radius",
    "M4": "every task at cost 1/20, 3/5 and 4/5: controller net - direct net <= cost x extra direct selects",
    "M5": "every commitment of either path is one COMMITTED answer in its audit log",
    "M6": "every control gets its expected mode and certificate or diagnostic; no negative control is DIRECT",
    "M7": "every DIRECT/VERIFY bank instance: 0 <= V* - V_dispatched <= bound; every UNRESOLVED: V* = R_a",
    "M8": "cost 1/20: every Tower task DIRECT or VERIFY under STOPPING_RULE with c*B <= 1/2; 3/5 and 4/5: "
          "every task DELIBERATE",
    "M9": "twin sessions differ only in revision_checks, by 2 per select; equal continuation; typed pages",
    "E1": "each held-out world, tolerance and pair: identical traces on >= 99% of tasks",
    "E2": "each held-out world, tolerance and pair: direct mean and p90 latency <= 1/2 of the controller's",
    "E3": "each held-out world: direct median tracemalloc peak <= cold controller median peak",
    "E4": "held-out worlds, both tolerances, cost 4/5: controller - direct declared net per task, seed-bootstrap "
          "CI95 lower > 0",
}


def dump(obj) -> str:
    """Indented JSON with every list of scalars on one line."""
    text = json.dumps(obj, indent=1, default=str)
    return re.sub(r"\[\n\s*([^\[\]{}]*?)\n\s*\]", lambda m: "[" + re.sub(r",\n\s*", ", ", m.group(1)) + "]", text)


def r6(x):
    return None if x is None else round(float(x), 6)


def _mean(xs):
    xs = [float(x) for x in xs if x is not None]
    return r6(sum(xs) / len(xs)) if xs else None


def _median(xs):
    xs = [float(x) for x in xs if x is not None]
    return r6(statistics.median(xs)) if xs else None


def _p90(xs):
    xs = sorted(float(x) for x in xs if x is not None)
    return r6(xs[min(len(xs) - 1, int(0.9 * len(xs)))]) if xs else None


def bootstrap(values, resamples: int = 2000, seed: int = 0):
    """Percentile bootstrap of the mean over clusters (one value per cluster). Deterministic."""
    values = [float(v) for v in values]
    if not values:
        return None, None, None
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(resamples))
    return r6(sum(values) / n), r6(means[int(0.025 * resamples)]), r6(means[min(resamples - 1, int(0.975 * resamples))])


# --------------------------------------------------------------------------- Tower

def _worlds() -> dict:
    from ralph.integration.qualification_bench import TOWER_WORLDS
    out = {name: {"split": "development" if name == DEV_WORLD else "held_out", "note": w.note,
                  "config": {k: str(v) for k, v in w.suite_kwargs().items()}, "table": "R10F"}
           for name, w in TOWER_WORLDS.items()}
    out[DEFAULT_WORLD] = {"split": "held_out", "note": "the R9F suite generator with its R10A defaults (budget 4)",
                          "config": {"select_budget": "4", "p_fault": "7/20", "p_alias": "2/5", "p_chain": "1/4",
                                     "p_mirror": "3/10", "p_conflict": "1/20"}, "table": "R10A"}
    return out


def suite_seed(name: str, seed: int) -> int:
    if name == DEFAULT_WORLD:
        return int.from_bytes(hashlib.sha256(f"R11A:{name}:{seed}".encode()).digest()[:6], "big")
    from ralph.integration.qualification_bench import tower_suite_seed
    return tower_suite_seed(name, seed)


def _suites(name: str, seed: int, tasks: int) -> dict:
    from ralph.integration.active_bench import make_suite
    from ralph.integration.qualification_bench import TOWER_WORLDS
    kwargs = {} if name == DEFAULT_WORLD else TOWER_WORLDS[name].suite_kwargs()
    suites = {u: make_suite(suite_seed(name, seed), tasks, u_max=u, alpha=TOWER_ALPHA, **kwargs) for u in TOWER_U}
    if any(s.pages != suites[TOWER_U[0]].pages for s in suites.values()):
        raise SystemExit("the tolerance must not change the archive")
    return suites


def _models(name: str) -> dict:
    from ralph.integration.r10a_yield_table import TABLE as R10A_TABLE
    from ralph.integration.r10f_yield_tables import DEV_SEEDS as TABLE_SEEDS, TABLES
    from ralph.integration.tower_host import yield_model_from_table
    table = R10A_TABLE if name == DEFAULT_WORLD else TABLES[name]
    origin = "R10A yield table" if name == DEFAULT_WORLD else f"R10F yield table of {name}"
    return {c: yield_model_from_table(table, c, provenance=f"{origin}: exhaustive-retrieval deliveries on development "
                                                           f"seeds {TABLE_SEEDS}; select cost {c}")
            for c in (SELECT_COST,) + HIGH_COSTS}


def _tower():
    import torch
    from elpis_tower.architectures.hybrid import Tower
    from r9f_active_matrix import GEOMETRY
    torch.manual_seed(7)
    return Tower(GEOMETRY, mode="DENSE_ACTIVE", target=300000, seed=3).eval()


def _sessions(m, suite, twin=True):
    import torch
    from r9f_active_matrix import encode, session_pair
    archive = torch.tensor([list(b"".join(suite.pages))], dtype=torch.long)
    active = encode(b"Key " + suite.truths[0].task.entity.encode() + b" val: ")
    return session_pair(m, archive, active) if twin else (session_pair(m, archive, active)[0], None)


def _timed(fn):
    t0 = time.perf_counter()
    res = fn()
    return res, time.perf_counter() - t0


def _run(policy, session, encode, task, registry, model, cache, cost=SELECT_COST):
    """(Outcome, meta with seconds) of one policy on one task."""
    from ralph.integration.fair_bench import run_fair_policy
    from ralph.integration.tower_host import DIRECT_VARIANTS, run_direct
    if policy in DIRECT_VARIANTS:
        run, sec = _timed(lambda: run_direct(policy, session, encode, task, registry, cost=cost))
        return run.outcome, dict(run.meta, planning_nodes=run.planning_nodes,
                                 bank_views_new=run.bank_views_after - run.bank_views_before, seconds=sec)
    return run_fair_policy(policy, session, encode, task, registry, model=model, cache=cache)


def _memory(policy, session, encode, truths, registry, model) -> dict:
    """Isolated runs under tracemalloc: per-task peaks and the bytes retained after the loop (the
    controller keeps its cache, created cold here; the direct path keeps nothing)."""
    gc.collect()
    tracemalloc.start()
    base = tracemalloc.get_traced_memory()[0]
    cache, peaks, selects = {}, [], 0
    for t in truths:
        tracemalloc.reset_peak()
        cur0 = tracemalloc.get_traced_memory()[0]
        out, _ = _run(policy, session, encode, t.task, registry, model, cache)
        peaks.append(tracemalloc.get_traced_memory()[1] - cur0)
        selects += out.selects
    gc.collect()
    retained = tracemalloc.get_traced_memory()[0] - base
    tracemalloc.stop()
    del cache
    return {"peak_bytes": peaks, "retained_bytes": retained, "selects": selects}


def tower_worker(seed: int, out_path: str, worlds, tasks: int) -> None:
    import torch
    from r9f_active_matrix import continuation, encode, footprint, grammar_check
    from ralph.integration.active_bench import REGISTRY, oracle
    from ralph.integration.dispatch_bench import compare_traces, trace_record
    from ralph.integration.fair_bench import task_metrics
    from ralph.integration.tower_host import DIRECT_VARIANTS, dispatch_tower
    report = {"seed": seed, "tasks": tasks, "worlds": {}}
    m = _tower()
    with torch.no_grad():
        for name in worlds:
            t_start = time.perf_counter()
            models = _models(name)
            suites = _suites(name, seed, tasks)
            a, b = _sessions(m, suites[TOWER_U[0]])
            if footprint(a) != footprint(b):
                raise SystemExit("twin sessions differ before any policy acted")
            settings, selects = [], 0
            for u, suite in suites.items():
                truths = suite.truths
                feasible = [oracle(t)["feasible"] for t in truths]
                policies = [p for pair in PAIRS for p in pair] + ["design_threshold"]
                caches = {p: {} for p in policies}
                high_caches = {c: {} for c in HIGH_COSTS}
                metrics = {p: [] for p in policies}
                ms = {p: [] for p in policies}
                nodes = {p: 0 for p in policies}
                views = {p: 0 for p in policies}
                decisions, pairs = {}, {f"{d}|{c}": {k: 0 for k in CHECKS} for d, c in PAIRS}
                high = {str(c): {k: 0 for k in CHECKS} for c in HIGH_COSTS}
                high_net = {str(c): [] for c in HIGH_COSTS}
                legacy = {"same_commit": 0, "same_selects": 0}
                mismatches, extra = [], {f"{d}|{c}": 0 for d, c in PAIRS}
                for i, (t, f) in enumerate(zip(truths, feasible)):
                    for variant in DIRECT_VARIANTS:
                        for cost in (SELECT_COST,) + HIGH_COSTS:
                            dec = dispatch_tower(t.task, variant, cost=cost, tolerance=TOLERANCE)
                            key = f"{variant}@{cost}"
                            cell = decisions.setdefault(key, {})
                            label = f"{dec.mode.value}:{dec.certificate}:{dec.regret_bound}"
                            cell[label] = cell.get(label, 0) + 1
                    traces = {}
                    for p in policies:
                        out, meta = _run(p, a, encode, t.task, REGISTRY, models[SELECT_COST], caches[p])
                        selects += out.selects
                        metrics[p].append(task_metrics(p, out, t, f))
                        ms[p].append(round(1000 * meta["seconds"], 4))
                        nodes[p] += meta.get("planning_nodes", 0)
                        views[p] += meta.get("bank_views_new", 0)
                        traces[p] = (out, meta)
                    for d, c in PAIRS:
                        cmp = compare_traces(trace_record(*traces[d], SELECT_COST), trace_record(*traces[c], SELECT_COST),
                                             SELECT_COST)
                        cell = pairs[f"{d}|{c}"]
                        for k in CHECKS:
                            cell[k] += bool(cmp[k])
                        extra[f"{d}|{c}"] += cmp["extra_selects"]
                        bad = [k for k in CHECKS if not cmp[k]]
                        if bad and len(mismatches) < 40:
                            mismatches.append({"task": i, "pair": f"{d}|{c}", "failed": bad,
                                               "extra_selects": cmp["extra_selects"],
                                               "direct": traces[d][0].reason[:80], "controller": traces[c][0].reason[:80]})
                    dt, dl = traces["direct"][0], traces["design_threshold"][0]
                    legacy["same_commit"] += dt.decision == dl.decision
                    legacy["same_selects"] += dt.selects == dl.selects
                    for cost in HIGH_COSTS:
                        out, meta = _run("controller", a, encode, t.task, REGISTRY, models[cost], high_caches[cost])
                        selects += out.selects
                        cmp = compare_traces(trace_record(*traces["direct"], cost), trace_record(out, meta, cost), cost)
                        for k in CHECKS:
                            high[str(cost)][k] += bool(cmp[k])
                        high_net[str(cost)].append(cmp["controller_net_gain"])
                settings.append({"u_max": u, "feasible": sum(feasible), "tags": [list(t.tags) for t in truths],
                                 "decisions": decisions, "pairs": pairs, "extra_selects": extra, "high": high,
                                 "high_net_gain": high_net, "legacy": legacy, "mismatches": mismatches,
                                 "metrics": metrics, "ms": ms, "planning_nodes": nodes, "bank_views_new": views})
            memory = {p: _memory(p, a, encode, suites[TOWER_U[0]].truths[:MEMORY_TASKS], REGISTRY, models[SELECT_COST])
                      for p in ("direct", "controller")}
            selects += sum(v["selects"] for v in memory.values())
            fa, fb = footprint(a), footprint(b)
            delta = fa["counters"]["revision_checks"] - fb["counters"]["revision_checks"]
            ca, cb = continuation(a), continuation(b)
            report["worlds"][name] = {
                "suite_seed": suite_seed(name, seed), "grammar": grammar_check(suites[TOWER_U[0]].pages),
                "seconds": round(time.perf_counter() - t_start, 2), "settings": settings, "memory": memory,
                "footprint": {
                    "differing_sections": sorted(k for k in fa if fa[k] != fb[k]),
                    "counters_equal_except_revision_checks": {k: v for k, v in fa["counters"].items()
                                                              if k != "revision_checks"} ==
                    {k: v for k, v in fb["counters"].items() if k != "revision_checks"},
                    "revision_check_delta": delta, "selects": selects, "revision_checks_explained": delta == 2 * selects,
                    "continuation_equal": ca[:3] == cb[:3]}}
    with open(out_path, "w") as fh:
        json.dump(report, fh, default=str)


def run_tower(worlds, seeds, jobs: int, tasks: int, work: str) -> dict:
    env = dict(os.environ)

    def run(seed):
        path = os.path.join(work, f"tower_seed{seed}.json")
        proc = subprocess.run([sys.executable, "-B", __file__, "--tower-seed", str(seed), "--worker-out", path,
                               "--tower-tasks", str(tasks), "--tower-worlds", *worlds],
                              env=env, capture_output=True, text=True, timeout=7200)
        return seed, proc.returncode, proc.stderr[-2000:], path

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        results = list(pool.map(run, seeds))
    failed = [(s, rc, err) for s, rc, err, _ in results if rc != 0]
    if failed:
        raise SystemExit(f"Tower worker failures: {failed}")
    reports = {}
    for s, _, _, p in results:
        with open(p) as fh:
            reports[s] = json.load(fh)
    return reports


def _selects_of(setting) -> int:
    return sum(m["selects"] for rows in setting["metrics"].values() for m in rows)


def tower_report(reports: dict) -> dict:
    from ralph.integration.fair_bench import aggregate
    seeds = sorted(reports)
    info = _worlds()
    names = [w for w in info if all(w in reports[s]["worlds"] for s in seeds)]
    out = {"seeds": seeds, "worlds": {}}
    checks = {"grammar_ok": 0, "only_counters_differ": 0, "revision_checks_explained": 0, "continuation_equal": 0,
              "cells": 0, "selects": 0}
    for name in names:
        cells = [reports[s]["worlds"][name] for s in seeds]
        for c in cells:
            checks["cells"] += 1
            checks["grammar_ok"] += bool(c["grammar"]["all_pages_typed_records"])
            checks["revision_checks_explained"] += bool(c["footprint"]["revision_checks_explained"])
            checks["selects"] += c["footprint"]["selects"]
            checks["only_counters_differ"] += c["footprint"]["differing_sections"] in ([], ["counters"]) and \
                c["footprint"]["counters_equal_except_revision_checks"]
            checks["continuation_equal"] += bool(c["footprint"]["continuation_equal"])
        entry = dict(info[name], seconds_mean=_mean(c["seconds"] for c in cells), tolerances={})
        mem = {p: {"peak_kib_median": _median(b / 1024 for c in cells for b in c["memory"][p]["peak_bytes"]),
                   "peak_kib_p90": _p90(b / 1024 for c in cells for b in c["memory"][p]["peak_bytes"]),
                   "retained_kib_median": _median(c["memory"][p]["retained_bytes"] / 1024 for c in cells)}
               for p in ("direct", "controller")}
        entry["memory"] = mem
        for k, u in enumerate(TOWER_U):
            sets = [c["settings"][k] for c in cells]
            assert all(s["u_max"] == u for s in sets)
            e = {"tasks": sum(len(s["metrics"]["direct"]) for s in sets), "feasible": sum(s["feasible"] for s in sets)}
            dec = {}
            for s in sets:
                for key, cell in s["decisions"].items():
                    for label, n in cell.items():
                        dec.setdefault(key, {})[label] = dec.setdefault(key, {}).get(label, 0) + n
            e["decisions"] = dec
            e["pairs"] = {}
            for d, c in PAIRS:
                key = f"{d}|{c}"
                counts = {ck: sum(s["pairs"][key][ck] for s in sets) for ck in CHECKS}
                e["pairs"][key] = dict(counts, extra_selects=sum(s["extra_selects"][key] for s in sets),
                                       latency={p: {"median": _median(x for s in sets for x in s["ms"][p]),
                                                    "p90": _p90(x for s in sets for x in s["ms"][p]),
                                                    "mean": _mean(x for s in sets for x in s["ms"][p])} for p in (d, c)},
                                       planning_nodes={p: sum(s["planning_nodes"][p] for s in sets) for p in (d, c)},
                                       bank_views_new={p: sum(s["bank_views_new"][p] for s in sets) for p in (d, c)})
            e["legacy"] = {k2: sum(s["legacy"][k2] for s in sets) for k2 in ("same_commit", "same_selects")}
            e["high"] = {}
            for cost in HIGH_COSTS:
                key = str(cost)
                counts = {ck: sum(s["high"][key][ck] for s in sets) for ck in CHECKS}
                per_seed = [sum(float(Fraction(x)) for x in s["high_net_gain"][key]) / len(s["high_net_gain"][key])
                            for s in sets]
                e["high"][key] = dict(counts, net_gain_per_task=bootstrap(per_seed),
                                      net_gain_total=str(sum(Fraction(x) for s in sets for x in s["high_net_gain"][key])))
            e["mismatches"] = [dict(mm, seed=seed) for seed, s in zip(seeds, sets) for mm in s["mismatches"]][:40]
            policies = list(sets[0]["metrics"])
            e["policies"] = {}
            for p in policies:
                rows = [mm for s in sets for mm in s["metrics"][p]]
                agg = aggregate(rows)
                e["policies"][p] = {k2: agg[k2] for k2 in ("commits", "correct", "false_claims", "false_claims_per_task",
                                                          "selective_risk", "abstain_on_feasible", "selects",
                                                          "assessments", "revocations")}
                e["policies"][p]["utility_lambda3_c1/20"] = agg["utility"][f"lambda={LAMBDA},c={SELECT_COST}"]
            e["selects_total"] = sum(_selects_of(s) for s in sets)
            entry["tolerances"][str(u)] = e
        out["worlds"][name] = entry
    out["checks"] = checks
    return out


def _high_seed_values(reports: dict, worlds, cost) -> list:
    """Per seed: the mean over the held-out worlds' tasks (both tolerances) of controller - direct net at cost."""
    out = []
    for s in sorted(reports):
        xs = [float(Fraction(x)) for w in worlds if w in reports[s]["worlds"]
              for st in reports[s]["worlds"][w]["settings"] for x in st["high_net_gain"][str(cost)]]
        if xs:
            out.append(sum(xs) / len(xs))
    return out


# --------------------------------------------------------------------------- bank and controls

def bank_cell(job) -> list:
    seed, stratum, n = job
    from ralph.integration.dispatch_bench import evaluate_spec, synthetic_spec
    return [dict(evaluate_spec(synthetic_spec(seed, stratum, i)), seed=seed) for i in range(n)]


def run_bank(seeds, per: int, jobs: int) -> list:
    from concurrent.futures import ProcessPoolExecutor
    from ralph.integration.dispatch_bench import STRATA
    work = [(s, st, per) for s in seeds for st in STRATA]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        return [r for cell in pool.map(bank_cell, work, chunksize=1) for r in cell]


def bank_report(rows: list) -> dict:
    from ralph.integration.dispatch_bench import STRATA
    out = {}
    for st in STRATA:
        rs = [r for r in rows if r["stratum"] == st]
        modes = {}
        for r in rs:
            k = f"{r['mode']}:{r['certificate']}"
            modes[k] = modes.get(k, 0) + 1
        deliberate = [r for r in rs if r["mode"] == "DELIBERATE" and r.get("v_star") is not None]
        seeds = sorted({r["seed"] for r in rs})

        def per_seed(key, subset):
            vals = []
            for s in seeds:
                xs = [float(Fraction(r[key])) for r in subset if r["seed"] == s]
                if xs:
                    vals.append(sum(xs) / len(xs))
            return bootstrap(vals)

        entry = {"instances": len(rs), "modes": modes,
                 "planner_exhausted": sum(r["planner_exhausted"] for r in rs),
                 "within_bound": sum(bool(r.get("within_bound")) for r in rs if r.get("v_star") is not None),
                 "dispatched_regret_max": max((float(Fraction(r["regret_dispatched"])) for r in rs
                                               if r.get("regret_dispatched") is not None), default=None),
                 "dispatched_regret_nonzero": sum(Fraction(r["regret_dispatched"]) != 0 for r in rs
                                                  if r.get("regret_dispatched") is not None),
                 "planner_avoided": sum(r["mode"] != "DELIBERATE" for r in rs),
                 "dispatch_terminals_median": _median(r["dispatch_terminals"] for r in rs),
                 "planner_terminals_median": _median(r["planner_terminals"] for r in rs),
                 "dispatch_ms_median": _median(r["dispatch_ms"] for r in rs),
                 "planner_ms_median": _median(r["planner_ms"] for r in rs),
                 "deliberate": {"instances": len(deliberate),
                                "always_direct_regret": per_seed("regret_always_direct", deliberate),
                                "always_direct_regret_positive": sum(Fraction(r["regret_always_direct"]) > 0
                                                                     for r in deliberate),
                                "always_direct_regret_max": max((float(Fraction(r["regret_always_direct"]))
                                                                 for r in deliberate), default=None),
                                "greedy_regret": per_seed("regret_greedy", deliberate),
                                "greedy_regret_positive": sum(Fraction(r["regret_greedy"]) > 0 for r in deliberate),
                                "cheapest_first_regret": per_seed("regret_cheapest_first", deliberate),
                                "reasons": _reason_counts(deliberate)},
                 "direct_like": {"instances": sum(r["mode"] in ("DIRECT", "VERIFY") for r in rs),
                                 "stopping_rule_regret_max": max((float(Fraction(r["regret_dispatched"])) for r in rs
                                                                  if r["certificate"] == "STOPPING_RULE"
                                                                  and r.get("regret_dispatched") is not None),
                                                                 default=None),
                                 "stopping_rule_bound_max": max((float(Fraction(r["regret_bound"])) for r in rs
                                                                 if r["certificate"] == "STOPPING_RULE"), default=None)}}
        out[st] = entry
    return out


def _reason_counts(rows) -> dict:
    out = {}
    for r in rows:
        for reason in r["reasons"]:
            k = reason.split(":")[0]
            out[k] = out.get(k, 0) + 1
    return out


def run_controls() -> list:
    from ralph.integration.dispatch_bench import controls, evaluate_control
    return [evaluate_control(c) for c in controls()]


# --------------------------------------------------------------------------- hypotheses

def hypotheses(tw: dict | None, bank_rows: list | None, ctrl: list | None, reports: dict | None) -> dict:
    out = {}
    held = [w for w, e in (tw or {}).get("worlds", {}).items() if e["split"] == "held_out"]
    scope = "held_out"
    if tw is not None and not held:
        # A development preview runs only the development world: E1-E4 are then computed on it, labelled as such.
        held, scope = list(tw["worlds"]), "development_preview"
    if tw is not None:
        cells = [(w, u, e) for w, entry in tw["worlds"].items() for u, e in entry["tolerances"].items()]
        tot = sum(e["tasks"] for _, _, e in cells) * len(PAIRS)
        m1 = all(e["pairs"][f"{d}|{c}"]["planning_nodes"][d] == 0 and e["pairs"][f"{d}|{c}"]["bank_views_new"][d] == 0
                 for _, _, e in cells for d, c in PAIRS)
        out["M1"] = {"pass": m1}

        def count(key):
            return sum(e["pairs"][f"{d}|{c}"][key] for _, _, e in cells for d, c in PAIRS)

        for h, key in (("M2", "prefix"), ("M3", "commit_on_same_evidence"), ("M5", "verified_both")):
            out[h] = {"pass": count(key) == tot, "held": count(key), "of": tot}
        high_tot = sum(e["tasks"] for _, _, e in cells) * len(HIGH_COSTS)
        m4 = count("regret_within") == tot and \
            sum(e["high"][str(cst)]["regret_within"] for _, _, e in cells for cst in HIGH_COSTS) == high_tot
        out["M4"] = {"pass": m4, "base": count("regret_within"), "base_of": tot,
                     "high": sum(e["high"][str(cst)]["regret_within"] for _, _, e in cells for cst in HIGH_COSTS),
                     "high_of": high_tot}
        bad = []
        for w, u, e in cells:
            n = e["tasks"]
            for key, cell in e["decisions"].items():
                variant, cost = key.split("@")
                (label, k), = cell.items() if len(cell) == 1 else ((None, 0),)
                if Fraction(cost) == SELECT_COST:
                    mode = "DIRECT" if variant == "direct" else "VERIFY"
                    ok = label is not None and label.startswith(f"{mode}:STOPPING_RULE:") and k == n and \
                        Fraction(label.split(":")[2]) <= TOLERANCE
                else:
                    ok = label is not None and label.startswith("DELIBERATE:") and k == n
                if not ok:
                    bad.append(f"{w} u{u} {key}: {cell}")
        out["M8"] = {"pass": not bad, "violations": bad[:10]}
        c = tw["checks"]
        out["M9"] = {"pass": c["grammar_ok"] == c["only_counters_differ"] == c["continuation_equal"] ==
                     c["revision_checks_explained"] == c["cells"], **c}
        e1, e2, e3 = [], [], []
        for w in held:
            entry = tw["worlds"][w]
            for u, e in entry["tolerances"].items():
                for d, cname in PAIRS:
                    cell = e["pairs"][f"{d}|{cname}"]
                    ident = min(cell[k] for k in ("same_offers", "same_evidence", "same_state", "same_answer",
                                                  "same_reason")) / e["tasks"]
                    e1.append((w, u, d, r6(ident), ident >= 0.99))
                    lat = cell["latency"]
                    ok = lat[d]["mean"] <= lat[cname]["mean"] / 2 and lat[d]["p90"] <= lat[cname]["p90"] / 2
                    e2.append((w, u, d, r6(lat[d]["mean"] / lat[cname]["mean"]), r6(lat[d]["p90"] / lat[cname]["p90"]), ok))
            mem = entry["memory"]
            e3.append((w, mem["direct"]["peak_kib_median"], mem["controller"]["peak_kib_median"],
                       mem["direct"]["peak_kib_median"] <= mem["controller"]["peak_kib_median"]))
        out["E1"] = {"pass": all(x[-1] for x in e1), "scope": scope, "cells": e1}
        out["E2"] = {"pass": all(x[-1] for x in e2), "scope": scope, "cells": e2}
        out["E3"] = {"pass": all(x[-1] for x in e3), "scope": scope, "cells": e3}
        vals = _high_seed_values(reports, held, Fraction(4, 5))
        mean, lo, hi = bootstrap(vals)
        out["E4"] = {"pass": lo is not None and lo > 0, "scope": scope, "mean_per_task": mean, "ci95": [lo, hi],
                     "seeds": len(vals)}
        v35 = bootstrap(_high_seed_values(reports, held, Fraction(3, 5)))
        out["E4"]["cost_3/5_reported"] = {"mean_per_task": v35[0], "ci95": [v35[1], v35[2]]}
    if ctrl is not None:
        neg_direct = [c["name"] for c in ctrl if c["kind"] == "negative" and c["mode"] == "DIRECT"]
        out["M6"] = {"pass": all(c["as_expected"] for c in ctrl) and not neg_direct,
                     "as_expected": sum(c["as_expected"] for c in ctrl), "of": len(ctrl), "negative_direct": neg_direct}
    if bank_rows is not None:
        viol = []
        for r in bank_rows:
            if r.get("v_star") is None:
                continue
            reg = Fraction(r["regret_dispatched"])
            if r["mode"] in ("DIRECT", "VERIFY") and not (0 <= reg <= Fraction(r["regret_bound"])):
                viol.append(r["name"])
            if r["mode"] == "UNRESOLVED" and Fraction(r["v_star"]) != 0:
                viol.append(r["name"])
        out["M7"] = {"pass": not viol, "violations": viol[:10],
                     "instances": len(bank_rows), "valued": sum(r.get("v_star") is not None for r in bank_rows)}
    return out


# --------------------------------------------------------------------------- driver and report

def environment() -> dict:
    env = {"python": sys.version.split()[0], "platform": platform.platform(), "machine": platform.machine(),
           "cpus": os.cpu_count()}
    try:
        import torch
        env["torch"] = torch.__version__
    except ImportError:
        env["torch"] = None
    try:
        env["git_head"] = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                                         check=True).stdout.strip()
    except Exception:
        env["git_head"] = None
    return env


def driver(args) -> dict:
    os.makedirs(args.work, exist_ok=True)
    seeds = args.seeds or (list(DEV_SEEDS[:2]) if args.dev else list(EVAL_SEEDS))
    worlds = args.tower_worlds or ([DEV_WORLD] if args.dev else list(_worlds()))
    t0 = time.perf_counter()
    ctrl = run_controls()
    t_ctrl = time.perf_counter() - t0
    t1 = time.perf_counter()
    bank_rows = None if args.skip_bank else run_bank(seeds, args.bank_per_stratum, args.jobs)
    t_bank = time.perf_counter() - t1
    t2 = time.perf_counter()
    reports = None if args.skip_tower else run_tower(worlds, seeds, args.jobs, args.tower_tasks, args.work)
    t_tower = time.perf_counter() - t2
    tw = tower_report(reports) if reports else None
    if bank_rows is not None:
        with open(os.path.join(args.work, "bank_rows.json"), "w") as fh:
            json.dump(bank_rows, fh, default=str)
    return {"phase": "R11A", "script": "research/ralph/qualification/r11a_dispatch_matrix.py",
            "mode": "development_preview" if args.dev else "evaluation", "seeds": seeds,
            "dev_seeds": list(DEV_SEEDS), "eval_seeds": list(EVAL_SEEDS), "consumed_banks": CONSUMED,
            "tower_tasks_per_seed": args.tower_tasks, "tolerances": list(TOWER_U), "select_cost": str(SELECT_COST),
            "high_costs": [str(c) for c in HIGH_COSTS], "regret_tolerance": str(TOLERANCE),
            "memory_tasks": MEMORY_TASKS, "bank_per_stratum": args.bank_per_stratum,
            "preregistration": PREREGISTRATION, "hypotheses": hypotheses(tw, bank_rows, ctrl, reports),
            "worlds": _worlds(), "controls": ctrl, "bank": bank_report(bank_rows) if bank_rows else None,
            "tower": tw, "timing": {"controls_seconds": round(t_ctrl, 1), "bank_seconds": round(t_bank, 1),
                                    "tower_seconds": round(t_tower, 1),
                                    "wall_seconds": round(time.perf_counter() - t0, 1)},
            "environment": environment()}


def markdown(rep: dict) -> str:
    L = [f"# R11A dispatch matrix ({rep['mode']})", "",
         f"Seeds {rep['seeds'][0]}-{rep['seeds'][-1]} ({len(rep['seeds'])}); Tower tasks per world and seed "
         f"{rep['tower_tasks_per_seed']}; u_max {rep['tolerances']}; select cost {rep['select_cost']}; high costs "
         f"{rep['high_costs']}; regret tolerance epsilon {rep['regret_tolerance']}. Generated by "
         f"`{rep['script']}`.", "", "## Hypotheses", "", "| id | preregistered | result |", "|---|---|---|"]
    for h, text in rep["preregistration"].items():
        res = rep["hypotheses"].get(h)
        L.append(f"| {h} | {text} | {'not run' if res is None else ('PASS' if res['pass'] else 'FAIL')} |")
    L.append("")
    hyp = rep["hypotheses"]
    for h in ("M2", "M3", "M4", "M5", "M6", "M7"):
        if h in hyp:
            L.append(f"* {h}: " + ", ".join(f"{k}={v}" for k, v in hyp[h].items() if k != "pass"))
    for h in ("E1", "E2", "E3"):
        if h in hyp:
            fails = [c for c in hyp[h]["cells"] if not c[-1]]
            L.append(f"* {h}: {len(hyp[h]['cells']) - len(fails)} of {len(hyp[h]['cells'])} cells pass"
                     + (f"; failing: {fails}" if fails else ""))
    if "E4" in hyp:
        e4 = hyp["E4"]
        L.append(f"* E4: cost 4/5, controller - direct declared net per task {e4['mean_per_task']} "
                 f"[{e4['ci95'][0]}, {e4['ci95'][1]}] over {e4['seeds']} seeds; cost 3/5 (reported): "
                 f"{e4['cost_3/5_reported']['mean_per_task']} [{e4['cost_3/5_reported']['ci95'][0]}, "
                 f"{e4['cost_3/5_reported']['ci95'][1]}]")
    L.append("")
    tw = rep.get("tower")
    if tw:
        L += ["## Tower: dispatch, trace identity, latency", "",
              "Counts are tasks. *identical* = same selects, evidence block ids, live-state digest, estimate, "
              "radius and reason. *prefix* = the controller's selects are a prefix of the direct path's. Latency is "
              "milliseconds per task, wall clock (Tower selects included), median / p90 / mean.", ""]
        for name, entry in tw["worlds"].items():
            L += [f"### {name} ({entry['split']}): {entry['note']}", "",
                  f"Knobs: {entry['config']}; yield table: {entry['table']}. Memory (first {rep['memory_tasks']} tasks, "
                  f"u_max 3): direct peak median {entry['memory']['direct']['peak_kib_median']} KiB, retained "
                  f"{entry['memory']['direct']['retained_kib_median']} KiB; cold controller peak median "
                  f"{entry['memory']['controller']['peak_kib_median']} KiB, retained "
                  f"{entry['memory']['controller']['retained_kib_median']} KiB.", "",
                  "| u_max | pair | tasks | same commit | identical | prefix | extra direct selects | latency direct "
                  "| latency controller | planning nodes |", "|---|---|---|---|---|---|---|---|---|---|"]
            for u, e in entry["tolerances"].items():
                for d, c in PAIRS:
                    cell = e["pairs"][f"{d}|{c}"]
                    ident = min(cell[k] for k in ("same_offers", "same_evidence", "same_state", "same_answer",
                                                  "same_reason"))
                    ld, lc = cell["latency"][d], cell["latency"][c]
                    L.append(f"| {u} | {d} / {c} | {e['tasks']} | {cell['same_commit']} | {ident} | {cell['prefix']} | "
                             f"{cell['extra_selects']} | {ld['median']} / {ld['p90']} / {ld['mean']} | "
                             f"{lc['median']} / {lc['p90']} / {lc['mean']} | {cell['planning_nodes'][c]} |")
            L.append("")
            L += ["| u_max | dispatch at cost (variant: mode:certificate:bound -> tasks) |", "|---|---|"]
            for u, e in entry["tolerances"].items():
                L.append(f"| {u} | " + "; ".join(f"{k} {v}" for k, v in e["decisions"].items()) + " |")
            L += ["", "| u_max | policy | commits | correct | false | false/task | abstain on feasible | selects | "
                      "utility λ=3, c=1/20 |", "|---|---|---|---|---|---|---|---|---|"]
            for u, e in entry["tolerances"].items():
                for p, v in e["policies"].items():
                    L.append(f"| {u} | {p} | {v['commits']} | {v['correct']} | {v['false_claims']} | "
                             f"{v['false_claims_per_task']} | {v['abstain_on_feasible']} | {v['selects']} | "
                             f"{v['utility_lambda3_c1/20']} |")
            L += ["", "| u_max | high cost | prefix | same commit | same selects | regret within | controller - direct "
                      "net per task [CI95] |", "|---|---|---|---|---|---|---|"]
            for u, e in entry["tolerances"].items():
                for cost, h in e["high"].items():
                    g = h["net_gain_per_task"]
                    L.append(f"| {u} | {cost} | {h['prefix']} | {h['same_commit']} | {h['same_selects']} | "
                             f"{h['regret_within']} | {g[0]} [{g[1]}, {g[2]}] |")
            L.append("")
            mm = [m for e in entry["tolerances"].values() for m in e["mismatches"]]
            if mm:
                L.append(f"Mismatching tasks (first {min(len(mm), 10)}): " + "; ".join(
                    f"seed {m['seed']} task {m['task']} {m['pair']} failed {m['failed']} (extra {m['extra_selects']})"
                    for m in mm[:10]))
                L.append("")
        c = tw["checks"]
        L += [f"Footprint: {c['cells']} world-seed cells; typed pages {c['grammar_ok']}; only counters differ "
              f"{c['only_counters_differ']}; revision checks = 2 x selects {c['revision_checks_explained']}; "
              f"continuation equal {c['continuation_equal']}; {c['selects']} clock-checked selects.", ""]
    if rep.get("controls"):
        L += ["## Controls", "", "| control | kind | mode | certificate | as expected | V* | dispatched | always DIRECT "
              "| bound | probe / planner evaluations |", "|---|---|---|---|---|---|---|---|---|---|"]
        for c in rep["controls"]:
            L.append(f"| {c['name']} | {c['kind']} | {c['mode']} | {c['certificate']} | {c['as_expected']} | "
                     f"{c['v_star']} | {c['v_dispatched']} | {c['v_always_direct']} | {c['regret_bound']} | "
                     f"{c['probe_nodes']} / {c['planner_nodes']} |")
        L.append("")
    if rep.get("bank"):
        L += ["## Synthetic bank", "", "Exact values under each instance's declared model. Regrets are V* minus the "
              "policy's value; per-task means are over seeds with a seed bootstrap. Evaluations are terminal "
              "(design-view) calls.", "",
              "| stratum | instances | modes | planner avoided | dispatched regret max | STOPPING_RULE regret max "
              "(bound max) | DELIBERATE: always-DIRECT regret [CI95], positive | greedy regret, positive | "
              "dispatch / planner evaluations (median) |", "|---|---|---|---|---|---|---|---|---|"]
        for st, e in rep["bank"].items():
            dl = e["deliberate"]
            a = dl["always_direct_regret"]
            g = dl["greedy_regret"]
            L.append(f"| {st} | {e['instances']} | {e['modes']} | {e['planner_avoided']} | {e['dispatched_regret_max']} "
                     f"| {e['direct_like']['stopping_rule_regret_max']} ({e['direct_like']['stopping_rule_bound_max']}) | "
                     f"{a[0]} [{a[1]}, {a[2]}], {dl['always_direct_regret_positive']}/{dl['instances']} | "
                     f"{g[0]}, {dl['greedy_regret_positive']}/{dl['instances']} | {e['dispatch_terminals_median']} / "
                     f"{e['planner_terminals_median']} |")
        L.append("")
    L += [f"Timing: {rep['timing']}. Environment: {rep['environment']}.", ""]
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", action="store_true", help="development world and bank on development seeds")
    ap.add_argument("--work", help="directory for the Tower worker outputs and the bank rows")
    ap.add_argument("--seeds", type=int, nargs="+")
    ap.add_argument("--tower-worlds", nargs="+")
    ap.add_argument("--skip-tower", action="store_true")
    ap.add_argument("--skip-bank", action="store_true")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--tower-tasks", type=int, default=TOWER_TASKS)
    ap.add_argument("--bank-per-stratum", type=int, default=BANK_PER_STRATUM)
    ap.add_argument("--tower-seed", type=int)
    ap.add_argument("--worker-out")
    ap.add_argument("--out")
    ap.add_argument("--markdown")
    args = ap.parse_args()
    if args.tower_seed is not None:
        tower_worker(args.tower_seed, args.worker_out, args.tower_worlds, args.tower_tasks)
        return
    if not args.work:
        raise SystemExit("--work is required")
    if not args.dev and not args.seeds and set(EVAL_SEEDS) & set(DEV_SEEDS):
        raise SystemExit("evaluation and development seeds overlap")
    out = driver(args)
    text = markdown(out)
    if args.out:
        with open(args.out, "w") as fh:
            fh.write(dump(out) + "\n")
    if args.markdown:
        with open(args.markdown, "w") as fh:
            fh.write(text)
    if args.dev and not args.markdown:
        with open(os.path.join(args.work, "preview.md"), "w") as fh:
            fh.write(text)
    print(json.dumps({"hypotheses": {k: v.get("pass") for k, v in out["hypotheses"].items()},
                      "timing": out["timing"]}, indent=1))
    failed = sorted(h for h, v in out["hypotheses"].items() if h.startswith("M") and not v["pass"])
    if failed:  # a mechanical failure is a defect; the report is written first
        print("mechanical hypotheses failed: " + ", ".join(failed), file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
