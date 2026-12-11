"""R10E qualification: incremental inference against the general BunnyNet path, paired on the same workloads.

Run from research/ralph with an explicit PYTHONPATH (the script never changes sys.path):

    env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python -B qualification/r10e_incremental_matrix.py --jobs 4 \\
        --out docs/receipts/r10e_incremental_matrix.json --markdown docs/receipts/r10e_incremental_matrix.md
    # development preview on DEV_SEEDS (printed, never reported):
    env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python -B qualification/r10e_incremental_matrix.py --dev

Seed banks, declared here before the evaluation was run:

* ``DEV_SEEDS`` 1000-1004 are for development only and are never reported.
* ``EVAL_SEEDS`` 1500-1519 are the R10E matrix and are not used for development.
* The consumed banks are not re-run: R9F 9 and 10-29, R10A 1100-1119, R10B 1200-1219, R10C
  1300-1319, R10D 1400-1419.

Workloads, per seed:

* Streams. One scalar task (dimension 1, Tower-shaped) for every n in (4, 8, 16, 32) sources and m in
  (1, 4) readings per source. Sources alternate between variance 1 and 4, and between declared clean
  and a bias bound of 2. Values are theta plus a declared-compatible offset plus noise U{-2..2}. On a
  quarter of the tasks one source carries a fault from the R9F bins. Readings arrive one at a time in
  a seeded order. After each arrival a monitor assesses the leave-one-source-out family F1 (all
  sources, plus each source revoked) at alpha 1/5, delta 1/20 and u_max 6, on three paths:
  * baseline: rebuild the state from every reading so far (``tower_active._bunnynet``), then
    ``robust_assess`` (the R9F/R10C path);
  * persistent general: one general ``BunnyNet`` kept across arrivals (append the reading through
    its own transitions), then ``robust_assess``; it separates the gain of persistence from the gain
    of the specialization;
  * incremental: ``TaskState.ingest`` of the one new reading, then ``TaskState.robust`` (the scalar
    specialization).
  At the end of the stream, on the final state:
  * ``robust_assess`` against the scalar specialization.
  * The final report is verified cold (``verify_robust``) and warm (the verification cache, after one
    derivation). A forged copy (the disposition altered) and the stale report of the previous step
    are presented too, warm and cold.
  * The per-source statistics are taken from R9F's per-source rebuilds (``consistency_edges``) and
    from the partition statistics (``scalar_single_source_stats``).
  * Every leave-one-source-out state is derived by the structural governor (``derive_states``) and by
    the downdate (``leave_one_source_out``).
  * The tracemalloc peak of one re-assessment on each path, the retained bytes of the owner, and the
    state's bytes by component (``memory_accounting``), all before compaction.
  * Every source is compacted (sealed), and the checks of E7 are run.
* Planner episodes. R10D tasks (``discriminative_bench.make_task``), two per world, at u_max 3, under
  ``controller.ExactPolicy`` (a fresh recursion at every step) and ``incremental.PersistentExactPolicy``
  (one memo per episode), on the same acquisition pools.

Times are wall-clock (perf_counter_ns) in one worker process per seed. They are machine-dependent and
are reported as measured. Speedups are ratios within one worker, so the workers' load cancels.

Preregistered hypotheses (``PREREGISTRATION``), stated before the evaluation:

* E1 (exact parity): zero mismatches, over every comparison. The checks: state digests and robust
  report digests at every stream step, per-source statistics, verification outcomes (the valid report
  accepted, forged and stale reports rejected, warm and cold), and the planner's steps and final
  beliefs.
* E2 (streaming monitor): at n = 32, for m = 1 and m = 4 separately, the median over seeds of
  (baseline stream time / incremental stream time) is at least 5.
* E3 (robust family on one state): at n = 32, the median over seeds of (robust_assess time / scalar
  specialization time) on the final state is at least 5, for m = 1 and m = 4.
* E4 (verification cache): at n = 32, the median over seeds of (cold verify_robust time / warm cache
  verification time) is at least 10, for m = 1 and m = 4.
* E5 (planner): in every episode the persistent policy takes the same steps to the same final belief
  as the fresh one, and every planning call after the first costs zero new nodes: the first call's
  full recursion has valued every belief the episode can reach. The node ratio (persistent / fresh)
  is reported; it is bounded below by the first call's share of the fresh total, so short episodes
  gain little. (A draft threshold, a median ratio of at most 1/2, was dropped before the evaluation
  after the development preview showed that bound: at u_max 3 the later calls are about a fifth of
  the fresh nodes.)
* E6 (memory is not constant): on every stream the state's retained canonical bytes strictly increase
  with every reading. The bytes per reading are reported. No constant-memory claim is made.
* E7 (compaction, section 7.4): at the end of every stream each source is compacted (sealed). For
  m = 4, every compaction succeeds; the robust report's statements (all but the digests it binds)
  are unchanged; the pre-compaction report is rejected as stale; a re-delivered reading of a sealed
  source is refused; and the state's canonical bytes decrease. For m = 1, every compaction is refused
  (a single block has nothing to compact) and the state is unchanged. The bytes of the compaction
  records, which live outside the state, are reported.
"""
import argparse
import hashlib
import json
import os
import platform
import random
import statistics
import sys
import time
import tracemalloc
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from fractions import Fraction

DEV_SEEDS = (1000, 1001, 1002, 1003, 1004)
EVAL_SEEDS = tuple(range(1500, 1520))
SIZES = ((4, 1), (8, 1), (16, 1), (32, 1), (4, 4), (8, 4), (16, 4), (32, 4))
ALPHA, DELTA, U_MAX = Fraction(1, 5), Fraction(1, 20), Fraction(6)
PLANNER_TASKS_PER_WORLD = 2
PREREGISTRATION = {
    "E1": "zero mismatches between every incremental path and the general path (state and report digests at every "
          "stream step, per-source statistics, verification outcomes warm and cold, planner steps)",
    "E2": "n = 32, m = 1 and m = 4: median over seeds of baseline / incremental streaming-monitor time >= 5",
    "E3": "n = 32, m = 1 and m = 4: median over seeds of robust_assess / scalar specialization time on the final "
          "state >= 5",
    "E4": "n = 32, m = 1 and m = 4: median over seeds of cold verify_robust / warm cache verification time >= 10",
    "E5": "planner episodes: identical steps and final beliefs, and zero new nodes in every planning call after the "
          "first (the node ratio is reported, not thresholded)",
    "E6": "retained canonical state bytes strictly increase with every reading on every stream (no constant memory)",
    "E7": "end of every stream, every source compacted: m = 4, report statements unchanged, old report stale, "
          "re-delivery to a sealed source refused, state bytes decrease; m = 1, every compaction refused, state unchanged",
}


def ns() -> int:
    return time.perf_counter_ns()


# --------------------------------------------------------------------------- streams

def make_stream(seed: int, n: int, m: int):
    from ralph.integration.active_bench import FAULT_BINS
    from ralph.integration.tower_active import Reading, SourceDeclaration
    rng = random.Random(f"R10E:{seed}:{n}:{m}")
    names = [chr(65 + i // 26) + chr(65 + i % 26) for i in range(n)]
    reg = {s: SourceDeclaration(s, 1 if i % 2 == 0 else 4, None if i % 4 < 2 else 2, "R10E stream fixture")
           for i, s in enumerate(names)}
    theta = rng.randint(-100, 100)
    offset = {s: 0 if reg[s].bias_bound is None else rng.randint(-2, 2) for s in names}
    faulty = None
    if rng.random() < 0.25:
        faulty = rng.choice(names)
        lo, hi = rng.choice(FAULT_BINS)
        offset[faulty] = rng.choice((-1, 1)) * rng.randint(lo, hi)
    arrivals = [s for s in names for _ in range(m)]
    rng.shuffle(arrivals)
    position, seen, order = {s: i for i, s in enumerate(names)}, {}, []
    for s in arrivals:  # each source's readings arrive in index order
        k = seen.get(s, 0)
        seen[s] = k + 1
        order.append(Reading("ENTAA", theta + offset[s] + rng.randint(-2, 2), s, k, 1000 * position[s] + k))
    return reg, tuple(order), faulty


def statements(rep) -> tuple:
    """Everything a robust report states except the digests it binds."""
    return (rep.disposition, rep.consistency, rep.lower, rep.upper,
            tuple((h.name, h.status, h.estimate, h.radius, h.eliminated, h.tested_pairs, h.edges) for h in rep.results))


def family_for(state, sources):
    from ralph.bunnynet.governor import RevokeSource
    from ralph.bunnynet.robust import Hypothesis, ModelFamily
    hyps = (Hypothesis("ALL", (), "every declaration holds"),) + tuple(
        Hypothesis(f"LOO-{s}", (RevokeSource(s),), f"{s} may violate its declaration") for s in sorted(sources))
    return ModelFamily("F1", "AT_MOST_ONE_VIOLATOR", state.digest(), hyps, DELTA)


def run_stream(seed: int, n: int, m: int) -> dict:
    from ralph.bunnynet.contracts import Disposition
    from ralph.bunnynet.governor import AddEvidence, AddPartition, BunnyNet
    from ralph.bunnynet.incremental import TaskState
    from ralph.bunnynet.incremental import leave_one_source_out
    from ralph.bunnynet.robust import derive_states, robust_assess, verify_robust
    from ralph.bunnynet.sufficient_state import EvidenceBlock
    from ralph.integration.tower_active import ASSUMPTIONS, _bunnynet, _reading_id, consistency_edges

    reg, order, faulty = make_stream(seed, n, m)
    ts = TaskState(1, assumptions=ASSUMPTIONS)
    persistent = BunnyNet(1, assumptions=ASSUMPTIONS)  # the general path, kept across arrivals
    t_base = t_inc = t_pers = 0
    mismatches, methods, sizes, dispositions = [], {}, [], {}
    prev_report = report = fam = None
    for j, r in enumerate(order):
        decl = reg[r.source]
        sources = {x.source for x in order[:j + 1]}
        blk = EvidenceBlock(_reading_id(r), r.source, ((1,),), ((decl.variance,),), (r.value,))
        a = ns()
        ts.ingest([(blk, decl.provenance())])
        fam_i = family_for(ts.state, sources)
        rep_i, method = ts.robust(fam_i, alpha=ALPHA, u_max=U_MAX)
        b = ns()
        bn = _bunnynet(order[:j + 1], reg, values=True, block_id=_reading_id)
        fam_b = family_for(bn.state, sources)
        rep_b = robust_assess(bn.state, fam_b, alpha=ALPHA, u_max=U_MAX)
        c = ns()
        new = () if persistent.state.source_partition(r.source) is not None else (AddPartition(r.source),)
        for t in new + (AddEvidence(r.source, blk, decl.provenance()),):
            if persistent.apply(t).disposition is not Disposition.COMMITTED:
                mismatches.append(f"persistent_refused@{j}")
        rep_p = robust_assess(persistent.state, family_for(persistent.state, sources), alpha=ALPHA, u_max=U_MAX)
        d = ns()
        t_inc, t_base, t_pers = t_inc + b - a, t_base + c - b, t_pers + d - c
        if not ts.state.digest() == bn.state.digest() == persistent.state.digest():
            mismatches.append(f"state@{j}")
        if not rep_i.digest() == rep_b.digest() == rep_p.digest():
            mismatches.append(f"report@{j}")
        methods[method] = methods.get(method, 0) + 1
        sizes.append(ts.state.representation_bytes())
        prev_report, report, fam = report, rep_i, fam_i
        dispositions[rep_i.disposition] = dispositions.get(rep_i.disposition, 0) + 1
    state = ts.state
    # robust family on the final state
    a = ns()
    robust_assess(state, fam, alpha=ALPHA, u_max=U_MAX)
    b = ns()
    ts.robust(fam, alpha=ALPHA, u_max=U_MAX)
    c = ns()
    t_robust_general, t_robust_scalar = b - a, c - b
    # verification: cold (general re-derivation) and warm (trusted re-derivation cached)
    a = ns()
    cold = verify_robust(report, state, fam, alpha=ALPHA, u_max=U_MAX)
    b = ns()
    ts.cache.derive(state, fam, alpha=ALPHA, u_max=U_MAX)
    c = ns()
    warm = ts.verify(report, fam, alpha=ALPHA, u_max=U_MAX)
    d = ns()
    t_verify_cold, t_verify_first, t_verify_warm = b - a, c - b, d - c
    forged = replace(report, disposition="CERTIFIED_UNDER_BOUNDED_FAMILY" if report.disposition !=
                     "CERTIFIED_UNDER_BOUNDED_FAMILY" else "INSUFFICIENT_EVIDENCE")
    checks = {
        "valid_cold": cold == (), "valid_warm": warm == (),
        "forged_rejected_cold": bool(verify_robust(forged, state, fam, alpha=ALPHA, u_max=U_MAX)),
        "forged_rejected_warm": bool(ts.verify(forged, fam, alpha=ALPHA, u_max=U_MAX)),
        "stale_rejected_cold": prev_report is None or bool(verify_robust(prev_report, state, fam, alpha=ALPHA,
                                                                         u_max=U_MAX)),
        "stale_rejected_warm": prev_report is None or bool(ts.verify(prev_report, fam, alpha=ALPHA, u_max=U_MAX)),
    }
    mismatches += [k for k, ok in checks.items() if not ok]
    # per-source statistics
    a = ns()
    _, rebuilt = consistency_edges(order, reg)
    b = ns()
    fast = ts.single_source_stats()
    c = ns()
    t_ps_rebuild, t_ps_stats = b - a, c - b
    if fast != rebuilt:
        mismatches.append("single_source_stats")
    # leave one source out: the general derivation of every hypothesis against the downdate
    a = ns()
    derived, failures = derive_states(state, fam)
    b = ns()
    loo = {s: leave_one_source_out(state, s) for s in sorted({r.source for r in order})}
    c = ns()
    t_loo_general, t_loo_downdate = b - a, c - b
    if failures or any(derived[f"LOO-{s}"].digest() != st.digest() or m != "DOWNDATE_SOLE_SOURCE_PARTITION"
                       for s, (st, m) in loo.items()):
        mismatches.append("leave_one_source_out")
    # transient memory of one re-assessment on the final state (separate pass)
    tracemalloc.start()
    tracemalloc.reset_peak()
    base_mem, _ = tracemalloc.get_traced_memory()
    _bunnynet(order, reg, values=True, block_id=_reading_id)
    robust_assess(state, fam, alpha=ALPHA, u_max=U_MAX)
    _, peak_general = tracemalloc.get_traced_memory()
    tracemalloc.reset_peak()
    base2, _ = tracemalloc.get_traced_memory()
    ts.robust(fam, alpha=ALPHA, u_max=U_MAX)
    _, peak_incremental = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    growth = all(x < y for x, y in zip(sizes, sizes[1:]))
    # source compaction at the end of the stream (section 7.4): exact statistics, explicit losses
    retained = ts.retained_bytes()  # before compaction
    accounting = ts.accounting(fam)
    digest_before = ts.state.digest()
    compacted, refused = 0, {}
    for s in sorted({r.source for r in order}):
        _, why, record = ts.compact(s)
        if record is None:
            refused[why.split(": ")[-1]] = refused.get(why.split(": ")[-1], 0) + 1
        else:
            compacted += 1
    compaction = {"compacted": compacted, "refused": refused}
    if compacted:
        fam_c = family_for(ts.state, {r.source for r in order})
        rep_c, _ = ts.robust(fam_c, alpha=ALPHA, u_max=U_MAX)
        first = order[0]
        decl = reg[first.source]
        again = ts.ingest([(EvidenceBlock(_reading_id(first), first.source, ((1,),), ((decl.variance,),),
                                          (first.value,)), decl.provenance())])
        after = ts.accounting(fam_c)
        compaction.update(exact=statements(rep_c) == statements(report),
                          stale_rejected=bool(ts.verify(report, fam_c, alpha=ALPHA, u_max=U_MAX)),
                          redelivery_refused=again[0] is Disposition.REJECTED_STRUCTURAL,
                          state_bytes_before=accounting["state_total"], state_bytes_after=after["state_total"],
                          record_bytes=after["compaction_records"])
        ok = (compacted == n and not refused and compaction["exact"] and compaction["stale_rejected"]
              and compaction["redelivery_refused"] and after["state_total"] < accounting["state_total"])
    else:
        ok = m == 1 and set(refused) == {"it holds fewer than two blocks"} and ts.state.digest() == digest_before
    compaction["as_predicted"] = ok
    if not ok:
        mismatches.append("compaction")
    return {"n": n, "m": m, "readings": len(order), "faulty": faulty, "mismatches": mismatches, "methods": methods,
            "dispositions": dispositions,
            "ms": {"stream_baseline": t_base / 1e6, "stream_incremental": t_inc / 1e6,
                   "stream_persistent_general": t_pers / 1e6,
                   "robust_general": t_robust_general / 1e6, "robust_scalar": t_robust_scalar / 1e6,
                   "verify_cold": t_verify_cold / 1e6, "verify_first_cached": t_verify_first / 1e6,
                   "verify_warm": t_verify_warm / 1e6, "per_source_rebuild": t_ps_rebuild / 1e6,
                   "per_source_from_stats": t_ps_stats / 1e6, "loo_general": t_loo_general / 1e6,
                   "loo_downdate": t_loo_downdate / 1e6},
            "peak_kib": {"rebuild_and_general": round((peak_general - base_mem) / 1024, 1),
                         "incremental_reassess": round((peak_incremental - base2) / 1024, 1)},
            "retained": retained, "bytes_first": sizes[0], "bytes_last": sizes[-1],
            "bytes_strictly_increasing": growth, "accounting": accounting, "compaction": compaction}


# --------------------------------------------------------------------------- planner episodes

class Recording:
    """A policy wrapper that records the planning nodes of every call."""

    def __init__(self, inner):
        self.inner, self.name, self.calls = inner, inner.name, []

    @property
    def nodes(self) -> int:
        return self.inner.nodes

    def choose(self, problem, b):
        n0 = self.inner.nodes
        try:
            return self.inner.choose(problem, b)
        finally:
            self.calls.append(self.inner.nodes - n0)


def run_planner(seed: int) -> list:
    from ralph.bunnynet.incremental import PersistentExactPolicy
    from ralph.discriminative import CalibrationProblem, DesignEvaluator
    from ralph.integration.discriminative_bench import (ANSWER_ALPHA, BUDGET, DELTA as D_DELTA, INSTRUMENTS, KIND,
                                                        REWARDS, WORLDS, make_policy, make_task, run_episode)
    out = []
    for world in WORLDS:
        for i in range(PLANNER_TASKS_PER_WORLD):
            task = make_task(seed, world, i)
            row = {"world": world, "index": i}
            for name, policy in (("fresh", Recording(make_policy("exact_dp"))),
                                 ("persistent", Recording(PersistentExactPolicy()))):
                pr = CalibrationProblem(DesignEvaluator(INSTRUMENTS, KIND, alpha=ANSWER_ALPHA, u_max=3,
                                                        delta=D_DELTA), REWARDS, BUDGET)
                a = ns()
                ep, acquired = run_episode(task, pr, policy)
                row[name] = {"ms": (ns() - a) / 1e6, "nodes": ep.planning_nodes, "steps": [list(s) for s in ep.steps],
                             "final": list(ep.final.counts), "spent": str(ep.final.spent), "stop": ep.stop,
                             "calls": len(policy.calls), "per_call": policy.calls}
            row["parity"] = all(row["fresh"][k] == row["persistent"][k] for k in ("steps", "final", "spent", "stop"))
            row["later_calls_free"] = not any(row["persistent"]["per_call"][1:])
            out.append(row)
    return out


def worker(seed: int) -> dict:
    t0 = time.time()
    streams = [run_stream(seed, n, m) for n, m in SIZES]
    planner = run_planner(seed)
    return {"seed": seed, "streams": streams, "planner": planner, "seconds": round(time.time() - t0, 3)}


# --------------------------------------------------------------------------- driver

def _median(xs):
    return statistics.median(xs) if xs else None


def driver(seeds, jobs: int) -> dict:
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        results = sorted(pool.map(worker, seeds), key=lambda r: r["seed"])
    mismatches = [(r["seed"], s["n"], s["m"], x) for r in results for s in r["streams"] for x in s["mismatches"]]
    mismatches += [(r["seed"], p["world"], p["index"], "planner") for r in results for p in r["planner"]
                   if not p["parity"]]
    by_size = {}
    for n, m in SIZES:
        rows = [s for r in results for s in r["streams"] if (s["n"], s["m"]) == (n, m)]
        ratio = {k: [s["ms"][a] / s["ms"][b] for s in rows if s["ms"][b] > 0]
                 for k, (a, b) in {"stream": ("stream_baseline", "stream_incremental"),
                                   "stream_persistence_only": ("stream_baseline", "stream_persistent_general"),
                                   "stream_specialization_only": ("stream_persistent_general", "stream_incremental"),
                                   "robust": ("robust_general", "robust_scalar"),
                                   "verify": ("verify_cold", "verify_warm"),
                                   "per_source": ("per_source_rebuild", "per_source_from_stats"),
                                   "loo": ("loo_general", "loo_downdate")}.items()}
        by_size[f"{n}|{m}"] = {
            "tasks": len(rows), "readings": rows[0]["readings"] if rows else 0,
            "median_ms": {k: round(_median([s["ms"][k] for s in rows]), 4) for k in rows[0]["ms"]} if rows else {},
            "speedup_median": {k: round(_median(v), 3) for k, v in ratio.items()},
            "speedup_min": {k: round(min(v), 3) for k, v in ratio.items()},
            "speedup_max": {k: round(max(v), 3) for k, v in ratio.items()},
            "peak_kib_median": {k: _median([s["peak_kib"][k] for s in rows]) for k in rows[0]["peak_kib"]},
            "retained_median": {k: _median([s["retained"][k] for s in rows]) for k in rows[0]["retained"]},
            "accounting_median": {k: _median([s["accounting"][k] for s in rows]) for k in rows[0]["accounting"]},
            "compaction": {"as_predicted": sum(s["compaction"]["as_predicted"] for s in rows),
                           "state_bytes_before_median": _median([s["compaction"].get("state_bytes_before") for s in rows
                                                                 if "state_bytes_before" in s["compaction"]]),
                           "state_bytes_after_median": _median([s["compaction"].get("state_bytes_after") for s in rows
                                                                if "state_bytes_after" in s["compaction"]]),
                           "record_bytes_median": _median([s["compaction"].get("record_bytes") for s in rows
                                                           if "record_bytes" in s["compaction"]])},
            "bytes_per_reading_median": _median([(s["bytes_last"] - s["bytes_first"]) / max(1, s["readings"] - 1)
                                                 for s in rows]),
            "methods": {k: sum(s["methods"].get(k, 0) for s in rows) for k in {k for s in rows for k in s["methods"]}},
            "dispositions": {k: sum(s["dispositions"].get(k, 0) for s in rows)
                             for k in {k for s in rows for k in s["dispositions"]}},
            "faulty_tasks": sum(1 for s in rows if s["faulty"]),
        }
    episodes = [p for r in results for p in r["planner"]]
    multi = [p for p in episodes if p["fresh"]["calls"] >= 2 and p["fresh"]["nodes"] > 0]
    node_ratio = [p["persistent"]["nodes"] / p["fresh"]["nodes"] for p in multi]
    time_ratio = [p["fresh"]["ms"] / p["persistent"]["ms"] for p in multi if p["persistent"]["ms"] > 0]
    planner = {"episodes": len(episodes), "episodes_multi_call": len(multi),
               "later_calls_free": sum(p["later_calls_free"] for p in episodes),
               "first_call_share_median": _median([p["fresh"]["per_call"][0] / p["fresh"]["nodes"] for p in multi]),
               "node_ratio_median": _median(node_ratio), "node_ratio_max": max(node_ratio) if node_ratio else None,
               "time_speedup_median": _median(time_ratio),
               "fresh_nodes_total": sum(p["fresh"]["nodes"] for p in episodes),
               "persistent_nodes_total": sum(p["persistent"]["nodes"] for p in episodes),
               "fresh_ms_total": round(sum(p["fresh"]["ms"] for p in episodes), 3),
               "persistent_ms_total": round(sum(p["persistent"]["ms"] for p in episodes), 3)}
    big = [by_size["32|1"], by_size["32|4"]]
    hyp = {
        "E1": not mismatches,
        "E2": all(b["speedup_median"]["stream"] >= 5 for b in big),
        "E3": all(b["speedup_median"]["robust"] >= 5 for b in big),
        "E4": all(b["speedup_median"]["verify"] >= 10 for b in big),
        "E5": all(p["parity"] and p["later_calls_free"] for p in episodes),
        "E6": all(s["bytes_strictly_increasing"] for r in results for s in r["streams"]),
        "E7": all(s["compaction"]["as_predicted"] for r in results for s in r["streams"]),
    }
    return {"phase": "R10E", "seeds": list(seeds), "sizes": [list(s) for s in SIZES], "alpha": str(ALPHA),
            "delta": str(DELTA), "u_max": str(U_MAX), "preregistration": PREREGISTRATION, "hypotheses": hyp,
            "mismatches": [list(x) for x in mismatches], "by_size": by_size, "planner": planner,
            "checks": {"eval_bank": list(seeds) == list(EVAL_SEEDS)},
            "seconds_per_seed": {r["seed"]: r["seconds"] for r in results}, "wall_seconds": round(time.time() - t0, 3),
            "environment": {"python": platform.python_version(), "jobs": jobs},
            "raw": {"streams": [{"seed": r["seed"], **{k: v for k, v in s.items() if k not in ("retained", "accounting")}}
                                for r in results for s in r["streams"]],
                    "planner": [{"seed": r["seed"], "world": p["world"], "index": p["index"],
                                 "fresh_nodes": p["fresh"]["nodes"], "persistent_nodes": p["persistent"]["nodes"],
                                 "fresh_ms": round(p["fresh"]["ms"], 3), "persistent_ms": round(p["persistent"]["ms"], 3),
                                 "calls": p["fresh"]["calls"], "fresh_per_call": p["fresh"]["per_call"],
                                 "persistent_per_call": p["persistent"]["per_call"], "parity": p["parity"]}
                                for r in results for p in r["planner"]]}}


def markdown(out) -> str:
    def cell(b, key):
        return f"{b['speedup_median'][key]:.1f} [{b['speedup_min'][key]:.1f}, {b['speedup_max'][key]:.1f}]"

    lines = ["# R10E incremental inference matrix", "",
             f"Seeds {out['seeds'][0]}-{out['seeds'][-1]} ({len(out['seeds'])}). Leave-one-source-out family F1 at "
             f"alpha {out['alpha']}, delta {out['delta']}, u_max {out['u_max']}. Median milliseconds per task (one "
             "worker process per seed, wall clock, machine-dependent); speedups are per-task ratios, median "
             "[min, max] over seeds.", "",
             "Components on the final state of each stream (the general path against the incremental one):", "",
             "| n | m | readings | robust general | robust scalar | x | verify cold | verify warm | x | per-source "
             "rebuild | from stats | x | LOO general | LOO downdate | x |", "|" + "---|" * 15]
    for key, b in out["by_size"].items():
        n, m = key.split("|")
        md = b["median_ms"]
        lines.append(f"| {n} | {m} | {b['readings']} | {md['robust_general']:.2f} | {md['robust_scalar']:.2f} | "
                     f"{cell(b, 'robust')} | {md['verify_cold']:.2f} | {md['verify_warm']:.3f} | {cell(b, 'verify')} | "
                     f"{md['per_source_rebuild']:.2f} | {md['per_source_from_stats']:.3f} | {cell(b, 'per_source')} | "
                     f"{md['loo_general']:.2f} | {md['loo_downdate']:.3f} | {cell(b, 'loo')} |")
    lines += ["", "Stream decomposition (median ms per stream): rebuild + general (the R9F/R10C path), a persistent "
              "general BunnyNet (append, then general robust_assess), and the incremental path (TaskState and the "
              "scalar specialization); the ratios are per-task medians.", "",
              "| n | m | rebuild + general | persistent general | incremental | x persistence | x specialization | "
              "x total |", "|---|---|---|---|---|---|---|---|"]
    for key, b in out["by_size"].items():
        n, m = key.split("|")
        md, sp = b["median_ms"], b["speedup_median"]
        lines.append(f"| {n} | {m} | {md['stream_baseline']:.1f} | {md['stream_persistent_general']:.1f} | "
                     f"{md['stream_incremental']:.1f} | {sp['stream_persistence_only']:.1f} | "
                     f"{sp['stream_specialization_only']:.1f} | {cell(b, 'stream')} |")
    lines += ["", "Memory (medians, at the end of the stream, before compaction): the state's retained canonical "
              "bytes, bytes per reading, the owner's canonical memo and verification cache bytes, and the tracemalloc "
              "peak (KiB) of one re-assessment of the final state on each path:", "",
              "| n | m | state bytes | bytes/reading | memo bytes | cache bytes | peak rebuild+general | peak incremental |",
              "|---|---|---|---|---|---|---|---|"]
    for key, b in out["by_size"].items():
        n, m = key.split("|")
        r, p = b["retained_median"], b["peak_kib_median"]
        lines.append(f"| {n} | {m} | {r['state_canonical_bytes']} | {b['bytes_per_reading_median']:.0f} | "
                     f"{r['memo_text_bytes']} | {r['verification_cache_bytes']} | {p['rebuild_and_general']} | "
                     f"{p['incremental_reassess']} |")
    lines += ["", "Bytes by component after the stream (medians, canonical text; section 7.4), and the end-of-stream "
              "compaction (every source sealed):", "",
              "| n | m | core | dedup | revocation | provenance | partition other | state other | family | audit | "
              "compaction as predicted | state bytes before | after | record bytes |", "|" + "---|" * 14]
    def num(x):
        return "refused" if x is None else x

    for key, b in out["by_size"].items():
        n, m = key.split("|")
        a, c = b["accounting_median"], b["compaction"]
        lines.append(f"| {n} | {m} | {a['statistical_core']} | {a['deduplication']} | {a['revocation']} | "
                     f"{a['provenance']} | {a['partition_other']} | {a['state_other']} | {a['model_family']} | "
                     f"{a['audit']} | {c['as_predicted']}/{b['tasks']} | {num(c['state_bytes_before_median'])} | "
                     f"{num(c['state_bytes_after_median'])} | {num(c['record_bytes_median'])} |")
    pl = out["planner"]
    def r3(x):
        return "n/a" if x is None else f"{x:.3f}"

    lines += ["", f"Planner (R10D tasks, u_max 3): {pl['episodes']} episodes, {pl['episodes_multi_call']} with at least "
              f"two planning calls; {pl['later_calls_free']} with zero new nodes after the first call; first call's "
              f"share of the fresh nodes median {r3(pl['first_call_share_median'])}; persistent / fresh nodes median "
              f"{r3(pl['node_ratio_median'])}, max {r3(pl['node_ratio_max'])}; time speedup median "
              f"{r3(pl['time_speedup_median'])}; nodes total {pl['fresh_nodes_total']} fresh against "
              f"{pl['persistent_nodes_total']} persistent.", "",
              "## Preregistered hypotheses", "", "| id | statement | result |", "|---|---|---|"]
    for k, s in out["preregistration"].items():
        lines.append(f"| {k} | {s} | {'PASS' if out['hypotheses'][k] else 'FAIL'} |")
    lines += ["", f"Mismatches: {len(out['mismatches'])}. Checks: {json.dumps(out['checks'])}. "
              f"Wall time {out['wall_seconds']} s.", ""]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", action="store_true", help="development preview on DEV_SEEDS (printed, not reported)")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out")
    ap.add_argument("--markdown")
    args = ap.parse_args()
    seeds = DEV_SEEDS if args.dev else EVAL_SEEDS
    out = driver(seeds, args.jobs)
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
