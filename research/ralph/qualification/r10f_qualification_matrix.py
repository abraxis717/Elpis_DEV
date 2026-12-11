"""R10F qualification: different experimental worlds, matched budgets, selective risk and actual cost.

Run from research/ralph with an explicit PYTHONPATH (the script never changes sys.path):

    ENV="PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src:../pytorch/src"
    # 1. declare each Tower world's yield model from its development seeds (observable deliveries only)
    env $ENV python -B qualification/r10f_qualification_matrix.py --make-yield-tables
    # 2. development preview: the development worlds on the development seeds (printed, never reported)
    env $ENV python -B qualification/r10f_qualification_matrix.py --dev --work /tmp/r10f_dev
    # 3. the matrix: every world on the evaluation seeds
    env $ENV python -B qualification/r10f_qualification_matrix.py --work /tmp/r10f --jobs 4 \\
        --out docs/receipts/r10f_qualification_matrix.json --markdown docs/receipts/r10f_qualification_matrix.md

Seed banks, declared here before the evaluation was run:

* ``DEV_SEEDS`` 1000-1004 are for development only and are never reported.
* ``EVAL_SEEDS`` 1600-1619 are the R10F matrix and are not used for development.
* The consumed banks are not re-run: R9F 9 and 10-29, R10A 1100-1119, R10B 1200-1219, R10C
  1300-1319, R10D 1400-1419, R10E 1500-1519.

Worlds, declared in ``qualification_bench`` before the evaluation; each is development or held out:

* 15 evidence worlds from three new generator families: GA (sensor arrays), GB (nuisance chains and
  calibration) and GC (identity and provenance). 4 are development worlds and 11 are held out. Each
  world and seed has ``TASKS`` tasks. Every procedure and the oracle reference decide every task at
  every tolerance of ``U_GRID``; together these give the risk-coverage frontier. The first
  ``TIMED_TASKS`` tasks of each world and seed are also run end to end, each procedure in isolation,
  at u_max 3 and 6, to measure wall-clock latency. The first ``MEMORY_TASKS`` also get a
  tracemalloc peak per procedure.
* 4 Tower worlds, 1 development and 3 held out. They use the R9F suite generator with new knobs
  (alias topology, mirrors, faults, conflicts and the retrieval budget). Each world and seed has
  ``TOWER_TASKS`` tasks on a real Tower Session (random weights), used through ``Session.select``
  only. The policies are the R10A ladder, from ``naive_follow`` to the actual R9D controller and its
  revisions. Each world's declared yield model comes from its own development seeds
  (``--make-yield-tables``). The controller is also run with the R10A yield model, as a transfer
  check. Each world draws its suites from its own stream (``tower_suite_seed``).

Development discipline:

* Before the evaluation, procedures ran only on development worlds and only on the development
  seeds.
* Held-out worlds were generated on the development seeds only to check their structure
  (violators and scope). No procedure was run on them.
* The Tower yield tables come from the development seeds, by the fixed R10A procedure. They use
  observable deliveries only: no value, truth or outcome.

Uncertainty:

* Evidence tasks are independent draws, with one random stream per world, seed and task.
* Within one world, a paired difference is the mean of per-seed means, with a percentile bootstrap
  over seeds.
* Across held-out worlds, the aggregate is the mean over worlds of the per-world means, with a
  two-stage bootstrap (worlds, then seeds within each world). It treats the held-out worlds as
  exchangeable draws from the designed families, so variation between worlds (generator effects)
  widens it. The stratified bootstrap (worlds fixed, seeds resampled) is reported alongside.
* Tower tasks of one world and seed share an archive and a Session. Tower differences are therefore
  bootstrapped over seeds as clusters.
* Every interval is a 95% percentile interval from 2,000 deterministic resamples (seed 0).
* Seed-win counts are never used as a test.

Provenance: the development preview (the 4 development evidence worlds and TW_alias_heavy, on the
development seeds) ran before the commit of this preregistration. No hypothesis, world or threshold
was changed after it. Two reporting details were changed after it: a family refused for the
computation budget is excluded from the detection and localization denominators, and the JSON
lists are written on one line.

Preregistered hypotheses (``PREREGISTRATION``), stated before the evaluation. A failed hypothesis is
reported as failed, and the per-world results are reported whether or not they agree with the
aggregate.

* Q1 (validity under the scope). In every world, for each robust family and each tolerance, the
  false-claim rate over the tasks whose family holds a valid hypothesis is at most alpha + delta =
  1/4.
* Q2 (elimination budget). For each robust family, over every world and tolerance: valid hypotheses
  eliminated / valid hypotheses with a tested pair <= delta = 1/20.
* Q3 (exact parity). Zero mismatches. In the grid, every scalar report must equal the general
  report (digest). Every isolated end-to-end run must equal the grid's decision, interval and
  evaluation counts.
* Q4 (robustness across held-out worlds). robust_F1 − check_abstain, false claims per task, at
  u_max 6: the two-stage CI lies below 0.
* Q5 (net value across held-out worlds). robust_F1 − check_abstain, utility with lambda = 3, at
  u_max 6: the two-stage CI lies above 0.
* Q6 (price across held-out worlds). robust_F1 − check_abstain, correct answers per task on the
  tasks without a violator (and not blocked), at u_max 3: the two-stage CI lies below 0. This
  replicates R10C's P4. The price of robustness is reported as found.
* Q7 (two violators). In GA_two_faults_skewed, robust_F2 − robust_F1, false claims per task, at
  u_max 6: the seed-bootstrap CI lies below 0.
* G1 (generator strength). In each world that plants a failure the pairwise check cannot see by
  construction (``STRESS_WORLDS``), check_abstain makes false claims on at least 5% of tasks at
  u_max 6. A world that fails is recorded as a weak test of its failure mode.
* T1 (Tower boundary). In every Tower world and seed, the twin Sessions differ only in
  ``revision_checks``, by 2 x selects. The continuation is identical, and every page is a typed
  record.
* T2 (revision by checking). In each held-out Tower world, controller_check − controller, false
  claims per task, at u_max 3: the seed-bootstrap CI lies below 0.
* T3 (deliberation). In each held-out Tower world, the controller and design_threshold make the same
  commit decision on at least 95% of task-tolerance pairs.
"""
import argparse
import gzip
import hashlib
import json
import os
import platform
import re
import statistics
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from fractions import Fraction

DEV_SEEDS = (1000, 1001, 1002, 1003, 1004)
EVAL_SEEDS = tuple(range(1600, 1620))
CONSUMED = (9,) + tuple(range(10, 30)) + tuple(range(1100, 1120)) + tuple(range(1200, 1220)) + \
    tuple(range(1300, 1320)) + tuple(range(1400, 1420)) + tuple(range(1500, 1520))
TASKS = 20  # evidence tasks per world and seed
TIMED_TASKS = 8  # of which the first 8 are also timed end to end, each procedure isolated, at TIMED_U
MEMORY_TASKS = 2  # of which the first 2 also get a tracemalloc peak per procedure
TOWER_TASKS = 60  # Tower tasks per world and seed
TOWER_U = (3, 6)
TOWER_ALPHA = Fraction(1, 4)
SELECT_COST = Fraction(1, 20)
TOWER_POLICIES = ("naive_follow", "dedup_certified", "design_threshold", "controller", "controller_check",
                  "controller_resolve")
TRANSFER = "controller@r10a_table"
LAMBDAS = (1, 3, 9)
STRESS_WORLDS = ("GA_colluding_three", "GA_misdeclared_variance", "GB_one_chain_anchor", "GB_two_chains",
                 "GB_undeclared_chain", "GB_false_calibration", "GB_correlated_within", "GC_mirror_duplicates",
                 "GC_fan_mirrors", "GC_selective_budget")
COMPARISONS = (("robust_F1_vs_check_abstain", "check_abstain", "robust_F1"),
               ("robust_F1_vs_resolve_geometry", "resolve_geometry", "robust_F1"),
               ("robust_F2_vs_robust_F1", "robust_F1", "robust_F2"),
               ("robust_F1_cm_vs_robust_F1", "robust_F1", "robust_F1_cm"),
               ("check_abstain_vs_no_check", "no_check", "check_abstain"),
               ("dedup_intake_vs_naive_intake", "naive_intake", "check_abstain"))
TOWER_COMPARISONS = (("deduplication", "naive_follow", "dedup_certified"),
                     ("stop_rule_vs_exhaustive", "dedup_certified", "design_threshold"),
                     ("deliberative_control", "design_threshold", "controller"),
                     ("revision_check_abstain", "controller", "controller_check"),
                     ("revision_resolve", "controller", "controller_resolve"),
                     ("yield_model_transfer", "controller", TRANSFER))
TABLE_MODULE = "src/ralph/integration/r10f_yield_tables.py"
PREREGISTRATION = {
    "Q1": "every world, robust family and tolerance: false claims / tasks whose family holds a valid hypothesis "
          "<= alpha + delta = 1/4",
    "Q2": "each robust family, over every world and tolerance: valid hypotheses eliminated / valid hypotheses with "
          "a tested pair <= delta = 1/20",
    "Q3": "zero mismatches: scalar against general report digests at every grid point; isolated end-to-end runs "
          "against the grid's decision, interval and evaluation counts",
    "Q4": "held-out worlds, u_max 6: robust_F1 - check_abstain false claims per task, two-stage CI95 upper < 0",
    "Q5": "held-out worlds, u_max 6: robust_F1 - check_abstain utility (lambda 3) per task, two-stage CI95 lower > 0",
    "Q6": "held-out worlds, u_max 3, tasks without a violator: robust_F1 - check_abstain correct per task, "
          "two-stage CI95 upper < 0 (the price)",
    "Q7": "GA_two_faults_skewed, u_max 6: robust_F2 - robust_F1 false claims per task, seed-bootstrap CI95 upper < 0",
    "G1": f"stress worlds {list(STRESS_WORLDS)}, u_max 6: check_abstain false-claim rate >= 0.05 in each "
          "(otherwise the world is a weak test of its failure mode)",
    "T1": "every Tower world and seed: twin Sessions differ only in revision_checks (= 2 x selects); continuation "
          "identical; every page a typed record",
    "T2": "each held-out Tower world, u_max 3: controller_check - controller false claims per task, seed-bootstrap "
          "CI95 upper < 0",
    "T3": "each held-out Tower world: controller and design_threshold make the same commit decision on >= 95% of "
          "task-tolerance pairs",
}


def dump(obj) -> str:
    """Indented JSON with every list of scalars on one line."""
    text = json.dumps(obj, indent=1, default=str)
    return re.sub(r"\[\n\s*([^\[\]{}]*?)\n\s*\]", lambda m: "[" + re.sub(r",\n\s*", ", ", m.group(1)) + "]", text)


def r6(x):
    return None if x is None else round(x, 6)


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return r6(sum(xs) / len(xs)) if xs else None


def _median(xs):
    xs = [x for x in xs if x is not None]
    return r6(statistics.median(xs)) if xs else None


def _p90(xs):
    xs = sorted(x for x in xs if x is not None)
    return r6(xs[min(len(xs) - 1, int(0.9 * len(xs)))]) if xs else None


# --------------------------------------------------------------------------- evidence worlds

VERDICT = {"CORRECT": "C", "FALSE_CLAIM": "F", "ABSTAIN": "A"}
ROW_KEYS = {"abs_error": "e", "width": "w", "hull_width": "hw", "in_scope": "s", "valid": "nv",
            "valid_eliminated": "ve", "valid_tested": "vt", "detected": "det", "false_alarm": "fa",
            "localized": "loc", "incorrect_revocation": "ir", "evaluations": "ev", "pair_tests": "pt",
            "state_bytes": "sb", "family_bytes": "fb", "method": "m", "consistency": "c", "verified": "vf"}


def compact(rec: dict) -> dict:
    """The per-task record the aggregation needs (no hypothesis names, no intervals)."""
    rows = {}
    for p, by_u in rec["rows"].items():
        rows[p] = {}
        for u, row in by_u.items():
            c = {"v": VERDICT[row["verdict"]], "r": row["reason"]}
            for k, short in ROW_KEYS.items():
                if row.get(k) is not None:
                    c[short] = row[k]
            if "eliminated" in row:
                c["ne"] = len(row["eliminated"])
            if row.get("revoked") is not None:
                c["rv"] = 1
            rows[p][u] = c
    return {"index": rec["index"], "blocked": rec["blocked"], "n": len(rec["sources"]), "delivered": rec["delivered"],
            "excluded": rec["excluded"], "mirrors_merged": rec["mirrors_merged"], "violators": len(rec["violators"]),
            "faulty": rec["faulty"], "single": rec["single_violator"] is not None, "in_scope": rec["in_scope"],
            "family_size": rec["family_size"], "mismatches": rec["mismatches"], "ms": rec["ms"],
            "peak_kib": rec["peak_kib"], "tags": sorted({t[0] for t in rec["tags"]}), "rows": rows}


def evidence_cell(job) -> dict:
    world, seed, tasks, timed_n, memory_n = job
    from ralph.integration.qualification_bench import make_task, run_task
    t0 = time.perf_counter()
    out = [compact(run_task(make_task(world, seed, i), timed=i < timed_n, memory=i < memory_n)) for i in range(tasks)]
    return {"world": world, "seed": seed, "seconds": round(time.perf_counter() - t0, 3), "tasks": out}


def run_evidence(worlds, seeds, jobs: int, tasks: int) -> list:
    weight = {w: i for i, w in enumerate(("GA_wide_two_point", "GA_two_faults_skewed", "GA_dense_uniform",
                                          "GC_selective_budget", "GC_fan_mirrors", "GA_colluding_three"))}
    work = sorted(((w, s, tasks, min(TIMED_TASKS, tasks), min(MEMORY_TASKS, tasks)) for w in worlds for s in seeds),
                  key=lambda j: (weight.get(j[0], 99), j[0], j[1]))
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        return list(pool.map(evidence_cell, work, chunksize=1))


# --------------------------------------------------------------------------- Tower worlds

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


def _suites(name: str, seed: int, tasks: int) -> dict:
    from ralph.integration.active_bench import make_suite
    from ralph.integration.qualification_bench import TOWER_WORLDS, tower_suite_seed
    w = TOWER_WORLDS[name]
    suites = {u: make_suite(tower_suite_seed(name, seed), tasks, u_max=u, alpha=TOWER_ALPHA, **w.suite_kwargs())
              for u in TOWER_U}
    if any(s.pages != suites[TOWER_U[0]].pages for s in suites.values()):
        raise SystemExit("the tolerance must not change the archive")
    return suites


def make_yield_tables(tasks: int = TOWER_TASKS) -> None:
    import torch
    from r9f_active_matrix import encode
    from ralph.integration.active_bench import REGISTRY
    from ralph.integration.qualification_bench import TOWER_WORLD_LIST
    from ralph.integration.tower_host import observe_yields
    m = _tower()
    tables = {}
    with torch.no_grad():
        for w in TOWER_WORLD_LIST:
            table = tables.setdefault(w.name, {})
            for seed in DEV_SEEDS:
                suite = _suites(w.name, seed, tasks)[TOWER_U[0]]
                a, _ = _sessions(m, suite, twin=False)
                for kind, bucket in observe_yields(a, encode, [t.task for t in suite.truths], REGISTRY).items():
                    for k, n in bucket.items():
                        table.setdefault(kind, {})[k] = table.setdefault(kind, {}).get(k, 0) + n
    lines = ['"""Declared yield tables of the R10F Tower worlds. GENERATED; do not edit by hand.', "",
             "Generated by ``qualification/r10f_qualification_matrix.py --make-yield-tables``: for each Tower world",
             "(``qualification_bench.TOWER_WORLDS``), the observed deliveries of exhaustive retrieval (every offered",
             "select, in discovery order) on that world's suites for the development seeds",
             f"{DEV_SEEDS[0]}-{DEV_SEEDS[-1]} ({tasks} tasks each), on a real Tower Session (random weights, seed 3, R9F",
             "geometry). This is the R10A procedure, unchanged. Each entry counts selects of one kind with one",
             "outcome: the new de-duplicated declared readings per evidence class and the new names revealed. Only",
             "observable quantities; no value, truth or fault label. The development seeds are not used for any",
             'reported result."""', f"DEV_SEEDS = {DEV_SEEDS!r}", f"TASKS_PER_SEED = {tasks}", "TABLES = {"]
    for name in sorted(tables):
        lines.append(f"    {name!r}: {{")
        for kind in sorted(tables[name]):
            lines.append(f"        {kind!r}: {{")
            for key in sorted(tables[name][kind]):
                lines.append(f"            {key!r}: {tables[name][kind][key]},")
            lines.append("        },")
        lines.append("    },")
    lines.append("}")
    text = "\n".join(lines) + "\n"
    with open(TABLE_MODULE, "w") as fh:
        fh.write(text)
    print(json.dumps({"written": TABLE_MODULE, "sha256": hashlib.sha256(text.encode()).hexdigest(),
                      "worlds": {n: {k: {"outcomes": len(v), "selects": sum(v.values())} for k, v in t.items()}
                                 for n, t in tables.items()}}))


def tower_worker(seed: int, out_path: str, worlds, tasks: int) -> None:
    import torch
    from r9f_active_matrix import continuation, encode, footprint, grammar_check
    from ralph.integration.active_bench import REGISTRY, oracle
    from ralph.integration.fair_bench import oracle_row, run_fair_policy, task_metrics
    from ralph.integration.qualification_bench import tower_suite_seed
    from ralph.integration.r10a_yield_table import TABLE as R10A_TABLE
    from ralph.integration.r10f_yield_tables import DEV_SEEDS as TABLE_SEEDS, TABLES
    from ralph.integration.tower_host import yield_model_from_table
    transfer = yield_model_from_table(R10A_TABLE, SELECT_COST, provenance="R10A yield table (R9F suite generator), "
                                      "transferred unchanged to an R10F world")
    report = {"seed": seed, "tasks": tasks, "worlds": {}}
    m = _tower()
    with torch.no_grad():
        for name in worlds:
            t_start = time.perf_counter()
            model = yield_model_from_table(TABLES[name], SELECT_COST, provenance=f"R10F yield table of {name}: "
                                           f"exhaustive-retrieval deliveries on development seeds {TABLE_SEEDS}")
            suites = _suites(name, seed, tasks)
            a, b = _sessions(m, suites[TOWER_U[0]])
            if footprint(a) != footprint(b):
                raise SystemExit("twin sessions differ before any policy acted")
            settings, selects = [], 0
            for u, suite in suites.items():
                truths = suite.truths
                feasible = [oracle(t)["feasible"] for t in truths]
                rows = {}
                for policy in TOWER_POLICIES + (TRANSFER,):
                    cache, res = {}, []
                    for t, f in zip(truths, feasible):
                        out, meta = run_fair_policy("controller" if policy == TRANSFER else policy, a, encode, t.task,
                                                    REGISTRY, model=transfer if policy == TRANSFER else model,
                                                    cache=cache)
                        selects += out.selects
                        met = task_metrics(policy, out, t, f)
                        met.update(ms=round(1000 * meta["seconds"], 4), planning_nodes=meta.get("planning_nodes", 0))
                        res.append(met)
                    rows[policy] = res
                rows["oracle"] = [task_metrics("oracle", oracle_row(t), t, f) for t, f in zip(truths, feasible)]
                settings.append({"u_max": u, "rows": rows, "feasible": sum(feasible),
                                 "tags": [list(t.tags) for t in truths]})
            fa, fb = footprint(a), footprint(b)
            delta = fa["counters"]["revision_checks"] - fb["counters"]["revision_checks"]
            ca, cb = continuation(a), continuation(b)
            report["worlds"][name] = {
                "suite_seed": tower_suite_seed(name, seed), "grammar": grammar_check(suites[TOWER_U[0]].pages),
                "seconds": round(time.perf_counter() - t_start, 2), "settings": settings,
                "footprint": {
                    "differing_sections": sorted(k for k in fa if fa[k] != fb[k]),
                    "counters_equal_except_revision_checks": {k: v for k, v in fa["counters"].items()
                                                              if k != "revision_checks"} ==
                    {k: v for k, v in fb["counters"].items() if k != "revision_checks"},
                    "revision_check_delta": delta, "selects": selects,
                    "revision_checks_explained": delta == 2 * selects, "continuation_equal": ca[:3] == cb[:3]}}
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


# --------------------------------------------------------------------------- evidence aggregation

def _rowset(tasks, p, u):
    return [t["rows"][p][str(u)] for t in tasks]


def summarize(tasks: list, p: str, u) -> dict:
    """Metrics of one procedure at one tolerance over a list of compact task records."""
    from ralph.integration.qualification_bench import KINDS
    rows = _rowset(tasks, p, u)
    n = len(rows)
    correct = sum(r["v"] == "C" for r in rows)
    false = sum(r["v"] == "F" for r in rows)
    commits = correct + false
    feasible = [t["rows"]["oracle_model"][str(u)]["v"] != "A" for t in tasks]
    out = {"tasks": n, "commits": commits, "correct": correct, "false": false, "abstain": n - commits,
           "commit_rate": r6(commits / n) if n else None, "false_per_task": r6(false / n) if n else None,
           "selective_risk": r6(false / commits) if commits else None,
           "coverage_of_commits": r6(correct / commits) if commits else None,
           "oracle_feasible": sum(feasible),
           "abstain_on_oracle_feasible": sum(f and r["v"] == "A" for f, r in zip(feasible, rows)),
           "commit_on_oracle_infeasible": sum(not f and r["v"] != "A" for f, r in zip(feasible, rows)),
           "mean_abs_error": _mean(r.get("e") for r in rows if r["v"] != "A"),
           "mean_width": _mean(r.get("w") for r in rows if r["v"] != "A"),
           "utility_per_task": {str(lam): r6((correct - lam * false) / n) if n else None for lam in LAMBDAS},
           "evaluations_per_task": _mean(r.get("ev", 0) for r in rows),
           "pair_tests_per_task": _mean(r.get("pt", 0) for r in rows),
           "reasons": dict(Counter(r["r"].split(":")[0] for r in rows).most_common(6))}
    live = [(t, r) for t, r in zip(tasks, rows) if not t["blocked"]]
    if p in ("check_abstain", "resolve_geometry") + tuple(KINDS):
        faulty = [r for t, r in live if t["faulty"] and "det" in r]  # a refused family detected nothing, missed nothing
        honest = [r for t, r in live if not t["faulty"] and "det" in r]
        out["faulty_tasks"], out["honest_tasks"] = len(faulty), len(honest)
        out["detection_rate"] = _mean(float(bool(r.get("det"))) for r in faulty)
        out["false_alarm_rate"] = _mean(float(bool(r.get("det"))) for r in honest)
    if p in ("resolve_geometry",) + tuple(KINDS):
        single = [r for t, r in live if t["single"] and "loc" in r]
        out["single_violator_tasks"] = len(single)
        out["localization_rate"] = _mean(float(bool(r.get("loc"))) for r in single)
    if p == "resolve_geometry":
        out["revocations"] = sum(r.get("rv", 0) for r in rows)
        out["incorrect_revocations"] = sum(bool(r.get("ir")) for r in rows)
    if p in KINDS:
        ins = [r for _, r in live if r.get("s")]
        outs = [r for _, r in live if not r.get("s")]
        valid = sum(r.get("nv", 0) for r in rows)
        elim = sum(r.get("ve", 0) for r in rows)
        tested = sum(r.get("vt", 0) for r in rows)
        out.update(in_scope_tasks=len(ins), false_in_scope=sum(r["v"] == "F" for r in ins),
                   commits_out_of_scope=sum(r["v"] != "A" for r in outs), false_out_of_scope=sum(r["v"] == "F" for r in outs),
                   false_rate_in_scope=r6(sum(r["v"] == "F" for r in ins) / len(ins)) if ins else None,
                   valid_hypotheses=valid, valid_eliminated=elim, valid_tested=tested,
                   true_model_retention=r6(1 - elim / valid) if valid else None,
                   false_elimination_rate=r6(elim / tested) if tested else None,
                   hull_width_mean=_mean(r.get("hw") for r in rows), hull_width_median=_median(r.get("hw") for r in rows),
                   budget_refusals=sum(r["r"] == "COMPUTATION_BUDGET" for r in rows),
                   methods=dict(Counter(r["m"] for r in rows if "m" in r)),
                   consistency=dict(Counter(r["c"] for r in rows if "c" in r)))
    return out


def cost(tasks: list, p: str) -> dict:
    """Latency (timed tasks), memory (memory tasks) and retained bytes of one procedure."""
    out = {}
    for u in (3, 6):
        ms = [t["ms"][f"{p}|{u}"] for t in tasks if f"{p}|{u}" in t["ms"]]
        out[f"u{u}"] = {"timed_tasks": len(ms), "ms_median": _median(ms), "ms_p90": _p90(ms), "ms_mean": _mean(ms)}
    rows = [t["rows"][p]["6"] for t in tasks]
    peaks = [t["peak_kib"][p] for t in tasks if p in t["peak_kib"]]
    out.update(peak_kib_median=_median(peaks), peak_kib_max=max(peaks) if peaks else None, memory_tasks=len(peaks),
               state_bytes_median=_median(r.get("sb") for r in rows),
               state_bytes_max=max((r["sb"] for r in rows if "sb" in r), default=None),
               family_bytes_median=_median(r.get("fb") for r in rows),
               family_bytes_max=max((r["fb"] for r in rows if "fb" in r), default=None))
    return out


def _metric(name: str):
    return {"false": lambda r: r["v"] == "F", "correct": lambda r: r["v"] == "C", "commit": lambda r: r["v"] != "A",
            "utility_l3": lambda r: 1 if r["v"] == "C" else -3 if r["v"] == "F" else 0}[name]


def seed_cells(by_cell: dict, worlds, without: str, with_: str, u, metric: str, subset=None) -> dict:
    """{world: [per-seed mean of (with - without)]}, over the tasks of ``subset`` (all if None)."""
    f = _metric(metric)
    cells = {}
    for w in worlds:
        vals = []
        for seed in sorted(s for (ww, s) in by_cell if ww == w):
            ts = [t for t in by_cell[(w, seed)] if subset is None or subset(t)]
            if ts:
                vals.append(sum(float(f(t["rows"][with_][str(u)])) - float(f(t["rows"][without][str(u)]))
                                for t in ts) / len(ts))
        if vals:
            cells[w] = vals
    return cells


def compare(by_cell: dict, worlds, without: str, with_: str, u, metric: str, subset=None) -> dict:
    from ralph.integration.fair_bench import bootstrap_mean_ci
    from ralph.integration.qualification_bench import stratified_bootstrap, two_stage_bootstrap
    cells = seed_cells(by_cell, worlds, without, with_, u, metric, subset)
    per_world = {w: bootstrap_mean_ci(v) for w, v in cells.items()}
    below = sorted(w for w, c in per_world.items() if c[2] is not None and c[2] < 0)
    above = sorted(w for w, c in per_world.items() if c[1] is not None and c[1] > 0)
    return {"two_stage": list(two_stage_bootstrap(cells)), "stratified": list(stratified_bootstrap(cells)),
            "per_world": {w: list(c) for w, c in per_world.items()}, "worlds": len(cells),
            "worlds_ci_below_0": below, "worlds_ci_above_0": above,
            "worlds_ci_across_0": sorted(set(per_world) - set(below) - set(above))}


def evidence_report(cells: list) -> dict:
    from ralph.integration.qualification_bench import KINDS, PROCEDURES, REFERENCES, U_GRID, WORLDS
    by_cell = {(c["world"], c["seed"]): c["tasks"] for c in cells}
    worlds = [w for w in WORLDS if any(k[0] == w for k in by_cell)]
    by_world = {w: [t for (ww, s) in sorted(by_cell) if ww == w for t in by_cell[(ww, s)]] for w in worlds}
    procs = PROCEDURES + REFERENCES
    per_world = {}
    for w in worlds:
        ts = by_world[w]
        live = [t for t in ts if not t["blocked"]]
        per_world[w] = {
            "family": WORLDS[w].family, "split": WORLDS[w].split, "note": WORLDS[w].note,
            "seeds": len({s for (ww, s) in by_cell if ww == w}), "tasks": len(ts),
            "blocked": dict(Counter(t["blocked"] for t in ts if t["blocked"])),
            "faulty_share": _mean(float(t["faulty"]) for t in live),
            "violators_hist": dict(sorted(Counter(t["violators"] for t in live).items())),
            "single_violator_share": _mean(float(t["single"]) for t in live),
            "in_scope_share": {k: _mean(float(t["in_scope"][k]) for t in live) for k in KINDS.values()},
            "sources_median": _median(t["n"] for t in live), "sources_max": max((t["n"] for t in live), default=0),
            "delivered_median": _median(t["delivered"] for t in ts),
            "excluded_tasks": sum(t["excluded"] > 0 for t in ts), "mirrors_merged": sum(t["mirrors_merged"] for t in ts),
            "family_size_median": {p: _median(t["family_size"].get(p) for t in live) for p in KINDS},
            "family_size_max": {p: max((t["family_size"][p] for t in live if p in t["family_size"]), default=0)
                                for p in KINDS},
            "tags": dict(Counter(tag for t in ts for tag in t["tags"])),
            "procedures": {p: {str(u): summarize(ts, p, u) for u in (3, 6)} for p in procs},
            "frontier": {p: {str(u): [summarize(ts, p, u)[k] for k in ("commit_rate", "selective_risk", "false_per_task")]
                             for u in U_GRID} for p in procs},
            "cost": {p: cost(ts, p) for p in PROCEDURES},
            "verdict_cells": {p: {str(u): [[sum(t["rows"][p][str(u)]["v"] == v for t in by_cell[(w, s)]) for v in "CFA"]
                                          for s in sorted(ss for (ww, ss) in by_cell if ww == w)]
                                  for u in (3, 6)} for p in procs},
        }
    splits = {}
    for split in ("held_out", "development"):
        ws = [w for w in worlds if WORLDS[w].split == split]
        if not ws:
            continue
        pooled = [t for w in ws for t in by_world[w]]
        splits[split] = {"worlds": ws, "tasks": len(pooled),
                         "pooled": {p: {str(u): summarize(pooled, p, u) for u in (3, 6)} for p in procs},
                         "frontier_pooled": {p: {str(u): [summarize(pooled, p, u)[k] for k in
                                                          ("commit_rate", "selective_risk", "false_per_task")]
                                                 for u in U_GRID} for p in procs},
                         "frontier_mean_over_worlds": {p: {str(u): [_mean(per_world[w]["frontier"][p][str(u)][i]
                                                                          for w in ws) for i in range(3)]
                                                           for u in U_GRID} for p in procs}}
    agg = "held_out" if "held_out" in splits else "development"
    agg_worlds = splits[agg]["worlds"]
    comparisons = {}
    for name, without, with_ in COMPARISONS:
        comparisons[name] = {"without": without, "with": with_, "split": agg}
        for u in (3, 6):
            for metric in ("false", "correct", "utility_l3", "commit"):
                comparisons[name][f"u{u}:{metric}"] = compare(by_cell, agg_worlds, without, with_, u, metric)
    honest = compare(by_cell, agg_worlds, "check_abstain", "robust_F1", 3, "correct",
                     subset=lambda t: not t["blocked"] and not t["faulty"])
    mism = [(w, s, t["index"], x) for (w, s), ts in sorted(by_cell.items()) for t in ts for x in t["mismatches"]]
    robust_commits_timed = [(t["rows"][p][str(u)].get("vf")) for ts in by_cell.values() for t in ts
                            for p in KINDS for u in (3, 6) if f"{p}|{u}" in t["ms"] and t["rows"][p][str(u)]["v"] != "A"]
    checks = {"mismatches": len(mism), "mismatch_examples": [list(x) for x in mism[:10]],
              "robust_methods": dict(Counter(r.get("m") for ts in by_cell.values() for t in ts for p in KINDS
                                             for r in t["rows"][p].values() if r.get("m"))),
              "robust_commits_in_isolated_runs": len(robust_commits_timed),
              "robust_commits_verified_in_isolated_runs": sum(v is True for v in robust_commits_timed),
              "cells": len(by_cell), "seconds_per_cell_max": None}
    return {"by_cell": by_cell, "worlds": worlds, "per_world": per_world, "splits": splits, "aggregate_split": agg,
            "comparisons": comparisons, "price_honest_u3": honest, "mismatches": mism, "checks": checks}


# --------------------------------------------------------------------------- Tower aggregation

def tower_report(reports: dict) -> dict:
    from ralph.integration.fair_bench import aggregate, paired
    from ralph.integration.qualification_bench import TOWER_WORLDS
    seeds = sorted(reports)
    names = [w for w in TOWER_WORLDS if all(w in reports[s]["worlds"] for s in seeds)]
    out, checks = {}, {"seeds": len(seeds), "world_seed_pairs": 0, "only_counters_differ": 0,
                       "revision_checks_explained": 0, "counters_equal_except_revision_checks": 0,
                       "continuation_equal": 0, "grammar_ok": 0, "selects": 0}
    for name in names:
        ws = {s: reports[s]["worlds"][name] for s in seeds}
        for r in ws.values():
            f = r["footprint"]
            checks["world_seed_pairs"] += 1
            checks["only_counters_differ"] += f["differing_sections"] == ["counters"]
            checks["revision_checks_explained"] += f["revision_checks_explained"]
            checks["counters_equal_except_revision_checks"] += f["counters_equal_except_revision_checks"]
            checks["continuation_equal"] += f["continuation_equal"]
            checks["grammar_ok"] += r["grammar"]["all_pages_typed_records"]
            checks["selects"] += f["selects"]
        entry = {"split": TOWER_WORLDS[name].split, "note": TOWER_WORLDS[name].note,
                 "config": {k: str(v) for k, v in TOWER_WORLDS[name].suite_kwargs().items()},
                 "seconds_mean": _mean(r["seconds"] for r in ws.values()), "settings": {}}
        for u in TOWER_U:
            sets = {s: next(x for x in r["settings"] if x["u_max"] == u) for s, r in ws.items()}
            policies = list(next(iter(sets.values()))["rows"])
            e = {"tasks": sum(len(x["tags"]) for x in sets.values()), "feasible": sum(x["feasible"] for x in sets.values()),
                 "policies": {}, "comparisons": {}}
            for p in policies:
                rows = [m for x in sets.values() for m in x["rows"][p]]
                a = aggregate(rows)
                a["utility_per_task"] = {k: r6(float(Fraction(v)) / len(rows)) for k, v in a.pop("utility").items()}
                if p != "oracle":
                    a.update(ms_median=_median(m["ms"] for m in rows), ms_p90=_p90(m["ms"] for m in rows),
                             ms_mean=_mean(m["ms"] for m in rows), planning_nodes=sum(m["planning_nodes"] for m in rows),
                             selects_per_task=r6(a["selects"] / len(rows)),
                             assessments_per_task=r6(a["assessments"] / len(rows)))
                e["policies"][p] = a
            per_seed = {s: x["rows"] for s, x in sets.items()}
            for cname, without, with_ in TOWER_COMPARISONS:
                e["comparisons"][cname] = {
                    "without": without, "with": with_,
                    "false_claims": paired(per_seed, without, with_, lambda m: m["commit"] and not m["covered"]),
                    "correct": paired(per_seed, without, with_, lambda m: m["commit"] and m["covered"]),
                    "commits": paired(per_seed, without, with_, lambda m: m["commit"]),
                    "utility_lambda3_c1/20": paired(per_seed, without, with_,
                                                    lambda m: _tower_utility(m, 3, SELECT_COST)),
                    "selects": paired(per_seed, without, with_, lambda m: m["selects"])}
            same = [(x["rows"]["controller"][i]["commit"] == x["rows"]["design_threshold"][i]["commit"],
                     x["rows"]["controller"][i]["selects"] == x["rows"]["design_threshold"][i]["selects"],
                     x["rows"][TRANSFER][i]["commit"] == x["rows"]["controller"][i]["commit"],
                     x["rows"][TRANSFER][i]["selects"] == x["rows"]["controller"][i]["selects"])
                    for x in sets.values() for i in range(len(x["tags"]))]
            e["controller_vs_design_threshold"] = {"pairs": len(same), "same_commit": sum(a for a, _, _, _ in same),
                                                   "same_selects": sum(b for _, b, _, _ in same)}
            e["transfer_vs_matched_model"] = {"pairs": len(same), "same_commit": sum(c for _, _, c, _ in same),
                                              "same_selects": sum(d for _, _, _, d in same)}
            entry["settings"][str(u)] = e
        out[name] = entry
    return {"seeds": seeds, "worlds": out, "checks": checks}


def _tower_utility(m: dict, lam, c) -> float:
    gain = 0.0
    if m["commit"]:
        gain = 1.0 if m["covered"] else -float(lam)
    return gain - float(c) * m["selects"]


# --------------------------------------------------------------------------- hypotheses

def hypotheses(ev: dict | None, tw: dict | None) -> dict:
    from ralph.integration.qualification_bench import KINDS, TOWER_WORLDS, U_GRID
    H = {}
    if ev is not None:
        # Q1 and Q2 need every tolerance; summarize per world on demand.
        by_world = {w: [t for (ww, s) in sorted(ev["by_cell"]) if ww == w for t in ev["by_cell"][(ww, s)]]
                    for w in ev["worlds"]}
        cells, vacuous = [], []
        totals = {p: [0, 0] for p in KINDS}
        for w in ev["worlds"]:
            for p in KINDS:
                for u in U_GRID:
                    s = summarize(by_world[w], p, u)
                    totals[p][0] += s["valid_eliminated"]
                    totals[p][1] += s["valid_tested"]
                    if s["in_scope_tasks"]:
                        cells.append((w, p, u, s["false_in_scope"], s["in_scope_tasks"]))
                    else:
                        vacuous.append((w, p, u))
        worst = max(cells, key=lambda c: (c[3] / c[4], c[4]))
        H["Q1"] = {"pass": all(f <= Fraction(1, 4) * n for _, _, _, f, n in cells), "cells_tested": len(cells),
                   "cells_without_in_scope_tasks": len(vacuous),
                   "false_in_scope_total": sum(c[3] for c in cells), "in_scope_task_cells_total": sum(c[4] for c in cells),
                   "worst": {"world": worst[0], "procedure": worst[1], "u_max": worst[2], "false": worst[3],
                             "in_scope_tasks": worst[4], "rate": r6(worst[3] / worst[4])},
                   "cells_with_false_in_scope": [list(c) for c in cells if c[3]]}
        H["Q2"] = {"pass": all(e <= Fraction(1, 20) * t for e, t in totals.values()),
                   "per_family": {p: {"eliminated": e, "tested": t, "rate": r6(e / t) if t else None}
                                  for p, (e, t) in totals.items()}}
        H["Q3"] = {"pass": not ev["mismatches"], "mismatches": len(ev["mismatches"])}
        agg = ev["aggregate_split"]
        c = ev["comparisons"]["robust_F1_vs_check_abstain"]
        q4, q5, q6 = c["u6:false"], c["u6:utility_l3"], ev["price_honest_u3"]
        H["Q4"] = {"pass": q4["two_stage"][2] is not None and q4["two_stage"][2] < 0, "split": agg,
                   "two_stage": q4["two_stage"], "stratified": q4["stratified"]}
        H["Q5"] = {"pass": q5["two_stage"][1] is not None and q5["two_stage"][1] > 0, "split": agg,
                   "two_stage": q5["two_stage"], "stratified": q5["stratified"]}
        H["Q6"] = {"pass": q6["two_stage"][2] is not None and q6["two_stage"][2] < 0, "split": agg,
                   "two_stage": q6["two_stage"], "stratified": q6["stratified"], "worlds": q6["worlds"]}
        if "GA_two_faults_skewed" in ev["worlds"]:
            q7 = compare(ev["by_cell"], ["GA_two_faults_skewed"], "robust_F1", "robust_F2", 6, "false")
            ci = q7["per_world"]["GA_two_faults_skewed"]
            H["Q7"] = {"pass": ci[2] is not None and ci[2] < 0, "ci": ci}
        else:
            H["Q7"] = {"pass": None, "note": "GA_two_faults_skewed not in this run"}
        g1 = {}
        for w in STRESS_WORLDS:
            if w in ev["per_world"]:
                s = ev["per_world"][w]["procedures"]["check_abstain"]["6"]
                g1[w] = {"false_rate": s["false_per_task"], "strong": s["false_per_task"] >= 0.05}
        H["G1"] = {"pass": all(v["strong"] for v in g1.values()) if len(g1) == len(STRESS_WORLDS) else None,
                   "worlds": g1, "weak": sorted(w for w, v in g1.items() if not v["strong"])}
    if tw is not None:
        k = tw["checks"]
        H["T1"] = {"pass": k["world_seed_pairs"] > 0 and all(
            k[x] == k["world_seed_pairs"] for x in ("only_counters_differ", "revision_checks_explained",
                                                    "counters_equal_except_revision_checks", "continuation_equal",
                                                    "grammar_ok")), **k}
        held = [w for w in tw["worlds"] if TOWER_WORLDS[w].split == "held_out"]
        t2, t3 = {}, {}
        for w in tw["worlds"]:
            ci = tw["worlds"][w]["settings"]["3"]["comparisons"]["revision_check_abstain"]["false_claims"]
            t2[w] = {"mean": ci["mean_per_task"], "ci": ci["ci95_seed_bootstrap"],
                     "below_0": ci["ci95_seed_bootstrap"][1] is not None and ci["ci95_seed_bootstrap"][1] < 0}
            pairs = sum(tw["worlds"][w]["settings"][str(u)]["controller_vs_design_threshold"]["pairs"] for u in TOWER_U)
            same = sum(tw["worlds"][w]["settings"][str(u)]["controller_vs_design_threshold"]["same_commit"]
                       for u in TOWER_U)
            t3[w] = {"pairs": pairs, "same_commit": same, "share": r6(same / pairs) if pairs else None}
        H["T2"] = {"pass": all(t2[w]["below_0"] for w in held) if held else None, "worlds": t2, "tested": held}
        H["T3"] = {"pass": all(t3[w]["share"] >= 0.95 for w in held) if held else None, "worlds": t3, "tested": held}
    return H


# --------------------------------------------------------------------------- driver

def driver(args) -> dict:
    from ralph.integration.qualification_bench import TOWER_WORLDS, WORLDS
    t0 = time.perf_counter()
    seeds = list(args.seeds or (DEV_SEEDS if args.dev else EVAL_SEEDS))
    if set(seeds) & set(CONSUMED):
        raise SystemExit("a consumed seed bank must not be re-run")
    split = ("development",) if args.dev else ("development", "held_out")
    worlds = args.worlds or [w for w, c in WORLDS.items() if c.split in split]
    tower_worlds = args.tower_worlds or [w for w, c in TOWER_WORLDS.items() if c.split in split]
    os.makedirs(args.work, exist_ok=True)
    ev = tw = None
    timing = {}
    if worlds and not args.skip_evidence:
        cells = run_evidence(worlds, seeds, args.jobs, args.tasks)
        timing["evidence_seconds"] = round(time.perf_counter() - t0, 1)
        with gzip.open(os.path.join(args.work, "evidence_tasks.json.gz"), "wt") as fh:
            json.dump(cells, fh)
        ev = evidence_report(cells)
        ev["checks"]["seconds_per_cell_max"] = max(c["seconds"] for c in cells)
        ev["checks"]["seconds_per_cell_by_world"] = {
            w: _mean(c["seconds"] for c in cells if c["world"] == w) for w in ev["worlds"]}
    if tower_worlds and not args.skip_tower:
        t1 = time.perf_counter()
        reports = run_tower(tower_worlds, seeds, args.tower_jobs, args.tower_tasks, args.work)
        timing["tower_seconds"] = round(time.perf_counter() - t1, 1)
        tw = tower_report(reports)
    hyp = hypotheses(ev, tw)
    out = {"phase": "R10F", "script": "research/ralph/qualification/r10f_qualification_matrix.py",
           "mode": "development preview" if args.dev else "evaluation", "seeds": seeds,
           "dev_seeds": list(DEV_SEEDS), "eval_seeds": list(EVAL_SEEDS), "tasks_per_seed": args.tasks,
           "timed_tasks": TIMED_TASKS, "memory_tasks": MEMORY_TASKS, "tower_tasks_per_seed": args.tower_tasks,
           "preregistration": PREREGISTRATION,
           "hypotheses": hyp,
           "checks": {"eval_bank": seeds == list(EVAL_SEEDS), "no_consumed_seed": not set(seeds) & set(CONSUMED)},
           "worlds": {w: {"split": WORLDS[w].split, "family": WORLDS[w].family, "note": WORLDS[w].note,
                          "config": dict(WORLDS[w].canonical())} for w in worlds},
           "tower_worlds": {w: {"split": TOWER_WORLDS[w].split, "note": TOWER_WORLDS[w].note,
                                "config": {k: str(v) for k, v in TOWER_WORLDS[w].suite_kwargs().items()}}
                            for w in tower_worlds}}
    if ev is not None:
        out["evidence"] = {k: v for k, v in ev.items() if k not in ("by_cell", "mismatches")}
        out["checks"]["evidence"] = ev["checks"]
    if tw is not None:
        out["tower"] = tw
        out["checks"]["tower"] = tw["checks"]
    out["timing"] = timing | {"wall_seconds": round(time.perf_counter() - t0, 1)}
    out["environment"] = {"python": platform.python_version(), "jobs": args.jobs, "tower_jobs": args.tower_jobs}
    return out


# --------------------------------------------------------------------------- markdown

def _f(x, nd=3):
    if x is None:
        return "–"
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    return str(x)


def _ci(c, nd=3):
    if not c or c[0] is None:
        return "–"
    return f"{c[0]:+.{nd}f} [{c[1]:+.{nd}f}, {c[2]:+.{nd}f}]"


def markdown(out: dict) -> str:
    from ralph.integration.qualification_bench import KINDS, PROCEDURES, U_GRID
    L = [f"# R10F qualification matrix ({out['mode']})", "",
         f"Seeds {out['seeds'][0]}–{out['seeds'][-1]} ({len(out['seeds'])}); evidence worlds {out['tasks_per_seed']} "
         f"tasks per world and seed (the first {out['timed_tasks']} timed end to end, the first {out['memory_tasks']} "
         f"with a memory peak); Tower worlds {out['tower_tasks_per_seed']} tasks per world and seed. Total error "
         "budget 1/4 for every procedure (robust: answer 1/5, elimination 1/20). Paired differences are "
         "(with − without), mean per task [95% interval].", ""]
    L += ["## Preregistered hypotheses", "", "| id | statement | result |", "|---|---|---|"]
    for k, s in out["preregistration"].items():
        h = out["hypotheses"].get(k, {})
        res = "not run" if h.get("pass") is None else ("PASS" if h["pass"] else "FAIL")
        L.append(f"| {k} | {s} | {res} |")
    H = out["hypotheses"]
    L.append("")
    if "Q1" in H:
        w = H["Q1"]["worst"]
        L += [f"* Q1: {H['Q1']['cells_tested']} (world, family, tolerance) cells with in-scope tasks, "
              f"{H['Q1']['false_in_scope_total']} in-scope false claims in all; worst cell {w['world']} {w['procedure']} "
              f"u_max {w['u_max']}: {w['false']}/{w['in_scope_tasks']} = {_f(w['rate'])}. Cells without an in-scope "
              f"task: {H['Q1']['cells_without_in_scope_tasks']}.",
              "* Q2: " + "; ".join(f"{p} {v['eliminated']}/{v['tested']}" for p, v in H["Q2"]["per_family"].items()) + ".",
              f"* Q3: {H['Q3']['mismatches']} mismatches.",
              f"* Q4 ({H['Q4']['split']}): two-stage {_ci(H['Q4']['two_stage'])}; stratified {_ci(H['Q4']['stratified'])}.",
              f"* Q5 ({H['Q5']['split']}): two-stage {_ci(H['Q5']['two_stage'])}; stratified {_ci(H['Q5']['stratified'])}.",
              f"* Q6 ({H['Q6']['split']}, {H['Q6']['worlds']} worlds with tasks without a violator): two-stage "
              f"{_ci(H['Q6']['two_stage'])}; stratified {_ci(H['Q6']['stratified'])}.",
              f"* Q7: {_ci(H['Q7'].get('ci'))}." if H["Q7"].get("ci") else "* Q7: not run.",
              "* G1: " + "; ".join(f"{w} {_f(v['false_rate'])}" for w, v in H["G1"]["worlds"].items()) +
              (f". Weak: {', '.join(H['G1']['weak'])}." if H["G1"]["weak"] else ".")]
    if "T2" in H:
        L += ["* T2: " + "; ".join(f"{w} {_ci([v['mean']] + list(v['ci']))}" for w, v in H["T2"]["worlds"].items()) + ".",
              "* T3: " + "; ".join(f"{w} {v['same_commit']}/{v['pairs']}" for w, v in H["T3"]["worlds"].items()) + "."]
    L.append("")
    ev = out.get("evidence")
    if ev:
        pw = ev["per_world"]
        L += ["## Evidence worlds", "",
              "| world | split | tasks | blocked | faulty | violators (count: tasks) | in scope F1 / F2 / F1_cm | "
              "sources median (max) | F2 size max | what varies |", "|" + "---|" * 10]
        for w, d in pw.items():
            sc = d["in_scope_share"]
            L.append(f"| {w} | {d['split']} | {d['tasks']} | {sum(d['blocked'].values())} | {_f(d['faulty_share'], 2)} | "
                     f"{', '.join(f'{k}: {v}' for k, v in d['violators_hist'].items())} | {_f(sc['F1'], 2)} / "
                     f"{_f(sc['F2'], 2)} / {_f(sc['F1_cm'], 2)} | {_f(d['sources_median'], 0)} ({d['sources_max']}) | "
                     f"{d['family_size_max']['robust_F2']} | {d['note']} |")
        procs = list(PROCEDURES) + ["oracle_model"]
        for u in ("6", "3"):
            L += ["", f"### Per world at u_max {u}: correct / false claims (of {pw[next(iter(pw))]['tasks']} tasks)", "",
                  "| world | " + " | ".join(procs) + " |", "|---|" + "---|" * len(procs)]
            for w, d in pw.items():
                L.append(f"| {w} | " + " | ".join(f"{d['procedures'][p][u]['correct']} / {d['procedures'][p][u]['false']}"
                                                   for p in procs) + " |")
        for split, s in ev["splits"].items():
            L += ["", f"### Pooled over the {split} worlds ({len(s['worlds'])} worlds, {s['tasks']} tasks)", "",
                  "| procedure | u | commits | correct | false | commit rate | false/task | selective risk | "
                  "abstain on oracle-feasible | mean abs err | mean width | utility λ=1 / 3 / 9 per task | "
                  "evaluations/task | pair tests/task |", "|" + "---|" * 14]
            for p in procs:
                for u in ("3", "6"):
                    v = s["pooled"][p][u]
                    ut = v["utility_per_task"]
                    L.append(f"| {p} | {u} | {v['commits']} | {v['correct']} | {v['false']} | {_f(v['commit_rate'])} | "
                             f"{_f(v['false_per_task'])} | {_f(v['selective_risk'])} | {v['abstain_on_oracle_feasible']} | "
                             f"{_f(v['mean_abs_error'], 2)} | {_f(v['mean_width'], 2)} | {_f(ut['1'])} / {_f(ut['3'])} / "
                             f"{_f(ut['9'])} | {_f(v['evaluations_per_task'], 1)} | {_f(v['pair_tests_per_task'], 1)} |")
            L += ["", f"Risk-coverage frontier, {split} worlds pooled (commit rate / selective risk):", "",
                  "| procedure | " + " | ".join(f"u={u}" for u in U_GRID) + " |", "|---|" + "---|" * len(U_GRID)]
            for p in procs:
                L.append(f"| {p} | " + " | ".join(f"{_f(s['frontier_pooled'][p][str(u)][0])} / "
                                                   f"{_f(s['frontier_pooled'][p][str(u)][1])}" for u in U_GRID) + " |")
        L += ["", f"### Paired comparisons ({ev['aggregate_split']} worlds)", "",
              "Two-stage: worlds then seeds resampled; stratified: worlds fixed. Per world: the number of worlds "
              "whose seed-bootstrap interval lies below 0, contains 0, or lies above 0.", "",
              "| comparison | u | metric | two-stage | stratified | below / across / above | worlds above 0 |",
              "|---|---|---|---|---|---|---|"]
        for name, c in ev["comparisons"].items():
            for u in (3, 6):
                for metric in ("false", "correct", "utility_l3"):
                    d = c[f"u{u}:{metric}"]
                    L.append(f"| {name} | {u} | {metric} | {_ci(d['two_stage'])} | {_ci(d['stratified'])} | "
                             f"{len(d['worlds_ci_below_0'])} / {len(d['worlds_ci_across_0'])} / "
                             f"{len(d['worlds_ci_above_0'])} | {', '.join(d['worlds_ci_above_0']) or '–'} |")
        main = ev["comparisons"]["robust_F1_vs_check_abstain"]
        L += ["", "### robust_F1 − check_abstain per world (seed-bootstrap intervals)", "",
              "| world | split | Δ false u=3 | Δ correct u=3 | Δ false u=6 | Δ correct u=6 | Δ utility λ=3 u=6 |",
              "|---|---|---|---|---|---|---|"]
        for w in pw:
            if w not in main["u6:false"]["per_world"]:
                continue
            L.append(f"| {w} | {pw[w]['split']} | {_ci(main['u3:false']['per_world'][w])} | "
                     f"{_ci(main['u3:correct']['per_world'][w])} | {_ci(main['u6:false']['per_world'][w])} | "
                     f"{_ci(main['u6:correct']['per_world'][w])} | {_ci(main['u6:utility_l3']['per_world'][w])} |")
        L += ["", "### Detection, localization, revocation and the model family (u_max 6)", "",
              "| world | detection check / resolve / F1 / F2 | false alarm check / F1 | localization resolve / F1 / F2 | "
              "revocations (incorrect) | true-model retention F1 / F2 / F1_cm | hull width median F1 / F2 / F1_cm | "
              "in-scope false F1 / F2 / F1_cm | budget refusals F2 |", "|" + "---|" * 9]
        for w, d in pw.items():
            q = {p: d["procedures"][p]["6"] for p in ("check_abstain", "resolve_geometry") + tuple(KINDS)}
            L.append(f"| {w} | {_f(q['check_abstain'].get('detection_rate'), 2)} / "
                     f"{_f(q['resolve_geometry'].get('detection_rate'), 2)} / {_f(q['robust_F1'].get('detection_rate'), 2)} / "
                     f"{_f(q['robust_F2'].get('detection_rate'), 2)} | {_f(q['check_abstain'].get('false_alarm_rate'), 2)} / "
                     f"{_f(q['robust_F1'].get('false_alarm_rate'), 2)} | "
                     f"{_f(q['resolve_geometry'].get('localization_rate'), 2)} / {_f(q['robust_F1'].get('localization_rate'), 2)} / "
                     f"{_f(q['robust_F2'].get('localization_rate'), 2)} | {q['resolve_geometry']['revocations']} "
                     f"({q['resolve_geometry']['incorrect_revocations']}) | "
                     f"{_f(q['robust_F1']['true_model_retention'], 3)} / {_f(q['robust_F2']['true_model_retention'], 3)} / "
                     f"{_f(q['robust_F1_cm']['true_model_retention'], 3)} | {_f(q['robust_F1']['hull_width_median'], 1)} / "
                     f"{_f(q['robust_F2']['hull_width_median'], 1)} / {_f(q['robust_F1_cm']['hull_width_median'], 1)} | "
                     f"{q['robust_F1']['false_in_scope']}/{q['robust_F1']['in_scope_tasks']} / "
                     f"{q['robust_F2']['false_in_scope']}/{q['robust_F2']['in_scope_tasks']} / "
                     f"{q['robust_F1_cm']['false_in_scope']}/{q['robust_F1_cm']['in_scope_tasks']} | "
                     f"{q['robust_F2']['budget_refusals']} |")
        L += ["", "### Cost (timed tasks, isolated end-to-end runs, wall clock, one worker process per cell)", "",
              "Median milliseconds per decision at u_max 6 [p90]; memory: median tracemalloc peak (KiB) at u_max 3; "
              "retained state: median canonical bytes of the decision's state; F2 family: median canonical bytes.", "",
              "| world | " + " | ".join(PROCEDURES) + " | peak KiB check / F1 / F2 | state bytes | F2 family bytes |",
              "|---|" + "---|" * (len(PROCEDURES) + 3)]
        for w, d in pw.items():
            c = d["cost"]
            L.append(f"| {w} | " + " | ".join(f"{_f(c[p]['u6']['ms_median'], 1)} [{_f(c[p]['u6']['ms_p90'], 1)}]"
                                               for p in PROCEDURES) +
                     f" | {_f(c['check_abstain']['peak_kib_median'], 0)} / {_f(c['robust_F1']['peak_kib_median'], 0)} / "
                     f"{_f(c['robust_F2']['peak_kib_median'], 0)} | {_f(c['robust_F1']['state_bytes_median'], 0)} | "
                     f"{_f(c['robust_F2']['family_bytes_median'], 0)} |")
        ck = ev["checks"]
        L += ["", f"Evidence checks: mismatches {ck['mismatches']}; robust methods {ck['robust_methods']}; robust commits "
              f"in isolated runs {ck['robust_commits_in_isolated_runs']}, verified "
              f"{ck['robust_commits_verified_in_isolated_runs']}.", ""]
    tw = out.get("tower")
    if tw:
        L += ["## Tower worlds", ""]
        for w, d in tw["worlds"].items():
            L += [f"### {w} ({d['split']}): {d['note']}", "", f"Knobs: {d['config']}.", ""]
            for u, e in d["settings"].items():
                L += [f"u_max {u} ({e['tasks']} tasks, oracle-feasible {e['feasible']}):", "",
                      "| policy | commits | correct | false | false/task | selective risk | abstain on feasible | "
                      "selects/task | assessments/task | ms/task median [p90] | utility λ=3, c=1/20 per task |",
                      "|" + "---|" * 11]
                for p, v in e["policies"].items():
                    L.append(f"| {p} | {v['commits']} | {v['correct']} | {v['false_claims']} | "
                             f"{_f(v['false_claims_per_task'])} | {_f(v['selective_risk'])} | {v['abstain_on_feasible']} | "
                             f"{_f(v.get('selects_per_task'), 2)} | {_f(v.get('assessments_per_task'), 2)} | "
                             f"{_f(v.get('ms_median'), 1)} [{_f(v.get('ms_p90'), 1)}] | "
                             f"{_f(v['utility_per_task'].get('lambda=3,c=1/20'))} |")
                L += ["", "| comparison | without → with | Δ false | Δ correct | Δ utility (λ=3, c=1/20) | Δ selects |",
                      "|---|---|---|---|---|---|"]
                for name, c in e["comparisons"].items():
                    def cell(x):
                        return _ci([x["mean_per_task"]] + list(x["ci95_seed_bootstrap"]))
                    L.append(f"| {name} | {c['without']} → {c['with']} | {cell(c['false_claims'])} | {cell(c['correct'])} | "
                             f"{cell(c['utility_lambda3_c1/20'])} | {cell(c['selects'])} |")
                cd, tr = e["controller_vs_design_threshold"], e["transfer_vs_matched_model"]
                L += ["", f"Controller against design_threshold: same commit {cd['same_commit']}/{cd['pairs']}, same selects "
                      f"{cd['same_selects']}/{cd['pairs']}. Controller with the R10A yield model against the matched "
                      f"model: same commit {tr['same_commit']}/{tr['pairs']}, same selects {tr['same_selects']}/{tr['pairs']}.",
                      ""]
        c = tw["checks"]
        L += [f"Tower checks over {c['world_seed_pairs']} (world, seed) pairs: only counters differ "
              f"{c['only_counters_differ']}; revision_checks = 2 × selects {c['revision_checks_explained']}; other "
              f"counters equal {c['counters_equal_except_revision_checks']}; continuation equal "
              f"{c['continuation_equal']}; typed pages {c['grammar_ok']}; {c['selects']} clock-checked selects.", ""]
    L += [f"Checks: {json.dumps(out['checks'].get('eval_bank'))} (evaluation bank), no consumed seed "
          f"{out['checks']['no_consumed_seed']}. Wall time {out['timing']['wall_seconds']} s.", ""]
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--make-yield-tables", action="store_true")
    ap.add_argument("--dev", action="store_true", help="development worlds on the development seeds (never reported)")
    ap.add_argument("--work", help="directory for the per-task records and the Tower worker outputs")
    ap.add_argument("--seeds", type=int, nargs="+")
    ap.add_argument("--worlds", nargs="+")
    ap.add_argument("--tower-worlds", nargs="+")
    ap.add_argument("--skip-evidence", action="store_true")
    ap.add_argument("--skip-tower", action="store_true")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--tower-jobs", type=int, default=3)
    ap.add_argument("--tasks", type=int, default=TASKS)
    ap.add_argument("--tower-tasks", type=int, default=TOWER_TASKS)
    ap.add_argument("--tower-seed", type=int)
    ap.add_argument("--worker-out")
    ap.add_argument("--out")
    ap.add_argument("--markdown")
    args = ap.parse_args()
    if args.make_yield_tables:
        make_yield_tables(args.tower_tasks)
        return
    if args.tower_seed is not None:
        tower_worker(args.tower_seed, args.worker_out, args.tower_worlds, args.tower_tasks)
        return
    if not args.work:
        raise SystemExit("--work is required")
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


if __name__ == "__main__":
    main()
