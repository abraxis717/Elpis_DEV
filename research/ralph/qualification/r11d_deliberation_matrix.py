"""R11D qualification: outcome-conditioned deliberation over an explicit reasoning state (no Tower, no PyTorch).

Run from research/ralph with an explicit PYTHONPATH (the script never changes sys.path):

    env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python -B qualification/r11d_deliberation_matrix.py --jobs 4 \\
        --out docs/receipts/r11d_deliberation_matrix.json --markdown docs/receipts/r11d_deliberation_matrix.md
    # development preview on DEV_SEEDS (printed, never reported):
    env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python -B qualification/r11d_deliberation_matrix.py --dev

Seed banks, declared here before the evaluation was run:

* ``DEV_SEEDS`` 1000-1004 are for development only and are never reported.
* ``EVAL_SEEDS`` 2000-2019 are the R11D matrix and were not used for development. R10D's own generator is re-run
  on the same seeds for C14; it never saw them.
* The consumed banks are not re-run: R9F 9 and 10-29, R10A-R10F 1100-1619, R11A 1700-1719, R11B 1800-1819,
  R11C 1900-1939.

Design. For each family of ``deliberation_bench.FAMILIES`` and each seed there is one declared task. Every policy
of ``ralph.deliberation.POLICIES`` plans once on the declared task (the same budget, actions and error budget for
all). Its exact expected utility under the declared model (``model_value``, net of declared action costs) is
computed, and ``EPISODES`` paired episodes run in every applicable world (common random numbers across policies
and worlds). The 20 tasks of a family are draws from one generator: a result for a family is a result for that
problem class, not for 20 classes.

Net utility = utility - action cost - PRICE x compute units. Compute units = planner nodes + 50 per distinct
admission evaluation; the plan is charged in full to its task (no amortization). PRICE = 1e-6 per unit is the
primary price; the sweep PRICES and the break-even price are reported.

Preregistered hypotheses (``PREREGISTRATION``), stated before the evaluation. A failed hypothesis is reported as
failed; a negative result is kept.

* H1 (key, brief section 11): per family, in the well-specified world, the exact net value of oc_exact minus that
  of the strongest heuristic (the member of HEURISTICS, greedy included, with the largest mean exact net value on
  that family's held-out tasks, chosen after the fact), paired per task at PRICE: the family supports H1 if the 95%
  seed-bootstrap CI lies above 0. H1 holds if at least one family supports it. Every family is reported, with the
  same comparison at every price, the break-even price, and oc_exact against design_exact (the value of outcome
  conditioning over the exact value-blind plan) and against r10d_design_necessary.
* H2 (C14, the optimistic design loss): (a) R10D's own bench on the fresh seeds (R10D_TASKS tasks per world per
  seed; exact_dp and no_acquisition): exact_dp - no_acquisition in scored net per task at u_max 3, seed-bootstrap
  CI upper < 0 (the R10 D4 failure reproduced); (b) in the R11D families, r10d_design_necessary's planned value
  minus its exact model value, pooled per seed over families, CI lower > 0; (c) design_exact's exact value is at
  least r10d_design_necessary's on every task (both value-blind at K = 1: a consistency check).
* H3 (C15, actual consequences): (a) planned value == exact model value for design_exact and oc_exact on every
  task, and planned <= exact model value for greedy, bounded and robust; (b) well-specified world: for every family
  and policy, the Monte Carlo mean of utility - cost from the separate generator lies within 4 standard errors of
  the mean exact model value.
* H4 (validity): well-specified world, every family and policy: incorrect commitments among scope-valid episodes
  at most alpha + delta = 1/4 of the scope-valid episodes; no commitment refused as ADAPTIVITY_SET_EXCEEDED; no
  episode over its declared budget in any world.
* H5 (C16, misspecification measured): every applicable world ran for every task and policy and is reported.
  Expectations, reported and not gated: wrong_noise, unmodeled_dependence and family_omits_truth produce incorrect
  commitments for some policy in some family; the planner's advantage can change sign under misspecification.
* H6 (C17, resources): with a node budget of RESOURCE_NODES, every run of design_exact, oc_exact, robust and
  bounded either completes or ends RESOURCE_EXHAUSTED with an abstention and no action; no commitment under
  RESOURCE_EXHAUSTED. The bounded planner's root bounds contain the exact value of its level's objective on
  every task.
* H7 (C12, C13): family A: on at least one task the exact plan diagnoses first and its next acquisition depends
  on the report; family B: on at least one task the exact plan's first action has no positive one-step value
  while its exact value exceeds stopping.
* H8 (rectangularity): on every task where the Pareto oracle fits its budget, V_R <= V_P <= V_B (K = 1); tasks
  over budget are reported as RESOURCE_EXHAUSTED and the gaps are reported.
* H9 (the value of conditioning on readings): per family, in the well-specified world, the exact value of oc_exact
  minus that of design_exact, paired per task. design_exact already plans contingently on deliveries and diagnostic
  reports; only oc_exact's value-adaptive route conditions on reading values. H9a: at price 0 (decision value
  alone) the family supports H9a if the 95% seed-bootstrap CI lies above 0. H9b: the same at PRICE (net of the
  compute). Each holds if at least one family supports it. oc_exact's value is at least design_exact's at price 0
  by construction (it takes the better plan), so H9a asks whether the improvement is strict on enough tasks.
  H9 was added after the development preview, before the freeze: there oc_exact - design_exact was <= 0 at PRICE
  in every family, and H1 alone cannot separate the two sources of the planners' advantage.

Development record (DEV_SEEDS only, before the freeze and before any EVAL_SEEDS run):

* Planning time: oc_exact first took about a minute per task. The state views, transitions, outcome sets, scenario
  consistency and admission radii are now memoized (caches change latency, never decisions or metered counts); the
  bench uses the ladder (1, 2), and family C's budget is the reference cost plus 2.
* greedy and bounded first took the smallest valid K; at K = 1 their restricted plans were weak, so every
  value-adaptive policy now takes the valid K with the best planned value.
* The first preview failed H8 on four family-B tasks (V_P below V_R = V_B with a single scenario). The Pareto oracle
  overwrote, instead of adding, the probabilities of distinct observations with the same canonical child (in B the
  first reading's outcomes all collapse to the canonical value 0). Fixed, with a regression test.
* Two compute-accounting gaps were closed: a plan that exhausted its budget was charged nothing and was repeated in
  every episode (it is now charged once as plan units and not repeated), and the policy-tree walks that fix the
  committing set were not metered (their visited states now count as nodes).
* The final preview (20 episodes per world, one R10D task per world and seed) passed H1-H8 and H9a and failed H9b.
"""
import argparse
import hashlib
import json
import os
import platform
import sys
import time
import tracemalloc
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction

DEV_SEEDS = (1000, 1001, 1002, 1003, 1004)
EVAL_SEEDS = tuple(range(2000, 2020))
EPISODES = 40
R10D_TASKS = 3
RESOURCE_NODES = 50
PARETO_NODES, PARETO_FRONT = 5000, 2000
MC_SE = 4
VALIDITY = Fraction(1, 4)
PREREGISTRATION = {
    "H1": "per family, well-specified, exact net value at PRICE: oc_exact - strongest heuristic (chosen after the fact "
          "among HEURISTICS), paired per task, seed-bootstrap CI95 lower > 0; H1 holds if at least one family supports it",
    "H2": "(a) R10D bench on seeds 2000-2019: exact_dp - no_acquisition scored net at u_max 3, CI95 upper < 0; (b) "
          "r10d_design_necessary planned - exact value, pooled per seed, CI95 lower > 0; (c) design_exact value >= "
          "r10d_design_necessary value on every task",
    "H3": "(a) planned == exact value for design_exact and oc_exact, planned <= exact value for greedy, bounded and "
          "robust, on every task; (b) well-specified: |Monte Carlo mean - mean exact value| <= 4 SE per family and policy",
    "H4": "well-specified: scope-valid incorrect commitments <= 1/4 of scope-valid episodes, every family and policy; "
          "zero ADAPTIVITY_SET_EXCEEDED; zero episodes over budget in any world",
    "H5": "every applicable world ran for every task and policy (mechanical); expectations reported, not gated",
    "H6": "node budget 50: design_exact, oc_exact, robust, bounded complete or RESOURCE_EXHAUSTED with abstention and no "
          "action, zero commitments under exhaustion; bounded's root bounds contain the exact value at its K",
    "H7": "family A: >= 1 task where the exact plan diagnoses first and branches on the report; family B: >= 1 task "
          "where the exact plan's first action has one-step value <= 0 and exact value > stopping",
    "H8": "V_R <= V_P <= V_B on every task where the Pareto oracle fits 5000 nodes and a front of 2000",
    "H9a": "per family, well-specified, exact value at price 0: oc_exact - design_exact (conditioning on reading values "
           "over the exact value-blind contingent plan), paired per task, CI95 lower > 0; holds if at least one family "
           "supports it",
    "H9b": "as H9a, net of compute at PRICE; holds if at least one family supports it",
}


def _s(x):
    return None if x is None else str(x)


def _f(x):
    return None if x is None else float(Fraction(x))


def aggregate(rows) -> dict:
    commits = [r for r in rows if r["decision"] == "COMMIT"]
    vals = [float(r["utility"] - r["cost"]) for r in rows]
    return {
        "n": len(rows), "commit": len(commits), "correct": sum(r["correct"] for r in rows),
        "incorrect": sum(r["incorrect"] for r in rows), "abstain": len(rows) - len(commits),
        "utility": str(sum((r["utility"] for r in rows), Fraction(0))),
        "cost": str(sum((r["cost"] for r in rows), Fraction(0))),
        "value_sum": sum(vals), "value_sq": sum(v * v for v in vals),
        "units": sum(r["units"] for r in rows), "online_units": sum(r["online_units"] for r in rows),
        "seconds": sum(r["seconds"] for r in rows), "actions": sum(r["actions"] for r in rows),
        "retained_bytes": sum(r["retained_bytes"] for r in rows),
        "point_error": sum(float(r["point_error"]) for r in commits),
        "scope_valid": sum(r["scope_valid"] for r in rows),
        "scope_valid_commit": sum(r["scope_valid"] for r in commits),
        "scope_valid_incorrect": sum(r["scope_valid"] and r["incorrect"] for r in rows),
        "revocations": sum(r["revoked"] is not None for r in commits),
        "incorrect_revocations": sum(r["revoked"] is not None and r["revoked"] != r["violator"] for r in commits),
        "over_budget": sum(r["over_budget"] for r in rows),
        "reasons": dict(Counter(r["reason"] for r in rows)), "K": dict(Counter(str(r["K"]) for r in rows)),
    }


def _merge(cells) -> dict:
    out = None
    for c in cells:
        if out is None:
            out = {k: (dict(v) if isinstance(v, dict) else v) for k, v in c.items()}
            continue
        for k, v in c.items():
            if isinstance(v, dict):
                for kk, vv in v.items():
                    out[k][kk] = out[k].get(kk, 0) + vv
            elif k in ("utility", "cost"):
                out[k] = str(Fraction(out[k]) + Fraction(v))
            else:
                out[k] += v
    return out


def _summary(task) -> dict:
    return {"digest": task.digest(), "scope": task.scope, "faults": list(task.faults), "budget": str(task.budget),
            "reward": str(task.reward), "loss": str(task.loss), "abstain": str(task.abstain),
            "prior": [[v, str(p)] for v, p in task.prior], "initial": list(task.initial), "ladder": list(task.ladder),
            "sources": [[s.name, s.op, str(s.cost), str(s.variance), _s(s.success), s.persistent, s.suspect,
                         s.capacity] for s in task.sources],
            "diagnostics": [[d.name, d.op, str(d.cost), list(d.subjects)] for d in task.diagnostics]}


def _resource_runs(task) -> dict:
    from ralph.deliberation import Context, make_policy, run_episode
    from ralph.integration.deliberation_bench import Episode, Host
    out = {}
    for name in ("design_exact", "oc_exact", "robust", "bounded"):
        pol = make_policy(name, Context(task), max_nodes=RESOURCE_NODES)
        runs = []
        for i in range(3):
            res = run_episode(task, pol, Host(Episode(task, "well_specified", f"R11D|resources|{task.name}|{i}")))
            runs.append({"reason": res.reason.split(":")[0], "decision": res.decision, "steps": len(res.steps)})
        exhausted = [r for r in runs if r["reason"] == "RESOURCE_EXHAUSTED"]
        out[name] = {"runs": runs, "exhausted": len(exhausted),
                     "violations": sum(r["decision"] != "ABSTAIN" or r["steps"] for r in exhausted)}
    return out


def _bounds_check(task, run) -> dict:
    """bounded's root bounds against the exact value of its level's (unrestricted) objective at the first
    well-specified episode's start."""
    from ralph.deliberation import (Admission, DeclaredModel, Objective, OutcomeProblem, Search, canonical_state,
                                    initial_state)
    from ralph.decision import PlanningExhausted
    from ralph.integration.deliberation_bench import Episode, Host
    rows = run.rows[("well_specified", "bounded")]
    lo, hi = rows[0]["bounds"]
    K = rows[0]["K"]
    ep = Episode(task, "well_specified", f"R11D|{task.family}|{run.seed}|0")
    root = canonical_state(initial_state(task, Host(ep).initial_values()))
    try:
        exact = Search(OutcomeProblem(Objective(task, DeclaredModel(task), Admission(task), K, "BAYES")),
                       max_nodes=400000).value(root)
    except PlanningExhausted as e:
        return {"status": f"RESOURCE_EXHAUSTED: {e}", "lower": str(lo), "upper": str(hi), "K": K}
    return {"status": "EXACT", "lower": str(lo), "upper": str(hi), "exact": str(exact), "K": K,
            "contains": lo <= exact <= hi, "gap": str(hi - lo)}


def _structure(task) -> dict:
    """C12 (family A) and C13 (family B) on the declared task."""
    from ralph import decision
    from ralph.deliberation import (Action, Admission, Context, DeclaredModel, Objective, Observation,
                                    OutcomeProblem, ReasoningState, initial_state, make_policy, transition)
    out = {}
    if task.diagnostics and not task.initial:
        pol = make_policy("design_exact", Context(task))
        root = ReasoningState(task)
        pol.prepare(root)
        first = pol.choose(root)
        out["first"] = first.label if first else "STOP"
        if first is not None and first.op in ("DIAGNOSE", "REQUEST_CALIBRATION"):
            d = task.diagnostic(first.target)
            nxt = {}
            for r in d.subjects + ("NONE",):
                st = transition(root, first, Observation("REPORT", r))
                a = pol.choose(st)
                nxt[r] = a.label if a else "STOP"
            out["next_by_report"] = nxt
            out["c12"] = len(set(v for k, v in nxt.items() if k != "NONE")) > 1
    if not task.initial and not task.diagnostics:
        model, adm = DeclaredModel(task), Admission(task)
        prob = OutcomeProblem(Objective(task, model, adm, 1, "BAYES"))
        root = ReasoningState(task)
        ref = decision.plan(prob, root, max_nodes=200000)
        one = dict(decision.one_step_values(prob, root))
        stop = prob.terminal(root)[0]
        out["first"] = ref.choice.label if ref.choice else "STOP"
        out["one_step"] = {a.label: str(j) for a, j in one.items()}
        out["c13"] = ref.choice is not None and one[ref.choice] <= 0 and ref.value > stop
    return out


def _memory(task) -> dict:
    from ralph.deliberation import POLICIES, Context, initial_state, make_policy
    out = {}
    for name in POLICIES:
        ctx = Context(task)
        pol = make_policy(name, ctx)
        tracemalloc.start()
        pol.prepare(initial_state(task, (0,) * len(task.initial)))
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        out[name] = {"peak_bytes": peak, "plan_memo_entries": sum(len(getattr(s, "base", {})) for s in pol.searches),
                     "admission_cache": len(ctx.admission.cache), "transition_cache": len(ctx.model.transitions)}
    return out


def task_worker(job) -> dict:
    family, seed, episodes, profile = job
    from ralph.deliberation import rectangularity_check
    from ralph.integration.deliberation_bench import run_task
    t0 = time.time()
    run = run_task(family, seed, episodes=episodes)
    task = run.task
    cells, mc = {}, {}
    for (world, p), rows in run.rows.items():
        cells[f"{world}|{p}"] = aggregate(rows)
        mc.setdefault(world, {})[p] = [sum(float(r["utility"] - r["cost"]) for r in rows) / len(rows),
                                       sum(r["online_units"] for r in rows) / len(rows)]
    rect = rectangularity_check(task, 1, max_nodes=PARETO_NODES, max_front=PARETO_FRONT)
    out = {
        "family": family, "seed": seed, "task": _summary(task),
        "values": {p: _s(v) for p, v in run.values.items()}, "planned": {p: _s(v) for p, v in run.planned.items()},
        "plan_units": {p: run.rows[("well_specified", p)][0]["plan_units"] for p in run.values},
        "plan_seconds": {p: run.rows[("well_specified", p)][0]["plan_seconds"] for p in run.values},
        "plan_memo": run.plan_cache, "K": {p: run.rows[("well_specified", p)][0]["K"] for p in run.values},
        "notes": {p: {k: v for k, v in n.items() if k in ("route", "ladder", "fallback", "blind_value", "excluded")}
                  for p, n in run.notes.items()},
        "cells": cells, "mc": mc,
        "rectangular": {k: (str(v) if isinstance(v, Fraction) else v) for k, v in rect.items()},
        "resources": _resource_runs(task), "bounds": _bounds_check(task, run), "structure": _structure(task),
    }
    if profile:
        out["memory"] = _memory(task)
    out["seconds"] = round(time.time() - t0, 3)
    return out


def r10d_worker(job) -> dict:
    seed, tasks = job
    from ralph.integration.discriminative_bench import WORLDS, make_task, run_task
    diffs = []
    for world in WORLDS:
        for i in range(tasks):
            rec = run_task(make_task(seed, world, i), policies=("no_acquisition", "exact_dp"))
            a = Fraction(rec["rows"]["exact_dp"]["3"]["scored_net"])
            b = Fraction(rec["rows"]["no_acquisition"]["3"]["scored_net"])
            diffs.append(float(a - b))
    return {"seed": seed, "diffs": diffs}


# --------------------------------------------------------------------------- driver

def _boot(values):
    from ralph.integration.fair_bench import bootstrap_mean_ci
    mean, lo, hi = bootstrap_mean_ci(values)
    return {"mean": mean, "ci95": [lo, hi], "n": len(values), "positive": sum(v > 0 for v in values),
            "negative": sum(v < 0 for v in values)}


def _exact_net(rec, policy, price) -> float:
    v = rec["values"][policy]
    if v is None:  # resource exhausted at planning: the runner abstains at once, and the compute is still charged
        v = rec["task"]["abstain"]
    units = rec["plan_units"][policy] + rec["mc"]["well_specified"][policy][1]
    return float(Fraction(v)) - float(price) * units


def _mc_net(rec, world, policy, price) -> float:
    value, online = rec["mc"][world][policy]
    return value - float(price) * (rec["plan_units"][policy] + online)


def driver(seeds, jobs: int, episodes: int, r10d_tasks: int) -> dict:
    from ralph.deliberation import ADMISSION_UNITS, MAX_NODES, POLICIES
    from ralph.integration.deliberation_bench import FAMILIES, HEURISTICS, PRICE, PRICES, WORLDS
    t0 = time.time()
    task_jobs = [(f, s, episodes, s == seeds[0]) for s in seeds for f in FAMILIES]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        r10d_fut = [pool.submit(r10d_worker, (s, r10d_tasks)) for s in seeds] if r10d_tasks else []
        recs = list(pool.map(task_worker, task_jobs))
        r10d = [f.result() for f in r10d_fut]
    by_family = {f: sorted((r for r in recs if r["family"] == f), key=lambda r: r["seed"]) for f in FAMILIES}

    # cells pooled over the tasks of a family
    cells = {}
    for f, rs in by_family.items():
        for key in rs[0]["cells"]:
            cells[f"{f}|{key}"] = _merge([r["cells"][key] for r in rs if key in r["cells"]])
    for key, c in cells.items():
        n = c["n"]
        c["mc_value"] = round(c["value_sum"] / n, 6)
        var = (c["value_sq"] - c["value_sum"] ** 2 / n) / (n - 1) if n > 1 else 0.0
        c["mc_se"] = round(max(var, 0.0) ** 0.5 / n ** 0.5, 6)
        c["commit_rate"] = round(c["commit"] / n, 6)
        c["selective_risk"] = round(c["incorrect"] / c["commit"], 6) if c["commit"] else None
        c["coverage"] = round(c["correct"] / c["commit"], 6) if c["commit"] else None
        c["mean_point_error"] = round(c["point_error"] / c["commit"], 6) if c["commit"] else None
        c["mean_actions"] = round(c["actions"] / n, 4)
        c["mean_units"] = round(c["units"] / n, 1)
        c["mean_online_units"] = round(c["online_units"] / n, 1)
        c["mean_online_ms"] = round(1000 * c["seconds"] / n, 3)
        c["mean_retained_bytes"] = round(c["retained_bytes"] / n, 1)
        c["scope_valid_miss_rate"] = round(c["scope_valid_incorrect"] / c["scope_valid"], 6) if c["scope_valid"] else None

    # exact values, planned values and plan costs per family and policy
    exact = {}
    for f, rs in by_family.items():
        for p in POLICIES:
            vals = [_f(r["values"][p]) for r in rs]
            exact[f"{f}|{p}"] = {
                "mean_exact_value": round(sum(v for v in vals if v is not None) / len(vals), 6),
                "exhausted_tasks": sum(v is None for v in vals),
                "mean_planned": (round(sum(_f(r["planned"][p]) for r in rs) / len(rs), 6)
                                 if all(r["planned"][p] is not None for r in rs) else None),
                "mean_plan_units": round(sum(r["plan_units"][p] for r in rs) / len(rs), 1),
                "max_plan_units": max(r["plan_units"][p] for r in rs),
                "mean_plan_seconds": round(sum(r["plan_seconds"][p] for r in rs) / len(rs), 4),
                "max_plan_seconds": round(max(r["plan_seconds"][p] for r in rs), 4),
                "mean_plan_memo": round(sum(r["plan_memo"][p] for r in rs) / len(rs), 1),
                "K": dict(Counter(str(r["K"][p]) for r in rs)),
                "routes": dict(Counter(str(r["notes"][p].get("route", "")) for r in rs)),
            }

    # H1 and the comparisons
    comparisons, h1_family, strongest = {}, {}, {}
    for f, rs in by_family.items():
        means = {p: sum(_exact_net(r, p, PRICE) for r in rs) / len(rs) for p in HEURISTICS}
        best = max(HEURISTICS, key=lambda p: (means[p], -HEURISTICS.index(p)))
        strongest[f] = best
        comp = {}
        for price in PRICES:
            for a, b in (("oc_exact", best), ("oc_exact", "design_exact"), ("oc_exact", "r10d_design_necessary"),
                         ("design_exact", best), ("robust", best), ("bounded", best), ("oc_exact", "greedy"),
                         ("oc_exact", "bounded")):
                d = [_exact_net(r, a, price) - _exact_net(r, b, price) for r in rs]
                comp[f"{a}-{b}|{price}"] = _boot(d)
        dv = [_exact_net(r, "oc_exact", 0) - _exact_net(r, best, 0) for r in rs]
        du = [(r["plan_units"]["oc_exact"] + r["mc"]["well_specified"]["oc_exact"][1])
              - (r["plan_units"][best] + r["mc"]["well_specified"][best][1]) for r in rs]
        mdv, mdu = sum(dv) / len(dv), sum(du) / len(du)
        comp["break_even_price"] = (mdv / mdu) if mdu > 0 and mdv > 0 else None
        comp["mean_value_gain_price0"] = round(mdv, 6)
        comp["mean_unit_increase"] = round(mdu, 1)
        comparisons[f] = comp
        h1_family[f] = comp[f"oc_exact-{best}|{PRICE}"]["ci95"][0] > 0

    # misspecification: MC paired comparisons per world
    misspec = {}
    for f, rs in by_family.items():
        best = strongest[f]
        for w in WORLDS:
            if w not in rs[0]["mc"]:
                misspec[f"{f}|{w}"] = "NOT_APPLICABLE"
                continue
            out = {}
            for a, b in (("oc_exact", best), ("oc_exact", "design_exact"), ("robust", best), ("design_exact", best)):
                out[f"{a}-{b}"] = _boot([_mc_net(r, w, a, PRICE) - _mc_net(r, w, b, PRICE) for r in rs])
            out["incorrect"] = {p: cells[f"{f}|{w}|{p}"]["incorrect"] for p in POLICIES}
            misspec[f"{f}|{w}"] = out

    # H2
    r10d_seed_means = [sum(r["diffs"]) / len(r["diffs"]) for r in sorted(r10d, key=lambda r: r["seed"])]
    h2a = _boot(r10d_seed_means) if r10d_seed_means else None
    per_seed = {}
    for r in recs:
        per_seed.setdefault(r["seed"], []).append(_f(r["planned"]["r10d_design_necessary"])
                                                  - _f(r["values"]["r10d_design_necessary"]))
    h2b = _boot([sum(v) / len(v) for _, v in sorted(per_seed.items())])
    h2c_viol = [(r["family"], r["seed"]) for r in recs
                if Fraction(r["values"]["design_exact"]) < Fraction(r["values"]["r10d_design_necessary"])]
    h2 = {"a_r10d_bench": h2a, "b_optimism": h2b, "c_violations": h2c_viol,
          "pass": bool(h2a and h2a["ci95"][1] < 0) and h2b["ci95"][0] > 0 and not h2c_viol}

    # H3
    ident_viol, bound_viol = [], []
    for r in recs:
        for p in ("design_exact", "oc_exact"):
            if r["values"][p] is not None and Fraction(r["planned"][p]) != Fraction(r["values"][p]):
                ident_viol.append((r["family"], r["seed"], p))
        for p in ("greedy", "bounded", "robust"):
            if r["values"][p] is not None and Fraction(r["planned"][p]) > Fraction(r["values"][p]):
                bound_viol.append((r["family"], r["seed"], p))
    mc_check = {}
    for f, rs in by_family.items():
        for p in POLICIES:
            c = cells[f"{f}|well_specified|{p}"]
            ex = exact[f"{f}|{p}"]["mean_exact_value"]
            dev = c["mc_value"] - ex
            mc_check[f"{f}|{p}"] = {"mc": c["mc_value"], "exact": ex, "se": c["mc_se"],
                                    "within": abs(dev) <= MC_SE * c["mc_se"] + 1e-9}
    h3 = {"identity_violations": ident_viol, "bound_violations": bound_viol,
          "mc_outside": [k for k, v in mc_check.items() if not v["within"]],
          "pass": not ident_viol and not bound_viol and all(v["within"] for v in mc_check.values())}

    # H4
    validity = {k.replace("|well_specified", ""): {"scope_valid": c["scope_valid"],
                                                   "scope_valid_incorrect": c["scope_valid_incorrect"],
                                                   "rate": c["scope_valid_miss_rate"]}
                for k, c in cells.items() if "|well_specified|" in k}
    adapt = sum(c["reasons"].get("ADAPTIVITY_SET_EXCEEDED", 0) for k, c in cells.items() if "|well_specified|" in k)
    over = sum(c["over_budget"] for c in cells.values())
    h4 = {"validity": validity, "adaptivity_refusals_well_specified": adapt, "over_budget": over,
          "adaptivity_refusals_by_world": {w: sum(c["reasons"].get("ADAPTIVITY_SET_EXCEEDED", 0)
                                                  for k, c in cells.items() if f"|{w}|" in k) for w in WORLDS},
          "pass": all(v["rate"] is None or v["rate"] <= float(VALIDITY) for v in validity.values())
          and adapt == 0 and over == 0}

    # H5
    missing = [(r["family"], r["seed"], w) for r in recs for w in WORLDS
               if w in r["mc"] and any(r["cells"][f"{w}|{p}"]["n"] != episodes for p in POLICIES)]
    not_applicable = sorted({(r["family"], w) for r in recs for w in WORLDS if w not in r["mc"]})
    errors = {w: sorted(f"{f}|{p}" for f in FAMILIES for p in POLICIES
                        if f"{f}|{w}|{p}" in cells and cells[f"{f}|{w}|{p}"]["incorrect"] > 0) for w in WORLDS}
    h5 = {"missing": missing, "not_applicable": [list(x) for x in not_applicable], "incorrect_commitments": errors,
          "expectation_errors_in_breaking_worlds": all(errors[w] for w in ("wrong_noise", "unmodeled_dependence",
                                                                            "family_omits_truth")),
          "pass": not missing}

    # H6
    res_viol = [(r["family"], r["seed"], p) for r in recs for p, v in r["resources"].items() if v["violations"]]
    exhausted = {p: sum(r["resources"][p]["exhausted"] for r in recs) for p in recs[0]["resources"]}
    bounds = [r["bounds"] for r in recs]
    bound_fail = [(r["family"], r["seed"]) for r in recs if r["bounds"]["status"] == "EXACT" and not r["bounds"]["contains"]]
    h6 = {"violations": res_viol, "exhausted_runs": exhausted, "runs_per_policy": 3 * len(recs),
          "bounds_exact": sum(b["status"] == "EXACT" for b in bounds), "bounds_failures": bound_fail,
          "bounds_with_gap": sum(b["status"] == "EXACT" and Fraction(b["gap"]) > 0 for b in bounds),
          "pass": not res_viol and not bound_fail}

    # H7
    c12 = [r["seed"] for r in by_family["A_diagnostic"] if r["structure"].get("c12")]
    c13 = [r["seed"] for r in by_family["B_complementary"] if r["structure"].get("c13")]
    h7 = {"c12_tasks": c12, "c13_tasks": c13, "pass": bool(c12) and bool(c13)}

    # H8
    rect = [r["rectangular"] for r in recs]
    rect_exact = [x for x in rect if x["status"] == "EXACT"]
    h8 = {"exact": len(rect_exact), "exhausted": len(rect) - len(rect_exact),
          "chain_violations": [x["task"] for x in rect_exact if not x["chain_holds"]],
          "rectangular_gap_positive": [x["task"] for x in rect_exact if Fraction(x["rectangular_gap"]) > 0],
          "max_rectangular_gap": max((float(Fraction(x["rectangular_gap"])) for x in rect_exact), default=None),
          "pass": all(x["chain_holds"] for x in rect_exact)}

    # H9
    h9 = {}
    for f, rs in by_family.items():
        c = comparisons[f]
        h9[f] = {"price0": c["oc_exact-design_exact|0"], "price": c[f"oc_exact-design_exact|{PRICE}"],
                 "adaptive_route_tasks": sum(r["notes"]["oc_exact"].get("route") == "ADAPTIVE" for r in rs),
                 "strict_gain_tasks": sum(Fraction(r["values"]["oc_exact"]) > Fraction(r["values"]["design_exact"])
                                          for r in rs if r["values"]["oc_exact"] is not None
                                          and r["values"]["design_exact"] is not None)}
        h9[f]["supports_a"] = h9[f]["price0"]["ci95"][0] > 0
        h9[f]["supports_b"] = h9[f]["price"]["ci95"][0] > 0

    hyp = {"H1": any(h1_family.values()), "H2": h2["pass"], "H3": h3["pass"], "H4": h4["pass"], "H5": h5["pass"],
           "H6": h6["pass"], "H7": h7["pass"], "H8": h8["pass"],
           "H9a": any(v["supports_a"] for v in h9.values()), "H9b": any(v["supports_b"] for v in h9.values())}
    memory = {r["family"]: r["memory"] for r in recs if "memory" in r}
    return {
        "phase": "R11D", "generator": "ralph.integration.deliberation_bench", "seeds": list(seeds),
        "episodes_per_world": episodes, "families": list(FAMILIES), "worlds": list(WORLDS), "policies": list(POLICIES),
        "heuristics": list(HEURISTICS), "price": str(PRICE), "prices": [str(p) for p in PRICES],
        "admission_units": ADMISSION_UNITS, "max_nodes": MAX_NODES, "r10d_tasks_per_world": r10d_tasks,
        "preregistration": PREREGISTRATION, "hypotheses": hyp, "h1_by_family": h1_family, "strongest_heuristic": strongest,
        "comparisons": comparisons, "misspecification": misspec, "exact": exact, "cells": cells,
        "H2": h2, "H3": h3, "mc_check": mc_check, "H4": h4, "H5": h5, "H6": h6, "H7": h7, "H8": h8, "H9": h9,
        "rectangular": rect, "memory": memory,
        "tasks": [{k: r[k] for k in ("family", "seed", "task", "values", "planned", "plan_units", "K", "notes",
                                     "structure", "bounds", "seconds")} for r in recs],
        "r10d_seed_means": r10d_seed_means,
        "checks": {"seeds": list(seeds) == list(EVAL_SEEDS)},
        "environment": {"python": platform.python_version(), "machine": platform.machine(), "jobs": jobs},
        "wall_seconds": round(time.time() - t0, 1),
    }


def _ci(v) -> str:
    if v is None:
        return "-"
    return f"{v['mean']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]"


def markdown(out) -> str:
    fams, pols, price = out["families"], out["policies"], out["price"]
    lines = [f"# R11D outcome-conditioned deliberation matrix", "",
             f"Seeds {out['seeds'][0]}-{out['seeds'][-1]} ({len(out['seeds'])}), one declared task per family per seed, "
             f"{out['episodes_per_world']} paired episodes per world. Primary compute price {price} per unit "
             f"(nodes + {out['admission_units']} per admission evaluation, the plan charged in full to its task). "
             f"Wall {out['wall_seconds']} s with {out['environment']['jobs']} workers.", "",
             "## Hypotheses (preregistered)", "", "| id | result | statement |", "|---|---|---|"]
    for k, v in out["hypotheses"].items():
        lines.append(f"| {k} | {'PASS' if v else 'FAIL'} | {out['preregistration'][k]} |")
    lines += ["", "## H1 per family (well-specified, exact net value at the primary price)", "",
              "| family | strongest heuristic | oc_exact - strongest | oc_exact - design_exact | oc_exact - r10d | "
              "design_exact - strongest | robust - strongest | bounded - strongest | break-even price | supports H1 |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for f in fams:
        c, b = out["comparisons"][f], out["strongest_heuristic"][f]
        be = c["break_even_price"]
        lines.append(f"| {f} | {b} | {_ci(c[f'oc_exact-{b}|{price}'])} | {_ci(c[f'oc_exact-design_exact|{price}'])} | "
                     f"{_ci(c[f'oc_exact-r10d_design_necessary|{price}'])} | {_ci(c[f'design_exact-{b}|{price}'])} | "
                     f"{_ci(c[f'robust-{b}|{price}'])} | {_ci(c[f'bounded-{b}|{price}'])} | "
                     f"{'-' if be is None else f'{be:.2e}'} | {out['h1_by_family'][f]} |")
    lines += ["", "## H9 per family (well-specified, oc_exact - design_exact, exact values)", "",
              "| family | price 0 | primary price | tasks on the adaptive route | tasks with a strict gain | "
              "supports H9a | supports H9b |", "|---|---|---|---|---|---|---|"]
    for f in fams:
        h = out["H9"][f]
        lines.append(f"| {f} | {_ci(h['price0'])} | {_ci(h['price'])} | {h['adaptive_route_tasks']} | "
                     f"{h['strict_gain_tasks']} | {h['supports_a']} | {h['supports_b']} |")
    lines += ["", "Price sweep, oc_exact minus the strongest heuristic:", "", "| family | " +
              " | ".join(out["prices"]) + " |", "|---|" + "---|" * len(out["prices"])]
    for f in fams:
        b = out["strongest_heuristic"][f]
        lines.append(f"| {f} | " + " | ".join(_ci(out["comparisons"][f][f"oc_exact-{b}|{p}"]) for p in out["prices"]) + " |")
    for f in fams:
        lines += ["", f"## {f}: well-specified world", "",
                  "| policy | exact value | planned | MC value (SE) | commit | incorrect | selective risk | actions | "
                  "plan units | online units | plan s | online ms | retained B | K | route |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for p in pols:
            e, c = out["exact"][f"{f}|{p}"], out["cells"][f"{f}|well_specified|{p}"]
            planned = "-" if e["mean_planned"] is None else f"{e['mean_planned']:.3f}"
            lines.append(f"| {p} | {e['mean_exact_value']:.3f} | {planned} | "
                         f"{c['mc_value']:.3f} ({c['mc_se']:.3f}) | {c['commit_rate']:.3f} | {c['incorrect']} | "
                         f"{'-' if c['selective_risk'] is None else c['selective_risk']} | {c['mean_actions']} | "
                         f"{e['mean_plan_units']:.0f} | {c['mean_online_units']:.0f} | {e['mean_plan_seconds']:.3f} | "
                         f"{c['mean_online_ms']:.2f} | {c['mean_retained_bytes']:.0f} | {e['K']} | {e['routes']} |")
    lines += ["", "## Misspecification (Monte Carlo, paired per task, net at the primary price)", "",
              "| family | world | oc_exact - strongest | oc_exact - design_exact | robust - strongest | "
              "incorrect commitments (policies with any) |", "|---|---|---|---|---|---|"]
    for f in fams:
        b = out["strongest_heuristic"][f]
        for w in out["worlds"]:
            m = out["misspecification"][f"{f}|{w}"]
            if m == "NOT_APPLICABLE":
                lines.append(f"| {f} | {w} | not applicable | | | |")
                continue
            bad = ", ".join(f"{p} {n}" for p, n in m["incorrect"].items() if n)
            lines.append(f"| {f} | {w} | {_ci(m[f'oc_exact-{b}'])} | {_ci(m['oc_exact-design_exact'])} | "
                         f"{_ci(m[f'robust-{b}'])} | {bad or '-'} |")
    h2, h3, h4, h6, h7, h8 = (out[k] for k in ("H2", "H3", "H4", "H6", "H7", "H8"))
    lines += ["", "## Other hypotheses", "",
              f"* H2 (C14): R10D bench exact_dp - no_acquisition at u_max 3 {_ci(h2['a_r10d_bench'])}; r10d planned - "
              f"exact value {_ci(h2['b_optimism'])}; design_exact below r10d on {len(h2['c_violations'])} tasks.",
              f"* H3 (C15): identity violations {len(h3['identity_violations'])}, bound violations "
              f"{len(h3['bound_violations'])}, Monte Carlo outside {MC_SE} SE: {h3['mc_outside'] or 'none'}.",
              f"* H4: adaptivity refusals (well-specified) {h4['adaptivity_refusals_well_specified']}, by world "
              f"{h4['adaptivity_refusals_by_world']}; episodes over budget {h4['over_budget']}; worst scope-valid miss "
              f"rate {max((v['rate'] or 0) for v in h4['validity'].values()):.4f}.",
              f"* H6 (C17): exhausted runs at {RESOURCE_NODES} nodes {h6['exhausted_runs']} of {h6['runs_per_policy']} "
              f"each; violations {len(h6['violations'])}; bounded bounds exact on {h6['bounds_exact']} tasks, "
              f"failures {len(h6['bounds_failures'])}, positive gap on {h6['bounds_with_gap']}.",
              f"* H7: C12 tasks {h7['c12_tasks']}; C13 tasks {h7['c13_tasks']}.",
              f"* H8: Pareto oracle exact on {h8['exact']} tasks, exhausted on {h8['exhausted']}; chain violations "
              f"{h8['chain_violations'] or 'none'}; positive rectangular gap on {len(h8['rectangular_gap_positive'])} "
              f"(max {h8['max_rectangular_gap']}).", ""]
    if out["memory"]:
        lines += ["## Planning memory (first seed per family, tracemalloc peak during planning)", "",
                  "| family | " + " | ".join(pols) + " |", "|---|" + "---|" * len(pols)]
        for f in fams:
            if f in out["memory"]:
                lines.append(f"| {f} | " + " | ".join(f"{out['memory'][f][p]['peak_bytes'] / 1024:.0f} KiB"
                                                    for p in pols) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", action="store_true", help="development preview on DEV_SEEDS (printed, not reported)")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--episodes", type=int, default=EPISODES)
    ap.add_argument("--r10d-tasks", type=int, default=R10D_TASKS)
    ap.add_argument("--out")
    ap.add_argument("--markdown")
    args = ap.parse_args()
    seeds = DEV_SEEDS if args.dev else EVAL_SEEDS
    out = driver(seeds, args.jobs, args.episodes, args.r10d_tasks)
    text = markdown(out)
    if args.dev or not args.out:
        print(text)
        print(json.dumps(out["hypotheses"]), out["wall_seconds"], file=sys.stderr)
        return
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1, sort_keys=True, default=str)
    with open(args.markdown, "w") as f:
        f.write(text)
    for path in (args.out, args.markdown):
        print(path, hashlib.sha256(open(path, "rb").read()).hexdigest())
    print(json.dumps(out["hypotheses"]), out["wall_seconds"], file=sys.stderr)


if __name__ == "__main__":
    os.environ.setdefault("PYTHONHASHSEED", "0")
    main()
