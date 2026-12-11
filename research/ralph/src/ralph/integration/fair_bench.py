"""R10A fair benchmark: matched baselines and evaluator-only metrics over the R9F suite.

Shared by every policy: the same ``TowerRetriever`` primitive on the same Session (``Session.select``
only), the same per-task select budget, the same declarations (``active_bench.REGISTRY``), the same
covariance assumptions, the same tolerance, the same nominal error budget alpha, the same evidence
identity semantics (reading identity (source, index), first copy counts, conflicting copies of a
used declared source block commitment) except in the two negative controls, and the same cost
accounting (selects, HARP visits, pages, BunnyNet evaluations, planning nodes, wall clock).

Ladder (each step changes one mechanism; the comparisons that isolate it are in ``CONTRIBUTIONS``):

=================  ==========  ============  ================  ======================  ===========================
policy             retrieval   identity      verification      contradiction           origin
=================  ==========  ============  ================  ======================  ===========================
naive_single       1 select    copies count  BunnyNet, fixed   none                    R9F ``single_pool`` (neg.)
naive_follow       all names   copies count  BunnyNet, fixed   none                    R9F ``follow_pool`` (neg.)
empirical          all names   dedup         mean +- 2 s/sqrt n  none                  R9F ``empirical`` (uncert.)
dedup_pool         all names   dedup         bias bounds dropped  none                 R10A (uncertified)
dedup_certified    all names   dedup         BunnyNet, fixed   none                    R10A
fixed_budget_1     1 select    dedup         BunnyNet, fixed   none                    R10A
design_threshold   until admitted  dedup     BunnyNet, fixed   none                    R9F ``ralph_no_check``
controller         R9D plan    dedup         BunnyNet, fixed   none                    R10A (``tower_host``)
controller_check   R9D plan    dedup         BunnyNet, fixed   test, abstain           R10A
controller_resolve R9D plan    dedup         BunnyNet, union   test, star revocation   R10A, matched budget
ralph_check_abstain until admitted dedup     BunnyNet, fixed   test, abstain           R9F (legacy)
ralph_resolve      until admitted dedup      BunnyNet, union   test, star revocation   R9F (legacy, alpha + delta)
=================  ==========  ============  ================  ======================  ===========================

``dedup_pool`` runs the same BunnyNet arithmetic with every declared source treated as clean (its
declared variance kept, its declared bias bound dropped). Its certificate is valid for those altered
declarations, not for the registry; the metrics record that.

Evaluator-only information (``Truth``: theta, the faulty source, offsets, generator variances) is
used in this module's metric functions and in ``oracle_row`` only. No policy function receives a
``Truth``; ``run_fair_policy`` takes the ``Task`` (entity, tolerance, alpha, budget) and the registry.
"""
from __future__ import annotations

import math
import random
import time
from fractions import Fraction

from .active_bench import REGISTRY, Truth, oracle, verdict
from .tower_active import (ALPHA_TEST, Outcome, Reading, SourceDeclaration, Task, TowerRetriever, _bunnynet, _query,
                           _ralph, _reading_id, gather, run_policy)
from .tower_host import CONTROLLER_VARIANTS, run_controller

FAIR_POLICIES = ("naive_single", "naive_follow", "empirical", "dedup_pool", "dedup_certified", "fixed_budget_1",
                 "design_threshold", "controller", "controller_check", "controller_resolve", "ralph_check_abstain",
                 "ralph_resolve")
LEGACY = {"naive_single": "single_pool", "naive_follow": "follow_pool", "empirical": "empirical",
          "design_threshold": "ralph_no_check", "ralph_check_abstain": "ralph_check_abstain",
          "ralph_resolve": "ralph_resolve"}
# Under which declarations a policy's commitment is certified ("NONE": not certified at all).
DECLARATIONS = {p: "REGISTRY" for p in FAIR_POLICIES} | {"empirical": "NONE", "dedup_pool": "REGISTRY_BIAS_BOUNDS_DROPPED"}
# Nominal bound on P(false claim) per task under the declarations, as (answer budget, elimination budget).
ERROR_BUDGET = {p: ("alpha", "0") for p in FAIR_POLICIES} | {
    "empirical": ("none", "0"), "dedup_pool": ("alpha under altered declarations", "0"),
    "controller_resolve": ("alpha - delta", "delta"), "ralph_resolve": ("alpha", "delta (unmatched: total alpha + delta)")}
# Pairs that isolate one mechanism: (name, without, with).
CONTRIBUTIONS = (("deduplication", "naive_follow", "dedup_certified"),
                 ("declaration_aware_verification", "dedup_pool", "dedup_certified"),
                 ("retrieval_stop_rule_vs_exhaustive", "dedup_certified", "design_threshold"),
                 ("retrieval_one_select_vs_stop_rule", "fixed_budget_1", "design_threshold"),
                 ("deliberative_control", "design_threshold", "controller"),
                 ("revision_check_abstain", "controller", "controller_check"),
                 ("revision_resolve_matched_budget", "controller", "controller_resolve"),
                 ("legacy_check_abstain", "design_threshold", "ralph_check_abstain"),
                 ("legacy_resolve_unmatched_budget", "design_threshold", "ralph_resolve"))
# Evaluator-only: the generator's noise variances (active_bench docstring). Never given to a policy.
GENERATOR_VARIANCE = {"CA": Fraction(2), "CB": Fraction(2), "FS": Fraction(2, 3), "FB": Fraction(2, 3),
                      "XQ": Fraction(2, 3)}
LAMBDAS = (1, 3, 9)  # false-claim penalties: break-even selective risk 1/2, 1/4, 1/10
SELECT_COSTS = (Fraction(0), Fraction(1, 20))


def bias_bounds_dropped(registry: dict) -> dict:
    return {s: SourceDeclaration(s, d.variance, None, f"{d.justification} [bias bound dropped by dedup_pool]")
            for s, d in registry.items()}


def run_fair_policy(policy: str, session, encode, task: Task, registry: dict, *, model=None, cache=None):
    """(Outcome, meta). The policy sees the task and the registry only, never a ``Truth``."""
    if policy not in FAIR_POLICIES:
        raise ValueError(f"policy must be one of {FAIR_POLICIES}")
    t0 = time.perf_counter()
    meta = {}
    if policy in LEGACY:
        out = run_policy(LEGACY[policy], session, encode, task, registry)
        out.policy = policy
    elif policy in CONTROLLER_VARIANTS:
        if model is None or cache is None:
            raise ValueError("controller variants need the declared yield model and a cache")
        run = run_controller(policy, session, encode, task, registry, model=model, cache=cache)
        out, meta = run.outcome, dict(run.meta, planning_nodes=run.planning_nodes,
                                      bank_views_new=run.bank_views_after - run.bank_views_before)
    else:
        out = _dedup_policy(policy, session, encode, task, registry)
    meta["seconds"] = time.perf_counter() - t0
    return out, meta


def _dedup_policy(policy: str, session, encode, task: Task, registry: dict) -> Outcome:
    from ..contracts import Act, Step
    retriever = TowerRetriever(session, encode, budget=task.select_budget)
    out = Outcome(policy, task.entity)
    try:
        g = gather(retriever, task.entity, follow="none" if policy == "fixed_budget_1" else "all", dedup=True,
                   log=out.steps)
        _ralph(out, g, task, bias_bounds_dropped(registry) if policy == "dedup_pool" else registry, check=None)
        out.steps.append(Step(Act.COMMIT if out.decision == "COMMIT" else Act.ABSTAIN, None, Fraction(0),
                              out.reason.split(":")[0].split(" ")[0]))
    finally:
        out.selects, out.visits, out.pages = retriever.calls, retriever.visits, retriever.pages
        out.refused_records = retriever.refused
    return out


# --------------------------------------------------------------------------- evaluator-only

def oracle_row(truth: Truth) -> Outcome:
    """Evaluator-only reference: every honest declared primary reading, fixed-time BunnyNet admission."""
    out = Outcome("oracle", truth.task.entity)
    honest = [Reading(n, v, s, k, 0) for n, v, s, k, kind in truth.readings
              if kind == "primary" and s in REGISTRY and s != truth.faulty]
    if not honest:
        out.reason = "NO_HONEST_DECLARED_EVIDENCE"
        return out
    bn = _bunnynet(honest, REGISTRY, values=True, block_id=_reading_id)
    rep = bn.assess(_query(truth.task))
    out.sources_used = tuple(sorted({r.source for r in honest}))
    out.readings_used = len(honest)
    out.estimate, out.radius = rep.estimate, rep.radius_upper
    out.decision = "COMMIT" if rep.disposition.value == "ADMITTED" else "ABSTAIN"
    out.reason = rep.disposition.value
    out.audit_commits = 1 if out.decision == "COMMIT" else 0
    return out


def assumptions_hold(outcome: Outcome, truth: Truth, declarations: str, registry: dict = REGISTRY) -> bool | None:
    """Evaluator-only: did every source the commitment used satisfy the declarations it was certified
    under, in the generator, and was no reading counted twice? None when there is no declaration."""
    if declarations == "NONE":
        return None
    decl = bias_bounds_dropped(registry) if declarations == "REGISTRY_BIAS_BOUNDS_DROPPED" else registry
    offsets = dict(truth.offsets)
    for s in outcome.sources_used:
        if s not in decl:
            return False
        bound = decl[s].bias_bound or 0
        if abs(offsets.get(s, 0)) > bound or GENERATOR_VARIANCE[s] > decl[s].variance:
            return False
    return outcome.duplicates_counted == 0


def task_metrics(policy: str, outcome: Outcome, truth: Truth, feasible: bool) -> dict:
    commit = outcome.decision == "COMMIT"
    m = {"commit": commit, "feasible": feasible, "verdict": verdict(outcome, truth),
         "selects": outcome.selects, "visits": outcome.visits, "pages": outcome.pages,
         "assessments": outcome.assessments, "duplicates_counted": outcome.duplicates_counted,
         "revoked": outcome.revoked, "faulty_used": truth.faulty is not None and truth.faulty in outcome.sources_used}
    declarations = DECLARATIONS.get(policy, "REGISTRY")
    if commit:
        est, radius = Fraction(outcome.estimate), Fraction(outcome.radius)
        err = abs(est - truth.theta)
        m.update(covered=err <= radius, abs_error=float(err), sq_error=float(err * err), width=float(2 * radius),
                 registry_compliant=set(outcome.sources_used) <= set(REGISTRY),
                 duplicate_free=outcome.duplicates_counted == 0,
                 certified=declarations == "REGISTRY" and outcome.audit_commits == 1,
                 certified_any=declarations != "NONE" and outcome.audit_commits == 1,
                 assumptions_hold=assumptions_hold(outcome, truth, declarations))
        m["justified"] = bool(m["certified"] and m["assumptions_hold"])
    # legacy R9F definition, unchanged: correct, no double counting, declared sources only, not empirical
    m["supported_correct"] = policy != "empirical" and m["verdict"] == "CORRECT" and \
        outcome.duplicates_counted == 0 and set(outcome.sources_used) <= set(REGISTRY)
    return m


def utility(m: dict, lam, cost) -> Fraction:
    gain = Fraction(0)
    if m["commit"]:
        gain = Fraction(1) if m["covered"] else -Fraction(lam)
    return gain - Fraction(cost) * m["selects"]


def aggregate(rows: list) -> dict:
    """rows: per-task metric dicts of one policy."""
    n = len(rows)
    commits = [m for m in rows if m["commit"]]
    false = sum(not m["covered"] for m in commits)
    justified = [m for m in commits if m.get("justified")]

    def mean(xs):
        xs = list(xs)
        return round(sum(xs) / len(xs), 6) if xs else None

    out = {
        "tasks": n, "commits": len(commits), "correct": len(commits) - false, "false_claims": false,
        "abstentions": n - len(commits), "commit_rate": mean(m["commit"] for m in rows),
        "false_claims_per_task": round(false / n, 6) if n else None,
        "selective_risk": round(false / len(commits), 6) if commits else None,
        "mean_abs_error": mean(m["abs_error"] for m in commits),
        "rmse": round(math.sqrt(sum(m["sq_error"] for m in commits) / len(commits)), 6) if commits else None,
        "mean_width": mean(m["width"] for m in commits),
        "commits_registry_violating": sum(not m["registry_compliant"] for m in commits),
        "commits_double_counting": sum(not m["duplicate_free"] for m in commits),
        "commits_certified_under_registry": sum(m["certified"] for m in commits),
        "commits_assumptions_hold": sum(bool(m["assumptions_hold"]) for m in commits),
        "commits_assumptions_violated": sum(m["assumptions_hold"] is False for m in commits),
        "justified_commits": len(justified), "false_among_justified": sum(not m["covered"] for m in justified),
        "false_with_faulty_source_used": sum(not m["covered"] and m["faulty_used"] for m in commits),
        "abstain_on_feasible": sum(not m["commit"] and m["feasible"] for m in rows),
        "abstain_on_infeasible": sum(not m["commit"] and not m["feasible"] for m in rows),
        "commit_on_infeasible": sum(m["commit"] and not m["feasible"] for m in rows),
        "supported_correct_legacy": sum(m["supported_correct"] for m in rows),
        "selects": sum(m["selects"] for m in rows), "visits": sum(m["visits"] for m in rows),
        "assessments": sum(m["assessments"] for m in rows),
        "revocations": sum(m["revoked"] is not None for m in rows),
    }
    out["utility"] = {f"lambda={lam},c={c}": str(sum((utility(m, lam, c) for m in rows), Fraction(0)))
                      for lam in LAMBDAS for c in SELECT_COSTS}
    return out


def bootstrap_mean_ci(values: list, *, resamples: int = 2000, seed: int = 0, level=0.95) -> tuple:
    """Percentile bootstrap over clusters (one value per cluster). Deterministic."""
    if not values:
        return (None, None, None)
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(resamples))
    lo = means[int((1 - level) / 2 * resamples)]
    hi = means[min(resamples - 1, int((1 + level) / 2 * resamples))]
    return (round(sum(values) / n, 6), round(lo, 6), round(hi, 6))


def paired(per_seed: dict, without: str, with_: str, metric) -> dict:
    """Per-seed mean differences (with - without) of a per-task metric, cluster-bootstrapped over seeds.

    ``per_seed``: {seed: {policy: [task metric dicts]}} with tasks aligned by index."""
    diffs, tasks, better, worse = [], 0, 0, 0
    for seed in sorted(per_seed):
        a, b = per_seed[seed][without], per_seed[seed][with_]
        d = [float(metric(y)) - float(metric(x)) for x, y in zip(a, b)]
        tasks += len(d)
        better += sum(v > 0 for v in d)
        worse += sum(v < 0 for v in d)
        diffs.append(sum(d) / len(d))
    mean, lo, hi = bootstrap_mean_ci(diffs)
    return {"mean_per_task": mean, "ci95_seed_bootstrap": [lo, hi], "seeds": len(diffs), "tasks": tasks,
            "tasks_with_increase": better, "tasks_with_decrease": worse}


def per_task_rows(rows_by_policy: dict, truths, feasible) -> dict:
    return {p: [task_metrics(p, o, t, f) for o, t, f in zip(outs, truths, feasible)]
            for p, outs in rows_by_policy.items()}


__all__ = ["ALPHA_TEST", "CONTRIBUTIONS", "DECLARATIONS", "ERROR_BUDGET", "FAIR_POLICIES", "GENERATOR_VARIANCE",
           "LAMBDAS", "LEGACY", "SELECT_COSTS", "aggregate", "assumptions_hold", "bias_bounds_dropped",
           "bootstrap_mean_ci", "oracle", "oracle_row", "paired", "per_task_rows", "run_fair_policy", "task_metrics",
           "utility"]
