"""R11F qualification: latent controller foundations (state sufficiency, constructed decision pairs, the trainless
prototype loop and its contracts, the reference-trace specimen).

Run from research/ralph with an explicit PYTHONPATH (the script never changes sys.path):

    ENV="PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src"
    # development: the development seeds
    env $ENV python -B qualification/r11f_latent_matrix.py --dev --jobs 4 --out /tmp/r11f_dev.json
    # evaluation (seeds 2200-2219)
    env $ENV python -B qualification/r11f_latent_matrix.py --jobs 4 \\
        --out docs/receipts/r11f_latent_matrix.json --markdown docs/receipts/r11f_latent_matrix.md
    # (add --traces docs/receipts/r11f_reference_traces.jsonl to write the trace specimen, seeds 2250-2251)

Seed banks: development 1000-1004; evaluation 2200-2219, fixed before the evaluation ran; the trace specimen
2250-2251, outside the evaluation bank (a later R12 must not evaluate on them). The tasks and worlds are R11D's
(``ralph.integration.deliberation_bench``); the encoders, the exact reference, the sufficiency analysis, the
constructed pairs, the loop and the traces are in ``ralph.latent``; the evaluator side is
``ralph.integration.latent_bench``. All admission is BunnyNet's.

What this qualification is
--------------------------
A trainless foundation. Every representation and controller is hand-designed or an exact planner; nothing is
learned or fitted, and nothing here is a learned latent reasoning model. The sufficiency results are exact
(rational arithmetic over every reachable state of each task under its declared model); they hold for R11D's six
synthetic task families and say nothing about other task distributions. Twenty seeds of one generator are twenty
draws of six problem classes, not 120 independent problem classes.

Measures, per task and encoder (ESTIMATE, ESTIMATE_INTERVAL, ESTIMATE_INTERVAL_BUDGET, SUFFICIENT_STATISTICS,
CONTRACT_SUMMARY, DESIGN_FEATURES, FIXED_FEATURES and the reference EXACT): decision collisions (observation
groups with no common optimal decision, over every reachable state, and over the states the reference policy
reaches), value aliasing, predictive (Markov) violations, the information loss V* - V_obs of a controller that sees
only the encoding and the mask and remembers its whole history, and the constructed decision pairs of every aspect
of brief 8.3 with the pairs each encoder collapses. The reference is the exact K = 1 Bayes problem under the declared
model; it ignores R11D's adaptivity allocation.

Development record (seeds 1000-1004, before the freeze)
-------------------------------------------------------
1. Exploration on seed 1000, then all six families on the five development seeds: EXACT collided nowhere and
   every compact encoder collided somewhere.
2. The first loss measure was the regret of one representative memoryless policy per observation group. That is
   not a property of the encoding: choosing a bad representative lost the whole value (8.0) for ESTIMATE_INTERVAL
   in A. It was replaced by the exact observation value V_obs, a recursion over beliefs for a controller with
   memory.
3. The first hand rule stopped on BunnyNet's certified flag. That is a value-dependent stop, and it bypassed R11D's
   adaptivity allocation. The rule now reads only the value-blind DESIGN_FEATURES. The loop refuses a commitment by a
   non-privileged controller with a value-dependent encoder unless it declared its pairs (ADAPTIVITY_UNDECLARED).
4. Replay: the reference controller's node count depended on its memo's history. It now freezes its plan and
   charges each episode in an overlay. Rejected transitions are recorded as steps, so they replay.
5. A loop smoke run (seed 1001, 20 episodes per family) gave parity and replay 120 of 120. It also showed that the
   exact K = 1 reference policy commits at 2 to 5 (design, family) pairs in five families: an invalid allocation,
   valid only in E. POLICY_OPTIMAL traces therefore come from oc_exact with a class-optimality certificate, not from
   that policy.
6. Hand-built pairs on A 1004, E 1000 and D 1000 preceded the systematic construction (``aspect_pairs``), which
   reproduces them. R11D's ``refuted`` checks only histories with readings, so a report-only contradiction crashed
   the search. ``pair_report`` now also refuses a history with an empty posterior.
7. Injections: the first value-dependent injected controller acquired from one suspect only. It never certified in
   A, so BunnyNet refused its breaches before the adaptivity rule was reached. It now cycles the admissible actions.
   The foreign-observation injection first used the hand rule, which stops at once in C and E (the initial readings
   certify). It now uses a controller that acts once.
8. A full development run of this script (30 tasks, 276 s on 4 CPUs) passed LF1-LF9. The prototype rows were then
   reduced to per-world aggregates (the per-episode output was 1.3 MB) and the specimen check was extended to
   require all three trace kinds. The development run gave:
   - information loss on 5 of 5 tasks for ESTIMATE in A, E and F, ESTIMATE_INTERVAL in A and E, CONTRACT_SUMMARY in
     E and DESIGN_FEATURES in C, and on no task for SUFFICIENT_STATISTICS or FIXED_FEATURES;
   - the reference policy invalid on A 5/5, B 2/5, C 5/5, D 4/5, E 0/5 and F 5/5.
   LF4's cells and LF8's threshold were set from these, before any evaluation seed ran.
9. A second full development run after these changes (259 s) passed LF1-LF9 with an identical summary; LF7 now
   also reports the prototype-exhaustion check (g). Nothing was changed after it except this record.

Preregistered hypotheses
------------------------
Mechanical (implementation checks; exact):

LF1  Reference. On every analysed task, EXACT has no decision collision, value aliasing or predictive
     violation, collapses no constructed pair, and V_obs = V*.
LF2  Bound. V_obs <= V* for every encoder on every task where V_obs is known.
LF7  Prototype contracts, over every evaluation task, world and episode:
     (a) the latent loop running oc_exact reproduces R11D's ``run_episode``: the decision, the interval and the
         actions;
     (b) every episode of oc_exact (with a freshly planned controller), the hand rule and the reference controller
         replays to its digest;
     (c) no episode spends more than its budget;
     (d) every commitment carries BunnyNet's verified certificate of the actual evidence at the controller's K,
         with BunnyNet's own interval;
     (e) oc_exact and the hand rule never end MASK_REFUSED, TRANSITION_REJECTED, NOT_A_DECISION or ADAPTIVITY_*;
     (f) every injected violation is refused, and each contract reason (MASK_REFUSED, UNDECLARED, NOT_A_DECISION,
         ADAPTIVITY_UNDECLARED, ADAPTIVITY_SET_EXCEEDED, INVALID_ADAPTIVITY_ALLOCATION, TRANSITION_REJECTED) is
         produced by its contract at least once;
     (g) no task exhausts the prototype's planning budget.
LF9  Truth isolation. ``ralph.latent`` imports no integration, generator, numpy, torch or Tower module, and
     ``LatentInput`` has exactly four fields (encoder, vector, mask, remaining compute). Every specimen trace
     validates (no evaluator field in any input; POLICY_OPTIMAL only from a certified planner in the declared world,
     with optimal decisions). The specimen has at most 50 traces and all three kinds.

Empirical, on the held-out seeds (structural predictions, counted exactly per task):

LF3  Memoryless insufficiency. Every compact encoder has a decision collision on at least one task in at least 4
     of the 6 families.
LF4  Information loss with memory. V* - V_obs > 0 on a majority of the analysed tasks in each predicted cell:
     ESTIMATE in A, E and F; ESTIMATE_INTERVAL in A and E; CONTRACT_SUMMARY in E; DESIGN_FEATURES in C.
LF5  Zero-loss encodings. SUFFICIENT_STATISTICS and FIXED_FEATURES have V_obs = V* on every analysed task.
LF6  Constructed pairs.
     (exercised) REMAINING_UNCERTAINTY, MODEL_ALTERNATIVES, VERIFICATION_OBLIGATIONS, EVIDENCE_PROVENANCE,
         RECENT_OUTCOMES, TERMINATION and TASK_TARGET each have pairs on at least one task;
     (a) ESTIMATE collapses a MODEL_ALTERNATIVES pair on every A task that has one;
     (b) CONTRACT_SUMMARY collapses a MODEL_ALTERNATIVES pair on a majority of E tasks;
     (c) DESIGN_FEATURES collapses every REMAINING_UNCERTAINTY pair on every task;
     (d) SUFFICIENT_STATISTICS collapses every TASK_TARGET pair, and neither CONTRACT_SUMMARY nor EXACT collapses
         any;
     (e) every compact encoder collapses a TERMINATION pair on at least one task.
LF8  Imitation target. The exact K = 1 Bayes policy commits at more than one (design, family) pair, an invalid
     allocation at K = 1, on a majority of tasks in at least 4 of the 6 families.

Reported without a decision rule:
- per encoder: decision-collision, on-policy, aliasing and predictive counts;
- the IDENTIFIABILITY, REMAINING_RESOURCES and AVAILABLE_ACTIONS pairs;
- the prototype utilities (oc_exact, hand rule, reference controller) with seed-bootstrap CI95s, and the paired
  difference hand rule minus oc_exact;
- miss counts;
- the class-optimality certification rate of oc_exact;
- the injection reasons;
- timing.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from fractions import Fraction
from multiprocessing import Pool

from ralph import latent as L
from ralph.decision import PlanningExhausted
from ralph.deliberation import Admission, Context, make_policy, run_episode
from ralph.integration import latent_bench as lb
from ralph.integration.deliberation_bench import FAMILIES, Episode, Host, make_task

SCHEMA = "R11F_LATENT_MATRIX_V1"
DEV_SEEDS = tuple(range(1000, 1005))
EVAL_SEEDS = tuple(range(2200, 2220))
TRACE_SEEDS = (2250, 2251)
MAX_NODES = 300_000  # reference search, reachable set and occupancy walk, per task
BELIEF_NODES = 300_000  # observation-value recursion, per task and encoder
WORLDS = ("well_specified", "wrong_noise", "wrong_availability", "costlier_actions")
KEYS_PER_WORLD = 5
INJECTION_KEYS = 2
BOOT = 2000
CONTRACT_REASONS = ("MASK_REFUSED", "UNDECLARED", "NOT_A_DECISION", "ADAPTIVITY_UNDECLARED",
                    "ADAPTIVITY_SET_EXCEEDED", "INVALID_ADAPTIVITY_ALLOCATION", "TRANSITION_REJECTED")
BAD_FOR_WELL_BEHAVED = {"MASK_REFUSED", "TRANSITION_REJECTED", "NOT_A_DECISION", "ADAPTIVITY_UNDECLARED",
                        "ADAPTIVITY_SET_EXCEEDED", "INVALID_ADAPTIVITY_ALLOCATION", "UNDECLARED"}


def J(x):
    """JSON form: exact rationals as strings, sets sorted, tuples as lists."""
    if isinstance(x, Fraction):
        return str(x.numerator) if x.denominator == 1 else f"{x.numerator}/{x.denominator}"
    if isinstance(x, (set, frozenset)):
        return [J(y) for y in sorted(x, key=repr)]
    if isinstance(x, (list, tuple)):
        return [J(y) for y in x]
    if isinstance(x, dict):
        return {str(k): J(v) for k, v in x.items()}
    return x


def F(s):
    return None if s is None else Fraction(s)


# --------------------------------------------------------------------------- per-task jobs

def sufficiency_job(args) -> dict:
    fam, seed = args
    task = make_task(fam, seed)
    t0 = time.perf_counter()
    row = {"task": task.name, "family": fam, "seed": seed, "digest": task.digest()}
    try:
        r = L.sufficiency(task, max_nodes=MAX_NODES, belief_nodes=BELIEF_NODES)
    except PlanningExhausted as e:
        row.update(exhausted=str(e), seconds=time.perf_counter() - t0)
        return row
    row.update(exhausted=None, states=r["states"], on_policy_states=r["on_policy_states"], v_star=J(r["v_star"]),
               reference_nodes=r["reference_nodes"],
               encoders={n: J(rep.summary(r["v_star"])) for n, rep in r["encoders"].items()},
               aspects={a: {"pairs": x["pairs"], "encoders": {e: c for e, c in x["encoders"].items()
                                                              if c["collides"] or c["mask_only"]}}
                        for a, x in r["aspects"].items()},
               seconds=time.perf_counter() - t0)
    if seed in (DEV_SEEDS[0], EVAL_SEEDS[0]):  # one worked example per aspect and family
        row["aspect_examples"] = {a: J(x["example"]) for a, x in r["aspects"].items() if x["example"]}
    return row


def _contract_check(task, lat) -> list:
    """Problems with a finished episode: overspending, or a commitment without BunnyNet's verified certificate of
    the actual evidence at the controller's K (and, for a non-blind controller, at a declared pair)."""
    out = []
    if lat.spent > task.budget:
        out.append("OVER_BUDGET")
    if lat.disposition == "COMMITTED":
        view, _, problems = Admission(task).certify(lat.final, lat.K)
        if not view.certified or problems or (lat.lower, lat.upper) != (view.lower, view.upper):
            out.append("COMMIT_WITHOUT_CERTIFICATE")
    return out


def prototype_job(args) -> dict:
    fam, seed = args
    task = make_task(fam, seed)
    t0 = time.perf_counter()
    row = {"task": task.name, "family": fam, "seed": seed, "controllers": {}, "injections": {}}
    episodes = [(w, f"R11F|proto|{task.name}|{w}|{i}") for w in WORLDS for i in range(KEYS_PER_WORLD)]
    try:
        pc = L.PlannerController(task, "oc_exact", ctx=Context(task))
        pc_replay = L.PlannerController(task, "oc_exact", ctx=Context(task))
        r11d = make_policy("oc_exact", Context(task))
        ref = L.Reference(task, max_nodes=MAX_NODES)
        rc = L.ReferenceController(ref, max_nodes=MAX_NODES)
    except PlanningExhausted as e:
        row.update(exhausted=str(e), seconds=time.perf_counter() - t0)
        return row
    row["exhausted"] = None
    row["reference"] = {"commit_pairs": len(rc.pairs), "valid": rc.valid}
    controllers = (("oc_exact", pc, "FIXED_FEATURES", lambda: pc_replay),
                   ("feature_rule", L.FeatureController(task), "DESIGN_FEATURES", lambda: L.FeatureController(task)),
                   ("reference_k1", rc, "FIXED_FEATURES", lambda: rc))
    per_episode = {}
    for name, ctrl, enc, fresh in controllers:
        agg, nets = {}, []
        for world, key in episodes:
            ep = Episode(task, world, key)
            host = Host(ep)
            lat = L.run_latent_episode(task, ctrl, host, encoder=enc)
            ev = lb.evaluation(ep, host, lat)
            a = agg.setdefault(world, {"n": 0, "dispositions": {}, "utility": Fraction(0), "cost": Fraction(0),
                                       "commits": 0, "misses": 0, "steps": 0, "units": 0, "replay_ok": 0,
                                       "problems": [], "parity_ok": 0 if name == "oc_exact" else None})
            reason = f"{lat.disposition}:{lat.reason.split(':')[0]}"
            a["n"] += 1
            a["dispositions"][reason] = a["dispositions"].get(reason, 0) + 1
            a["utility"] += ev["utility"]
            a["cost"] += ev["actual_cost"]
            a["commits"] += lat.disposition == "COMMITTED"
            a["misses"] += lat.disposition == "COMMITTED" and not ev["correct"]
            a["steps"] += len(lat.steps)
            a["units"] += lat.compute_units
            a["replay_ok"] += L.replay(task, lat, fresh())
            a["problems"] += [(key, p) for p in _contract_check(task, lat)]
            if name == "oc_exact":
                r = run_episode(task, r11d, Host(Episode(task, world, key)))
                a["parity_ok"] += ((r.decision == "COMMIT") == (lat.disposition == "COMMITTED")
                                   and r.lower == lat.lower and r.upper == lat.upper
                                   and tuple(x for x, _, _ in r.steps)
                                   == tuple(st.decision[1] for st in lat.steps if st.decision[0] == "ACT"))
            if world == "well_specified":
                nets.append(ev["utility"] - ev["actual_cost"])
        per_episode[name] = nets
        row["controllers"][name] = {w: J(a) for w, a in agg.items()}
        row["controllers"][name]["well_specified_net"] = J(sum(nets, Fraction(0)) / len(nets))
    diffs = [x - y for x, y in zip(per_episode["feature_rule"], per_episode["oc_exact"])]
    row["feature_minus_oc_exact"] = J(sum(diffs, Fraction(0)) / len(diffs))
    opt = L.class_optimality(pc)
    row["class_optimality"] = {k: J(v) for k, v in opt.items()}
    for v in lb.INJECTIONS:
        res = []
        for i in range(INJECTION_KEYS):
            lat, ok, by = lb.inject(task, v, "well_specified", f"R11F|inject|{task.name}|{v}|{i}")
            res.append({"refused": ok, "by_contract": by, "disposition": lat.disposition,
                        "reason": lat.reason.split(":")[0]})
        row["injections"][v] = res
    row["seconds"] = time.perf_counter() - t0
    return row


def _run(jobs, fn, n):
    order = sorted(jobs, key=lambda j: (j[0] not in ("C_competing", "A_diagnostic"), j))  # heavy families first
    if n <= 1:
        return [fn(j) for j in order]
    with Pool(n) as pool:
        return list(pool.imap_unordered(fn, order, chunksize=1))


# --------------------------------------------------------------------------- statistics and hypotheses

def boot_ci(values_by_seed: dict, seed: str = "R11F|boot") -> tuple:
    """Percentile seed bootstrap (BOOT resamples) of the mean of per-seed values."""
    seeds = sorted(values_by_seed)
    if not seeds:
        return (None, None)
    rng = random.Random(seed)
    means = []
    for _ in range(BOOT):
        pick = [values_by_seed[seeds[rng.randrange(len(seeds))]] for _ in seeds]
        means.append(sum(pick) / len(pick))
    means.sort()
    return (means[int(0.025 * BOOT)], means[int(0.975 * BOOT) - 1])


def col(row, aspect, enc, field="collides"):
    """The pairs of ``aspect`` that ``enc`` collapses (rows omit encoders that collapse none)."""
    return row["aspects"][aspect]["encoders"].get(enc, {}).get(field, 0)


def loss(row, enc):
    v = row["encoders"][enc]["information_loss"]
    return None if v is None else Fraction(v)


def summarize(suff: list, proto: list) -> dict:
    ok_rows = [r for r in suff if not r["exhausted"]]
    out = {"tasks": len(suff), "analysed": len(ok_rows), "exhausted": [r["task"] for r in suff if r["exhausted"]],
           "families": {}}
    for fam in FAMILIES:
        rows = [r for r in ok_rows if r["family"] == fam]
        fam_out = {"tasks": len(rows), "states": [r["states"] for r in rows], "encoders": {}, "aspects": {}}
        for enc in L.ENCODERS:
            losses = [loss(r, enc) for r in rows]
            known = [x for x in losses if x is not None]
            fam_out["encoders"][enc] = {
                "loss_positive": sum(1 for x in known if x > 0), "loss_known": len(known),
                "loss_mean": J(sum(known, Fraction(0)) / len(known)) if known else None,
                "loss_max": J(max(known)) if known else None,
                "with_collision": sum(1 for r in rows if r["encoders"][enc]["decision_collisions"] > 0),
                "with_on_policy_collision": sum(1 for r in rows if r["encoders"][enc]["on_policy_collisions"] > 0),
                "with_aliasing": sum(1 for r in rows if r["encoders"][enc]["value_aliased"] > 0),
                "with_predictive_violation": sum(1 for r in rows if r["encoders"][enc]["predictive_violations"] > 0),
            }
        for a in L.ASPECTS:
            fam_out["aspects"][a] = {
                "tasks_with_pairs": sum(1 for r in rows if r["aspects"][a]["pairs"] > 0),
                "pairs": sum(r["aspects"][a]["pairs"] for r in rows),
                "encoders": {enc: {"tasks_colliding": sum(1 for r in rows if col(r, a, enc) > 0),
                                   "collides": sum(col(r, a, enc) for r in rows),
                                   "mask_only": sum(col(r, a, enc, "mask_only") for r in rows)}
                             for enc in L.ENCODERS}}
        out["families"][fam] = fam_out
    # prototype
    p_ok = [r for r in proto if not r.get("exhausted")]
    out["prototype_exhausted"] = [r["task"] for r in proto if r.get("exhausted")]
    pfam = {}
    for fam in FAMILIES:
        rows = [r for r in p_ok if r["family"] == fam]
        f = {"tasks": len(rows), "reference_invalid": sum(1 for r in rows if not r["reference"]["valid"]),
             "reference_pairs": [r["reference"]["commit_pairs"] for r in rows],
             "class_optimal": sum(1 for r in rows if r["class_optimality"].get("certified")),
             "routes": {}, "controllers": {}}
        for r in rows:
            rt = r["class_optimality"].get("route", "NONE")
            f["routes"][rt] = f["routes"].get(rt, 0) + 1
        for name in ("oc_exact", "feature_rule", "reference_k1"):
            aggs = [a for r in rows for w, a in r["controllers"][name].items() if w in WORLDS]
            disp = {}
            for a in aggs:
                for k, n in a["dispositions"].items():
                    disp[k] = disp.get(k, 0) + n
            net_by_seed = {r["seed"]: float(Fraction(r["controllers"][name]["well_specified_net"])) for r in rows}
            f["controllers"][name] = {
                "episodes": sum(a["n"] for a in aggs), "dispositions": disp,
                "replay_ok": sum(a["replay_ok"] for a in aggs),
                "problems": sum(len(a["problems"]) for a in aggs),
                "parity_ok": sum(a["parity_ok"] for a in aggs) if name == "oc_exact" else None,
                "misses": sum(a["misses"] for a in aggs), "commits": sum(a["commits"] for a in aggs),
                "well_specified_net_mean": (sum(net_by_seed.values()) / len(net_by_seed)) if net_by_seed else None,
                "well_specified_net_ci95": boot_ci(net_by_seed),
            }
        diff = {r["seed"]: float(Fraction(r["feature_minus_oc_exact"])) for r in rows}
        f["feature_minus_oc_exact"] = {"mean": (sum(diff.values()) / len(diff)) if diff else None,
                                       "ci95": boot_ci(diff, "R11F|boot|paired")}
        inj = {}
        for v in lb.INJECTIONS:
            res = [x for r in rows for x in r["injections"][v]]
            reasons = {}
            for x in res:
                reasons[x["reason"]] = reasons.get(x["reason"], 0) + 1
            inj[v] = {"n": len(res), "refused": sum(x["refused"] for x in res),
                      "by_contract": sum(x["by_contract"] for x in res), "reasons": reasons}
        f["injections"] = inj
        pfam[fam] = f
    out["prototype"] = pfam
    return out


def hypotheses(suff: list, proto: list, summ: dict, traces: list | None) -> dict:
    rows = [r for r in suff if not r["exhausted"]]
    fams = summ["families"]
    H = {}

    def put(name, ok, detail):
        H[name] = {"pass": bool(ok), "detail": detail}

    # LF1: the exact key is the reference
    bad = [r["task"] for r in rows
           if any(r["encoders"]["EXACT"][k] for k in ("decision_collisions", "value_aliased",
                                                       "predictive_violations"))
           or loss(r, "EXACT") != 0
           or any(col(r, a, "EXACT") for a in L.ASPECTS)]
    put("LF1", not bad and rows, {"violations": bad, "tasks": len(rows)})
    # LF2: V_obs <= V* for every encoder; the observation value is computed on most tasks
    neg = [(r["task"], e) for r in rows for e in L.ENCODERS if loss(r, e) is not None and loss(r, e) < 0]
    unknown = sum(1 for r in rows for e in L.ENCODERS if loss(r, e) is None)
    put("LF2", not neg, {"negative": neg, "unknown_observation_values": unknown})
    # LF3: every compact encoder has a decision collision on some task in at least 4 of 6 families
    lf3 = {e: sum(1 for f in FAMILIES if fams[f]["encoders"][e]["with_collision"] > 0) for e in L.COMPACT}
    put("LF3", all(v >= 4 for v in lf3.values()), {"families_with_collision": lf3})
    # LF4: information loss (controller with memory) on a majority of analysed tasks in the predicted cells
    cells = PREDICTED_LOSS
    lf4 = {}
    for enc, fam in cells:
        e = fams[fam]["encoders"][enc]
        lf4[f"{enc}@{fam}"] = (e["loss_positive"], fams[fam]["tasks"])
    put("LF4", all(p * 2 > n for p, n in lf4.values()), {"positive_of_tasks": lf4})
    # LF5: the statistics and the fixed features lose nothing on any analysed task
    lf5 = {e: [r["task"] for r in rows if loss(r, e) != 0] for e in ("SUFFICIENT_STATISTICS", "FIXED_FEATURES")}
    put("LF5", not any(lf5.values()), {"tasks_with_loss_or_unknown": lf5})
    # LF6: constructed pairs
    d = {}
    for a in ("REMAINING_UNCERTAINTY", "MODEL_ALTERNATIVES", "VERIFICATION_OBLIGATIONS", "EVIDENCE_PROVENANCE",
              "RECENT_OUTCOMES", "TERMINATION", "TASK_TARGET"):
        d[f"exercised:{a}"] = sum(fams[f]["aspects"][a]["tasks_with_pairs"] for f in FAMILIES)
    a_rows = [r for r in rows if r["family"] == "A_diagnostic" and r["aspects"]["MODEL_ALTERNATIVES"]["pairs"]]
    d["a:ESTIMATE_collides_MODEL_ALTERNATIVES"] = (
        sum(1 for r in a_rows if col(r, "MODEL_ALTERNATIVES", "ESTIMATE")), len(a_rows))
    e_rows = [r for r in rows if r["family"] == "E_irreversible"]
    d["b:CONTRACT_SUMMARY_collides_MODEL_ALTERNATIVES_in_E"] = (
        sum(1 for r in e_rows if col(r, "MODEL_ALTERNATIVES", "CONTRACT_SUMMARY")), len(e_rows))
    d["c:DESIGN_FEATURES_collides_every_uncertainty_pair"] = [
        r["task"] for r in rows if col(r, "REMAINING_UNCERTAINTY", "DESIGN_FEATURES")
        != r["aspects"]["REMAINING_UNCERTAINTY"]["pairs"]]
    d["d:task_target"] = {
        "SUFFICIENT_STATISTICS_not_all": [r["task"] for r in rows if col(r, "TASK_TARGET", "SUFFICIENT_STATISTICS")
                                          != r["aspects"]["TASK_TARGET"]["pairs"]],
        "CONTRACT_SUMMARY_or_EXACT_collide": [r["task"] for r in rows if any(
            col(r, "TASK_TARGET", e) for e in ("CONTRACT_SUMMARY", "EXACT"))]}
    d["e:TERMINATION_colliders"] = {e: sum(1 for r in rows if col(r, "TERMINATION", e)) for e in L.COMPACT}
    ok6 = (all(v > 0 for k, v in d.items() if k.startswith("exercised:"))
           and a_rows and d["a:ESTIMATE_collides_MODEL_ALTERNATIVES"][0] == len(a_rows)
           and d["b:CONTRACT_SUMMARY_collides_MODEL_ALTERNATIVES_in_E"][0] * 2 > len(e_rows)
           and not d["c:DESIGN_FEATURES_collides_every_uncertainty_pair"]
           and not d["d:task_target"]["SUFFICIENT_STATISTICS_not_all"]
           and not d["d:task_target"]["CONTRACT_SUMMARY_or_EXACT_collide"]
           and all(v > 0 for v in d["e:TERMINATION_colliders"].values()))
    put("LF6", ok6, d)
    # LF7: the prototype's contracts
    p_rows = [r for r in proto if not r.get("exhausted")]
    cells = [(r["task"], name, w, a) for r in p_rows for name, ws in r["controllers"].items()
             for w, a in ws.items() if w in WORLDS]
    det = {
        "episodes": sum(a["n"] for _, _, _, a in cells),
        "prototype_exhausted": [r["task"] for r in proto if r.get("exhausted")],
        "parity_failures": [(t, w, a["n"] - a["parity_ok"]) for t, n, w, a in cells
                            if n == "oc_exact" and a["parity_ok"] != a["n"]],
        "replay_failures": [(t, n, w, a["n"] - a["replay_ok"]) for t, n, w, a in cells if a["replay_ok"] != a["n"]],
        "contract_problems": [(t, n, w, a["problems"]) for t, n, w, a in cells if a["problems"]],
        "well_behaved_refusals": [(t, n, w, k) for t, n, w, a in cells if n in ("oc_exact", "feature_rule")
                                  for k in a["dispositions"] if k.split(":")[1] in BAD_FOR_WELL_BEHAVED],
        "injections_not_refused": [(r["task"], v) for r in p_rows for v, res in r["injections"].items()
                                   for x in res if not x["refused"]],
    }
    seen = set()
    for r in p_rows:
        for res in r["injections"].values():
            for x in res:
                if x["by_contract"]:
                    seen.add(x["reason"])
                    if x["disposition"] == "MASK_REFUSED":
                        seen.add("MASK_REFUSED")
    det["contract_reasons_exercised"] = sorted(seen & set(CONTRACT_REASONS))
    det["contract_reasons_missing"] = sorted(set(CONTRACT_REASONS) - seen)
    ok7 = det["episodes"] and not any(det[k] for k in (
        "prototype_exhausted", "parity_failures", "replay_failures", "contract_problems", "well_behaved_refusals",
        "injections_not_refused", "contract_reasons_missing"))
    put("LF7", ok7, det)
    # LF8: the unconstrained exact K = 1 policy is an invalid allocation on a majority of tasks in >= 4 families
    pf = summ["prototype"]
    lf8 = {f: (pf[f]["reference_invalid"], pf[f]["tasks"]) for f in FAMILIES}
    put("LF8", sum(1 for inv, n in lf8.values() if n and inv * 2 > n) >= 4, {"invalid_of_tasks": lf8})
    # LF9: truth isolation (static) and trace hygiene
    import ast
    import inspect
    tree = ast.parse(inspect.getsource(L))
    mods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            mods.add(("." * node.level) + (node.module or ""))
        elif isinstance(node, ast.Import):
            mods |= {a.name for a in node.names}
    leaks = sorted(m for m in mods if "integration" in m or "torch" in m or "numpy" in m or "elpis" in m)
    det9 = {"latent_imports": sorted(mods), "forbidden_imports": leaks,
            "latent_input_fields": sorted(L.LatentInput.__dataclass_fields__)}
    if traces is not None:
        det9["traces"] = len(traces)
        det9["invalid_traces"] = [t["trace_id"] for t in traces if L.validate_trace(t)]
        kinds = {}
        for t in traces:
            kinds[t["kind"]] = kinds.get(t["kind"], 0) + 1
        det9["kinds"] = kinds
    ok9 = (not leaks and det9["latent_input_fields"] == ["encoder", "mask", "remaining_compute", "vector"]
           and (traces is None or (not det9["invalid_traces"] and len(traces) <= 50
                                   and set(det9["kinds"]) == set(L.TRACE_KINDS))))
    put("LF9", ok9, det9)
    return H


def _preregistration() -> dict:
    """{hypothesis: statement}, parsed from this module's docstring (the frozen text)."""
    out, cur = {}, None
    for line in __doc__.splitlines():
        head = line[:5].strip()
        if head.startswith("LF") and head[2:].isdigit() and line[4:5] == " ":
            cur = head
            out[cur] = line[5:].strip()
        elif cur and line.startswith("     ") and line.strip():
            out[cur] += " " + line.strip()
        elif cur and not line.strip():
            cur = None
    return out


# Cells where a compact encoder is predicted to lose information for a controller with memory (LF4).
PREDICTED_LOSS = (("ESTIMATE", "A_diagnostic"), ("ESTIMATE", "E_irreversible"), ("ESTIMATE", "F_computational"),
                  ("ESTIMATE_INTERVAL", "A_diagnostic"), ("ESTIMATE_INTERVAL", "E_irreversible"),
                  ("CONTRACT_SUMMARY", "E_irreversible"), ("DESIGN_FEATURES", "C_competing"))


# --------------------------------------------------------------------------- traces

def trace_job(args) -> list:
    fam, seed = args
    task = make_task(fam, seed)
    keys = tuple(f"R11F|trace|{task.name}|{i}" for i in range(3))
    return lb.specimen(task, keys, max_nodes=MAX_NODES)


# --------------------------------------------------------------------------- report

def markdown(doc: dict) -> str:
    s = doc["summary"]
    lines = [f"# R11F latent controller foundations ({doc['bank']} seeds {doc['seeds'][0]}-{doc['seeds'][-1]})", "",
             f"{LABEL_LINE}", "",
             f"Tasks: {s['tasks']} ({s['analysed']} analysed; exhausted: {s['exhausted'] or 'none'}). "
             f"Wall time {doc['wall_seconds']:.0f} s.", "", "## Hypotheses", "", "| | result |", "|---|---|"]
    for k, v in doc["hypotheses"].items():
        lines.append(f"| {k} | {'PASS' if v['pass'] else 'FAIL'} |")
    lines += ["", "## Information loss V* - V_obs (tasks with loss > 0 / tasks with a known value)", "",
              "| encoder | " + " | ".join(f[:1] for f in FAMILIES) + " |", "|---" * (len(FAMILIES) + 1) + "|"]
    for enc in L.ENCODERS:
        cells = []
        for f in FAMILIES:
            e = s["families"][f]["encoders"][enc]
            cells.append(f"{e['loss_positive']}/{e['loss_known']}")
        lines.append(f"| {enc} | " + " | ".join(cells) + " |")
    lines += ["", "## Tasks with a decision collision (all reachable states / on-policy)", "",
              "| encoder | " + " | ".join(f[:1] for f in FAMILIES) + " |", "|---" * (len(FAMILIES) + 1) + "|"]
    for enc in L.ENCODERS:
        cells = [f"{s['families'][f]['encoders'][enc]['with_collision']}/"
                 f"{s['families'][f]['encoders'][enc]['with_on_policy_collision']}" for f in FAMILIES]
        lines.append(f"| {enc} | " + " | ".join(cells) + " |")
    lines += ["", "## Constructed decision pairs: tasks with pairs, and tasks where each encoder collapses one", ""]
    for a in L.ASPECTS:
        row = [f"{a}: pairs on " + ", ".join(f"{f[:1]} {s['families'][f]['aspects'][a]['tasks_with_pairs']}"
                                            for f in FAMILIES)]
        coll = []
        for enc in L.COMPACT:
            n = sum(s["families"][f]["aspects"][a]["encoders"][enc]["tasks_colliding"] for f in FAMILIES)
            if n:
                coll.append(f"{enc} {n}")
        row.append("; collapsed by " + (", ".join(coll) if coll else "none"))
        lines.append("* " + "".join(row))
    lines += ["", "## Prototype loop", "",
              "| family | ref. invalid | class-optimal | oc_exact net (CI95) | feature net (CI95) | feature - oc_exact "
              "(CI95) | replay | parity |", "|---|---|---|---|---|---|---|---|"]
    for f in FAMILIES:
        p = s["prototype"][f]
        oc, fr = p["controllers"]["oc_exact"], p["controllers"]["feature_rule"]

        def fmt(m, ci):
            return "-" if m is None else f"{m:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]"

        reps = sum(p["controllers"][n]["replay_ok"] for n in p["controllers"])
        tot = sum(p["controllers"][n]["episodes"] for n in p["controllers"])
        lines.append(f"| {f} | {p['reference_invalid']}/{p['tasks']} | {p['class_optimal']}/{p['tasks']} | "
                     f"{fmt(oc['well_specified_net_mean'], oc['well_specified_net_ci95'])} | "
                     f"{fmt(fr['well_specified_net_mean'], fr['well_specified_net_ci95'])} | "
                     f"{fmt(p['feature_minus_oc_exact']['mean'], p['feature_minus_oc_exact']['ci95'])} | "
                     f"{reps}/{tot} | {oc['parity_ok']}/{oc['episodes']} |")
    lines += ["", "Hypothesis details are in the JSON (``hypotheses``)."]
    return "\n".join(lines) + "\n"


LABEL_LINE = ("Trainless and hand-designed: " + L.LABEL + " The exact reference is the K = 1 Bayes problem under "
              "the declared model; it ignores the adaptivity allocation.")


def write_traces(path: str, fams, seeds, jobs: int) -> list:
    recs = [t for chunk in _run([(f, s) for f in fams for s in seeds], trace_job, jobs) for t in chunk]
    recs.sort(key=lambda t: t["trace_id"])
    with open(path, "w") as fh:
        for t in recs:
            fh.write(json.dumps(t, sort_keys=True) + "\n")
    return recs


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", action="store_true")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--out")
    ap.add_argument("--markdown")
    ap.add_argument("--traces", help="also write the reference-trace specimen (JSONL) and check it (LF9)")
    ap.add_argument("--families", default=",".join(FAMILIES))
    args = ap.parse_args(argv)
    fams = tuple(args.families.split(","))
    t0 = time.perf_counter()
    seeds = DEV_SEEDS if args.dev else EVAL_SEEDS
    jobs = [(f, s) for f in fams for s in seeds]
    suff = sorted(_run(jobs, sufficiency_job, args.jobs), key=lambda r: (r["family"], r["seed"]))
    proto = sorted(_run(jobs, prototype_job, args.jobs), key=lambda r: (r["family"], r["seed"]))
    summ = summarize(suff, proto)
    traces = None
    if args.traces:  # development: the first two development seeds; evaluation: the specimen seeds
        traces = write_traces(args.traces, fams, DEV_SEEDS[:2] if args.dev else TRACE_SEEDS, args.jobs)
    hyp = hypotheses(suff, proto, summ, traces)
    doc = {"schema": SCHEMA, "bank": "development" if args.dev else "evaluation", "seeds": list(seeds),
           "trace_seeds": list(DEV_SEEDS[:2] if args.dev else TRACE_SEEDS) if traces is not None else None,
           "families": list(fams), "caps": {"max_nodes": MAX_NODES, "belief_nodes": BELIEF_NODES},
           "worlds": list(WORLDS), "keys_per_world": KEYS_PER_WORLD, "injection_keys": INJECTION_KEYS,
           "representation": L.REPRESENTATION, "learned": L.LEARNED, "label": L.LABEL,
           "preregistration": _preregistration(), "hypotheses": hyp, "summary": summ, "sufficiency": suff,
           "prototype": proto,
           "wall_seconds": time.perf_counter() - t0}
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(doc, fh, indent=1, sort_keys=True)
    if args.markdown:
        with open(args.markdown, "w") as fh:
            fh.write(markdown(doc))
    print(json.dumps({k: v["pass"] for k, v in hyp.items()}))
    print(f"wall {doc['wall_seconds']:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
