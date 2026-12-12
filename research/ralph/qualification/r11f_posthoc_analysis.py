"""R11F post hoc analysis (after the held-out evaluation; analysis only).

Run from research/ralph with an explicit PYTHONPATH (the script never changes sys.path):

    env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python -B qualification/r11f_posthoc_analysis.py \\
        --matrix docs/receipts/r11f_latent_matrix.json --out docs/receipts/r11f_posthoc_analysis.json

This script was written after the evaluation of ``r11f_latent_matrix.py`` (seeds 2200-2219) and changes none of its
preregistered results. It explains two observations of that evaluation:

1. LF5 failed: FIXED_FEATURES has positive information loss on A2217. The script recomputes the loss, tests whether
   it comes from the commit-or-abstain decision (a variant in which the observer may refuse a certified commitment
   state by state), and finds explicit pairs of mirrored histories (the two suspects' readings exchanged) that
   FIXED_FEATURES encodes identically while their optimal next decisions are disjoint.
2. A cross-check between two exact computations: the observation value of the value-blind encoding
   (DESIGN_FEATURES) and the value of R11D's exact value-blind plan (``class_optimality`` 'blind'), over every
   evaluation task, and the correspondence between oc_exact's class-optimality certificate and zero DESIGN_FEATURES
   loss. On the one task where the two values differ (F2206), the script recomputes the observation value with the
   state-by-state commit-or-abstain decision that R11D's runner applies (RISK_EXCEEDS_REWARD).

The variant is computed by substituting ``latent.commit_utility`` inside a context manager for the duration of one
call; nothing outside this analysis uses it.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import sys
from fractions import Fraction

from ralph import latent as L
from ralph.integration.deliberation_bench import make_task

SCHEMA = "R11F_POSTHOC_ANALYSIS_V1"
ENCODERS = ("FIXED_FEATURES", "SUFFICIENT_STATISTICS", "ESTIMATE_INTERVAL_BUDGET", "CONTRACT_SUMMARY", "DESIGN_FEATURES")


def S(x):
    return None if x is None else str(x)


@contextlib.contextmanager
def state_by_state_commit_check():
    """The observer may refuse a certified commitment wherever its commit value is below abstention."""
    original = L.commit_utility

    def checked(ref, b):
        u = original(ref, b)
        return None if u is None or u < ref.task.abstain else u

    L.commit_utility = checked
    try:
        yield
    finally:
        L.commit_utility = original


def analyse(fam: str, seed: int, encoders=ENCODERS) -> tuple:
    task = make_task(fam, seed)
    ref = L.Reference(task)
    v_star = ref.start_value()
    states = L.reachable(ref)
    adm = ref.ctx.admission
    out = {"task": task.name, "states": len(states), "v_star": S(v_star),
           "parameters": {"sources": [(s.name, S(s.variance), S(s.cost)) for s in task.sources],
                          "diagnostics": [(d.name, S(d.cost), list(d.subjects)) for d in task.diagnostics],
                          "faults": list(task.faults), "prior": [(z, S(p)) for z, p in task.prior],
                          "scope": task.scope},
           "encoders": {}}
    for enc in encoders:
        obs = {k: L.observe(enc, states[k], adm) for k in states}
        v_obs, _ = L.observation_value(ref, states, obs)
        with state_by_state_commit_check():
            v_chk, _ = L.observation_value(ref, states, obs)
        out["encoders"][enc] = {"v_obs": S(v_obs), "loss": S(v_star - v_obs),
                                "v_obs_with_commit_check": S(v_chk), "loss_with_commit_check": S(v_star - v_chk)}
    return task, ref, states, out


def mirrored_pairs(ref, states, encoder="FIXED_FEATURES") -> list:
    """Pairs of reachable histories with one reading per suspect and no report, identical except that the two
    suspects' readings are exchanged, that ``encoder`` encodes identically while their optimal next decisions are
    disjoint."""
    adm = ref.ctx.admission
    qs = {k: ref.q(b) for k, b in states.items()}
    opt = {k: frozenset(d for d, v in q.items() if v == max(q.values())) for k, q in qs.items()}
    occ = L.occupancy(ref, ref.policy)

    def per_source(b):
        out = {}
        for s, v in b.readings:
            out.setdefault(s, []).append(v)
        return {s: tuple(sorted(v)) for s, v in out.items()}

    singles = {}
    for k, b in states.items():
        ps = per_source(b)
        if not b.reports and len(ps) == 2 and all(len(v) == 1 for v in ps.values()):
            singles[k] = ps
    pairs = []
    for k, ps in singles.items():
        (s1, v1), (s2, v2) = sorted(ps.items())
        if not v1 < v2:
            continue
        for k2, p2 in singles.items():
            b, b2 = states[k], states[k2]
            if b2.spent != b.spent or b2.attempts != b.attempts or p2 != {s1: v2, s2: v1}:
                continue
            if L.observe(encoder, b, adm) == L.observe(encoder, b2, adm) and not opt[k] & opt[k2]:
                pairs.append([{"readings": {s: list(v) for s, v in per_source(x).items()},
                               "attempts": [list(a) for a in x.attempts], "spent": S(x.spent),
                               "on_reference_policy_path": occ.get(kk, 0) > 0,
                               "q": {a: S(v) for a, v in sorted(qs[kk].items())}, "optimal": sorted(opt[kk]),
                               "fixed_features_head": [S(v) for v in L.encode("FIXED_FEATURES", x, adm)[:4]],
                               "separated_by_sufficient_statistics":
                                   L.observe("SUFFICIENT_STATISTICS", b, adm)
                                   != L.observe("SUFFICIENT_STATISTICS", b2, adm)}
                              for kk, x in ((k, b), (k2, b2))])
    return pairs


def cross_check(matrix: dict) -> dict:
    suff = {r["task"]: r for r in matrix["sufficiency"]}
    proto = {r["task"]: r for r in matrix["prototype"]}
    equal, differ, cert_mismatch = 0, [], []
    for t, r in sorted(suff.items()):
        v_obs = Fraction(r["encoders"]["DESIGN_FEATURES"]["v_obs"])
        co = proto[t]["class_optimality"]
        blind = co.get("blind")
        if blind is not None and Fraction(blind) == v_obs:
            equal += 1
        else:
            differ.append({"task": t, "v_obs_design_features": S(v_obs), "r11d_blind_value": blind,
                           "route": co.get("route")})
        loss_zero = Fraction(r["encoders"]["DESIGN_FEATURES"]["information_loss"]) == 0
        if bool(co.get("certified")) != loss_zero:
            cert_mismatch.append(t)
    return {"tasks": len(suff), "v_obs_design_features_equals_r11d_blind_value": equal, "differ": differ,
            "certified": sum(1 for r in proto.values() if r["class_optimality"].get("certified")),
            "certified_iff_design_features_loss_zero_mismatches": cert_mismatch}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--matrix", required=True)
    ap.add_argument("--out")
    args = ap.parse_args(argv)
    with open(args.matrix) as fh:
        matrix = json.load(fh)
    doc = {"schema": SCHEMA, "post_hoc": True, "matrix_schema": matrix["schema"], "matrix_seeds": matrix["seeds"]}
    _, ref, states, a2217 = analyse("A_diagnostic", 2217)
    a2217["mirrored_pairs_fixed_features"] = mirrored_pairs(ref, states)
    a2217["prefix_note"] = ("each pair shares its action sequence; after its first action a history holds one reading, "
                            "whose canonical value is 0, so the one-reading prefixes are the same exact state and the "
                            "encoding is identical at every step")
    doc["lf5_a2217"] = a2217
    doc["design_features_cross_check"] = cross_check(matrix)
    task, ref, states, f2206 = analyse("F_computational", 2206, ("DESIGN_FEATURES",))
    f2206["certified_states_with_commit_value_below_abstention"] = sum(
        1 for b in states.values() if (lambda u: u is not None and u < task.abstain)(L.commit_utility(ref, b)))
    f2206["r11d_blind_value"] = next(r["class_optimality"].get("blind") for r in matrix["prototype"]
                                     if r["task"] == "F2206")
    doc["f2206"] = f2206
    text = json.dumps(doc, indent=1, sort_keys=True)
    if args.out:
        with open(args.out, "w") as fh:
            fh.write(text + "\n")
    print(json.dumps({"a2217_fixed_features_loss": a2217["encoders"]["FIXED_FEATURES"]["loss"],
                      "a2217_loss_with_commit_check": a2217["encoders"]["FIXED_FEATURES"]["loss_with_commit_check"],
                      "a2217_pairs": len(a2217["mirrored_pairs_fixed_features"]),
                      "cross_check_equal": doc["design_features_cross_check"]["v_obs_design_features_equals_r11d_blind_value"],
                      "cross_check_differ": [d["task"] for d in doc["design_features_cross_check"]["differ"]],
                      "certificate_mismatches": doc["design_features_cross_check"][
                          "certified_iff_design_features_loss_zero_mismatches"],
                      "f2206_v_obs_with_commit_check": f2206["encoders"]["DESIGN_FEATURES"]["v_obs_with_commit_check"],
                      "f2206_r11d_blind_value": f2206["r11d_blind_value"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
