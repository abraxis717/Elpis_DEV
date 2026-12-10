"""R9D qualification matrix: every BN-C16 scenario under every baseline policy, plus the
differential check of the shared Bellman operator against the frozen AE, AG and AJ planners.

Run from research/ralph with PYTHONPATH=src. Prints one JSON document. Expected values are
exact (Fractions printed as strings) under the declared rewards, costs and outcome model;
realized values are single deterministic synthetic episodes. The phase differential runs in
a subprocess whose PYTHONPATH adds the phase source directories explicitly.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys
import time

from ralph.controller import AcquisitionProblem, Belief, PlanningOracle, baseline_policies, run_episode
from ralph.decision import evaluate_policy, one_step_values, plan
from ralph.scenarios import all_scenarios

ROOT = pathlib.Path(__file__).resolve().parents[1]


def scenario_rows():
    out = []
    for sc in all_scenarios():
        bn = sc.fresh()
        problem = AcquisitionProblem(PlanningOracle(bn.state, sc.candidates, sc.query()), sc.rewards,
                                     sc.max_acquisitions)
        t0 = time.perf_counter()
        best = plan(problem, Belief())
        plan_seconds = time.perf_counter() - t0
        row = {"scenario": sc.name, "lesson": sc.lesson, "optimal_value": str(best.value), "optimal_root_action": best.action,
               "planning_nodes": best.nodes, "planning_seconds": round(plan_seconds, 6),
               "one_step_J": {a: str(j) for a, j in one_step_values(problem, Belief())}, "policies": []}
        for pol in baseline_policies(sc.prior_precision(), sc.max_acquisitions):
            expected, _ = evaluate_policy(problem, Belief(), pol)
            realized = {}
            for label, world in (sc.worlds or (("world", sc.world),)):
                bn2 = sc.fresh()
                ep = run_episode(bn2, world, sc.candidates, sc.query(), sc.rewards, pol,
                                 max_acquisitions=sc.max_acquisitions)
                holds = None
                if ep.estimate is not None:
                    holds = abs(ep.estimate - world.truth(sc.target)) <= ep.radius_upper
                realized[label] = {"final": ep.final.value, "acquired": list(ep.acquired()), "net": str(ep.net),
                                   "reason": ep.reason, "claim_holds_in_world": holds, "data_looks": ep.data_looks}
            row["policies"].append({"policy": pol.name, "expected_value": str(expected),
                                    "gap_to_optimal": str(best.value - expected), "realized": realized})
        out.append(row)
    return out


def phase_differential():
    phase_src = [ROOT / "phases" / p / "src" for p in ("r20n0ae", "r20n0ag", "r20n0aj")]
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1",
               PYTHONPATH=os.pathsep.join(str(p) for p in [ROOT / "src", *phase_src]))
    t0 = time.perf_counter()
    proc = subprocess.run([sys.executable, "-B", str(ROOT / "tests" / "controller" / "phase_differential_check.py")],
                          cwd=ROOT, env=env, capture_output=True, text=True, timeout=1200)
    report = json.loads(proc.stdout) if proc.stdout.strip() else {"error": proc.stderr[-2000:]}
    report["returncode"] = proc.returncode
    report["seconds"] = round(time.perf_counter() - t0, 3)
    return report


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    args = ap.parse_args(argv)
    doc = {"value_scope": "EXACT_UNDER_DECLARED_REWARDS_COSTS_AND_OUTCOME_MODEL",
           "scenarios": scenario_rows(), "phase_differential": phase_differential()}
    text = json.dumps(doc, indent=2, sort_keys=True)
    if args.out:
        pathlib.Path(args.out).write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
