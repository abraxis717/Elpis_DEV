"""R9F replication: the R9F matrix on further seeds, fixed before this script was first run.

The primary R9F run is seed 9 (``docs/receipts/r9f_active_matrix.json``). This script reruns the
same matrix, unchanged, on seeds 10..29. Seed 9 is not part of the aggregate. Each seed gets a
fresh synthetic suite, so a different archive, different tasks and different faults; the
generator settings are unchanged. The question is which seed-9 findings hold up and which were
specific to that one draw.

Each seed runs ``qualification/r9f_active_matrix.py`` in its own subprocess on the real Tower with
the same explicit environment as the primary run (no sys.path edits). The per-seed grammar,
footprint and continuation checks therefore repeat on 20 different archives. Per-seed outputs go
to ``--work``, which is not committed. The aggregate goes to ``--out`` and ``--markdown``.

Wall-clock timings are not aggregated, because seeds run concurrently (``--jobs``). The comparisons
are paired: within a seed, every policy sees the same tasks and the same archive.

    cd research/ralph && python -B qualification/r9f_replication.py --work DIR \\
        --out docs/receipts/r9f_replication.json --markdown docs/receipts/r9f_replication.md
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

ROOT = pathlib.Path(__file__).resolve().parents[1]  # research/ralph
MATRIX = ROOT / "qualification" / "r9f_active_matrix.py"
SEEDS = tuple(range(10, 30))
POOLING = ("single_pool", "follow_pool")
RALPH = ("ralph_no_check", "ralph_check_abstain", "ralph_resolve")
CERTIFIED = POOLING + RALPH
POLICIES = ("single_pool", "follow_pool", "empirical") + RALPH
CHECKING = ("ralph_check_abstain", "ralph_resolve")
BINS = ("3-5", "6-11", "12-19", "20-30")
# One row per (seed, u_max, policy), in this column order; rows are stored as comma-separated lines.
COLUMNS = ("commit", "correct", "supported_correct", "false_claim", "abstain", "abstain_feasible", "selects",
           "assessments", "revocations", "honest_false", "fault_false", "duplicate_commits", "undeclared_commits",
           "aliases_followed")


def run_seed(seed: int, tasks: int, work: pathlib.Path) -> dict:
    out = work / f"seed_{seed}.json"
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT / "src"), str(ROOT.parent / "pytorch" / "src")]),
               PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    start = time.perf_counter()
    proc = subprocess.run([sys.executable, "-B", str(MATRIX), "--seed", str(seed), "--tasks", str(tasks),
                           "--out", str(out), "--markdown", os.devnull],
                          cwd=ROOT, env=env, capture_output=True, text=True, timeout=3600)
    report = json.loads(out.read_text()) if out.is_file() else None
    return {"seed": seed, "returncode": proc.returncode, "seconds": round(time.perf_counter() - start, 1),
            "report": report, "stderr_tail": proc.stderr.strip().splitlines()[-8:] if proc.returncode else []}


def row(setting: dict, policy: str) -> list:
    summary, c = setting["summary"], setting["compact"][policy]
    pol = summary["policies"][policy]
    return [c["commit"], c["correct"], c["supported_correct"], c["false_claim"], c["abstain"],
            c["feasible"]["abstain"], c["selects"], c["assessments"], c["revocations"],
            summary["honest_world"][policy]["FALSE_CLAIM"], summary["fault_world"][policy]["FALSE_CLAIM"],
            c["commits_relying_on_duplicates"], c["commits_using_undeclared_sources"], pol["aliases_followed"]]


def spread(values: list) -> dict:
    return {"sum": sum(values), "min": min(values), "median": statistics.median(values), "max": max(values)}


def paired(per_seed: dict) -> dict:
    """Seed counts for each comparison; per_seed[seed][policy] is the row dict for one setting."""
    n = len(per_seed)

    def count(pred) -> int:
        return sum(1 for rows in per_seed.values() if pred(rows))

    def best(rows, key, group):
        return max(rows[p][key] for p in group)

    out = {
        "seeds": n,
        "supported_correct: ralph_no_check > both pooling": count(
            lambda r: r["ralph_no_check"]["supported_correct"] > best(r, "supported_correct", POOLING)),
        "supported_correct: ralph_check_abstain > both pooling": count(
            lambda r: r["ralph_check_abstain"]["supported_correct"] > best(r, "supported_correct", POOLING)),
        "supported_correct: ralph_resolve > both pooling": count(
            lambda r: r["ralph_resolve"]["supported_correct"] > best(r, "supported_correct", POOLING)),
        "raw correct: ralph_no_check >= best pooling": count(
            lambda r: r["ralph_no_check"]["correct"] >= best(r, "correct", POOLING)),
        "raw correct: ralph_resolve >= best pooling": count(
            lambda r: r["ralph_resolve"]["correct"] >= best(r, "correct", POOLING)),
        "fault-world false claims: check_abstain < no_check": count(
            lambda r: r["ralph_check_abstain"]["fault_false"] < r["ralph_no_check"]["fault_false"]),
        "fault-world false claims: check_abstain <= no_check": count(
            lambda r: r["ralph_check_abstain"]["fault_false"] <= r["ralph_no_check"]["fault_false"]),
        "fault-world false claims: resolve < no_check": count(
            lambda r: r["ralph_resolve"]["fault_false"] < r["ralph_no_check"]["fault_false"]),
        "honest-world false claims: 0 for every certified policy": count(
            lambda r: all(r[p]["honest_false"] == 0 for p in CERTIFIED)),
        "honest-world false claims: empirical > 0": count(lambda r: r["empirical"]["honest_false"] > 0),
        "selects: ralph_no_check < follow_pool": count(
            lambda r: r["ralph_no_check"]["selects"] < r["follow_pool"]["selects"]),
        "selects: ralph_resolve < follow_pool": count(
            lambda r: r["ralph_resolve"]["selects"] < r["follow_pool"]["selects"]),
        "BunnyNet evaluations: every RALPH variant > every pooling policy": count(
            lambda r: min(r[p]["assessments"] for p in RALPH) > max(r[p]["assessments"] for p in POOLING)),
        "duplicate-relying commits: 0 for RALPH variants, > 0 for both pooling": count(
            lambda r: all(r[p]["duplicate_commits"] == 0 for p in RALPH)
            and all(r[p]["duplicate_commits"] > 0 for p in POOLING)),
        "supported_correct: resolve > check_abstain": count(
            lambda r: r["ralph_resolve"]["supported_correct"] > r["ralph_check_abstain"]["supported_correct"]),
        "supported_correct: resolve = check_abstain": count(
            lambda r: r["ralph_resolve"]["supported_correct"] == r["ralph_check_abstain"]["supported_correct"]),
        "supported_correct: resolve < check_abstain": count(
            lambda r: r["ralph_resolve"]["supported_correct"] < r["ralph_check_abstain"]["supported_correct"]),
        "feasible abstentions: check_abstain > no_check": count(
            lambda r: r["ralph_check_abstain"]["abstain_feasible"] > r["ralph_no_check"]["abstain_feasible"]),
    }
    return out


def detection(reports: list, u: int) -> dict:
    """Fault outcomes summed over seeds, by fault size, for the RALPH variants."""
    out = {}
    for policy in RALPH:
        table = {}
        for b in BINS:
            cells = {}
            for rep in reports:
                setting = next(s for s in rep["settings"] if s["u_max"] == u)
                for k, v in setting["summary"]["faults"].get(policy, {}).get(b, {}).items():
                    cells[k] = cells.get(k, 0) + v
            total = sum(cells.values())
            not_retrieved = sum(v for k, v in cells.items() if k.startswith("faulty_not_retrieved"))
            # detected: an edge followed by abstention, or the faulty source itself revoked. Revoking an
            # honest source is not a detection; it is counted separately.
            detected = sum(v for k, v in cells.items() if k.startswith(("contradiction_abstain:", "revoked_faulty:")))
            honest_revoked = sum(v for k, v in cells.items() if k.startswith("revoked_honest:"))
            false = sum(v for k, v in cells.items() if k.endswith(":FALSE_CLAIM"))
            table[b] = {"faults": total, "retrieved": total - not_retrieved, "detected": detected,
                        "revoked_honest": honest_revoked, "false_claims": false, "cells": dict(sorted(cells.items()))}
        out[policy] = table
    return out


def aggregate(results: list) -> dict:
    reports = [r["report"] for r in results]
    agg = {"seeds": [r["seed"] for r in results], "settings": []}
    for u in reports[0]["config"]["u_max_settings"]:
        per_seed, rows = {}, []
        tasks = feasible = feasible_union1 = honest = fault = 0
        for r in results:
            setting = next(s for s in r["report"]["settings"] if s["u_max"] == u)
            summary = setting["summary"]
            tasks += summary["tasks"]
            feasible += summary["feasible"]
            feasible_union1 += summary["feasible_union1"]
            honest += summary["honest_world"]["tasks"]
            fault += summary["fault_world"]["tasks"]
            per_seed[r["seed"]] = {}
            for p in POLICIES:
                values = row(setting, p)
                per_seed[r["seed"]][p] = dict(zip(COLUMNS, values))
                rows.append(",".join(str(v) for v in [r["seed"], p] + values))
        alarms = {p: {"revocations": 0, "contradiction_abstentions": 0, "tested_tasks": 0} for p in CHECKING}
        for r in results:
            setting = next(s for s in r["report"]["settings"] if s["u_max"] == u)
            for p in CHECKING:
                for k in alarms[p]:
                    alarms[p][k] += setting["summary"]["false_alarms"][p][k]
        agg["settings"].append({
            "u_max": u, "tasks": tasks, "feasible": feasible, "feasible_union1": feasible_union1,
            "honest_world_tasks": honest, "fault_world_tasks": fault,
            "policies": {p: {c: spread([per_seed[s][p][c] for s in per_seed]) for c in COLUMNS} for p in POLICIES},
            "paired": paired(per_seed),
            "false_alarms": alarms,
            "fault_detection": detection(reports, u),
            "columns": ",".join(("seed", "policy") + COLUMNS),
            "rows": rows,
        })
    return agg


def markdown(doc: dict) -> str:
    lines = ["# R9F replication (seeds %d..%d)" % (min(doc["seeds"]), max(doc["seeds"])), "",
             "Generated by `qualification/r9f_replication.py`. Seed 9 (the primary run) is not included.",
             "Sums over seeds, with the per-seed range in brackets. \"honest false\" and \"fault false\" are",
             "false claims in the honest world and in the fault world.", ""]
    checks = doc["per_seed_checks"]
    lines += ["Per-seed checks: %d/%d matrix runs exited 0; footprint differing sections == [counters] in %d; "
              "revision_checks delta == 2 x selects in %d; continuation equal in %d; all pages typed records in %d."
              % (checks["exit_0"], checks["seeds"], checks["only_counters_differ"], checks["revision_checks_explained"],
                 checks["continuation_equal"], checks["grammar_ok"]), ""]
    shown = ("commit", "correct", "supported_correct", "false_claim", "abstain", "abstain_feasible", "selects",
             "assessments", "revocations", "honest_false", "fault_false")
    for s in doc["aggregate"]["settings"]:
        lines += ["## u_max = %d" % s["u_max"], "",
                  "%d tasks, %d oracle-feasible (%d at union look 1); %d honest-world and %d fault-world tasks."
                  % (s["tasks"], s["feasible"], s["feasible_union1"], s["honest_world_tasks"], s["fault_world_tasks"]),
                  "", "| policy | " + " | ".join(c.replace("_", " ") for c in shown) + " |",
                  "|---" * (len(shown) + 1) + "|"]
        for p in POLICIES:
            cells = []
            for c in shown:
                v = s["policies"][p][c]
                text = "%d [%d–%d]" % (v["sum"], v["min"], v["max"])
                cells.append("(uncertified)" if p == "empirical" and c == "supported_correct" else text)
            lines.append("| %s | %s |" % (p, " | ".join(cells)))
        lines += ["", "| paired comparison | seeds |", "|---|---|"]
        n = s["paired"]["seeds"]
        for k, v in s["paired"].items():
            if k != "seeds":
                lines.append("| %s | %d/%d |" % (k, v, n))
        fa = s["false_alarms"]
        lines += ["", "False alarms in honest tasks: " + "; ".join(
            "%s %d revocations, %d contradiction abstentions over %d tested tasks"
            % (p, fa[p]["revocations"], fa[p]["contradiction_abstentions"], fa[p]["tested_tasks"]) for p in CHECKING),
            "", "| policy | fault size | faults | retrieved | detected | honest source revoked | false claims |",
            "|---|---|---|---|---|---|---|"]
        for p, table in s["fault_detection"].items():
            for b, t in table.items():
                lines.append("| %s | %s | %d | %d | %d | %d | %d |" % (p, b, t["faults"], t["retrieved"], t["detected"],
                                                                     t["revoked_honest"], t["false_claims"]))
        lines.append("")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", required=True, help="directory for per-seed outputs (not committed)")
    ap.add_argument("--tasks", type=int, default=150)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS),
                    help="override for tests only; the replication itself uses the fixed default 10..29")
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--out")
    ap.add_argument("--markdown")
    args = ap.parse_args()
    work = pathlib.Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        results = sorted(pool.map(lambda s: run_seed(s, args.tasks, work), args.seeds), key=lambda r: r["seed"])
    failed = [r for r in results if r["report"] is None]
    done = [r["report"] for r in results if r["report"] is not None]
    checks = {
        "seeds": len(results),
        "exit_0": sum(r["returncode"] == 0 for r in results),
        "only_counters_differ": sum(rep["footprint"]["differing_sections"] == ["counters"] for rep in done),
        "revision_checks_explained": sum(rep["footprint"]["revision_checks_explained"] for rep in done),
        "continuation_equal": sum(rep["footprint"]["continuation_equal"] for rep in done),
        "grammar_ok": sum(rep["grammar"]["all_pages_typed_records"] for rep in done),
        "failed": [{"seed": r["seed"], "returncode": r["returncode"], "stderr_tail": r["stderr_tail"]} for r in failed],
    }
    doc = {
        "script": "research/ralph/qualification/r9f_replication.py",
        "matrix": "research/ralph/qualification/r9f_active_matrix.py (unchanged, one subprocess per seed)",
        "seeds": sorted(args.seeds),
        "primary_seed_excluded": 9,
        "tasks_per_seed": args.tasks,
        "jobs": args.jobs,
        "wall_seconds": round(time.perf_counter() - start, 1),
        "per_seed_checks": checks,
        "per_seed": [{"seed": r["seed"], "returncode": r["returncode"], "seconds": r["seconds"],
                      "archive_pages": r["report"]["archive"]["pages"], "archive_sha256": r["report"]["archive"]["sha256"],
                      "ralph_selects": r["report"]["footprint"]["ralph_selects"],
                      "revision_check_delta": r["report"]["footprint"]["revision_check_delta"],
                      "verdict_digests": {str(s["u_max"]): s["verdict_digest"] for s in r["report"]["settings"]}}
                     for r in results if r["report"] is not None],
    }
    if not failed:
        doc["aggregate"] = aggregate(results)
        doc["environment"] = results[0]["report"]["environment"]
    text = json.dumps(doc, indent=1)
    if args.out:
        pathlib.Path(args.out).write_text(text + "\n")
    if args.markdown and not failed:
        pathlib.Path(args.markdown).write_text(markdown(doc))
    print(json.dumps({"per_seed_checks": checks, "wall_seconds": doc["wall_seconds"]}, indent=1))
    ok = not failed and all(checks[k] == len(results) for k in
                            ("exit_0", "only_counters_differ", "revision_checks_explained", "continuation_equal",
                             "grammar_ok"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
