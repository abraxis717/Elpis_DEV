"""R11C post-hoc check of the multidimensional fixture repair (run after the R11C evaluation).

Run from research/ralph with an explicit PYTHONPATH (the script never changes sys.path):

    env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python -B qualification/r11c_posthoc_md_repair.py \\
        --jobs 4 --out docs/receipts/r11c_posthoc_md_repair.json

What happened. The preregistered R11C evaluation (seeds 1900-1919, frozen commit 263428f) failed CM6 on one
of its 360 multidimensional fixtures (seed 1913, d = 2, index 5). Three random combinations of design rows
left that fixture with one identifiable target, so its shared-representation obligation, which needs two,
was not evaluated. CM6 counts an unevaluated obligation as a failure. Every other obligation held on that
fixture, and every obligation held on the other 359 fixtures.

The repair. ``correlation_bench.md_fixture`` now adds identifiable targets from a separate random stream
when fewer than two exist. The other 359 evaluation fixtures are bit-identical under the repaired code.

This check. It is post hoc. It does not replace the preregistered result: CM6 remains FAIL for the R11C
evaluation. The check runs every ``md_checks`` obligation:
* on the repaired evaluation fixture (1913, 2, 5);
* on a fresh bank, seeds 1920-1939 (never used before; 6 fixtures per d and seed, d in {2, 4, 8}).
It reports the CM6 obligations and the CM7 float tallies.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor

REPAIRED = (1913, 2, 5)
FRESH_SEEDS = tuple(range(1920, 1940))
FIXTURES = 6
KEYS = ("batch", "lowrank", "identifiable", "witnesses", "revocation_refused", "revocation_exact",
        "cross_partition_refused", "revision_exact", "revision_matches_xl", "revision_witnesses",
        "competing_models_commute", "extra_direction_refused", "new_direction_nonidentifiable",
        "old_targets_unchanged", "wide_revision_after_extension", "new_direction_identifiable_after_evidence")


def failed_obligations(c: dict) -> list:
    failed = [k for k in KEYS if c.get(k) is not True]
    rep = c.get("representation")
    if rep is None or not (rep["feasible_at_rank"] and rep["below_rank_rejected"] and rep["competitor_feasible"]):
        failed.append("representation")
    if c["float_beyond_tolerance"] or c["float_backend"]["contradicted"] or c["float_backend"]["value_beyond_1e-6"]:
        failed.append("float")
    return failed


def worker(args) -> list:
    from ralph.integration.correlation_bench import md_checks, md_fixture
    seed, d, indices = args
    out = []
    for i in indices:
        fx = md_fixture(seed, d, i)
        c = md_checks(fx)
        out.append({"seed": seed, "d": d, "index": i, "identifiable_targets": len(fx.identifiable),
                    "failed": failed_obligations(c), "float_accepted": c["float_accepted"],
                    "float_refused": c["float_refused"], "rank_one": (c.get("representation") or {}).get("rank_one")})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out")
    args = ap.parse_args(argv)
    t0 = time.perf_counter()
    jobs = [(REPAIRED[0], REPAIRED[1], (REPAIRED[2],))] + [(s, d, tuple(range(FIXTURES))) for d in (2, 4, 8)
                                                           for s in FRESH_SEEDS]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        results = [r for rs in pool.map(worker, jobs) for r in rs]
    repaired, fresh = results[0], results[1:]
    failures = [r for r in fresh if r["failed"]]
    rank_one: dict = {}
    for r in fresh:
        rank_one[str(r["rank_one"])] = rank_one.get(str(r["rank_one"]), 0) + 1
    rep = {"phase": "R11C_POSTHOC_MD_REPAIR", "script": "research/ralph/qualification/r11c_posthoc_md_repair.py",
           "preregistered_result_unchanged": "CM6 FAIL (evaluation seeds 1900-1919, frozen commit 263428f)",
           "repaired_evaluation_fixture": repaired,
           "fresh_bank": {"seeds": list(FRESH_SEEDS), "fixtures": len(fresh), "fixtures_failing": len(failures),
                          "failures": failures[:20],
                          "float_accepted": sum(r["float_accepted"] for r in fresh),
                          "float_refused": sum(r["float_refused"] for r in fresh),
                          "rank_one_lower_bound": rank_one},
           "pass": not repaired["failed"] and not failures,
           "timing": {"wall_seconds": round(time.perf_counter() - t0, 1)}}
    text = json.dumps(rep, indent=1)
    if args.out:
        with open(args.out, "w") as fh:
            fh.write(text)
    print("repaired fixture:", "PASS" if not repaired["failed"] else repaired["failed"])
    print(f"fresh bank: {len(fresh) - len(failures)}/{len(fresh)} fixtures pass every obligation")
    return 0 if rep["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
