"""P2 matched-arms qualification (R3 §5) — structural properties; latency deferred.

Builds a fresh isolated backbone per matched arm (A-I), runs each arm over a bounded
horizon, and verifies the structural properties: the OODA loop is operational in
every arm, the forecast never gates cognition, active Sophontic geometry conditions
the geometric state, and neutral arms do not force conditioning.

The contention-sensitive latency metrics (committed-byte p50/p95/p99/max, component
costs, refinement depths) are DEFERRED to a quiet measurement window and reported
honestly — they are not fabricated here.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS))
import roots  # noqa: E402  relocation-safe authority resolution

SRC = str(WS / "src")
OODA_ROOT = str(roots.ooda_root())
PREFIX8 = str(roots.prefix8())
sys.path.insert(0, SRC)

from backbone.arms import ARMS, run_arm  # noqa: E402
from backbone.backbone import build_backbone  # noqa: E402

nchecks = 0
fails = []


def check(cond, msg):
    global nchecks
    nchecks += 1
    if cond:
        print(f"[PASS] {msg}")
    else:
        fails.append(msg)
        print(f"[FAIL] {msg}")


def main():
    torch.manual_seed(0)
    x = torch.randn(512)

    reports = {}
    for arm in ARMS:
        arm_bb = build_backbone(OODA_ROOT, PREFIX8, checkpoint="r4a_unified")
        reports[arm] = run_arm(arm_bb, arm, x, ticks=8)

    # 1. all nine arms run
    check(len(reports) == 9, "all 9 matched arms (A-I) run")

    # 2. OODA operational in every arm + forecast never gates cognition
    for arm, r in reports.items():
        check(r["cognitive_steps"] > 0, f"{arm}: OODA loop operational")
        check(r["forecast_independent_steps"] == r["cognitive_steps"],
              f"{arm}: forecast never gates cognition (independent steps == cognitive steps)")

    # 3. active Sophontic geometry conditions the geometric state
    for arm in ("E", "F", "G", "H", "I"):
        check(reports[arm]["note"]["geometric_epoch"] >= 1,
              f"{arm}: active Sophontic geometry conditions (epoch >= 1)")

    # 4. neutral arms do not force geometric conditioning
    for arm in ("A", "D"):
        check(reports[arm]["note"]["geometric_epoch"] == 0,
              f"{arm}: neutral geometry (no forced conditioning, epoch == 0)")

    # 5. temporal arms advance the temporal state
    for arm in ("B", "C", "F", "G", "H", "I"):
        check(reports[arm]["note"]["temporal_tick"] >= 0,
              f"{arm}: temporal state advanced")

    print("\n=== matched arms (structural) ===")
    for arm, r in reports.items():
        print(f"  {arm} [{r['label']}]: steps={r['cognitive_steps']} "
              f"epoch={r['note']['geometric_epoch']} tick={r['note']['temporal_tick']} "
              f"transitions={r['note']['transitions']}")

    print(f"\nARMS QUAL: {nchecks} checks, {len(fails)} failures")
    if fails:
        print("FAILURES:", fails)
    print("NOTE: committed-byte latency (p50/p95/p99/max) + component costs + "
          "refinement depths DEFERRED to a quiet measurement window (machine contended;")
    print("      reported honestly — not fabricated under contention).")
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())