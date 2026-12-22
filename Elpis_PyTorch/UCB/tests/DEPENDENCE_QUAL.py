"""P3 cognitive-dependence qualification: causal measurement + interventions + ledger.

Proves the L0 control is clean (zero expert-dependence), every expert candidate
contributes causally (nonzero dependence), results are deterministic under a fixed
seed, and the negative-result ledger is honest.
"""
from __future__ import annotations

import sys
from pathlib import Path

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS / "src"))

import torch  # noqa: E402
from learning.dependence import (  # noqa: E402
    DecisionHead, measure_expert_dependence, negative_ledger,
    run_causal_interventions,
)
from learning.expert_bank import CANDIDATES  # noqa: E402

nchecks = 0
fails = []


def check(name, cond):
    global nchecks
    nchecks += 1
    if cond:
        print(f"[PASS] {name}")
    else:
        print(f"[FAIL] {name}")
        fails.append(name)


def main():
    torch.manual_seed(0)

    # 1. L0 baseline control is CLEAN (zero expert-dependence)
    l0 = measure_expert_dependence("L0")
    check("L0 baseline dependence == 0 (clean control)", l0["dependence"] == 0.0)
    check("L0 neutral_is_identity", l0["neutral_is_identity"])

    # 2. every expert candidate contributes causally (nonzero dependence)
    for level in ("L1", "L2", "L3", "L4"):
        m = measure_expert_dependence(level)
        check(f"{level} dependence > 0 (causal contribution)", m["dependence"] > 0.0)
        check(f"{level} neutral_is_identity", m["neutral_is_identity"])

    # 3. deterministic under a fixed seed
    m1 = measure_expert_dependence("L1", seed=42)
    m2 = measure_expert_dependence("L1", seed=42)
    check("deterministic (same seed -> same dependence)", m1["dependence"] == m2["dependence"])

    # 4. not degenerate (different seed -> different dependence)
    m3 = measure_expert_dependence("L1", seed=43)
    check("different seed -> different dependence", m3["dependence"] != m1["dependence"])

    # 5. full sweep covers all candidates + records the baseline
    results = run_causal_interventions()
    check("all candidates measured", len(results["candidates"]) == len(CANDIDATES))
    check("baseline recorded == 0", results["baseline_dependence"] == 0.0)

    # 6. negative ledger is clean (no control leak, no dead expert)
    ledger = negative_ledger(results)
    check("ledger clean (no leak / no dead expert)",
          not any(("LEAK" in line) or ("NO causal effect" in line) for line in ledger))
    check("ledger non-empty", len(ledger) >= 1)

    # 7. decision head shape contract
    head = DecisionHead(64, 16)
    out = head(torch.randn(8, 64))
    check("DecisionHead shape (B, n_actions)", out.shape == (8, 16))
    check("DecisionHead finite", bool(torch.isfinite(out).all()))

    print("\n=== measured expert-dependence ===")
    for m in results["candidates"]:
        print(f"  {m['level']}: {m['dependence']:.6f}")
    print("\nDEPENDENCE QUAL: "
          f"{nchecks} checks, {len(fails)} failures")
    if fails:
        print("FAILURES:", fails)
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())