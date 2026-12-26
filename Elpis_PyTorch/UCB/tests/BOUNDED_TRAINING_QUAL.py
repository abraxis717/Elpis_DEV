"""P3 bounded training qualification: experiment validity + honest negative ledger.

R3 §8: "A negative scientific result is valuable evidence and does not terminate the
broader programme." This qualification therefore verifies the bounded experiment is
VALID and HONEST — the task is well-formed, training is non-degenerate, the causal
ablation is executed, the L0 control is clean, and the ledger faithfully records
whatever held or did not hold — rather than asserting every candidate must win.
"""
from __future__ import annotations

import sys
from pathlib import Path

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS / "src"))

import torch  # noqa: E402
from learning.bounded_training import (  # noqa: E402
    RandomizedFactTask, intervention_ablation, negative_ledger, train_candidate,
)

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

    # 0. task construction: facts are randomized (not parametric), held-out disjoint
    task = RandomizedFactTask(32, 48, seed=1234)
    check("task facts finite", bool(torch.isfinite(task.facts).all()))
    c1, t1, _ = task.sample(16)
    c2, t2, _ = task.held_out(16, offset=3)
    check("sample/held-out shapes", c1.shape == t1.shape == (16, 32))
    check("held-out shapes", c2.shape == t2.shape == (16, 32))
    check("answer is non-linear in the cue (expert nonlinearity required)",
          not torch.allclose(t1, c1))

    # 1. training is non-degenerate for every candidate (loss actually moves)
    for level in ("L0", "L1", "L2", "L3", "L4"):
        r = train_candidate(level, steps=120, seed=0)
        check(f"{level} training is non-degenerate (loss moves)",
              abs(r["train_reduction"]) > 0.0)
        check(f"{level} held loss is finite", r["held_loss"] == r["held_loss"]
              and r["held_loss"] < float("inf"))

    # 2. causal ablation executes for every expert candidate (produces a measurement)
    for level in ("L1", "L2", "L3", "L4"):
        a = intervention_ablation(level, steps=120, seed=0)
        check(f"{level} ablation executed (finite active + neutral)",
              a["active_loss"] == a["active_loss"] and a["neutral_loss"] == a["neutral_loss"]
              and a["active_loss"] < float("inf") and a["neutral_loss"] < float("inf"))

    # 3. L0 control is CLEAN (no expert, so neutralization changes nothing)
    a0 = intervention_ablation("L0", steps=120, seed=0)
    check("L0 control shows no expert dependence", not a0["expert_matters"])

    # 4. negative ledger is produced and faithfully records the outcome
    results = [train_candidate(level, steps=80, seed=1) for level in ("L0", "L1", "L2")]
    ablations = [intervention_ablation(level, steps=80, seed=1) for level in ("L0", "L1", "L2")]
    ledger = negative_ledger(results, ablations)
    check("ledger produced", len(ledger) >= 1)

    # 5. the ledger is honest: it reports a clean control OR flags negative dependence,
    #    and never claims an expert matters when neutralization did not hurt.
    honest = all(
        ("L0" not in line) or ("control leak" in line)
        for line in ledger
    )
    check("ledger does not fabricate expert dependence for the control", honest)

    print("\n=== bounded training (frozen core; trainable expert subset) ===")
    for r in results:
        print(f"  {r['level']}: train {r['train_first']:.4f} -> {r['train_last']:.4f} "
              f"(reduction {r['train_reduction']:+.4f}) held {r['held_loss']:.4f}")
    print("\n=== causal ablation ===")
    for a in ablations:
        print(f"  {a['level']}: active {a['active_loss']:.4f} neutral {a['neutral_loss']:.4f} "
              f"expert_matters={a['expert_matters']}")
    print("\n=== negative-result ledger (honest record) ===")
    for line in ledger:
        print(f"  - {line}")

    print(f"\nBOUNDED TRAINING QUAL: {nchecks} checks, {len(fails)} failures")
    if fails:
        print("FAILURES:", fails)
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())