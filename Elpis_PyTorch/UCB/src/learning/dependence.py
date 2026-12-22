"""P3 cognitive-dependence measurement + causal interventions + negative ledger.

Measures how much the cognitive decision depends on the expert-bank proposals and
applies causal interventions (neutrality hooks) to isolate each dependency's
contribution. Produces the negative-result ledger.

A bounded APRA-like decision head is used for the measurement; wiring the expert
bank into the live ooda_dev APRA is a remaining integration objective. The
measurement is causal: neutralizing a dependency and observing the decision change
isolates that dependency's contribution (evidence removal, not correlation).
"""
from __future__ import annotations

import torch
from torch import nn

from learning.expert_bank import (
    CANDIDATES, NeutralityProfile, apply_neutrality, build_candidate,
)


class DecisionHead(nn.Module):
    """Bounded APRA-like decision head: cognitive proposal -> action logits."""

    def __init__(self, d_in: int, n_actions: int):
        super().__init__()
        self.head = nn.Linear(d_in, n_actions)

    def forward(self, proposal):
        return self.head(proposal)


def _decision_divergence(a: torch.Tensor, b: torch.Tensor) -> float:
    """Mean absolute divergence between two decision logit sets."""
    return float((a - b).abs().mean())


def measure_expert_dependence(level: str, d_in: int = 64, d_hidden: int = 128,
                              n_actions: int = 16, *, n_samples: int = 256,
                              seed: int = 0) -> dict:
    """Causal measurement: how much does the decision depend on the expert proposal?

    Neutralizing the expert contribution (identity passthrough) and observing the
    decision change isolates the expert dependency. L0 (baseline) must show ZERO
    dependence — a nonzero baseline dependence would indicate a leaky control.
    """
    torch.manual_seed(seed)
    bank = build_candidate(level, d_in, d_hidden, trainable=False)
    head = DecisionHead(d_in, n_actions)
    head.requires_grad_(False)
    h = torch.randn(n_samples, d_in)

    proposal_active = apply_neutrality(bank, NeutralityProfile(), h)
    proposal_neutral = apply_neutrality(bank, NeutralityProfile(expert=True), h)

    logits_active = head(proposal_active)
    logits_neutral = head(proposal_neutral)
    dependence = _decision_divergence(logits_active, logits_neutral)

    return dict(level=level, dependence=dependence,
                active_shape=list(logits_active.shape),
                neutral_is_identity=torch.equal(proposal_neutral, h))


def run_causal_interventions(d_in: int = 64, d_hidden: int = 128, n_actions: int = 16,
                             *, n_samples: int = 256, seed: int = 0) -> dict:
    """Run the dependence measurement across all candidates + build the ledger."""
    ledger = []
    for level in CANDIDATES:
        m = measure_expert_dependence(level, d_in, d_hidden, n_actions,
                                      n_samples=n_samples, seed=seed)
        ledger.append(m)
    return dict(candidates=ledger,
                baseline_dependence=next(m["dependence"] for m in ledger if m["level"] == "L0"))


def negative_ledger(results: dict) -> list:
    """Negative-result ledger: honest records of what did NOT hold.

    A negative result is valuable evidence (R3) and does not terminate the programme.
    """
    ledger = []
    baseline = results["baseline_dependence"]
    if baseline != 0.0:
        ledger.append(f"CONTROL LEAK: L0 baseline dependence is {baseline} (expected 0)")
    for m in results["candidates"]:
        if m["level"] == "L0":
            continue
        if m["dependence"] == 0.0:
            ledger.append(f"{m['level']}: expert proposal has NO causal effect on the "
                          f"decision (dependence 0) — the expert is not contributing")
        if not m["neutral_is_identity"]:
            ledger.append(f"{m['level']}: expert neutralization did not restore identity")
    if not ledger:
        ledger.append("no negative results: all candidates contribute causally, "
                      "baseline control is clean")
    return ledger


def main() -> int:
    torch.manual_seed(0)
    results = run_causal_interventions()
    ledger = negative_ledger(results)

    print("=== P3 cognitive-dependence measurement (causal, expert neutralization) ===")
    for m in results["candidates"]:
        print(f"  {m['level']}: expert-dependence = {m['dependence']:.6f}  "
              f"neutral_is_identity={m['neutral_is_identity']}")
    print(f"\nbaseline (L0) dependence = {results['baseline_dependence']:.6f} "
          f"(must be 0 — clean control)")
    print("\n=== negative-result ledger ===")
    for line in ledger:
        print(f"  - {line}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())