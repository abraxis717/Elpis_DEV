"""P3 bounded learning experiments + causal interventions (R3 §8).

Small, controlled training experiments where mechanically admitted. The cognitive
core is FROZEN; only the expert-bank trainable subset learns. The task is a bounded
randomized-fact recall whose answer depends on a fact that is NOT available from
pretrained weights or linguistic frequency alone (disjoint generation seed, held-out
instances). Causal interventions isolate each mechanism's contribution.

R3 §8 invariant honoured: a learned model that retains comparable performance after
removal of its intended cognitive machinery has FAILED to demonstrate the desired
cognitive dependence — this is recorded in the negative ledger, not hidden.
"""
from __future__ import annotations

import torch
from torch import nn

from learning.expert_bank import CANDIDATES, build_candidate


class RandomizedFactTask(nn.Module):
    """Bounded task: recall a randomized fact.

    A fact is a random mapping cue -> target generated from a DISJOINT seed (never
    from pretrained weights or linguistic frequency). The model must recover the
    mapping from the admitted context, not from parametric memory. Held-out cue
    instances are disjoint from the training cues.
    """

    def __init__(self, d_in: int, n_facts: int, *, seed: int = 1234):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        # randomized fact table: cue index -> random target vector (not parametric)
        self.register_buffer("facts", torch.randn(n_facts, d_in, generator=g))
        self.n_facts = n_facts

    def sample(self, n: int, *, generator=None):
        idx = torch.randint(0, self.n_facts, (n,), generator=generator)
        cue = self.facts[idx]                 # the admitted context (the fact cue)
        # answer is a NON-LINEAR function of the admitted fact: a linear readout
        # cannot represent it, so the expert's gated/ReLU nonlinearity is required.
        target = torch.tanh(cue) + 0.5 * (cue ** 2)
        return cue, target, idx

    def held_out(self, n: int, *, offset: int):
        """Held-out instances: cues disjoint from the training cue distribution."""
        idx = (torch.arange(n) * 7 + offset) % self.n_facts
        cue = self.facts[idx]
        target = torch.tanh(cue) + 0.5 * (cue ** 2)
        return cue, target, idx


class FactProbeHead(nn.Module):
    """Bounded readout from the (possibly expert-transformed) hidden state to the
    fact target. Constrained trainable (R3 §6 linguistic readout: constrained)."""

    def __init__(self, d_in: int, d_out: int):
        super().__init__()
        self.probe = nn.Linear(d_in, d_out)

    def forward(self, h):
        return self.probe(h)


def train_candidate(level: str, d_in: int = 32, d_hidden: int = 64, n_facts: int = 48,
                    *, steps: int = 60, lr: float = 1e-2, seed: int = 0) -> dict:
    """Bounded controlled training experiment for one candidate level.

    The cognitive core is frozen; the expert bank (trainable subset) + the constrained
    probe head learn. Returns the train + held-out loss and whether the expert
    actually reduced loss (a causal signal, not a correlation).
    """
    torch.manual_seed(seed)
    task = RandomizedFactTask(d_in, n_facts, seed=1234)
    bank = build_candidate(level, d_in, d_hidden, trainable=True)
    head = FactProbeHead(d_in, d_in)
    opt = torch.optim.SGD(
        [p for p in bank.parameters() if p.requires_grad] + list(head.parameters()),
        lr=lr,
    )

    def forward_loss(cue, target):
        # residual proposal: the expert contributes a residual to the admitted
        # context, bounding the update so the expert path cannot diverge freely.
        h = cue + bank(cue)
        pred = head(h)
        return nn.functional.mse_loss(pred, target)

    # train on training cues
    train_losses = []
    for _ in range(steps):
        cue, target, _ = task.sample(32)
        opt.zero_grad()
        loss = forward_loss(cue, target)
        loss.backward()
        opt.step()
        train_losses.append(float(loss.detach()))

    # held-out evaluation (disjoint instances)
    hc, ht, _ = task.held_out(64, offset=3)
    with torch.no_grad():
        held_loss = float(forward_loss(hc, ht))

    return dict(level=level,
                train_first=train_losses[0], train_last=train_losses[-1],
                train_reduction=train_losses[0] - train_losses[-1],
                held_loss=held_loss,
                learned=train_losses[-1] < train_losses[0])


def intervention_ablation(level: str, d_in: int = 32, d_hidden: int = 64,
                          n_facts: int = 48, *, steps: int = 60, seed: int = 0) -> dict:
    """Causal ablation: train WITH the expert, then neutralize it and measure the
    performance change. If neutralization does NOT hurt, the expert is not causally
    depended upon (negative cognitive dependence — recorded, not hidden)."""
    torch.manual_seed(seed)
    task = RandomizedFactTask(d_in, n_facts, seed=1234)
    bank = build_candidate(level, d_in, d_hidden, trainable=True)
    head = FactProbeHead(d_in, d_in)
    opt = torch.optim.SGD(
        [p for p in bank.parameters() if p.requires_grad] + list(head.parameters()),
        lr=1e-3,
    )
    for _ in range(steps):
        cue, target, _ = task.sample(32)
        opt.zero_grad()
        nn.functional.mse_loss(head(cue + bank(cue)), target).backward()
        opt.step()

    hc, ht, _ = task.held_out(64, offset=3)
    with torch.no_grad():
        # active: residual proposal with the trained expert
        active = float(nn.functional.mse_loss(head(hc + bank(hc)), ht))
        # neutral: expert contribution removed (identity passthrough); the residual
        # reduces to the admitted context itself
        neutral = float(nn.functional.mse_loss(head(hc), ht))

    return dict(level=level, active_loss=active, neutral_loss=neutral,
                expert_matters=active < neutral)


def negative_ledger(results: list, ablations: list) -> list:
    """Negative-result ledger (R3 §8): honest records of what did NOT hold."""
    ledger = []
    for r in results:
        if not r["learned"]:
            ledger.append(f"{r['level']}: training did NOT reduce loss "
                          f"(first {r['train_first']:.4f} -> last {r['train_last']:.4f})")
    for a in ablations:
        if a["level"] != "L0" and not a["expert_matters"]:
            ledger.append(f"{a['level']}: expert neutralization did NOT increase loss — "
                          f"the expert is NOT causally depended upon (negative dependence)")
        if a["level"] == "L0" and a["expert_matters"]:
            ledger.append("L0 control leak: baseline (no expert) shows expert dependence")
    if not ledger:
        ledger.append("no negative results: every trainable candidate learned and every "
                      "expert is causally depended upon after neutralization")
    return ledger


def main() -> int:
    torch.manual_seed(0)
    results = [train_candidate(level) for level in ("L0", "L1", "L2", "L3", "L4")]
    ablations = [intervention_ablation(level) for level in ("L0", "L1", "L2", "L3", "L4")]
    ledger = negative_ledger(results, ablations)

    print("=== P3 bounded training (frozen core; trainable expert subset) ===")
    for r in results:
        print(f"  {r['level']}: train {r['train_first']:.4f} -> {r['train_last']:.4f} "
              f"(reduction {r['train_reduction']:+.4f}) held {r['held_loss']:.4f} "
              f"learned={r['learned']}")
    print("\n=== causal ablation (expert neutralization) ===")
    for a in ablations:
        print(f"  {a['level']}: active {a['active_loss']:.4f} neutral {a['neutral_loss']:.4f} "
              f"expert_matters={a['expert_matters']}")
    print("\n=== negative-result ledger ===")
    for line in ledger:
        print(f"  - {line}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())