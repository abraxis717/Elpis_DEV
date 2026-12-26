"""P3 selective learning substrate — recurrent expert bank + L0-L4 candidates.

Defines the candidate cognitive-proposal architectures for the bounded
cognitive-dependence learning experiments. The expert bank sits at the ERSA-APRA
interface: it receives the recurrent hidden state and produces constrained cognitive
proposals consumed by APRA.

Candidates (R3 §7 authoritative):
  L0  existing backbone : no expert bank (frozen core only) — control arm
  L1  shared dense recurrent SwiGLU (single gated expert)
  L2  four-expert top-1 recurrent MoE
  L3  eight-expert top-1 recurrent MoE
  L4  structured hybrid (SwiGLU + dense experts, top-2 routing)

Constraints honoured (R3 §3 / R2): no dynamic LoRA, no autonomous weight mutation
(candidates are constructed and frozen; the substrate selects the trainable subset
explicitly), no unbounded history, no repeated HARP encoding. A negative learning
result is valuable evidence and does not terminate the programme.
"""
from __future__ import annotations

import torch
from torch import nn

CANDIDATES = ("L0", "L1", "L2", "L3", "L4")


class DenseExpert(nn.Module):
    """Single dense expert: Linear -> ReLU -> Linear."""

    def __init__(self, d_in: int, d_hidden: int, d_out: int):
        super().__init__()
        self.fc1 = nn.Linear(d_in, d_hidden)
        self.fc2 = nn.Linear(d_hidden, d_out)

    def forward(self, h):
        return self.fc2(torch.relu(self.fc1(h)))


class SwigluExpert(nn.Module):
    """Gated SwiGLU expert: out(W_silu(h) * W_v(h))."""

    def __init__(self, d_in: int, d_hidden: int, d_out: int):
        super().__init__()
        self.w = nn.Linear(d_in, d_hidden)
        self.v = nn.Linear(d_in, d_hidden)
        self.out = nn.Linear(d_hidden, d_out)

    def forward(self, h):
        return self.out(torch.nn.functional.silu(self.w(h)) * self.v(h))


class MoeRouter(nn.Module):
    """Learned top-k router over N experts. Returns expert indices + gate weights."""

    def __init__(self, d_in: int, n_experts: int, top_k: int = 1):
        super().__init__()
        self.gate = nn.Linear(d_in, n_experts)
        self.top_k = min(top_k, n_experts)

    def forward(self, h):
        logits = self.gate(h)
        k = self.top_k
        _, idx = torch.topk(logits, k, dim=-1)
        weights = torch.softmax(logits, dim=-1)
        gate = weights.gather(-1, idx)
        return idx, gate


class ExpertBank(nn.Module):
    """Recurrent expert bank at the ERSA-APRA interface.

    forward(h) -> constrained cognitive proposal. L0 is the identity (baseline);
    higher levels route through the expert mix. Output dim matches input dim so the
    proposal can be committed back into the recurrent state (bounded, no growth).
    """

    def __init__(self, level: str, d_in: int, d_hidden: int, n_experts: int = 4):
        super().__init__()
        if level not in CANDIDATES:
            raise ValueError(f"unknown candidate level {level!r}")
        self.level = level
        self.n_experts = n_experts
        self.d_in = d_in
        self.router = None
        self.experts = nn.ModuleList()
        if level == "L1":
            # L1: shared dense recurrent SwiGLU (single gated expert)
            self.experts = nn.ModuleList([SwigluExpert(d_in, d_hidden, d_in)])
        elif level == "L2":
            # L2: four-expert top-1 recurrent MoE
            self.experts = nn.ModuleList([DenseExpert(d_in, d_hidden, d_in)
                                          for _ in range(4)])
            self.router = MoeRouter(d_in, 4, top_k=1)
        elif level == "L3":
            # L3: eight-expert top-1 recurrent MoE
            self.experts = nn.ModuleList([DenseExpert(d_in, d_hidden, d_in)
                                          for _ in range(8)])
            self.router = MoeRouter(d_in, 8, top_k=1)
        elif level == "L4":
            # L4: structured hybrid — SwiGLU expert + dense experts, top-2 routing
            self.experts = nn.ModuleList(
                [SwigluExpert(d_in, d_hidden, d_in)]
                + [DenseExpert(d_in, d_hidden, d_in) for _ in range(4)])
            self.router = MoeRouter(d_in, 5, top_k=2)
        # L0: no experts (existing backbone / control arm)

    @property
    def is_baseline(self) -> bool:
        return self.level == "L0" or len(self.experts) == 0

    def forward(self, h):
        if self.is_baseline:
            return h
        if self.router is None:                      # single dense / swiglu expert
            return self.experts[0](h)
        idx, gate = self.router(h)                   # top-k routing
        acc = torch.zeros_like(h)
        for j in range(idx.shape[-1]):
            sel = idx[..., j]                        # [B] expert index
            w = gate[..., j].unsqueeze(-1)           # [B,1]
            # apply the selected expert to the (batched) hidden state
            flat = h.reshape(-1, self.d_in)
            sel_flat = sel.reshape(-1)
            out_flat = torch.zeros_like(flat)
            for e in range(len(self.experts)):
                mask = (sel_flat == e)
                if bool(mask.any()):
                    out_flat[mask] = self.experts[e](flat[mask])
            acc = acc + w.reshape(-1, 1) * out_flat.reshape_as(h)
        return acc


def build_candidate(level: str, d_in: int = 64, d_hidden: int = 128,
                    n_experts: int = 4, *, trainable: bool = False) -> ExpertBank:
    """Construct a candidate expert bank. Frozen by default (no autonomous weight
    mutation); the learning substrate explicitly selects the trainable subset."""
    bank = ExpertBank(level, d_in, d_hidden, n_experts)
    if not trainable:
        bank.requires_grad_(False)
    return bank


def parameter_inventory(bank: ExpertBank) -> dict:
    """Frozen / trainable parameter inventory for the candidate."""
    total = sum(p.numel() for p in bank.parameters())
    trainable = sum(p.numel() for p in bank.parameters() if p.requires_grad)
    frozen = total - trainable
    by_module = {name: int(sum(p.numel() for p in mod.parameters()))
                 for name, mod in bank.named_modules() if list(mod.parameters())}
    return dict(level=bank.level, total=total, trainable=trainable, frozen=frozen,
                n_experts=len(bank.experts), has_router=bank.router is not None,
                by_module=by_module)


# --------------------------------------------------------------------------
# Cognitive-dependence neutrality hooks (causal interventions for P3 learning).
# Each hook NEUTRALIZES one cognitive dependence so its causal contribution can be
# measured against the L0 baseline. Neutralization is explicit + fail-closed.
# --------------------------------------------------------------------------
class NeutralityProfile:
    """Which cognitive dependencies are neutralized for an intervention arm.

    Fail-closed at the construction boundary: a non-bool dependency flag is rejected
    immediately, so neutralization can never silently coerce a malformed profile.
    """

    def __init__(self, *, apra=False, expert=False, geometry=False, temporal=False):
        for name, val in (("apra", apra), ("expert", expert),
                          ("geometry", geometry), ("temporal", temporal)):
            if not isinstance(val, bool):
                raise ValueError(
                    f"neutrality flag {name!r} must be bool, got {type(val).__name__}")
        self.apra = apra
        self.expert = expert
        self.geometry = geometry
        self.temporal = temporal

    def any(self) -> bool:
        return any((self.apra, self.expert, self.geometry, self.temporal))

    def neutralized_inputs(self):
        return [k for k, v in (("apra", self.apra), ("expert", self.expert),
                               ("geometry", self.geometry), ("temporal", self.temporal)) if v]


def apply_neutrality(bank: ExpertBank, profile: NeutralityProfile, h: torch.Tensor):
    """Apply causal-intervention neutralization to a cognitive proposal.

    expert neutralization zeroes the expert contribution (identity passthrough);
    the other dependencies are recorded for the experiment harness to neutralize at
    their own interfaces. Fail-closed: an unknown profile flag is rejected.
    """
    for flag in ("apra", "expert", "geometry", "temporal"):
        if not isinstance(getattr(profile, flag), bool):
            raise ValueError(f"neutrality flag {flag} must be bool")
    if profile.expert and not bank.is_baseline:
        return h                              # expert contribution removed (identity)
    return bank(h)