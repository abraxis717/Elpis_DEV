"""Recurrent latent operators for the Hermes program (DEV-H04).

All operators implement, or are compared against, the proposed interface

    step_latent(x, context_view, scratch_state, depth) -> (x_next, scratch_next, diagnostics)

and are differentiable. RESEARCH_ONLY: nothing here is runtime authority.
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn


class SlotWalk(nn.Module):
    """One recurrent step = one reusable hop of a functional graph.

    The latent state ``a`` is a distribution over nodes. ``context_view`` (the node/successor
    tables) is read-only: the step reads it and never writes it. The step is the same
    transformation at every depth, so a learned hop map is reusable by construction; what
    training must establish is that SGD actually finds it.
    """

    def __init__(self, v: int, d: int = 24, tau: float = 0.25):
        super().__init__()
        self.v, self.d, self.tau = v, d, tau
        self.node = nn.Parameter(torch.randn(v, d) / math.sqrt(d))     # keys
        self.succ = nn.Parameter(torch.randn(v, d) / math.sqrt(d))     # successor keys
        self.readout = nn.Parameter(torch.zeros(v, 6))                 # payload logits
        nn.init.normal_(self.readout, std=0.5)

    def encode(self, start: int, device) -> torch.Tensor:
        a = torch.zeros(self.v, device=device)
        a[start] = 1.0
        return a

    def encode_batch(self, starts: torch.Tensor) -> torch.Tensor:
        a = torch.zeros(starts.numel(), self.v, device=starts.device)
        a[torch.arange(starts.numel(), device=starts.device), starts] = 1.0
        return a

    def step_latent(self, x, context_view=None, scratch_state=None, depth=0):
        """x: [..., V] latent; returns (x_next, scratch, diagnostics)."""
        n, s = self.node, self.succ
        read = x @ s                                   # successor key of the attended node
        score = read @ n.t()
        x_next = torch.softmax(score / self.tau, dim=-1)
        diag = {"entropy": float(-(x_next * x_next.clamp_min(1e-9).log()).sum(-1).mean()),
                "delta": float((x_next - x).abs().sum(-1).mean()),
                "depth": depth}
        return x_next, scratch_state, diag

    def logits(self, a):
        return a @ self.readout


class SharedMLP(nn.Module):
    """Weight-tied recurrent feedback on a flat hidden state (the AX33-style control)."""

    def __init__(self, v: int, d: int = 96):
        super().__init__()
        self.v, self.d = v, d
        self.inp = nn.Linear(v, d)
        self.step = nn.Linear(d, d)
        self.readout = nn.Linear(d, 6)

    def encode(self, start: int, device) -> torch.Tensor:
        a = torch.zeros(self.v, device=device)
        a[start] = 1.0
        return self.inp(a)

    def encode_batch(self, starts: torch.Tensor) -> torch.Tensor:
        a = torch.zeros(starts.numel(), self.v, device=starts.device)
        a[torch.arange(starts.numel(), device=starts.device), starts] = 1.0
        return self.inp(a)

    def step_latent(self, x, context_view=None, scratch_state=None, depth=0):
        x_next = x + self.step(x)                      # residual feedback
        diag = {"norm": float(x.norm(dim=-1).mean()), "depth": depth}
        return x_next, scratch_state, diag

    def logits(self, a):
        return self.readout(a)


class Feedforward(nn.Module):
    """Compute-matched feedforward control: depth-many UNshared transformations, no reuse."""

    def __init__(self, v: int, d: int = 96, lmax: int = 5):
        super().__init__()
        self.v, self.d, self.lmax = v, d, lmax
        self.inp = nn.Linear(v, d)
        self.layers = nn.ModuleList([nn.Linear(d, d) for _ in range(lmax)])
        self.readout = nn.Linear(d, 6)

    def encode(self, start: int, device) -> torch.Tensor:
        a = torch.zeros(self.v, device=device)
        a[start] = 1.0
        return self.inp(a)

    def encode_batch(self, starts: torch.Tensor) -> torch.Tensor:
        a = torch.zeros(starts.numel(), self.v, device=starts.device)
        a[torch.arange(starts.numel(), device=starts.device), starts] = 1.0
        return self.inp(a)

    def step_latent(self, x, context_view=None, scratch_state=None, depth=0):
        layer = self.layers[min(depth, self.lmax - 1)]
        x_next = x + layer(x)                          # a DIFFERENT map per depth
        diag = {"norm": float(x.norm(dim=-1).mean()), "depth": depth}
        return x_next, scratch_state, diag

    def logits(self, a):
        return self.readout(a)


class HiddenStep(nn.Module):
    """Weight-tied latent step over hidden states [..., d]: one reusable transformation.

    This is the operator the H07 adapter inserts into the decoder. It is depth-independent
    (the same map at every iteration) and differentiable.
    """

    def __init__(self, d: int, hidden: int | None = None):
        super().__init__()
        self.d = d
        self.mlp = nn.Linear(d, hidden or d)

    def step_latent(self, x, context_view=None, scratch_state=None, depth=0):
        x_next = x + self.mlp(x)
        diag = {"delta": float((x_next - x).abs().mean()), "depth": depth}
        return x_next, scratch_state, diag


def consistency_penalty(deltas: torch.Tensor) -> torch.Tensor:
    """State-update consistency: successive update directions must not drift.

    Penalises the cosine drift between consecutive per-step updates, i.e. asks the operator
    to apply one reusable transformation rather than a depth-indexed schedule.
    """
    if deltas.shape[1] < 2:
        return deltas.new_tensor(0.0)
    d = torch.nn.functional.normalize(deltas, dim=-1)
    return (1.0 - (d[:, 1:] * d[:, :-1]).sum(-1)).mean()
