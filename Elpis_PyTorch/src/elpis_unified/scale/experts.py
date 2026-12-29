"""Sparse experts behind a local top-k router.

Only selected experts execute, so an unselected expert's parameters keep ``grad is None`` and AdamW leaves their values,
moments and step counts untouched. The router learns through a straight-through weight: the forward value is the
selected experts' renormalized probability (exactly 1 for top-1), the backward path their full softmax probability.
``mode='packed'`` groups rows by expert and multiplies the groups together; ``'reference'`` runs the selected experts
one after another. Both compute the same function."""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from ..dispatch.blocks import RMSNorm

INIT = 0.02


class Expert(nn.Module):
    """A SwiGLU transformation ``down(silu(gate(x)) * up(x))``."""

    def __init__(self, width: int, hidden: int):
        super().__init__()
        self.gate = nn.Linear(width, hidden, bias=False)
        self.up = nn.Linear(width, hidden, bias=False)
        self.down = nn.Linear(hidden, width, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


def initialize(module: nn.Module, depth: int) -> None:
    """Upstream initialization: normal(0.02); residual outputs scaled by the depth. No work on meta tensors."""
    for name, p in module.named_parameters():
        if p.is_meta or p.dim() < 2:
            continue
        std = INIT / math.sqrt(2 * depth) if name.endswith('down.weight') else INIT
        with torch.no_grad():
            p.normal_(0.0, std)


def capacity_top_k(scores: torch.Tensor, k: int, capacity: float) -> torch.Tensor:
    """Top-k with at most ``ceil(capacity * rows * k / experts)`` rows per expert; overflow takes the next best
    expert with room (rows in order, so deterministic)."""
    n, E = scores.shape
    limit = max(1, math.ceil(capacity * n * k / E))
    order = scores.argsort(-1, descending=True).tolist()
    load = [0] * E
    out = []
    for ranked in order:
        chosen = [e for e in ranked if load[e] < limit][:k]
        chosen += [e for e in ranked if e not in chosen][:k - len(chosen)]
        for e in chosen:
            load[e] += 1
        out.append(chosen)
    return torch.tensor(out, device=scores.device)


class ExpertLayer(nn.Module):
    """``x + sum_j w_j expert_{i_j}(norm(x))`` over the router's top-k experts of each row."""

    def __init__(self, width: int, count: int, hidden: int, active: int = 1, temperature: float = 1.0,
                 capacity: float = 0.0):
        super().__init__()
        if not 1 <= active <= count:
            raise ValueError('active experts must be between 1 and the expert count')
        self.active, self.temperature, self.capacity = active, temperature, capacity
        self.norm = RMSNorm(width)
        self.router = nn.Linear(width, count, bias=False)
        self.experts = nn.ModuleList([Expert(width, hidden) for _ in range(count)])
        self.mode = 'reference'
        self.collect: list | None = None           # training: (probabilities, chosen experts) of every call
        self.usage: torch.Tensor | None = None     # rows served per expert since the last reset

    def route(self, x: torch.Tensor) -> tuple:
        scores = self.router(x).float() / self.temperature
        probs = torch.softmax(scores, -1)
        if self.capacity:
            index = capacity_top_k(scores.detach(), self.active, self.capacity)
        elif self.active == 1:
            index = scores.argmax(-1, keepdim=True)
        else:
            index = scores.topk(self.active, -1).indices
        picked = probs.gather(1, index)
        weight = picked / picked.sum(-1, keepdim=True).clamp_min(1e-12) + (picked - picked.detach())
        return index, weight.to(x.dtype), probs

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        index, weight, probs = self.route(h)
        if self.collect is not None:
            self.collect.append((probs, index.detach()))
        if self.usage is not None:
            self.usage += torch.bincount(index.reshape(-1).detach(), minlength=len(self.experts)).to(self.usage.device)
        out = self._packed(h, index, weight) if self.mode == 'packed' else self._reference(h, index, weight)
        return x + out

    def _reference(self, h, index, weight) -> torch.Tensor:
        if index.numel() == 1:                                       # one row, top-1: a single expert, no gather
            return self.experts[int(index)](h) * weight
        out = torch.zeros_like(h)
        for e in torch.unique(index).tolist():
            rows, slot = (index == e).nonzero(as_tuple=True)
            out = out.index_add(0, rows, self.experts[e](h[rows]) * weight[rows, slot, None])
        return out

    def _packed(self, h, index, weight) -> torch.Tensor:
        n, k = index.shape
        if n * k == 1:
            return self.experts[int(index)](h) * weight
        flat = index.reshape(-1)
        order = torch.argsort(flat, stable=True)
        rows = torch.arange(n, device=h.device).repeat_interleave(k)[order]
        chosen, counts = torch.unique_consecutive(flat[order], return_counts=True)
        chosen = chosen.tolist()
        picked = weight.reshape(-1)[order, None]
        if len(chosen) == 1:
            y = self.experts[chosen[0]](h[rows])
        else:
            most = int(counts.max())
            group = torch.arange(len(chosen), device=h.device).repeat_interleave(counts)
            start = (torch.cumsum(counts, 0) - counts).repeat_interleave(counts)
            position = torch.arange(n * k, device=h.device) - start
            x = h.new_zeros(len(chosen), most, h.shape[-1])
            x[group, position] = h[rows]
            gate = torch.stack([self.experts[e].gate.weight for e in chosen]).transpose(1, 2)
            up = torch.stack([self.experts[e].up.weight for e in chosen]).transpose(1, 2)
            down = torch.stack([self.experts[e].down.weight for e in chosen]).transpose(1, 2)
            y = torch.bmm(F.silu(torch.bmm(x, gate.to(x.dtype))) * torch.bmm(x, up.to(x.dtype)),
                          down.to(x.dtype))[group, position]
        return torch.zeros_like(h).index_add(0, rows, y * picked)

    def dense(self, x: torch.Tensor) -> torch.Tensor:
        """The dense comparator: every expert, weighted by the full softmax (equals the layer with every expert
        active)."""
        h = self.norm(x)
        probs = torch.softmax(self.router(h).float() / self.temperature, -1).to(x.dtype)
        return x + sum(probs[:, e, None] * expert(h) for e, expert in enumerate(self.experts))


def layers_of(module: nn.Module) -> list:
    return [m for m in module.modules() if isinstance(m, ExpertLayer)]


def balance_loss(module: nn.Module) -> torch.Tensor | None:
    """The Switch Transformer auxiliary loss, summed over the layers that ran: the number of experts times the sum over
    experts of (share of the dispatched rows) x (mean router probability), minus 1. Its gradient lowers the scores of
    overloaded experts even while the probabilities are still uniform, where a divergence of the mean probabilities from
    uniform has none."""
    total = None
    for layer in layers_of(module):
        if not layer.collect:
            continue
        probs = torch.cat([p for p, _ in layer.collect])
        chosen = torch.cat([i.reshape(-1) for _, i in layer.collect])
        load = torch.bincount(chosen, minlength=probs.shape[1]).to(probs.dtype) / chosen.numel()
        value = probs.shape[1] * (load * probs.mean(0)).sum() - 1.0
        total = value if total is None else total + value
        layer.collect = []
    return total


def usage_report(module: nn.Module) -> dict:
    """Per layer: rows per expert, normalized entropy of the load, unused experts, the most loaded share."""
    out = {}
    for name, layer in module.named_modules():
        if isinstance(layer, ExpertLayer) and layer.usage is not None:
            u = layer.usage.float()
            total = float(u.sum())
            p = u / max(total, 1.0)
            entropy = float(-(p[p > 0] * p[p > 0].log()).sum()) / max(math.log(len(u)), 1e-9) if len(u) > 1 else 0.0
            out[name] = {'rows': int(total), 'experts': len(u), 'unused': int((u == 0).sum()),
                         'load_entropy': round(entropy, 4), 'max_share': round(float(p.max()) if total else 0.0, 4)}
    return out


def track(module: nn.Module, on: bool = True) -> None:
    for layer in layers_of(module):
        layer.usage = torch.zeros(len(layer.experts), dtype=torch.long) if on else None


def set_mode(module: nn.Module, mode: str) -> None:
    if mode not in ('reference', 'packed'):
        raise ValueError(mode)
    for layer in layers_of(module):
        layer.mode = mode
