"""The three attention axes of SI: across faculty publications (grouped-query, masked), across completed
transformations (Block Attention Residuals, adapted from Superintelligence-1 ``model.py`` at 078be52, Apache-2.0),
and across retained accepted states (history tokens in the same masked attention)."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def rms(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    x = x.float()
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


def masked_softmax(scores: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Softmax over the valid entries of the last dimension; a row with none gets zero weights (no evidence is
    ever fabricated from an invalid publication)."""
    any_valid = valid.any(-1, keepdim=True)
    safe = torch.where(valid, scores, torch.full_like(scores, float('-inf')))
    safe = torch.where(any_valid, safe, torch.zeros_like(safe))
    return torch.softmax(safe, -1) * valid


class TypedKV(nn.Module):
    """Keys and values either shared across token types or projected per type (component-specific)."""

    def __init__(self, width: int, out: int, types: int, per_type: bool):
        super().__init__()
        self.per_type = per_type
        if per_type:
            self.k = nn.Parameter(torch.randn(types, width, out) / width ** 0.5)
            self.v = nn.Parameter(torch.randn(types, width, out) / width ** 0.5)
        else:
            self.k = nn.Linear(width, out, bias=False)
            self.v = nn.Linear(width, out, bias=False)

    def forward(self, x: torch.Tensor, types: torch.Tensor) -> tuple:
        if not self.per_type:
            return self.k(x), self.v(x)
        return (torch.einsum('mkw,kwo->mko', x, self.k[types]), torch.einsum('mkw,kwo->mko', x, self.v[types]))


class FacultyAttention(nn.Module):
    """Joint attention over the token set: every token may address every valid publication. ``heads`` query heads
    over ``kv_heads`` key/value groups, QK normalization and a per-head sigmoid gate (as upstream)."""

    def __init__(self, width: int, heads: int, kv_heads: int, types: int, per_type: bool):
        super().__init__()
        self.heads, self.kv_heads, self.d = heads, kv_heads, width // heads
        self.q = nn.Linear(width, heads * self.d, bias=False)
        self.kvp = TypedKV(width, kv_heads * self.d, types, per_type)
        self.gate = nn.Linear(width, heads, bias=False)
        self.o = nn.Linear(width, width, bias=False)

    def forward(self, x: torch.Tensor, valid: torch.Tensor, types: torch.Tensor, trace: list | None = None):
        m, K, _ = x.shape
        q = rms(self.q(x).reshape(m, K, self.heads, self.d))
        k, v = self.kvp(x, types)
        k = rms(k.reshape(m, K, self.kv_heads, self.d))
        v = v.reshape(m, K, self.kv_heads, self.d)
        group = self.heads // self.kv_heads
        k, v = k.repeat_interleave(group, 2), v.repeat_interleave(group, 2)
        scores = torch.einsum('mqhd,mkhd->mhqk', q, k) / self.d ** 0.5
        weights = masked_softmax(scores, valid[:, None, None, :].expand_as(scores))
        y = torch.einsum('mhqk,mkhd->mqhd', weights, v.float())
        y = y * torch.sigmoid(self.gate(x))[..., None]
        if trace is not None:
            trace.append({'faculty_weights': weights.detach(), 'valid': valid})
        return self.o(y.reshape(m, K, -1).to(x.dtype))


class DestinationRead(nn.Module):
    """One read of the token set per destination: a learned query (shared or destination-owned, optionally
    conditioned on the SI state) with grouped-query keys and values."""

    def __init__(self, width: int, heads: int, kv_heads: int, destinations: int, per_destination: bool, types: int,
                 per_type: bool):
        super().__init__()
        self.heads, self.kv_heads, self.d = heads, kv_heads, width // heads
        self.queries = nn.Parameter(torch.randn(destinations if per_destination else 1, heads * self.d) * 0.1)
        self.condition = nn.Linear(width, heads * self.d, bias=False)
        self.kvp = TypedKV(width, kv_heads * self.d, types, per_type)
        self.o = nn.Linear(width, width, bias=False)

    def forward(self, state: torch.Tensor, x: torch.Tensor, valid: torch.Tensor, types: torch.Tensor,
                destination: torch.Tensor, trace: list | None = None) -> torch.Tensor:
        """``[m, D, width]`` for the ``D`` destination indices given."""
        m, K, _ = x.shape
        index = destination if len(self.queries) > 1 else torch.zeros_like(destination)
        q = rms((self.queries[index][None] + self.condition(state)[:, None]).reshape(m, len(index), self.heads, self.d))
        k, v = self.kvp(x, types)
        k = rms(k.reshape(m, K, self.kv_heads, self.d))
        v = v.reshape(m, K, self.kv_heads, self.d)
        group = self.heads // self.kv_heads
        k, v = k.repeat_interleave(group, 2), v.repeat_interleave(group, 2)
        scores = torch.einsum('mqhd,mkhd->mhqk', q, k) / self.d ** 0.5
        weights = masked_softmax(scores, valid[:, None, None, :].expand_as(scores))
        y = torch.einsum('mhqk,mkhd->mqhd', weights, v.float())
        if trace is not None:
            trace.append({'destination_weights': weights.detach(), 'destinations': index, 'valid': valid})
        return self.o(y.reshape(m, len(index), -1).to(x.dtype))


class BlockAttnRes(nn.Module):
    """Attention over completed transformations: ``V = stack(completed + partial)``, ``K = RMSNorm(V)``,
    ``softmax_m(q . K_m)``, output ``sum_m a_m V_m`` over the raw values (upstream). ``conditioned`` adds a linear
    function of the partial sum to the learned query."""

    def __init__(self, width: int, conditioned: bool):
        super().__init__()
        self.gain = nn.Parameter(torch.ones(width))
        self.query = nn.Parameter(torch.zeros(width))
        self.condition = nn.Linear(width, width, bias=False) if conditioned else None
        if conditioned:
            nn.init.zeros_(self.condition.weight)

    def forward(self, blocks: list, partial: torch.Tensor, trace: list | None = None) -> torch.Tensor:
        sources = blocks + [partial]
        V = torch.stack(sources)                                  # [M, m, K, w]
        K = rms(V) * self.gain
        q = self.query.float()
        if self.condition is not None:
            q = q + self.condition(partial)[None]
            logits = (K * q).sum(-1)
        else:
            logits = torch.einsum('d,mbkd->mbk', q, K)
        alpha = logits.softmax(0)
        if trace is not None:
            trace.append({'depth_weights': alpha.detach()})
        return torch.einsum('mbk,mbkd->bkd', alpha, V.float()).to(partial.dtype)


class SwiGLU(nn.Module):
    def __init__(self, width: int, hidden: int):
        super().__init__()
        self.gate = nn.Linear(width, hidden, bias=False)
        self.up = nn.Linear(width, hidden, bias=False)
        self.down = nn.Linear(hidden, width, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))
