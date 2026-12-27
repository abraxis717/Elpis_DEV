"""SI's shared transformation blocks. Weights are shared across recurrence; nothing is duplicated by depth."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .attention import FacultyAttention, SwiGLU, rms
from .config import SIConfig


class RMSNorm(nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))

    def forward(self, x):
        return (rms(x) * self.weight).to(x.dtype)


class AttentionBlock(nn.Module):
    """Pre-norm, sandwich-normalized faculty attention and SwiGLU, returned as two residual deltas."""

    def __init__(self, cfg: SIConfig, types: int):
        super().__init__()
        w = cfg.width
        self.n1, self.p1, self.n2, self.p2 = RMSNorm(w), RMSNorm(w), RMSNorm(w), RMSNorm(w)
        self.attend = FacultyAttention(w, cfg.heads, cfg.kv_heads, types, cfg.kv == 'component')
        self.ff = SwiGLU(w, cfg.hidden)
        with torch.no_grad():                        # small residual branches at initialization, as upstream
            self.attend.o.weight.mul_(0.5)
            self.ff.down.weight.mul_(0.5)

    def mix(self, x, valid, types, trace=None):
        return self.p1(self.attend(self.n1(x), valid, types, trace))

    def feed(self, x):
        return self.p2(self.ff(self.n2(x)))


class DenseBlock(nn.Module):
    """The matched dense control: the concatenated (masked) token set updates the SI token only."""

    def __init__(self, cfg: SIConfig, tokens: int, hidden: int):
        super().__init__()
        w = cfg.width
        self.n1, self.p1 = RMSNorm(w), RMSNorm(w)
        self.up = nn.Linear(tokens * w, hidden, bias=False)
        self.down = nn.Linear(hidden, w, bias=False)
        self.n2, self.p2 = RMSNorm(w), RMSNorm(w)
        self.ff = SwiGLU(w, cfg.hidden)

    def mix(self, x, valid, types, trace=None):
        flat = (self.n1(x) * valid[..., None]).flatten(1)
        delta = torch.zeros_like(x)
        delta[:, 0] = self.p1(self.down(F.silu(self.up(flat))))
        return delta

    def feed(self, x):
        delta = torch.zeros_like(x)
        delta[:, 0] = self.p2(self.ff(self.n2(x[:, 0])))
        return delta


class CellBlock(nn.Module):
    """The simplified recurrent controller: a gated cell over the mean of the valid publications (no attention)."""

    def __init__(self, cfg: SIConfig):
        super().__init__()
        self.n1 = RMSNorm(cfg.width)
        self.cell = nn.GRUCell(cfg.width, cfg.width)

    def mix(self, x, valid, types, trace=None):
        pooled = (x * valid[..., None])[:, 1:].sum(1) / valid[:, 1:].float().sum(-1, keepdim=True).clamp_min(1)
        delta = torch.zeros_like(x)
        delta[:, 0] = self.cell(self.n1(pooled), x[:, 0]) - x[:, 0]
        return delta

    def feed(self, x):
        return torch.zeros_like(x)
