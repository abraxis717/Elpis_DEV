"""The SI controller: a recurrent state token over a typed set of publications, upstream-style blocks, one
operation head and one destination-specific attention query per component.

Interface (R19 section 5): ``(state, publications, validity) -> next_state, operation_logits, hidden``; a
destination representation is read only for the component an operation selects. Termination is part of the
operation decision (ACT and MISS end a transaction).
"""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from .blocks import RMSNorm, Stack
from .config import R19Config


class DestinationRead(nn.Module):
    """One query per destination over shared grouped keys and values of the controller's final tokens."""

    def __init__(self, cfg: R19Config, destinations: tuple):
        super().__init__()
        w = cfg.width
        self.heads, self.kv_heads, self.dim = cfg.heads, cfg.kv_heads, w // cfg.heads
        self.query = nn.ModuleDict({d: nn.Linear(w, cfg.heads * self.dim, bias=False) for d in destinations})
        self.key = nn.Linear(w, cfg.kv_heads * self.dim, bias=False)
        self.value = nn.Linear(w, cfg.kv_heads * self.dim, bias=False)
        self.out = nn.Linear(cfg.heads * self.dim, w, bias=False)
        self.norm = RMSNorm(w)

    def forward(self, name: str, h: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        n, K, _ = h.shape
        q = self.query[name](h[:, 0]).view(n, self.heads, 1, self.dim)
        k = self.key(h).view(n, K, self.kv_heads, self.dim).transpose(1, 2)
        v = self.value(h).view(n, K, self.kv_heads, self.dim).transpose(1, 2)
        repeat = self.heads // self.kv_heads
        k, v = k.repeat_interleave(repeat, 1), v.repeat_interleave(repeat, 1)
        scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.dim)
        scores = scores.masked_fill(~valid[:, None, None, :], float('-inf'))
        read = torch.matmul(torch.softmax(scores, -1), v).reshape(n, -1)
        return self.norm(h[:, 0] + self.out(read))


class Controller(nn.Module):
    def __init__(self, cfg: R19Config, slots: int, ops: tuple, destinations: tuple):
        super().__init__()
        w = cfg.width
        self.cfg, self.slots, self.ops = cfg, slots, ops
        self.state0 = nn.Parameter(torch.zeros(w))
        self.roles = nn.Parameter(torch.randn(slots + 1 + int(cfg.latch), w) * 0.1)
        self.stack = Stack(cfg)
        self.op_head = nn.Linear(w, len(ops))
        self.read = DestinationRead(cfg, destinations)
        self.cell = nn.GRUCell(w, w) if cfg.update == 'gru' else None
        if self.cell is not None:
            with torch.no_grad():                    # the update gate starts near 'retain'
                for bias in (self.cell.bias_ih, self.cell.bias_hh):
                    bias[w:2 * w].fill_(1.0)

    def initial(self, n: int) -> torch.Tensor:
        return self.state0.expand(n, -1)

    def forward(self, state: torch.Tensor, tokens: torch.Tensor, valid: torch.Tensor, latch: torch.Tensor | None = None,
                latched: torch.Tensor | None = None) -> tuple:
        """``latch`` is the retained objective (the state after a transaction's first event), valid once
        ``latched``; it is read, never rewritten."""
        ones = torch.ones(len(state), 1, dtype=torch.bool)
        parts, masks = [state[:, None], tokens], [ones, valid]
        if self.cfg.latch:
            parts.append(latch[:, None])
            masks.append(latched[:, None])
        x = torch.cat(parts, 1) + self.roles
        valid = torch.cat(masks, 1)
        h = self.stack(x, valid)
        out = h[:, 0]
        next_state = out if self.cell is None else self.cell(out.float(), state.float()).to(out.dtype)
        return next_state, self.op_head(out), h, valid

    def destination(self, name: str, h: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        return self.read(name, h, valid)


class GRUController(nn.Module):
    """The recurrent control for the attention controller: the same publications concatenated by slot with their
    validity, one GRU state, linear destination queries; parameters matched to the attention controller."""

    def __init__(self, cfg: R19Config, slots: int, ops: tuple, destinations: tuple):
        super().__init__()
        w = cfg.width
        self.cfg, self.slots, self.ops = cfg, slots, ops
        self.state0 = nn.Parameter(torch.zeros(w))
        self.inputs = nn.Linear((slots + int(cfg.latch)) * (w + 1), w)
        self.cell = nn.GRUCell(w, w)
        self.norm = RMSNorm(w)
        self.op_head = nn.Linear(w, len(ops))
        self.query = nn.ModuleDict({d: nn.Linear(w, w) for d in destinations})

    def initial(self, n: int) -> torch.Tensor:
        return self.state0.expand(n, -1)

    def forward(self, state, tokens, valid, latch=None, latched=None) -> tuple:
        if self.cfg.latch:
            tokens = torch.cat((tokens, latch[:, None]), 1)
            valid = torch.cat((valid, latched[:, None]), 1)
        mask = valid[..., None].to(tokens.dtype)
        x = torch.cat((tokens * mask, mask), -1).flatten(1)
        out = self.norm(self.cell(F.gelu(self.inputs(x)).float(), state.float()))
        return out, self.op_head(out), out[:, None], torch.ones(len(state), 1, dtype=torch.bool)

    def destination(self, name: str, h: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        return self.norm(h[:, 0] + self.query[name](h[:, 0]))
