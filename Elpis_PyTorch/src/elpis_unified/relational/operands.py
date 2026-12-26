"""Operands (short byte identities) and the frozen lookups built from them.

A lookup encodes ``namespace + operand + padding`` with the frozen HARP page encoder (the value field
masked, as for resident keys) and lifts that key through the pseudo-inverse of the frozen query
projection, so the unchanged read ranks candidates by their similarity to it. Nothing here learns.
"""
from __future__ import annotations

import collections

import torch

from . import faculties as ops
from .extension import KEY_FIELD, VALUE_FIELD

KEY_WIDTH = KEY_FIELD[1] - KEY_FIELD[0]
CACHE_LIMIT = 4096          # operand queries cached per tower
VALUE_WIDTH = VALUE_FIELD[1] - VALUE_FIELD[0]


class OperandEncoder:
    """Queries of operands for one tower, cached by operand bytes (the encoder is frozen)."""

    def __init__(self, tower, namespace: bytes, limit: int = CACHE_LIMIT):
        self.tower = tower
        self.namespace = torch.tensor(list(namespace), dtype=torch.uint8)
        weight = tower.harp.query_proj.weight.detach().double()
        self.lift = torch.linalg.pinv(weight).float()                   # 128 x 32
        self.generation = tower.authority.generation
        self.limit = limit
        self.cache: collections.OrderedDict = collections.OrderedDict()   # least recently used first

    def pages(self, operands: torch.Tensor) -> torch.Tensor:
        """Query pages of ``operands`` ``[N, KEY_WIDTH]`` uint8 (zero padded)."""
        n = len(operands)
        return torch.cat((self.namespace.expand(n, -1), operands, torch.zeros(n, VALUE_WIDTH, dtype=torch.uint8)), 1)

    @torch.no_grad()
    def queries(self, operands: torch.Tensor) -> torch.Tensor:
        """Lifted queries ``[N, 128]`` of ``operands`` ``[N, L <= KEY_WIDTH]``; each distinct one once."""
        if self.tower.authority.generation != self.generation:
            raise RuntimeError('operand cache belongs to other weights')
        if operands.shape[1] < KEY_WIDTH:
            operands = torch.cat((operands, torch.zeros(len(operands), KEY_WIDTH - operands.shape[1],
                                                        dtype=torch.uint8)), 1)
        unique, inverse = torch.unique(operands, dim=0, return_inverse=True)
        names = [row.numpy().tobytes() for row in unique]
        found = {name: self.cache[name] for name in names if name in self.cache}
        missing = [i for i, name in enumerate(names) if name not in found]
        if missing:
            keys = ops.page_keys(self.tower, self.pages(unique[missing]))
            lifted = keys @ self.lift.T
            for i, u in zip(missing, lifted):
                found[names[i]] = u.clone()
        for name in names:
            self.cache[name] = found[name]
            self.cache.move_to_end(name)
        while len(self.cache) > self.limit:
            self.cache.popitem(last=False)
        return torch.stack([found[name] for name in names])[inverse]


def shared_encoder(tower, namespace: bytes) -> 'OperandEncoder':
    """One encoder (and bounded cache) per tower and weight generation, shared by its drones."""
    encoder = tower.__dict__.get('_operand_encoder')
    if encoder is None or encoder.generation != tower.authority.generation \
            or bytes(encoder.namespace.tolist()) != namespace:
        encoder = tower.__dict__['_operand_encoder'] = OperandEncoder(tower, namespace)
    return encoder


def window_spans(x: torch.Tensor, spans: list) -> tuple:
    """Window operands of ``x [B, T]``: ``(bytes [B, T, S, KEY_WIDTH] uint8, valid [B, T, S] bool)``.

    Span ``(offset, length)`` at position ``t`` is ``x[t - offset - length + 1 : t - offset + 1]``."""
    B, T = x.shape
    out = torch.zeros(B, T, len(spans), KEY_WIDTH, dtype=torch.uint8)
    valid = torch.zeros(B, T, len(spans), dtype=torch.bool)
    bytes_ = x.to(torch.uint8)
    for s, (offset, length) in enumerate(spans):
        first = offset + length - 1
        if first >= T:
            continue
        valid[:, first:, s] = True
        for k in range(length):                      # byte k of the span
            out[:, first:, s, k] = bytes_[:, k:T - first + k]
    return out, valid


def value_operand(pages: torch.Tensor, index: torch.Tensor) -> tuple:
    """The value field of the selected pages, up to its first zero byte.

    ``pages [B, P, 32]``, ``index [B, T]`` (-1 none) -> ``(bytes [B, T, KEY_WIDTH], valid [B, T])``."""
    B, T = index.shape
    safe = index.clamp_min(0)
    field = torch.gather(pages[:, :, VALUE_FIELD[0]:VALUE_FIELD[1]], 1,
                         safe[..., None].expand(B, T, VALUE_WIDTH))
    keep = (field != 0).long().cumprod(-1).to(torch.uint8)
    field = field * keep
    out = torch.zeros(B, T, KEY_WIDTH, dtype=torch.uint8)
    out[..., :VALUE_WIDTH] = field
    return out, (index >= 0) & (field[..., 0] != 0)


def operand_codes(tower, operands: torch.Tensor) -> torch.Tensor:
    """The mean frozen byte code of each operand's nonzero bytes ``[..., 128]`` (zero if empty)."""
    table = ops.byte_codes(tower)
    present = (operands != 0).to(table.dtype)
    codes = table[operands.long()] * present[..., None]
    return codes.sum(-2) / present.sum(-1, keepdim=True).clamp_min(1.0)


def operand_embedding(tower, operands: torch.Tensor) -> torch.Tensor:
    """The frozen core embedding of single-byte operands ``[..., 128]`` (zero for longer or empty ones)."""
    single = (operands[..., 0] != 0) & (operands[..., 1] == 0)
    return tower.core.backbone.embed.weight[operands[..., 0].long()] * single[..., None].to(tower.dtype)
