"""Sophontic geometric operators (successor) and protected state conditioning.

The operators are re-expressed from ``UCB/src/geometry/sophontic_ops.py``
(itself recovered from SOPHONTIC_P2C3E); ``qualification`` checks them
bit-for-bit against that predecessor. Nothing else is added to the geometry:
no geodesics, metrics, curvature or invented transforms.

``GeometricConditioner`` applies protected replacement to the ERSA state
``[B, 4, 32, 32]`` along the key axis, using a key whose reserved columns
(0, 1, 2) are zero, so protected storage is preserved exactly. With the
addressed column ``a = S k`` of each head:

    b     = (1 + max_gain * s) a + s code
    a_hat = b * min(1, max(|a|, bound) / |b|)
    S_hat = S + (a_hat - a) k^T
    S'    = S + P_k(S_hat - S)          s in [-1, 1]; s = 0 leaves S unchanged

The radial bound keeps repeated publications from accumulating: conditioning
alone never raises an addressed column above max(its current norm, bound).
"""
from __future__ import annotations

import hashlib
import math

import torch
from torch import nn
from torch.nn import functional as F

from .config import GeometryConfig, HEADS, KEY_DIM, RESERVED_COLUMNS, VALUE_DIM

LATENT = 768
N_KEYS = 4

# Truth-functional tree syntax (source-defined). op 0=AND 1=OR 2=XOR 3=IMPLIES.
TREES = {
    'A': 0, 'B': 1, 'AND': (0, 0, 1), 'OR': (1, 0, 1), 'XOR': (2, 0, 1), 'IMPLIES': (3, 0, 1),
    'NAND = XOR(IMPLIES(A,B),A)': (2, (3, 0, 1), 0),
    'NOR = XOR(IMPLIES(A,B),B)': (2, (3, 0, 1), 1),
    'XNOR = IMPLIES(XOR(A,B),AND(A,B))': (3, (2, 0, 1), (0, 0, 1)),
}


def normalize_direction(x: torch.Tensor) -> torch.Tensor:
    """RMS-normalized direction N(x)."""
    return F.normalize(x, dim=-1, eps=1e-12) * math.sqrt(LATENT)


def address_key(query: str, device="cpu") -> torch.Tensor:
    """Stable random code derived only from the exact query bytes."""
    raw = hashlib.sha256(b'ELPIS-ERSA-QUERY-KEY-v1\0' + query.encode('utf-8')).digest()
    generator = torch.Generator(device='cpu').manual_seed(int.from_bytes(raw[:8], 'little') & ((1 << 63) - 1))
    return F.normalize(torch.randn(N_KEYS, KEY_DIM, generator=generator, dtype=torch.float32), dim=-1).to(device)


def orthogonal_keys(keys, queries):
    """Deterministic two-key Gram-Schmidt. No truth, world, or gold input."""
    i, j = sorted(range(2), key=lambda i: queries[i].encode('utf-8'))
    a = keys[i]
    b = keys[j] - (keys[j] * a).sum(-1, keepdim=True) * a
    if not bool((b.norm(dim=-1) > 0.1).all()):
        raise ValueError('degenerate key pair')
    b = F.normalize(b, dim=-1)
    out = [None, None]
    out[i] = a
    out[j] = b
    if float((a * b).sum(-1).abs().max()) >= 2e-6:
        raise ValueError('orthogonality')
    return tuple(out)


def project(c: torch.Tensor, key: torch.Tensor, axis: int) -> torch.Tensor:
    """Rank-one orthogonal projection P_k of cell c along unit key, on tensor dim axis."""
    if c.ndim != 4 or c.shape[1:] != (N_KEYS, KEY_DIM, KEY_DIM) or key.shape != (N_KEYS, KEY_DIM):
        raise ValueError('project geometry')
    k = key.to(c)
    if axis == 2:
        return k[None, :, :, None] * (c * k[None, :, :, None]).sum(2, keepdim=True)
    if axis == 3:
        return k[None, :, None, :] * (c * k[None, :, None, :]).sum(3, keepdim=True)
    raise RuntimeError('invalid axis')


def derived_address(keys, queries, device="cpu") -> torch.Tensor:
    """Typed-carrier address: a unit key orthogonal to every existing key."""
    key = address_key('ELPIS-TYPED-DERIVED-V1\0' + '\0'.join(sorted(queries)), device)
    for k in keys:
        key = key - (key * k).sum(-1, keepdim=True) * k
    if not bool((key.norm(dim=-1) > 0.1).all()):
        raise ValueError('degenerate derived key')
    key = F.normalize(key, dim=-1)
    if max(float((key * k).sum(-1).abs().max()) for k in keys) >= 2e-6:
        raise ValueError('derived orthogonality')
    return key


def protected_replace(c: torch.Tensor, proposed: torch.Tensor, key: torch.Tensor, axis: int) -> torch.Tensor:
    """S' = S + P_k(S_hat - S). Components orthogonal to the key are preserved."""
    return c + project(proposed - c, key, axis)


def _bool_tree(tree, ab: torch.Tensor) -> torch.Tensor:
    if isinstance(tree, int):
        return ab[:, tree]
    op, left, right = tree
    a = _bool_tree(left, ab)
    b = _bool_tree(right, ab)
    return (a & b) if op == 0 else (a | b) if op == 1 else (a ^ b) if op == 2 else (~a | b)


def possible_mask(tree, masks: torch.Tensor) -> torch.Tensor:
    """Exact typed possible-world mask (1 = some allowed world False, +2 = some True)."""
    worlds = torch.tensor([[False, False], [False, True], [True, False], [True, True]], device=masks.device)
    allowed = ((masks[:, None, :] & (1 + worlds.long())[None, :, :]) != 0).all(-1)
    if not bool(allowed.any(1).all()):
        raise ValueError('empty possible world set')
    v = _bool_tree(tree, worlds)
    return (allowed & ~v[None, :]).any(1).long() + 2 * (allowed & v[None, :]).any(1).long()


def conditioning_key(query: str, reserved: int = RESERVED_COLUMNS) -> torch.Tensor:
    """The address key of ``query`` with the reserved key columns removed, renormalized per head."""
    key = address_key(query, 'cpu').clone()
    key[:, :reserved] = 0
    return F.normalize(key, dim=-1)


class GeometricConditioner(nn.Module):
    """Protected conditioning of the ERSA state along a fixed, query-derived key."""

    def __init__(self, config: GeometryConfig):
        super().__init__()
        self.query, self.max_gain, self.reserved = config.query, config.max_gain, RESERVED_COLUMNS
        self.bound = config.bound
        # Deterministic operator table: rebuilt from the query, never serialized.
        self.register_buffer('key', conditioning_key(config.query), persistent=False)
        self.code = nn.Parameter(torch.zeros(HEADS, VALUE_DIM)) if config.temporal_code else None

    def addressed(self, state: torch.Tensor) -> torch.Tensor:
        """``S k``: the addressed column of every head, ``[B, 4, 32]``."""
        return (state @ self.key.to(state.dtype)[None, :, :, None])[..., 0]

    def propose(self, state: torch.Tensor, signal: torch.Tensor, delta: torch.Tensor | None = None) -> torch.Tensor:
        s = signal.reshape(-1, 1, 1).to(dtype=state.dtype, device=state.device)
        current = self.addressed(state)
        proposed = (1.0 + self.max_gain * s) * current
        if self.code is not None:
            proposed = proposed + s * self.code[None].to(state.dtype)
        if delta is not None:                       # state-dependent proposal (same commit and bound)
            proposed = proposed + s * delta.to(state.dtype)
        limit = current.norm(dim=-1, keepdim=True).clamp_min(self.bound)
        proposed = proposed * (limit / proposed.norm(dim=-1, keepdim=True).clamp_min(1e-12)).clamp(max=1.0)
        return state + (proposed - current)[..., None] * self.key.to(state.dtype)[None, :, None, :]

    def forward(self, state: torch.Tensor, signal: torch.Tensor, delta: torch.Tensor | None = None) -> torch.Tensor:
        if state.ndim != 4 or state.shape[1:] != (HEADS, VALUE_DIM, KEY_DIM):
            raise ValueError('conditioning expects the ERSA state [B, 4, 32, 32]')
        if signal.numel() not in (1, state.shape[0]) or not bool(torch.isfinite(signal).all()) \
                or float(signal.detach().abs().max()) > 1.0:
            raise ValueError('conditioning signal must be finite, in [-1, 1], scalar or per batch row')
        if delta is not None and (delta.shape != (state.shape[0], HEADS, VALUE_DIM) or not bool(torch.isfinite(delta).all())):
            raise ValueError('conditioning delta must be finite [B, 4, 32]')
        return protected_replace(state, self.propose(state, signal, delta), self.key, 3)
