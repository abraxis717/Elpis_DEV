"""The scaled learned substrate, ``tower.relational.r21``, around R20's interface banks (``tower.relational.r20``).

``<faculty>``      a sparse component-local bank between that faculty's SI query and its native interface heads; it
                   runs only when SI selects the faculty
``si.specialists`` SI-owned sparse specialists applied to the SI state after the event stack
``si.context``     SI's latent workspace across bytes: causal attention over byte summaries with a bounded window

Every output projection starts at zero, so a new model computes exactly what its R20 interface computes; capacity is
added behind routers that activate only selected experts. ``ScaledController`` presents R20's controller interface to
the unchanged executor, so SI keeps choosing every operation."""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from torch.nn import functional as F

from ..config import DIM
from ..dispatch.banks import Bytes
from ..dispatch.blocks import MLP, RMSNorm
from ..dispatch.r20 import banks as banks20
from ..tower import seeded
from .config import FACULTIES, OWNERS, BankSpec, ContextSpec, ScaleConfig
from .experts import INIT, ExpertLayer, initialize


class ComponentBank(nn.Module):
    """``u + up(layers(down(u)))``: shared translation in and out, sparse specialist layers inside."""

    def __init__(self, interface: int, spec: BankSpec, temperature: float = 1.0, capacity: float = 0.0):
        super().__init__()
        self.spec = spec
        self.norm_in = RMSNorm(interface)
        self.down = nn.Linear(interface, spec.width, bias=False)
        self.layers = nn.ModuleList([ExpertLayer(spec.width, spec.experts, spec.hidden, spec.active, temperature,
                                                 capacity) for _ in range(spec.layers)])
        self.norm_out = RMSNorm(spec.width)
        self.up = nn.Linear(spec.width, interface, bias=False)

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        x = self.down(self.norm_in(u))
        for layer in self.layers:
            x = layer(x)
        return u + self.up(self.norm_out(x))


class ContextBlock(nn.Module):
    def __init__(self, width: int, spec: ContextSpec, temperature: float, capacity: float):
        super().__init__()
        self.heads, self.kv_heads, self.dim, self.length = spec.heads, spec.kv_heads, width // spec.heads, spec.length
        self.attn_norm = RMSNorm(width)
        self.q_proj = nn.Linear(width, width, bias=False)
        self.k_proj = nn.Linear(width, spec.kv_heads * self.dim, bias=False)
        self.v_proj = nn.Linear(width, spec.kv_heads * self.dim, bias=False)
        self.o_proj = nn.Linear(width, width, bias=False)
        self.q_norm, self.k_norm = RMSNorm(self.dim), RMSNorm(self.dim)
        self.distance = nn.Parameter(torch.zeros(spec.heads, spec.length))      # bias per head and byte distance
        self.mlp_norm = RMSNorm(width)
        self.mlp = MLP(width, spec.dense)
        self.experts = ExpertLayer(width, spec.experts, spec.hidden, 1, temperature, capacity) if spec.experts else None

    def forward(self, x: torch.Tensor, cache: tuple | None) -> tuple:
        """``x [B, T, W]``; ``cache`` = ``(keys, values, valid)`` of the last ``length - 1`` bytes (``valid`` is
        cleared for a stream that starts a new document)."""
        B, T, W = x.shape
        h = self.attn_norm(x)
        q = self.q_norm(self.q_proj(h).view(B, T, self.heads, self.dim)).transpose(1, 2)
        k = self.k_norm(self.k_proj(h).view(B, T, self.kv_heads, self.dim)).transpose(1, 2)
        v = self.v_proj(h).view(B, T, self.kv_heads, self.dim).transpose(1, 2)
        valid = torch.ones(B, T, dtype=torch.bool, device=x.device)
        if cache is not None:
            k, v = torch.cat((cache[0], k), 2), torch.cat((cache[1], v), 2)
            valid = torch.cat((cache[2], valid), 1)
        S = k.shape[2]
        start = max(0, S - self.length + 1) if self.length > 1 else S
        keep = (k[:, :, start:].detach(), v[:, :, start:].detach(), valid[:, start:])
        distance = torch.arange(S - T, S, device=x.device)[:, None] - torch.arange(S, device=x.device)[None]
        visible = (distance >= 0) & (distance < self.length) & valid[:, None, :]
        repeat = self.heads // self.kv_heads
        k, v = k.repeat_interleave(repeat, 1), v.repeat_interleave(repeat, 1)
        scores = torch.matmul(q.float(), k.float().transpose(-1, -2)) / math.sqrt(self.dim)
        scores = scores + self.distance[:, distance.clamp(0, self.length - 1)].float()[None]
        scores = scores.masked_fill(~visible[:, None], float('-inf'))
        y = torch.matmul(torch.softmax(scores, -1), v.float()).to(x.dtype)
        x = x + self.o_proj(y.transpose(1, 2).reshape(B, T, W))
        x = x + self.mlp(self.mlp_norm(x))
        if self.experts is not None:
            x = self.experts(x.reshape(B * T, W)).reshape(B, T, W)
        return x, keep


class ContextStack(nn.Module):
    """One summary per byte (its visible window and frozen orientation), then causal blocks over the last ``length``
    summaries. Computed once per byte, never per SI event."""

    def __init__(self, interface: int, spec: ContextSpec, byte: int, temperature: float = 1.0, capacity: float = 0.0):
        super().__init__()
        self.spec = spec
        self.byte = Bytes(byte)
        self.encode = nn.Linear(4 * byte + DIM, interface)
        self.blocks = nn.ModuleList([ContextBlock(interface, spec, temperature, capacity) for _ in range(spec.layers)])
        self.norm = RMSNorm(interface)
        self.out = nn.Linear(interface, interface, bias=False)

    def summarize(self, window: torch.Tensor, h: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        """``window [B, T, 4]``, ``h [B, T, DIM]`` -> ``[B, T, W]``."""
        rms = h / h.pow(2).mean(-1, keepdim=True).clamp_min(1e-12).sqrt()
        return self.encode(torch.cat((self.byte(emb, window).flatten(2), rms.to(emb.dtype)), -1))

    def forward(self, window: torch.Tensor, h: torch.Tensor, emb: torch.Tensor, cache: list | None = None) -> tuple:
        x = self.summarize(window, h, emb)
        kept = []
        for i, block in enumerate(self.blocks):
            x, keep = block(x, None if cache is None else cache[i])
            kept.append(keep)
        return self.out(self.norm(x)), kept


class Substrate(nn.ModuleDict):
    def __init__(self, cfg: ScaleConfig):
        si = nn.ModuleDict()
        if cfg.si is not None:
            si['specialists'] = ComponentBank(cfg.width, cfg.si, cfg.temperature, cfg.capacity)
        if cfg.context is not None:
            si['context'] = ContextStack(cfg.width, cfg.context, cfg.byte, cfg.temperature, cfg.capacity)
        banks = {'si': si}
        for name in FACULTIES:
            spec = getattr(cfg, name)
            if spec is not None:
                banks[name] = ComponentBank(cfg.width, spec, cfg.temperature, cfg.capacity)
        super().__init__(banks)
        self.cfg = cfg
        self.reset()

    def reset(self) -> None:
        """Upstream initialization of the scaled parameters; output projections zero (identity at start)."""
        for name, module in self.named_modules():
            if isinstance(module, ComponentBank):
                initialize(module, module.spec.layers)
                with torch.no_grad():
                    if not module.down.weight.is_meta:
                        module.down.weight.normal_(0.0, INIT)          # the projection is not a residual output
                        module.up.weight.zero_()
            elif isinstance(module, ContextStack):
                initialize(module, module.spec.layers)
                with torch.no_grad():
                    if not module.out.weight.is_meta:
                        module.out.weight.zero_()


def attach(tower, cfg: ScaleConfig, *, seed: int | None = None) -> Substrate:
    """R20 interface banks at ``cfg`` and the scaled substrate, both from their own seeded streams."""
    banks20.attach(tower, cfg.interface(), seed=seed)
    with seeded(tower.config.seed if seed is None else seed, 'scale-r21'):
        substrate = Substrate(cfg)
    tower.relational.r21 = substrate.to(tower.device, tower.dtype)
    tower.authority.capture()
    return tower.relational.r21


def modules_of(tower) -> nn.ModuleDict:
    """The trainable hierarchy: ``r20.<owner>`` interface banks and ``r21.<owner>`` substrate."""
    return nn.ModuleDict({'r20': tower.relational.r20, 'r21': tower.relational.r21})


def owner_of(name: str) -> str:
    """The owner of ``r20.<owner>...`` or ``r21.<owner>...``."""
    parts = name.split('.')
    if parts[0] in ('r20', 'r21') and len(parts) > 1 and parts[1] in OWNERS:
        return parts[1]
    raise ValueError(f'unowned parameter {name}')


def ownership(tower) -> dict:
    """Parameters per owner over both trees; raises if a tensor is shared or unowned."""
    seen, out = {}, {o: 0 for o in OWNERS}
    for name, p in modules_of(tower).named_parameters(remove_duplicate=False):
        if id(p) in seen:
            raise ValueError(f'parameter shared: {seen[id(p)]} and {name}')
        seen[id(p)] = name
        out[owner_of(name)] += p.numel()
    return out


class ScaledController:
    """R20's controller with SI specialists on the state and faculty banks on the destination queries. Not a module:
    it owns no parameters."""

    def __init__(self, tower, checkpointing: bool = False):
        self.base = tower.relational.r20.controller
        self.substrate = tower.relational.r21
        self.checkpointing = checkpointing            # recompute each event's graph in backward

    def initial(self, n: int) -> torch.Tensor:
        return self.base.initial(n)

    def __call__(self, state, tokens, valid, latch=None, latched=None) -> tuple:
        if self.checkpointing and torch.is_grad_enabled():
            return checkpoint(self._step, state, tokens, valid, latch, latched, use_reentrant=False)
        return self._step(state, tokens, valid, latch, latched)

    def _step(self, state, tokens, valid, latch, latched) -> tuple:
        next_state, logits, h, hvalid = self.base(state, tokens, valid, latch, latched)
        si = self.substrate['si']
        if 'specialists' in si:
            next_state = si['specialists'](next_state)
            logits = self.base.op_head(next_state)
            h = torch.cat((next_state[:, None].to(h.dtype), h[:, 1:]), 1)
        return next_state, logits, h, hvalid

    def destination(self, name: str, h: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        if self.checkpointing and torch.is_grad_enabled():
            return checkpoint(self._destination, name, h, valid, use_reentrant=False)
        return self._destination(name, h, valid)

    def _destination(self, name, h, valid) -> torch.Tensor:
        u = self.base.destination(name, h, valid)
        return self.substrate[name](u) if name in self.substrate else u
