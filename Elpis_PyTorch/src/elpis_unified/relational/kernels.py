"""The compute requests of one relational pass, for one drone or a batch of drones.

Each kernel maps per-drone inputs to per-drone outputs and is a function of each
row alone. In exact mode every matrix product is computed per item as a batched
product, for one drone as for many, so a batch equals each drone's own execution
bit for bit. ``RowExact`` alone is not enough here: the substrate's narrow
interfaces (one to a few outputs, or a two-value publication input) take a
different BLAS path for a single row than for one item of a batch.
"""
from __future__ import annotations

import contextlib

import torch
from torch.nn import functional as F

from ..swarm.exact import RowExact, _linear_per_item
from . import faculties as ops

ORIENT_HEADS = ('orient.route', 'orient.query', 'orient.guide', 'orient.publish', 'orient.publish.gate')
DECIDE_HEADS = ('decide.continue', 'decide.correct', 'decide.query')
PUBLISH_HEADS = ('observe.publish', 'observe.publish.gate')


def _split(tensors: dict, n: int) -> list:
    if n == 1:
        return [tensors]
    return [{k: None if v is None else v[i:i + 1].clone() for k, v in tensors.items()} for i in range(n)]


class _ItemExact(RowExact):
    """``RowExact`` with one row computed as a batch of one, so both paths run the same arithmetic."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is F.linear and args[0].dim() >= 2 and args[0].shape[0] == 1:
            bias = args[2] if len(args) > 2 else kwargs.get('bias')
            return _linear_per_item(args[0], args[1] if len(args) > 1 else kwargs['weight'], bias)
        return super().__torch_function__(func, types, args, kwargs)


class RelationalKernels:
    def __init__(self, tower, *, exact: bool = True):
        self.tower, self.exact = tower, exact

    def mode(self, rows: int):
        return _ItemExact() if self.exact else contextlib.nullcontext()

    @torch.no_grad()
    def orient(self, hs: list) -> list:
        """Orientation heads and the neutral latent, for each ``h [1,128]``."""
        tower, sub = self.tower, self.tower.relational
        h = torch.cat(hs)
        with self.mode(len(hs)):
            out = sub.emit_many(ORIENT_HEADS, h=h)
            z0 = ops.neutral(tower, h)
        cfg = sub.config
        u = h + out['orient.query'] if cfg.enabled('orient.query') else h.clone()
        return _split({'route': out['orient.route'], 'u': u, 'guide': out['orient.guide'],
                       'value': out['orient.publish'], 'gate': out['orient.publish.gate'], 'z0': z0}, len(hs))

    @torch.no_grad()
    def hop(self, items: list) -> list:
        """One refinement with a retrieved code, then the APRA and publication heads, per ``(h, code, base)``."""
        tower, sub = self.tower, self.tower.relational
        cfg = sub.config
        h, code, base = (torch.cat([item[i] for item in items]) for i in range(3))
        with self.mode(len(items)):
            e = ops.capped(sub.emit('observe.evidence', code=code, h=h), h, cfg.evidence_cap) \
                if cfg.enabled('observe.evidence') else torch.zeros_like(h)
            z, d = ops.refine(tower, base, e)
            decided = sub.emit_many(DECIDE_HEADS, d=d, z=z, h=h)
            published = sub.emit_many(PUBLISH_HEADS, code=code, h=h)
            stimulus = sub.emit('observe.stimulate', code=code, h=h) if cfg.enabled('observe.stimulate') else None
        u2 = h + decided['decide.query'] if cfg.enabled('decide.query') else h.clone()
        return _split({'z': z, 'd': d, 'continue': decided['decide.continue'], 'correct': decided['decide.correct'],
                       'u': u2, 'value': published['observe.publish'], 'gate': published['observe.publish.gate'],
                       'stimulus': stimulus}, len(items))

    @torch.no_grad()
    def act(self, items: list) -> list:
        """Messages, integration and Decode, per ``(z, guide, correct, geometry, publication, recalled)``."""
        tower, sub = self.tower, self.tower.relational
        cfg = sub.config
        z, guide, correct, geometry, publication, recalled = (torch.cat([item[i] for item in items])
                                                              for i in range(6))
        zero = z.new_zeros(len(items), cfg.width)
        with self.mode(len(items)):
            messages = (guide if cfg.enabled('orient.guide') else zero,
                        correct if cfg.enabled('decide.correct') else zero,
                        sub.emit('geometry.condition', a=geometry) if cfg.enabled('geometry.condition') else zero,
                        sub.emit('temporal.condition', s=publication) if cfg.enabled('temporal.condition') else zero,
                        sub.emit('state.recall', r=recalled) if cfg.enabled('state.recall') else zero)
            delta = ops.capped(sub.emit('act.integrate', z=z, messages=torch.cat(messages, -1)), z,
                               cfg.integrate_cap)
            logits = tower.act(z + delta)
        finite = torch.isfinite(logits).all(-1)
        return [(logits[i:i + 1].clone(), bool(finite[i])) for i in range(len(items))]
