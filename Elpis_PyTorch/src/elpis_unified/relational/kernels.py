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
import types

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
    def apply_latent(self, state, payload: torch.Tensor) -> torch.Tensor:
        """One drone's internal transition, with the arithmetic batched drones share; the evolved orientation."""
        cells, tail, orientation = self.latent([(state.cells[0], state.tails[0], payload)])[0]
        state.cells, state.tails = [cells], [tail]
        return orientation

    @torch.no_grad()
    def latent(self, items: list) -> list:
        """The internal transition, for each ``(cells, tail, payload [1,128])``: the recurrent state after it
        and the evolved orientation ``[1,128]``."""
        from .evolution import latent_step
        cells, tails, payload = (torch.cat([item[i] for item in items]) for i in range(3))
        state = types.SimpleNamespace(cells=[cells], tails=[tails])
        block = self.tower.core.backbone.blocks[0]
        with self.mode(len(items)):
            mixed = latent_step(self.tower, state, payload, payload.new_ones(len(items)))
            orientation = (mixed + block.channel(block.channel_norm(mixed)))[:, 0]
        return [(state.cells[0][i:i + 1].clone(), state.tails[0][i:i + 1].clone(), orientation[i:i + 1].clone())
                for i in range(len(items))]

    @torch.no_grad()
    def orient(self, hs: list) -> list:
        """Orientation heads and the neutral latent, for each ``h [1,128]`` (with an extension:
        ``(h, window, span_valid)``, adding the extension heads)."""
        tower, sub = self.tower, self.tower.relational
        ext = sub.config.extension
        if ext is None:
            h, extra = torch.cat(hs), None
        else:
            h, window, valid = (torch.cat([item[i] for item in hs]) for i in range(3))
        with self.mode(len(hs)):
            out = sub.emit_many(ORIENT_HEADS, h=h)
            z0 = ops.neutral(tower, h)
            if ext is not None:
                extra = self._orient_extension(h, window, valid)
        cfg = sub.config
        u = h + out['orient.query'] if cfg.enabled('orient.query') else h.clone()
        result = {'route': out['orient.route'], 'u': u, 'guide': out['orient.guide'],
                  'value': out['orient.publish'], 'gate': out['orient.publish.gate'], 'z0': z0}
        if extra is not None:
            result.update(extra)
        return _split(result, len(hs))

    def _orient_extension(self, h, window, valid) -> dict:
        sub = self.tower.relational
        ext = sub.config.extension
        orient = sub.faculties['orient']
        n = len(h)
        extra: dict = {}
        if ext.enabled('orient.stimulate'):
            out = sub.extension.emit(orient, 'orient.stimulate', {'h': h})
            extra['stimulus_value'] = out['orient.stimulate']
            extra['stimulus_gate'] = out['orient.stimulate.gate']
        if ext.enabled('orient.lookup'):
            logits = sub.extension.emit(orient, 'orient.lookup', {'h': h, 'window': window})['orient.lookup']
            mask = torch.cat((torch.ones(n, 1, dtype=torch.bool), valid, torch.ones(n, 1, dtype=torch.bool)), 1)
            extra['lookup'] = logits.masked_fill(~mask, float('-inf'))
        if ext.enabled('orient.retain'):
            out = sub.extension.emit(orient, 'orient.retain', {'h': h, 'window': window})['orient.retain.gate']
            keep = out[:, 1:].masked_fill(~valid, float('-inf'))
            extra['retain_gate'] = out[:, :1]
            extra['retain_span'] = torch.where(valid.any(-1, keepdim=True), keep, torch.zeros_like(keep))
        if ext.enabled('state.copy'):
            extra['copy_gate'] = sub.extension.emit(orient, 'state.copy', {'h': h})['state.copy.gate']
        return extra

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
            extra = {}
            ext = cfg.extension
            if ext is not None and ext.enabled('decide.lookup'):
                extra['lookup2'] = sub.extension.emit(sub.faculties['decide'], 'decide.lookup',
                                                      {'d': d, 'z': z, 'h': h})['decide.lookup']
            if ext is not None and ext.enabled('observe.retain'):
                extra['retain_value'] = sub.extension.emit(sub.faculties['observe'], 'observe.retain',
                                                           {'code': code, 'h': h})['observe.retain.gate']
        u2 = h + decided['decide.query'] if cfg.enabled('decide.query') else h.clone()
        return _split({'z': z, 'd': d, 'continue': decided['decide.continue'], 'correct': decided['decide.correct'],
                       'u': u2, 'value': published['observe.publish'], 'gate': published['observe.publish.gate'],
                       'stimulus': stimulus, **extra}, len(items))

    @torch.no_grad()
    def act(self, items: list) -> list:
        """Messages, integration and Decode, per ``(z, guide, correct, geometry, publication, recalled)``
        (with an extension also the retained operand's code, copy gate and copy direction)."""
        tower, sub = self.tower, self.tower.relational
        cfg = sub.config
        z, guide, correct, geometry, publication, recalled = (torch.cat([item[i] for item in items])
                                                              for i in range(6))
        ext = cfg.extension
        zero = z.new_zeros(len(items), cfg.width)
        with self.mode(len(items)):
            messages = (guide if cfg.enabled('orient.guide') else zero,
                        correct if cfg.enabled('decide.correct') else zero,
                        sub.emit('geometry.condition', a=geometry) if cfg.enabled('geometry.condition') else zero,
                        sub.emit('temporal.condition', s=publication) if cfg.enabled('temporal.condition') else zero,
                        sub.emit('state.recall', r=recalled) if cfg.enabled('state.recall') else zero)
            if ext is not None and ext.enabled('state.operand'):
                operand = torch.cat([item[6] for item in items])
                message = sub.extension.emit(sub.faculties['state'], 'state.operand',
                                             {'r': recalled, 'operand': operand})['state.operand']
                messages = (*messages[:4], messages[4] + message)
            delta = ops.capped(sub.integrate(z, torch.cat(messages, -1)), z, cfg.integrate_cap)
            if ext is not None and ext.enabled('state.copy'):
                gate = torch.cat([item[7] for item in items])
                direction = torch.cat([item[8] for item in items])
                delta = delta + gate * z.pow(2).mean(-1, keepdim=True).sqrt() * direction
            logits = tower.act(z + delta)
        finite = torch.isfinite(logits).all(-1)
        return [(logits[i:i + 1].clone(), bool(finite[i])) for i in range(len(items))]
