"""The R15 transitions on rows ``[N, ...]``. Training, evaluation, live sessions and batched execution call these
same functions; they differ only in batching and in who chooses the next event.

Frozen: the ERSA orientation, the HARP query projection and resident read, APRA's anchored refinement, tied
Decode. Trainable: the faculty interfaces, blocks and heads that build their inputs, and the edge adapters.
"""
from __future__ import annotations

import torch

from ..relational import faculties as ops
from .adapters import FACTS, INTEGRATE

APRA_CAP = 0.125                 # an orientation revision moves at most this fraction of the orientation RMS
USES_CORRECT = tuple(n in ('integrated', 'evidence_message') for n in INTEGRATE)
USES_RECALL = tuple(n in ('integrated', 'recall_message') for n in INTEGRATE)


def unit(a: torch.Tensor) -> torch.Tensor:
    """Normalized rows; a zero row stays zero (an invalid address) and passes no gradient."""
    square = a.pow(2).sum(-1, keepdim=True)
    valid = square > 1e-12
    size = torch.where(valid, square, torch.ones_like(square)).sqrt()
    return torch.where(valid, a / size, torch.zeros_like(a))


def facts(n: int, like: torch.Tensor, **values) -> torch.Tensor:
    """``[N, len(FACTS)]`` of observable event features; absent ones are zero. ``reads_done`` is scaled by 1/16."""
    columns = []
    for name in FACTS:
        v = values.get(name)
        if v is None:
            v = like.new_zeros(n)
        elif not torch.is_tensor(v):
            v = like.new_full((n,), float(v))
        if name == 'reads_done':
            v = v / 16
        columns.append(v.to(like.dtype))
    return torch.stack(columns, -1)


def local_address(tower, h: torch.Tensor) -> torch.Tensor:
    """The address of the operand in the current orientation (independent of memory and event features)."""
    f = tower.relational.faculties['orient']
    return unit(tower.relational.control.encode['local'](f.represent('orient.query', f.project({'h': h}))))


def orient_decide(tower, h: torch.Tensor, mem_msg: torch.Tensor, obs: torch.Tensor) -> dict:
    """Orient's choice of operand source and intent, with the accepted memory read visible."""
    ctl = tower.relational.control
    f = tower.relational.faculties['orient']
    a_mem = unit(ctl.encode['memory'](mem_msg))
    rep = f.represent('orient.route', f.project({'h': h}) + ctl.inject['orient'](a_mem) + ctl.facts(obs))
    return {'source': ctl.head['orient'](rep), 'a_local': local_address(tower, h), 'a_mem': a_mem}


def query(tower, a: torch.Tensor) -> torch.Tensor:
    """The input of the one frozen HARP query projection."""
    return tower.relational.control.to_query(a)


def evidence(tower, code: torch.Tensor, h0: torch.Tensor) -> torch.Tensor:
    cfg = tower.relational.config
    return ops.capped(tower.relational.emit('observe.evidence', code=code, h=h0), h0, cfg.evidence_cap)


def refine(tower, base: str, h0: torch.Tensor, z_prev: torch.Tensor, e: torch.Tensor) -> tuple:
    """One APRA refinement: ``(z, correction)``. ``z_prev`` starts at ``initial_state(base, ...)``."""
    if base == 'anchored':
        return ops.refine(tower, h0, e)
    if base == 'recursive':
        return ops.refine(tower, z_prev, e)
    n = ops.neutral(tower, h0)                                   # gated: a bounded accumulation around neutral
    _, d = ops.refine(tower, h0, e)
    return n + ops.capped((z_prev - n) + d, n, 1.0), d


def initial_state(tower, base: str, h0: torch.Tensor, neutral: torch.Tensor) -> torch.Tensor:
    return {'anchored': neutral, 'recursive': h0, 'gated': neutral}[base]


def decide(tower, h0: torch.Tensor, z: torch.Tensor, d: torch.Tensor, a: torch.Tensor, obs: torch.Tensor,
           value_embedding: torch.Tensor | None = None) -> dict:
    """Decide's next operation, retention intent, correction message and the next address."""
    ctl = tower.relational.control
    f = tower.relational.faculties['decide']
    projected = f.project({'d': d, 'z': z, 'h': h0})
    rep = f.represent('decide.continue', projected + ctl.inject['decide'](a) + ctl.facts(obs))
    nxt = ctl.head['decide'](rep)
    correct = f.heads['decide_correct'](f.represent('decide.correct', projected))
    kind = ctl.config.transition
    if kind == 'apra':
        source = ctl.encode['decision'](rep)
    elif kind == 'copy':
        source = ctl.copy(value_embedding)
    else:
        source = ctl.entangled(z)
    return {'next': nxt, 'correct': correct, 'source': source, 'a_next': unit(ctl.bridge(unit(source)))}


def revision_delta(tower, h0: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
    """The proposed orientation change from the current address (the otherwise unused query head), uncapped."""
    ctl = tower.relational.control
    f = tower.relational.faculties['orient']
    rep = f.represent('orient.query', f.project({'h': h0}) + ctl.inject['orient'](a))
    return f.heads['orient_query'](rep)


def revise(tower, h0: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
    """The bounded revision, as ``MemorySession.apply_orientation`` applies it."""
    return h0 + ops.capped(revision_delta(tower, h0, a), h0, APRA_CAP)


def act(tower, z: torch.Tensor, messages: dict, mem_gate, mem_direction, obs: torch.Tensor,
        choice: torch.Tensor | None = None) -> dict:
    """Act's integration choice, the integration of the chosen messages, and Decode."""
    ctl = tower.relational.control
    cfg = tower.relational.config
    f = tower.relational.faculties['act']
    rep = f.represent('act.integrate', f.project({'z': z, **messages}) + ctl.facts(obs))
    integrate = ctl.head['act'](rep)
    if choice is None:
        choice = integrate.argmax(-1)
    keep_correct = torch.tensor(USES_CORRECT, device=z.device)[choice].to(z.dtype)[..., None]
    keep_recall = torch.tensor(USES_RECALL, device=z.device)[choice].to(z.dtype)[..., None]
    parts = (messages['guide'], messages['correct'] * keep_correct, messages['geometry'], messages['temporal'],
             messages['recall'] * keep_recall)
    delta = ops.capped(tower.relational.integrate(z, torch.cat(parts, -1)), z, cfg.integrate_cap)
    if mem_gate is not None:
        delta = delta + mem_gate * keep_recall * z.pow(2).mean(-1, keepdim=True).sqrt() * mem_direction
    return {'integrate': integrate, 'choice': choice, 'logits': tower.act(z + delta)}
