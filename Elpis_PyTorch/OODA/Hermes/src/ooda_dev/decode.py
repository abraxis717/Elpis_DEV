"""Decode policies: direct prediction, fixed refinement, bounded adaptive refinement.

The default validated baseline remains DIRECT prediction. Fixed refinement is
available explicitly. The adaptive policy is a bounded, deterministic,
transparent heuristic (DECISIONS.md item 8) — it is labeled experimental until
a measured utility justification exists, and it can never deliberate without
bound: every path terminates after at most ``max_refinements`` anchored steps.

Policy signals used (candidate mechanisms, not established cognitive truths):
* predictive margin (top1 - top2 of direct logits);
* evidence availability and resident-context validity;
* disagreement between direct and refined hypotheses (argmax change).
"""
from __future__ import annotations

from dataclasses import dataclass

import torch

from .apra import refine_state

DEFAULT_TAU = 0.5


@dataclass
class DecodeResult:
    logits: torch.Tensor
    mode: str
    refinements: int
    margin: float | None
    evidence_used: bool


def _margin(logits):
    top2 = logits.topk(2, dim=-1).values
    return float((top2[0, 0] - top2[0, 1]))


def direct(model, h):
    """Always-direct baseline: the canonical no-evidence decision."""
    logits = model.decision(h, 'one', None)
    return DecodeResult(logits, 'direct', 0, _margin(logits), False)


def fixed(model, h, evidence, depth=1):
    """Explicit fixed refinement chain; depth bounded by the caller."""
    if depth <= 0:
        return direct(model, h)
    z = h
    for _ in range(depth):
        z = refine_state(model.core, z, evidence)
    logits = model.read(z)
    return DecodeResult(logits, f'fixed{depth}', depth, _margin(logits), True)


def adaptive(model, h, evidence, *, tau=DEFAULT_TAU, max_refinements=1):
    """Bounded emit-versus-refine policy.

    Deterministic rule:
    1. Compute the direct hypothesis and its margin.
    2. If margin >= tau, or no valid evidence, or budget exhausted -> emit direct.
    3. Otherwise refine once with the evidence.
    4. If the refined hypothesis disagrees with the direct one -> emit refined
       (evidence overrides a low-margin hypothesis); else emit direct (the
       refinement confirmed the stable hypothesis).
    """
    if type(max_refinements) is not int or max_refinements < 0 or max_refinements > 4:
        raise ValueError('refinement budget')
    base = direct(model, h)
    if base.margin >= tau or evidence is None or max_refinements == 0:
        return base
    z = refine_state(model.core, h, evidence)
    refined_logits = model.read(z)
    disagree = bool(torch.equal(refined_logits.argmax(-1), base.logits.argmax(-1))) is False
    if disagree:
        return DecodeResult(refined_logits, 'adaptive', 1, _margin(refined_logits), True)
    return base