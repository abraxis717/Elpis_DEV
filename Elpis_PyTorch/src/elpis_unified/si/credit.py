"""Event-conditioned learning eligibility (R18K/L).

eligible = declared training permission AND causal participation AND a valid learning signal

A loss item's permitted owners are the owners its signal is about (``CREDIT``) plus, for delayed credit, the owners
whose earlier publications the answer depends on (``DELAYED``: the hypothesis, the evidence behind it and the
revision). Participation needs no separate mask: a row that never ran APRA, never revised or never queried has no
path to those parameters, and an owner no row used gets ``grad is None``. Each permitted set is differentiated with
respect to that set's parameters only, so one example's signal never reaches an owner only another example permits.
Parameters outside every set keep ``grad is None``: the optimizer skips them entirely (no decay, no moment update,
no step count).

Item weights reproduce the trainer's loss exactly (the mean over categories of per-category means). ``backward``
merges losses that cannot depend on each other's permitted parameters into one traversal (``CLASS``); the
per-item routine is the reference it is qualified against.
"""
from __future__ import annotations

import torch

from .ownership import SHARED

CREDIT = {'engage': ('orient',), 'memory_gate': ('memory',), 'memory_operand': ('memory',), 'status': ('observe',),
          'operand': ('composer', 'si'), 'operation': ('decide', 'si'), 'output': ('output', 'si'),
          'compute': ('compute', 'si'), 'answer': ('output', 'compute', 'si'), 'pair': ('decide', 'si'),
          'ponder': ('si',)}
DELAYED = {'answer': ('apra', 'revision', 'observe')}
# losses of one class never depend (with gradient) on a parameter another loss of the same class permits: the
# perception heads read frozen or discrete inputs; the control heads choose discretely; the act heads are separate
CLASS = {'engage': 'leaf', 'memory_gate': 'leaf', 'memory_operand': 'leaf', 'status': 'leaf', 'operand': 'control',
         'operation': 'control', 'pair': 'control', 'output': 'act', 'compute': 'act', 'answer': 'answer',
         'ponder': 'shared'}


def item_weights(categories: torch.Tensor) -> torch.Tensor:
    _, inverse, counts = torch.unique(categories, return_inverse=True, return_counts=True)
    return 1.0 / (len(counts) * counts[inverse].float())


def participation(action: dict) -> dict:
    """Which rows of one action used each delayed-credit owner's publication."""
    reads, refines, revised = action['reads'], action['refines'], action['revised']
    return {'queried': reads > 0, 'used_apra': (reads + refines) > 0, 'revised': revised > 0}


def signatures(losses, names, permitted: frozenset, delayed: bool = True) -> dict:
    """``{(class, owner set): loss}`` whose sum equals the trainer's total over ``names``."""
    groups: dict = {}
    for name in names:
        if name not in losses.items:
            continue
        values = torch.cat([v for v, _ in losses.items[name]])
        weights = item_weights(torch.cat([c for _, c in losses.items[name]]))
        sig = frozenset(CREDIT.get(name, ()) + (DELAYED.get(name, ()) if delayed else ())) & permitted
        key = (CLASS[name], sig)
        term = (weights * values).sum()
        groups[key] = groups[key] + term if key in groups else term
    return groups


def _accumulate(loss, owners: frozenset, named: list, owner_of) -> None:
    params = [p for n, p in named if p.requires_grad and owner_of(n) in owners]
    if not params or not loss.requires_grad:
        return
    grads = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
    for p, g in zip(params, grads):
        if g is not None:
            p.grad = g.detach().clone() if p.grad is None else p.grad + g


def backward(groups: dict, named: list, owner_of) -> None:
    """Accumulate every group into its own owners only. The shared substrate appears in many groups, so by
    linearity it is differentiated once over their sum (one traversal of SI's recurrence); faculty sets are
    differentiated per class, each traversal stopping at that class's parameters."""
    shared = [loss for (_, sig), loss in groups.items() if SHARED in sig]
    if shared:
        _accumulate(sum(shared), frozenset((SHARED,)), named, owner_of)
    faculty: dict = {}
    for (klass, sig), loss in groups.items():
        rest = sig - {SHARED}
        if rest:
            total, owners = faculty.get(klass, (0, frozenset()))
            faculty[klass] = (total + loss, owners | rest)
    for loss, owners in faculty.values():
        _accumulate(loss, owners, named, owner_of)


def backward_per_item(losses, names, permitted: frozenset, named: list, owner_of, delayed: bool = True) -> None:
    """The reference routing for qualification: one backward per loss item and owner set."""
    for name in names:
        if name not in losses.items:
            continue
        values = torch.cat([v for v, _ in losses.items[name]])
        weights = item_weights(torch.cat([c for _, c in losses.items[name]]))
        sig = frozenset(CREDIT.get(name, ()) + (DELAYED.get(name, ()) if delayed else ())) & permitted
        for i in range(len(values)):
            _accumulate(weights[i] * values[i], sig, named, owner_of)
