"""First-divergence failure localization (R19 section 17). The expert program labels a run it does not influence
(``force_ops=0``, ``force_args=0``): execution is identical to autonomous, and every failed scored transaction is
classified by its first event that departs from the program.
"""
from __future__ import annotations

import collections

import torch

from ..native.engine import segment_targets
from . import executor
from .banks import ACT, BIND, CANDIDATES, ERASE, MISS, OBSERVE, OPS, RECALL, REFINE, REVISE, WRITE
from .native_env import EXHAUSTED, RESOLVED, UNRESOLVED, Env
from .program import LENGTH, Teacher

COGNITIVE = (OBSERVE, BIND, REFINE, REVISE)


class _Recorder(Teacher):
    """The teacher as an observer: records, for each transaction, the first divergent event."""

    def __init__(self, env, ep):
        super().__init__(env, ep)
        n = env.n
        self.diverged = [None] * n
        self.observes = torch.zeros(n, dtype=torch.long)
        self._gold_now = {}

    def next_op(self, rows, env):
        gold = super().next_op(rows, env)
        self._gold_now = dict(zip(rows.tolist(), gold.tolist()))
        return gold

    def advance(self, rows, choice, env):
        for row, c in zip(rows.tolist(), choice.tolist()):
            g = self._gold_now[row]
            if c == OBSERVE:
                self.observes[row] += 1
            if self.diverged[row] is None and g >= 0 and (c != g or not bool(env.arg_right[row])):
                ptr = int(min(self.ptr[row], LENGTH - 1))
                detail = {'event': int(env.events[row]), 'gold': OPS[g], 'chosen': OPS[c],
                          'observe_index': int(self.observes[row])}
                if g == OBSERVE:
                    detail['gold_key'] = self.key[row, ptr].tolist()
                    k = int(env.reads[row]) - 1
                    detail['chosen_key'] = env.keys_log[row, k].tolist() if c == OBSERVE and k >= 0 else None
                if g in (WRITE, ERASE, RECALL):
                    detail['gold_source'] = int(self.source[row, ptr])
                self.diverged[row] = detail
        super().advance(rows, choice, env)


def classify(detail: dict | None, outcome: int, source: int) -> str:
    """The category of one failed transaction."""
    if detail is None:
        if outcome == EXHAUSTED:
            return 'RESOURCE_EXHAUSTION'
        if source >= 0 and source < len(CANDIDATES) and CANDIDATES[source].startswith('pv'):
            return 'STALE_PUBLICATION'
        return 'INCORRECT_DECODE'
    g, c, first = OPS.index(detail['gold']), OPS.index(detail['chosen']), detail['event'] == 1
    if g == c:
        if g == OBSERVE:
            return {1: 'WRONG_FIRST_OPERAND', 2: 'WRONG_SECOND_OPERAND'}.get(detail['observe_index'], 'WRONG_QUERY')
        if g in (WRITE, ERASE, RECALL):
            return 'WRONG_REGISTER'
        if g == ACT:
            return 'INCORRECT_DECODE'
        return 'WRONG_NATIVE_ARGUMENT'
    if g == RECALL:
        return 'MISSED_RECALL'
    if g == OBSERVE and c == ACT and first:
        return 'FALSE_DIRECT'
    if first:
        return 'WRONG_INITIAL_OPERATION'
    if c == ACT:
        return 'PREMATURE_FINISH'
    if c == MISS:
        return 'FALSE_UNRESOLVED'
    if g in (ACT, MISS):
        return 'UNNECESSARY_CONTINUATION'
    if g == REFINE:
        return 'INCORRECT_REFINEMENT'
    if g in (BIND, WRITE, ERASE):
        return 'MISSING_PUBLICATION'
    return 'INCORRECT_EVIDENCE_INTERPRETATION'


def localize(tower, ep, *, ablate: frozenset = frozenset(), examples: int = 3) -> dict:
    """Counts by category over failed scored transactions, with a few detailed examples."""
    with torch.no_grad():
        env = Env(tower, ep.x, ep.pages, pages2=ep.pages2, switch=ep.switch, signal=ep.signal, ablate=ablate)
        teacher = _Recorder(env, ep)
        executor.run(tower.relational.r19.controller, env, teacher=teacher, force_ops=0.0, force_args=0.0)
    mask = ep.mask.reshape(-1)
    status, y = ep.status.reshape(-1).long(), ep.y.reshape(-1).long()
    right = torch.where(status == 0, (env.outcome == RESOLVED) & (env.answer == y), env.outcome == UNRESOLVED)
    failed = (mask & ~right).nonzero()[:, 0].tolist()
    counts, shown = collections.Counter(), []
    for i in failed:
        row, t = divmod(i, ep.x.shape[1])
        category = classify(teacher.diverged[i], int(env.outcome[i]), int(env.source[i]))
        if teacher.diverged[i] is None and int(env.recalls[i]) > 0:    # an earlier memory publication went wrong
            earlier = [d for d in teacher.diverged[row * ep.x.shape[1]:i] if d and d['gold'] in ('write', 'erase')]
            if earlier:
                category = 'WRONG_REGISTER' if earlier[0]['chosen'] == earlier[0]['gold'] else 'MISSING_PUBLICATION'
        counts[category] += 1
        if len(shown) < examples:
            ops = [OPS[o] for o in env.ops_log[i].tolist() if o >= 0]
            shown.append({'family': ep.family, 'row': row, 'position': t, 'category': category,
                          'answer': int(env.answer[i]), 'target': int(y[i]), 'status': int(status[i]),
                          'operations': ops, 'divergence': teacher.diverged[i]})
    return {'scored': int(mask.sum()), 'failed': len(failed), 'categories': dict(counts), 'examples': shown}
