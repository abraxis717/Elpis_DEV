"""Typed proposals of the control events, their versions and budgets, and the ledger that accepts each at most
once. A rejected proposal changes nothing but the ledger (and costs an attempt)."""
from __future__ import annotations

import collections
import dataclasses

import torch

from .adapters import INTEGRATE, NEXT, SOURCES

OPS = {'orient': SOURCES, 'decide': NEXT, 'act': INTEGRATE}
STATUS = ('resolved', 'unresolved', 'exhausted', 'invalid')


@dataclasses.dataclass(frozen=True)
class Revisions:
    position: int
    context: int
    address: int
    generation: int
    orientation: int
    memory: int
    decision: int


@dataclasses.dataclass(frozen=True)
class Budget:
    reads: int
    transitions: int
    local: int
    revisions: int
    events: int

    def allows(self, op: str) -> bool:
        if self.events <= 0 and op not in ('finish', 'unresolved'):
            return False
        need = {'local_query': ('reads',), 'recalled_query': ('reads',), 'next': ('reads', 'transitions'),
                'refine_local': ('local',), 'revise': ('revisions',)}.get(op, ())
        return all(getattr(self, n) > 0 for n in need)


@dataclasses.dataclass(frozen=True)
class Proposal:
    owner: str
    op: str
    revisions: Revisions
    session: int
    sequence: int
    budget: Budget
    payload: torch.Tensor | None = None


class Ledger:
    """One session's accepted and rejected proposals (bounded log, monotonic sequence)."""

    def __init__(self, session: int):
        self.session = session
        self.sequence = 0
        self.accepted = collections.Counter()
        self.rejected = collections.Counter()
        self.log = collections.deque(maxlen=128)

    def propose(self, owner: str, op: str, revisions: Revisions, budget: Budget, payload=None) -> Proposal:
        return Proposal(owner, op, revisions, self.session, self.sequence + 1, budget, payload)

    def reason(self, p: Proposal, current: Revisions) -> str | None:
        if p.session != self.session:
            return 'foreign session'
        if p.sequence <= self.sequence:
            return 'repeated proposal'
        if p.revisions != current:
            return 'stale revisions'
        if p.owner not in OPS or p.op not in OPS[p.owner]:
            return 'unknown operation'
        if p.payload is not None and not bool(torch.isfinite(p.payload).all()):
            return 'nonfinite payload'
        if not p.budget.allows(p.op):
            return 'exhausted budget'
        return None

    def submit(self, p: Proposal, current: Revisions) -> str | None:
        """Accept ``p`` once (None) or record why not."""
        why = self.reason(p, current)
        if why is None:
            self.sequence = p.sequence
            self.accepted[f'{p.owner}.{p.op}'] += 1
        else:
            self.rejected[why] += 1
        self.log.append((p.sequence, p.owner, p.op, why))
        return why

    def copy(self, session: int) -> 'Ledger':
        out = Ledger(session)
        out.sequence, out.accepted, out.rejected = self.sequence, self.accepted.copy(), self.rejected.copy()
        out.log = collections.deque(self.log, maxlen=self.log.maxlen)
        return out
