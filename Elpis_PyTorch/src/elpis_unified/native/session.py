"""Live native control beside the R13 direct path.

Each stream keeps its own frozen orientation, memory bank and resident table (``NativeState``); the direct path
is a ``RelationalSession`` (single) or the relational swarm (packed). Each position is perceived once, so a
retried prepare never repeats a memory write; the engaged actions of one tick run as one batch.
"""
from __future__ import annotations

import collections

import torch
from torch.nn import functional as F

from ..relational import faculties as ops
from ..relational.session import RelationalSession
from . import engine, harp, memory as bank
from .interfaces import WINDOW


def fresh(publication, applied: int) -> bool:
    """A temporal publication applies at most once and only forwards in sequence."""
    return publication is not None and publication.sequence > applied


class NativeState:
    """One stream's native state: the current byte and history, orientation, bank and resident table."""

    def __init__(self, tower, pages: torch.Tensor, first: int, source=None):
        self.tower = tower
        self.source = source                          # R18: the direct session whose ERSA step is reused (exact)
        self.state = tower.new_state(1)
        self.bank = bank.Bank(1, tower.relational.native.config.addressing)
        self.history = [0, 0, 0]                      # bytes t-3..t-1
        self.byte = int(first)
        self.position = 0
        self.counters = collections.Counter()
        self._perceived: tuple | None = None
        self.conditioned = -1                         # sequence of the last temporal publication applied
        self.si_state: dict | None = None             # R18: SI state carried across positions (persisting SI)
        self.si_pending: dict | None = None           # this position's new state, accepted only on advance (commit)
        self.set_table(pages)

    def set_table(self, pages: torch.Tensor) -> None:
        self.pages = pages.clone()
        self.table = harp.tables_of(self.tower, self.pages[None])
        self._perceived = None
        self.si_state = self.si_pending = None        # publications from the replaced context are not carried over

    @torch.no_grad()
    def perceive(self) -> dict:
        if self._perceived is not None and self._perceived[0] == self.position:
            return self._perceived[1]
        tower, module = self.tower, self.tower.relational.native
        emb = tower.core.backbone.embed.weight
        h = ops.orient_step(tower, torch.tensor([[self.byte]]), self.state, None) if self.source is None \
            else self.source._h.detach().clone()
        back = self.history
        logits = module.memory_ops(emb, h, torch.tensor([[self.byte, back[-1], back[-2]]]))
        write, erase, read = (logits[k] > 0 for k in ('write', 'erase', 'read'))
        key_src, value_src = int(logits['key'].argmax()), int(logits['value'].argmax())
        read_src = int(logits['read_key'].argmax())
        sources = [self.byte, back[-1], back[-2], -1, -1]
        value = back[-1] if value_src == 1 else self.byte
        if value_src == 2 and bool(write):            # the retrieved value of the current byte's own key
            key = torch.full((1, 16), self.byte)
            q = harp.query_keys(tower, tower.relational.config.namespace.encode(), key)
            page, _, _, found = harp.rank(self.table, q, torch.zeros(1, dtype=torch.long), key)
            value = int(self.table.pages[0, page[0], 24])
            write = write & found
            self.counters['retrieved_reads'] += 1
        out = self.bank.step(torch.tensor([sources[key_src]]), torch.tensor([key_src - 3 if key_src >= 3 else -1]),
                             write, erase, emb[torch.tensor([value])], torch.tensor([sources[read_src]]),
                             torch.tensor([read_src - 3 if read_src >= 3 else -1]))
        byte, has = bank.recalled_byte(out, emb)
        present = bool(has & read)
        recall = int(byte) if present else 0
        window = torch.tensor([[*back[-(WINDOW - 1):], self.byte]])
        engage, r = module.request(emb, h, window, torch.tensor([recall]), torch.tensor([present]))
        seen = {'h0': h, 'window': window, 'recall': torch.tensor([recall]), 'present': torch.tensor([present]),
                'table': torch.zeros(1, dtype=torch.long), 'r': r, 'engaged': bool(engage[0] > 0)}
        self._perceived = (self.position, seen)
        self.counters['perceived'] += 1
        return seen

    @torch.no_grad()
    def condition(self, publication) -> bool:
        """Apply one temporal publication (``temporal.Publication``, or None) to this stream's orientation state.

        Optional and bounded: the tower's protected geometric conditioning, with ``|signal| <= 1``; reserved columns
        are untouched. Duplicated, delayed or reordered deliveries are ignored. It takes effect from the next
        perception and never waits: pass ``channel.latest()``, which is None once the channel is stale or its source
        was revised. One channel per stream. The direct path is not conditioned."""
        if not fresh(publication, self.conditioned):
            return False
        if self.source is not None:                   # only native is conditioned: the states part here for good
            shared = self.source._s
            self.state.cells = [c.detach().clone() for c in shared.cells]
            self.state.tails = [t.detach().clone() for t in shared.tails]
            self.state.position, self.source = shared.position, None
        self.tower.condition(self.state, torch.tensor([float(publication.signal)]))
        self.conditioned = publication.sequence
        self.counters['conditioned'] += 1
        return True

    def advance(self, byte: int) -> None:
        if self.si_pending is not None:
            self.si_state, self.si_pending = self.si_pending, None
        self.history = [*self.history[1:], self.byte]
        self.byte = int(byte)
        self.position += 1
        self._perceived = None


@torch.no_grad()
def act_batch(tower, states: list, opt: engine.Options) -> list:
    """The engaged states' actions as one batch: ``[(report, logits or None)]`` in order (None: not engaged or
    unresolved, so the direct byte stands)."""
    seen = [s.perceive() for s in states]
    out = [[{'engaged': x['engaged'], 'status': None, 'reads': 0, 'ops': [], 'keys': []}, None] for x in seen]
    rows = [i for i, x in enumerate(seen) if x['engaged']]
    if not rows:
        return out
    tables = [states[i].table for i in rows]
    width = max(t.keys.shape[1] for t in tables)
    pad = lambda v: F.pad(v, (0, 0) * (v.dim() - 2) + (0, width - v.shape[1]))                  # noqa: E731
    merged = harp.Tables(torch.cat([pad(t.keys) for t in tables]),
                         torch.cat([F.pad(t.mask.long(), (0, width - t.mask.shape[1])) for t in tables]).bool(),
                         torch.cat([pad(t.pages) for t in tables]), None)
    batch = {k: torch.cat([seen[i][k] for i in rows]) for k in ('h0', 'window', 'recall', 'present', 'r')}
    batch['table'] = torch.arange(len(rows))
    carry = engine.persists(tower, opt)
    if carry:
        si = tower.relational.native.si
        fresh_state = si.initial_state(1, batch['h0'].dtype)
        carried = [states[i].si_state or fresh_state for i in rows]
        batch['si_state'] = {k: torch.cat([c[k] for c in carried]) for k in fresh_state}
    action = engine.act(tower, merged, batch, opt, None, torch.Generator())
    if carry:
        for row, i in enumerate(rows):             # a retried prepare recomputes this from the same carried state
            states[i].si_pending = {k: v[row:row + 1].detach().clone() for k, v in action['si_state'].items()}
    for row, i in enumerate(rows):
        report = out[i][0]
        report['status'] = ('resolved', 'unresolved', 'exhausted')[int(action['status'][row])]
        report['reads'] = int(action['reads'][row])
        report['ops'] = [int(o) for o in action['ops'][row] if o >= 0]
        report['keys'] = action['keys'][row, :report['reads']].tolist()
        states[i].counters.update({'actions': 1, 'reads': report['reads'], f'status_{report["status"]}': 1})
        if report['status'] == 'resolved':
            out[i][1] = action['logits'][row:row + 1].clone()
    return out


class NativeSession:
    def __init__(self, tower, pages: torch.Tensor, first: int, opt: engine.Options = engine.Options(), *,
                 share_orientation: bool = False):
        """``share_orientation`` reuses the direct path's ERSA step in native perception. Both run the same frozen
        recurrence over the same bytes, so it is exact while the direct path applies no stimulation (no relational
        extension); a temporal publication, which conditions native only, ends the sharing."""
        self.tower, self.options = tower, opt
        self.direct = RelationalSession(tower)
        self.direct.admit_initial(pages, torch.tensor([first]))
        if share_orientation and tower.relational.config.extension is not None:
            raise ValueError('a stimulating direct path keeps its own ERSA state')
        self.native = NativeState(tower, pages, first, self.direct if share_orientation else None)

    def edit_context(self, page: bytes) -> None:
        """Replace the oldest resident page (the direct path's carrier and the native table alike)."""
        self.direct.evict_oldest(1)
        self.direct.ingest_resident(page)
        new = torch.tensor(list(page), dtype=self.native.pages.dtype)[None]
        self.native.set_table(torch.cat((self.native.pages[1:], new)))

    def condition(self, publication) -> bool:
        return self.native.condition(publication)

    def prepare(self) -> tuple:
        """``(ticket, logits, report)`` for the next byte; nothing is committed."""
        ticket, logits, _ = self.direct.prepare_relational()
        report, native = act_batch(self.tower, [self.native], self.options)[0]
        return ticket, logits if native is None else native, report

    def commit(self, ticket, byte: int) -> None:
        self.direct.commit(ticket, torch.tensor([[byte]]))
        self.native.advance(byte)

    def retire(self) -> None:
        self.direct.retire()


class NativeSwarm:
    """Many streams of one tower: the direct path on the relational swarm, native actions packed."""

    def __init__(self, tower, capacity: int, opt: engine.Options = engine.Options()):
        from ..relational.swarm import RelationalSwarmRuntime
        from ..swarm.runtime import RuntimeConfig
        self.tower, self.options = tower, opt
        self.runtime = RelationalSwarmRuntime(tower, RuntimeConfig(capacity=capacity, exact=True,
                                                                   max_pending=8 * capacity + 64))
        self.states: dict = {}

    def create(self, pages: torch.Tensor, first: int) -> int:
        drone = self.runtime.create(pages, torch.tensor([first]))
        self.states[drone] = NativeState(self.tower, pages, first)
        return drone

    def prepare(self, drones: list) -> dict:
        requests = {d: self.runtime.propose(d, 'relational') for d in drones}
        self.runtime.run(list(requests.values()))
        native = act_batch(self.tower, [self.states[d] for d in drones], self.options)
        out = {}
        for d, (report, logits) in zip(drones, native):
            ticket, direct, _ = requests[d].result()
            out[d] = (ticket, direct if logits is None else logits, report)
        return out

    def commit(self, tickets: dict, bytes_: dict) -> None:
        commits = [self.runtime.commit(d, tickets[d], bytes_[d]) for d in tickets]
        self.runtime.run(commits)
        for c in commits:
            c.result()
        for d in tickets:
            self.states[d].advance(bytes_[d])

    def condition(self, drone: int, publication) -> bool:
        return self.states[drone].condition(publication)

    def retire(self, drone: int) -> None:
        self.runtime.retire(drone)
        self.states.pop(drone)
