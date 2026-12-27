"""A packed executor for the native path: one contiguous array per piece of drone state, perception and action
over ready rows, no per-drone Python in the native hot path. The R13 direct path is unchanged (the relational
swarm runtime), and ``session.NativeSwarm`` stays the exact reference and fallback; this class follows the same
create/prepare/commit/retire contract.

Perception runs the frozen ERSA step, the memory router, the frozen bank recurrence and the engage router for
all drones of a tick at once; each position is perceived once, so a retried prepare never repeats a memory write.
"""
from __future__ import annotations

import contextlib

import torch
from torch.nn import functional as F

from ..relational import faculties as ops
from ..swarm.exact import RowExact, _elementwise_per_item, vector_block
from . import engine, harp, memory as bank
from .interfaces import WINDOW
from .session import fresh


class RowExactNative(RowExact):
    """``RowExact`` for the native interfaces, which also use GELU (element-wise, vectorized head and tail)."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func is F.gelu and len(args) == 1 and not kwargs and args[0].dim() >= 2 and args[0].shape[0] > 1:
            block = vector_block(args[0].dtype)
            if block:
                return _elementwise_per_item(F.gelu, args[0], block)
        return super().__torch_function__(func, types, args, kwargs)


class PackedNativeSwarm:
    def __init__(self, tower, capacity: int, opt: engine.Options = engine.Options(), *, pages: int = 64,
                 direct: bool = True, exact: bool = True):
        nat = tower.relational.native
        state = tower.new_state(1)
        if state.history is not None or tower.memory_policy() is not None:
            raise ValueError('the packed executor supports the plain byte recurrence only')
        self.tower, self.options, self.capacity, self.page_bound = tower, opt, capacity, pages
        self.exact = exact                           # perception row-exact with a single session (bit for bit)
        self.addressing = nat.config.addressing
        self.cells = torch.zeros(capacity, *state.cells[0].shape[1:])
        self.tails = torch.zeros(capacity, *state.tails[0].shape[1:], dtype=state.tails[0].dtype)
        self.fresh_cells, self.fresh_tails = state.cells[0].clone(), state.tails[0].clone()
        self.bank = bank.Bank(capacity, self.addressing)
        self.history = torch.zeros(capacity, 3, dtype=torch.long)          # bytes t-3..t-1
        self.byte = torch.zeros(capacity, dtype=torch.long)
        self.position = torch.zeros(capacity, dtype=torch.long)
        self.keys = torch.zeros(capacity, pages, 32)
        self.mask = torch.zeros(capacity, pages, dtype=torch.bool)
        self.pages = torch.zeros(capacity, pages, 32, dtype=torch.uint8)
        # the perception of the current position of each drone
        self.seen_at = torch.full((capacity,), -1)
        self.h0 = torch.zeros(capacity, state.tails[0].shape[-1])
        self.window = torch.zeros(capacity, WINDOW, dtype=torch.long)
        self.recall = torch.zeros(capacity, dtype=torch.long)
        self.present = torch.zeros(capacity, dtype=torch.bool)
        self.r = None
        self.engaged = torch.zeros(capacity, dtype=torch.bool)
        self.conditioned: dict = {}                  # slot -> sequence of the last temporal publication applied
        si = getattr(nat, 'si', None)                # R18: carried SI state per slot
        self.si_state = si.initial_state(capacity, self.cells.dtype) if si is not None and si.cfg.persist else None
        self.si_pending = None if self.si_state is None else {k: v.clone() for k, v in self.si_state.items()}
        self.si_has_pending = torch.zeros(capacity, dtype=torch.bool)   # accepted on advance (commit)
        self.free = list(range(capacity - 1, -1, -1))
        self.slot_of: dict = {}
        self.drone_of: dict = {}
        self.runtime = None
        if direct:
            from ..relational.swarm import RelationalSwarmRuntime
            from ..swarm.runtime import RuntimeConfig
            self.runtime = RelationalSwarmRuntime(tower, RuntimeConfig(capacity=capacity, exact=True,
                                                                       max_pending=8 * capacity + 64))
        self._next = 0

    # ------------------------------------------------------------- lifecycle
    def create(self, pages: torch.Tensor, first: int) -> int:
        if not self.free:
            raise RuntimeError('no free drone slot')
        if pages.shape[0] > self.page_bound:
            raise ValueError('resident table larger than the packed bound')
        if self.runtime is not None:
            drone = self.runtime.create(pages, torch.tensor([first]))
        else:
            drone, self._next = self._next, self._next + 1
        slot = self.free.pop()
        table = harp.tables_of(self.tower, pages[None])
        P = pages.shape[0]
        self.keys[slot], self.mask[slot], self.pages[slot] = 0, False, 0
        self.keys[slot, :P], self.mask[slot, :P], self.pages[slot, :P] = table.keys[0], table.mask[0], table.pages[0]
        self.cells[slot], self.tails[slot] = self.fresh_cells[0], self.fresh_tails[0]
        self.bank.state[slot] = 0
        self.bank.tags[slot], self.bank.age[slot] = -1, 0
        self.history[slot], self.byte[slot], self.position[slot], self.seen_at[slot] = 0, int(first), 0, -1
        self._clear_si(slot)
        self.slot_of[drone], self.drone_of[slot] = slot, drone
        return drone

    def _clear_si(self, slot: int) -> None:
        if self.si_state is not None:
            first = self.tower.relational.native.si.initial_state(1, self.cells.dtype)
            for key, value in first.items():
                self.si_state[key][slot] = value[0]
            self.si_has_pending[slot] = False

    def retire(self, drone: int) -> None:
        self._clear_si(self.slot_of[drone])
        slot = self.slot_of.pop(drone)
        del self.drone_of[slot]
        self.conditioned.pop(slot, None)
        self.free.append(slot)
        if self.runtime is not None:
            self.runtime.retire(drone)

    @torch.no_grad()
    def condition(self, drone: int, publication) -> bool:
        """``session.NativeState.condition`` on one drone's packed orientation cells."""
        slot = self.slot_of[drone]
        if not fresh(publication, self.conditioned.get(slot, -1)):
            return False
        state = self.tower.new_state(1)
        state.cells = [self.cells[slot:slot + 1]]
        self.tower.condition(state, torch.tensor([float(publication.signal)]))
        self.cells[slot] = state.cells[0][0]
        self.conditioned[slot] = publication.sequence
        return True

    # ------------------------------------------------------------- perception
    @torch.no_grad()
    def perceive(self, slots: torch.Tensor) -> None:
        todo = slots[self.seen_at[slots] != self.position[slots]]
        if not len(todo):
            return
        with (RowExactNative() if self.exact and len(todo) > 1 else contextlib.nullcontext()):
            self._perceive(todo)

    def _perceive(self, todo: torch.Tensor) -> None:
        tower, nat = self.tower, self.tower.relational.native
        emb = tower.core.backbone.embed.weight
        n = len(todo)
        state = tower.new_state(n)
        state.cells, state.tails = [self.cells[todo]], [self.tails[todo]]
        x = self.byte[todo]
        h = ops.orient_step(tower, x[:, None], state, None)
        self.cells[todo], self.tails[todo] = state.cells[0], state.tails[0]
        back1, back2 = self.history[todo, -1], self.history[todo, -2]
        logits = nat.memory_ops(emb, h, torch.stack((x, back1, back2), -1))
        write, erase, read = (logits[k] > 0 for k in ('write', 'erase', 'read'))
        key_src, value_src, read_src = (logits[k].argmax(-1) for k in ('key', 'value', 'read_key'))
        sources = torch.stack((x, back1, back2, torch.full_like(x, -1), torch.full_like(x, -1)), -1)
        write_id = sources.gather(1, key_src[:, None])[:, 0]
        write_const = torch.where(key_src >= 3, key_src - 3, -1)
        read_id = sources.gather(1, read_src[:, None])[:, 0]
        read_const = torch.where(read_src >= 3, read_src - 3, -1)
        value = torch.where(value_src == 1, back1, x)
        retrieved = (value_src == 2) & write
        if retrieved.any():                      # the retrieved value of the current byte's own key
            at = retrieved.nonzero()[:, 0]
            table = todo[at]
            key = x[at][:, None].expand(-1, 16)
            q = harp.query_keys(tower, tower.relational.config.namespace.encode(), key)
            tables = harp.Tables(self.keys, self.mask, self.pages, None)
            page, _, _, found = harp.rank(tables, q, table, key)
            value = value.clone()
            value[at] = self.pages[table, page, 24].long()
            write = write.clone()
            write[at] = write[at] & found
        sub = bank.Bank(n, self.addressing)
        sub.state, sub.tags, sub.age, sub.clock = (self.bank.state[todo], self.bank.tags[todo],
                                                   self.bank.age[todo], self.bank.clock)
        out = sub.step(write_id, write_const, write, erase, emb[value], read_id, read_const)
        self.bank.state[todo], self.bank.tags[todo], self.bank.age[todo] = sub.state, sub.tags, sub.age
        self.bank.clock = sub.clock
        byte, has = bank.recalled_byte(out, emb)
        present = has & read
        recall = torch.where(present, byte, 0)
        window = torch.cat((self.history[todo, -(WINDOW - 1):], x[:, None]), 1)
        engage, r = nat.request(emb, h, window, recall, present)
        if self.r is None:
            self.r = torch.zeros(self.capacity, r.shape[1])
        self.h0[todo], self.window[todo], self.recall[todo], self.present[todo] = h, window, recall, present
        self.r[todo], self.engaged[todo] = r, engage > 0
        self.seen_at[todo] = self.position[todo]

    # ------------------------------------------------------------- action
    @torch.no_grad()
    def act(self, slots: torch.Tensor) -> dict:
        """Perceive, then run the engaged rows' actions as one batch. Returns tensors aligned with ``slots``."""
        self.perceive(slots)
        engaged = self.engaged[slots]
        rows = slots[engaged]
        n = len(slots)
        out = {'engaged': engaged, 'status': torch.full((n,), -1), 'reads': torch.zeros(n, dtype=torch.long),
               'logits': None, 'resolved': torch.zeros(n, dtype=torch.bool), 'action': None,
               'rows': engaged.nonzero()[:, 0]}
        if len(rows):
            tables = harp.Tables(self.keys[rows], self.mask[rows], self.pages[rows].long(), None)
            batch = {'h0': self.h0[rows], 'window': self.window[rows], 'recall': self.recall[rows],
                     'present': self.present[rows], 'r': self.r[rows], 'table': torch.arange(len(rows))}
            carry = self.si_state is not None and engine.persists(self.tower, self.options)
            if carry:
                batch['si_state'] = {k: v[rows] for k, v in self.si_state.items()}
            action = engine.act(self.tower, tables, batch, self.options, None, torch.Generator())
            if carry:
                for key, value in action['si_state'].items():
                    self.si_pending[key][rows] = value.detach().to(self.si_pending[key].dtype)
                self.si_has_pending[rows] = True
            at = out['rows']
            out['status'][at], out['reads'][at] = action['status'], action['reads']
            out['resolved'][at] = action['status'] == engine.RESOLVED
            out['logits'], out['action'] = action['logits'], action
        return out

    def advance(self, slots: torch.Tensor, bytes_: torch.Tensor) -> None:
        if self.si_state is not None:
            ready = slots[self.si_has_pending[slots]]
            for key in self.si_state:
                self.si_state[key][ready] = self.si_pending[key][ready]
            self.si_has_pending[ready] = False
        self.history[slots] = torch.cat((self.history[slots, 1:], self.byte[slots, None]), 1)
        self.byte[slots] = bytes_
        self.position[slots] += 1

    # ------------------------------------------------------------- the swarm contract
    def prepare(self, drones: list) -> dict:
        requests = None
        if self.runtime is not None:
            requests = {d: self.runtime.propose(d, 'relational') for d in drones}
            self.runtime.run(list(requests.values()))
        slots = torch.tensor([self.slot_of[d] for d in drones])
        got = self.act(slots)
        row_of = {int(i): k for k, i in enumerate(got['rows'].tolist())}
        action = got['action']
        out = {}
        for i, d in enumerate(drones):
            report = {'engaged': bool(got['engaged'][i]), 'status': None, 'reads': 0, 'ops': [], 'keys': []}
            native = None
            if i in row_of:
                k = row_of[i]
                report['status'] = ('resolved', 'unresolved', 'exhausted')[int(action['status'][k])]
                report['reads'] = int(action['reads'][k])
                report['ops'] = [o for o in action['ops'][k].tolist() if o >= 0]
                report['keys'] = action['keys'][k, :report['reads']].tolist()
                if report['status'] == 'resolved':
                    native = got['logits'][k:k + 1].clone()
            ticket, direct, _ = requests[d].result() if requests is not None else (None, None, None)
            out[d] = (ticket, direct if native is None else native, report)
        return out

    def commit(self, tickets: dict, bytes_: dict) -> None:
        if self.runtime is not None:
            commits = [self.runtime.commit(d, tickets[d], bytes_[d]) for d in tickets]
            self.runtime.run(commits)
            for c in commits:
                c.result()
        slots = torch.tensor([self.slot_of[d] for d in tickets])
        self.advance(slots, torch.tensor([bytes_[d] for d in tickets]))

    # ------------------------------------------------------------- accounting
    def private_bytes(self) -> int:
        per = [self.cells, self.tails, self.bank.state, self.bank.tags, self.bank.age, self.history, self.byte,
               self.position, self.keys, self.mask, self.pages, self.seen_at, self.h0, self.window, self.recall,
               self.present, self.engaged] + ([] if self.r is None else [self.r])
        return sum(t.element_size() * t[0].numel() if t.dim() else 0 for t in per)
