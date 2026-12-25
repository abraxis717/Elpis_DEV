"""Explicit memory in the shared swarm runtime (R14).

One frozen tower and one controller serve every drone; each drone's explicit memory is a column slice of its
own ERSA state, with its own revisions. A commit advances the byte in the shared batched ERSA step, then the
controller is evaluated for the ready drones together (``relational-memory``, exact arithmetic) and each drone
validates and commits its own operations. Admission and observation run through the drone's session, byte by byte where
the policy shares columns. The operator calls of ready drones run in batches (``relational-memory_apply`` and
``relational-memory_read``), whatever byte or stage each drone is at. The override policy commits serially
(its protect gate belongs to one drone).
"""
from __future__ import annotations

import collections

import torch

from elpis_ooda.runtime import need

from .memory_session import MemoryControl, _MemoryCore
from .swarm import RelationalDroneSession, RelationalSwarmRuntime


class MemoryDroneSession(MemoryControl, RelationalDroneSession):
    """A swarm drone with explicit memory."""

    rates = None

    def __init__(self, view, pool, *, temporal=None, profile: str = 'one', publish_temporal: bool = True):
        RelationalDroneSession.__init__(self, view, pool, temporal=temporal, profile=profile,
                                        publish_temporal=publish_temporal)
        self._memory_setup(view.tower, False, None)

    def fork(self) -> 'MemoryDroneSession':
        child = RelationalDroneSession.fork(self)
        child.core = _MemoryCore(self.model.tower, False, child)
        child.core.backbone.geometry_readout = self.core.backbone.geometry_readout
        child.memory_counters = collections.Counter(self.memory_counters)
        child.memory_log = collections.deque(self.memory_log, maxlen=self.memory_log.maxlen)
        child.protect = None if self.protect is None else self.protect.clone()
        child.orientation_window = list(self.orientation_window)
        child.trace_window = [list(t) for t in self.trace_window]
        child._staging = None
        return child

    def admit_prefix(self, values: torch.Tensor, publication) -> None:
        """This drone's own initial admission: the byte steps and memory steps of ``admit_initial``, byte by byte
        as canonical."""
        count = len(values)
        state = self._clone()
        view = self.core.backbone
        h = None
        with self._memory_boundary():
            view.pending_signal = None if publication is None else publication.signal
            try:
                for at in range(count):
                    h = view.encode(values[at:at + 1].reshape(1, 1), state)[:, -1]
            finally:
                view.pending_signal = None
        need(count == 0 or bool(torch.isfinite(h).all() and torch.isfinite(state.cells[0]).all()), 'admission state')
        if count:
            self.adopt_initial(values, h, state.cells[0], state.tails[0], getattr(state, 'history', None),
                               publication)
        else:
            self.adopt_initial(values, None, None, None, None, publication)

    def memory_request(self, byte: int) -> tuple:
        """The controller inputs for the byte just committed."""
        embed = self.model.core.backbone.embed.weight
        previous = self.recent[-2] if len(self.recent) > 1 else None
        current = embed[byte][None, None]
        return (self._h[:, None], current,
                torch.zeros_like(current) if previous is None else embed[previous][None, None])

    def memory_after(self, byte: int, out: dict):
        """This drone's operations for the committed byte, with the controller outputs computed in a batch: a
        generator of operator calls whose results the runtime sends back. The staged state is published when it
        finishes, and discarded if it fails."""
        state = self._clone()
        with self._memory_boundary(committed=1):
            yield from self._memory_steps(state, self._h[:, None], byte, out)
        self._s = state


class MemorySwarmRuntime(RelationalSwarmRuntime):
    session_class = MemoryDroneSession

    def _admit_prefixes(self, sessions: list) -> None:
        for session, prefix in sessions:
            need(isinstance(prefix, torch.Tensor) and prefix.device.type == 'cpu', 'byte packet')
            values = prefix.long().reshape(-1)
            need(not len(values) or (0 <= int(values.min()) and int(values.max()) < 256), 'byte packet')
            session.admit_prefix(values, session.publication())

    def _commit(self, drone, ticket, byte):
        s = drone.session
        if self.tower.relational.config.memory.policy == 'override' or not s.can_commit(ticket, byte):
            s.commit(ticket, torch.tensor([[byte]], dtype=torch.long, device='cpu'))   # byte packets are host data
            drone.committed += 1
            return
        yield from super()._commit(drone, ticket, byte)
        out = yield from self._forward_memory(s.memory_request(byte))
        yield from self._operations(s.memory_after(byte, out))

    def _forward_memory(self, request):
        from ..swarm.runtime import Op
        out = yield Op(('relational-memory',), request)
        return out

    def _operations(self, steps):
        from ..swarm.runtime import Op
        result = None
        while True:
            try:
                name, args = steps.send(result)
            except StopIteration:
                return
            try:
                result = yield Op((f'relational-memory_{name}',), args)
            except Exception as exc:
                steps.throw(exc)                       # the drone's staged operations are discarded

    def _observe_external(self, drone, data, resident):
        yield from ()
        return drone.session.observe_external(data, resident=resident)
