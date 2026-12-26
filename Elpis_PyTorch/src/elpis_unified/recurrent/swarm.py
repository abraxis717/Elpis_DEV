"""Control actions for swarm drones: the same executor, its kernel requests batched over ready drones by kind
and geometry (independent of depth: a sixteen-read drone never makes a direct one wait for its rounds)."""
from __future__ import annotations

import collections

from elpis_ooda.runtime import need

from ..relational.memory_swarm import MemoryDroneSession, MemorySwarmRuntime
from . import executor
from .kernels import ControlKernels
from .session import _IDS, ControlState


class ControlDroneSession(ControlState, MemoryDroneSession):
    def __init__(self, view, pool, *, temporal=None, profile: str = 'one', publish_temporal: bool = True):
        MemoryDroneSession.__init__(self, view, pool, temporal=temporal, profile=profile,
                                    publish_temporal=publish_temporal)
        self._control_setup()

    def fork(self) -> 'ControlDroneSession':
        child = MemoryDroneSession.fork(self)
        child.reads = self.reads.copy(child)
        child.control_ledger = self.control_ledger.copy(next(_IDS))
        child.control_counters = collections.Counter(self.control_counters)
        child._staged = None
        return child

    def discard(self, ticket):
        out = super().discard(ticket)
        self._drop_staged()
        return out


class ControlSwarmRuntime(MemorySwarmRuntime):
    session_class = ControlDroneSession

    def __init__(self, tower, config=None):
        need(getattr(tower.relational, 'control', None) is not None, 'attach the control adapters first')
        super().__init__(tower, config)
        self.relational_kernels = ControlKernels(tower, exact=self.config.exact,
                                                 graph='eager' if self.config.graph == 'eager' else 'traced')

    def _propose(self, drone, policy, prefix, cursor, tau, hops):
        if policy != 'relational':
            return (yield from super()._propose(drone, policy, prefix, cursor, tau, hops))
        s = drone.session
        s._live()
        need(s._pending is None, 'pending boundary')
        need(s._h is not None and len(s._h) == 1, 'an action requires an admitted single stream')
        staged = yield from self._forward(executor.control_pass(s))
        ticket = s._issue_control(staged)
        return ticket, staged.logits, 'relational'

    def _commit(self, drone, ticket, byte):
        s = drone.session
        staged = s._staged if ticket is s._pending else None
        yield from super()._commit(drone, ticket, byte)
        if staged is not None:
            s._publish_staged(staged)
        s._staged = None

    def _program(self, drone, request):
        s = drone.session
        if request.kind == 'deliberate':
            s._live()
            need(s._pending is None, 'deliberation at action boundaries only')
            need(s._h is not None, 'nothing to deliberate on')
            staged = yield from self._forward(executor.control_pass(s, deliberate=True))
            s._publish_staged(staged)
            s.control_counters['deliberations'] += 1
            return staged.report
        need(request.kind != 'observe_relational', 'observe bytes, then deliberate')
        return (yield from super()._program(drone, request))
