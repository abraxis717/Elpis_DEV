"""Relational execution in the shared swarm runtime.

One frozen tower and one instance of each faculty substrate serve every drone;
each drone owns its recurrent state, register, pending proposal and context. A
relational action runs the same pass as ``RelationalSession``; its requests are
batched with the ready requests of other drones (``relational-orient``,
``relational-hop``, ``relational-act``), and drones that act directly, refine once
or twice, or only deliberate advance independently. The R11 runtime is inherited
unchanged for every other policy and request.
"""
from __future__ import annotations

import collections

import torch

from elpis_ooda.runtime import need

from ..swarm.drone import DroneSession
from ..swarm.runtime import Op, RuntimeConfig, SwarmRuntime, _Failure
from .kernels import RelationalKernels
from .session import RelationalCore, RelationalPass


class RelationalDroneSession(RelationalPass, DroneSession):
    """A swarm drone that can act relationally."""

    def __init__(self, view, pool, *, temporal=None, profile: str = 'one', publish_temporal: bool = True):
        DroneSession.__init__(self, view, pool, temporal=temporal, profile=profile)
        self.core = RelationalCore(view.tower, False)
        self._relational_init(publish_temporal)

    def fork(self) -> 'RelationalDroneSession':
        child = DroneSession.fork(self)
        child.register = self.register.copy()
        child.relational_counters = collections.Counter(self.relational_counters)
        child.core = RelationalCore(self.model.tower, False)
        child.latent_position = self.latent_position
        for name in ('geometry_readout', 'pending_stimulus', 'pending_latent'):
            value = getattr(self.core.backbone, name)
            if isinstance(value, tuple):
                value = tuple(None if v is None else v.clone() for v in value)
            setattr(child.core.backbone, name, value if value is None or isinstance(value, tuple)
                    else value.clone())
        return child

    # ------------------------------------------------------------- conditioning outside the session
    @torch.no_grad()
    def conditioned_geometry(self, signal: float) -> torch.Tensor:
        """The addressed geometric state right after ``signal`` conditions the current state (the kernels
        condition batched states; the single session records this at its conditioning boundary)."""
        tower = self.model.tower
        state = tower.new_state(1)
        state.cells = [self._s.cells[0].clone()]
        tower.condition(state, torch.tensor([signal], dtype=torch.float32, device=state.cells[0].device))
        return tower.geometry.addressed(state.cells[0]).flatten(1).clone()

    def adopt_initial(self, prefix, h, cells, tails, history, publication):
        if publication is not None and prefix.numel():
            self.core.backbone.geometry_readout = self.conditioned_geometry(publication.signal)
        return super().adopt_initial(prefix, h, cells, tails, history, publication)

    def revisions(self):
        report = super().revisions()
        report.update(self.relational_report())
        return report


class RelationalSwarmRuntime(SwarmRuntime):
    session_class = RelationalDroneSession

    def __init__(self, tower, config: RuntimeConfig | None = None):
        need(tower.relational is not None, 'the tower has no relational substrate')
        super().__init__(tower, config)
        self.relational_kernels = RelationalKernels(tower, exact=self.config.exact,
                                                    graph='eager' if self.config.graph == 'eager' else 'traced')

    # ------------------------------------------------------------- requests
    def deliberate(self, drone_id: int, *, deadline_us=None):
        """Internal evolution (retrieval, refinement, publication) without a byte; nothing is committed."""
        return self._submit(drone_id, 'deliberate', deadline_us=deadline_us)

    def evolve(self, drone_id: int, *, reflect: bool = False, deadline_us=None):
        """Internal evolution without a byte (``RelationalSession.evolve``); nothing is committed."""
        return self._submit(drone_id, 'evolve', reflect, deadline_us=deadline_us)

    def observe_relational(self, drone_id: int, data: bytes, *, deadline_us=None):
        """Independent observation processing: admit bytes one at a time, publishing each position."""
        return self._submit(drone_id, 'observe_relational', bytes(data), deadline_us=deadline_us)

    # ------------------------------------------------------------- programs
    def _forward(self, generator):
        value = None
        while True:
            try:
                kind, data = generator.send(value)
            except StopIteration as stop:
                return stop.value
            value = yield Op((f'relational-{kind}',), data)

    def _program(self, drone, request):
        s = drone.session
        if request.kind == 'evolve':
            return (yield from self._forward(s.internal_evolution(request.args[0])))
        if request.kind == 'deliberate':
            s._live()
            need(s._pending is None, 'deliberation at action boundaries only')
            need(s._h is not None, 'nothing to deliberate on')
            before = s.register.publications
            plan = yield from self._forward(s.relational_pass())
            s.relational_counters['deliberations'] += 1
            return {'hops': plan['hops'], 'pages': plan['pages'], 'published': s.register.publications - before}
        if request.kind == 'observe_relational':
            need(s._pending is None, 'external input is admitted at action boundaries only')
            for byte in request.args[0]:
                yield from self._observe_external(drone, bytes((byte,)), False)
                yield from self._forward(s.relational_pass())
            return len(request.args[0])
        return (yield from super()._program(drone, request))

    def _propose(self, drone, policy, prefix, cursor, tau, hops):
        if policy != 'relational':
            return (yield from super()._propose(drone, policy, prefix, cursor, tau, hops))
        s = drone.session
        s._live()
        need(s._pending is None, 'pending boundary')
        need(s._h is not None and len(s._h) == 1, 'relational action requires an admitted single stream')
        plan = yield from self._forward(s.relational_pass())
        logits, finite = yield Op(('relational-act',), plan['inputs'])
        ticket = s.finish_relational(plan, finite)
        return ticket, logits, 'relational'

    def _commit(self, drone, ticket, byte):
        s = drone.session
        if s.can_commit(ticket, byte):
            yield from self._forward(s.internal_transition())     # precedes the committed byte's step
        if s.core.backbone.pending_stimulus is not None:          # the stimulated step runs in the session
            s.commit(ticket, torch.tensor([[byte]], dtype=torch.long))
            drone.committed += 1
            return
        publication = s.publication() if s.can_commit(ticket, byte) else None
        geometry = None if publication is None else s.conditioned_geometry(publication.signal)
        yield from super()._commit(drone, ticket, byte)
        if geometry is not None:
            s.core.backbone.geometry_readout = geometry

    def _observe_external(self, drone, data, resident):
        s = drone.session
        if isinstance(data, (bytes, bytearray)) and data:
            yield from self._forward(s.internal_transition())
        if s.core.backbone.pending_stimulus is not None:
            return s.observe_external(data, resident=resident)
        publication = s.publication() if isinstance(data, (bytes, bytearray)) and data else None
        geometry = None if publication is None else s.conditioned_geometry(publication.signal)
        added = yield from super()._observe_external(drone, data, resident)
        if geometry is not None and s._consumed_publication == publication.sequence:
            s.core.backbone.geometry_readout = geometry
        return added

    def _execute(self, key, ops: list) -> list:
        if not key[0].startswith('relational-'):
            return super()._execute(key, ops)
        try:
            return getattr(self.relational_kernels, key[0].split('-', 1)[1])([op.data for op in ops])
        except Exception as exc:
            if len(ops) == 1:
                return [_Failure(exc)]
            self.counters['batch_isolation'] += 1          # isolate the faulty drone
            return [self._execute(key, [op])[0] for op in ops]
