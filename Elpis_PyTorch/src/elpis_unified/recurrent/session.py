"""An opt-in session that acts through the dependency-driven control executor (R14 memory underneath)."""
from __future__ import annotations

import collections
import itertools

import torch

from elpis_ooda.runtime import need

from ..relational.memory_session import MemorySession, OrientationProposal
from ..session import _accounted
from . import core, executor
from .events import Ledger
from .kernels import ControlKernels
from .service import ResidentReadService

_IDS = itertools.count(1)


class ControlState:
    """The control behaviour of a session or a swarm drone: the counted read service, the proposal ledger, the
    staged action and the orientation revision."""

    def _control_setup(self) -> None:
        need(getattr(self.model.relational, 'control', None) is not None, 'attach the control adapters first')
        self.reads = ResidentReadService(self)
        self.control_ledger = Ledger(next(_IDS))
        self.control_counters = collections.Counter()
        self.revision_hook = None               # diagnostics only: replaces a proposed orientation delta
        self._staged = None
        self.last_report = None

    def _value(self, config, source: int, window: list, h: torch.Tensor, staging):
        """A 'retrieved' memory value is read through the counted service (never a hidden lookup)."""
        if source != 2:
            return super()._value(config, source, window, h, staging)
        if not config.value_retrieval:
            return None
        u = core.query(self.model, core.local_address(self.model, h[:, 0]))
        result = self.reads.request('memory', u, self.reads.revisions())
        if result is None or not result.found:
            return None
        staging.counters['value_retrievals'] += 1
        return self.model.core.backbone.embed.weight[result.value_byte] * config.value_gain

    def _revise(self, raw: torch.Tensor) -> torch.Tensor:
        """R14's validated, capped orientation revision (the external position and recurrence are unchanged)."""
        proposal = OrientationProposal('decide', self.memory_revisions(), self.memory_sequence + 1, raw)
        ok, why = self.apply_orientation(proposal)
        need(ok, f'orientation revision rejected: {why}')
        return self._h

    def _issue_control(self, staged):
        ticket = self.finish_relational({'hops': staged.reads, 'stimulus': None, 'pending': None}, staged.finite)
        self._staged, self.last_report = staged, staged.report
        return ticket

    def _publish_staged(self, staged) -> None:
        for value, tags in staged.publications:
            self.register.publish(value, tags)
        if staged.reads:
            self.control_counters['actions_with_reads'] += 1

    def _drop_staged(self) -> None:
        staged, self._staged = self._staged, None
        if staged is not None and staged.report['revisions']:
            self._h = staged.h_before            # the revision belonged to the discarded action
            self.orientation_revision += 1


class ControlSession(ControlState, MemorySession):
    def __init__(self, tower, *, temporal=None, publish_temporal: bool = True, profile: str = 'one',
                 specialized: bool = False):
        MemorySession.__init__(self, tower, temporal=temporal, publish_temporal=publish_temporal, profile=profile,
                               specialized=specialized)
        self.kernels = ControlKernels(tower, exact=True, graph='traced' if specialized else 'eager')
        self.core.backbone.kernels = self.kernels
        self._control_setup()

    @_accounted
    def prepare_relational(self):
        """One action: ``(ticket, logits, report)``. Nothing is published until the ticket commits."""
        self._live()
        need(self._pending is None, 'pending boundary')
        need(self._h is not None and len(self._h) == 1, 'an action requires an admitted single stream')
        staged = self._drive(executor.control_pass(self))
        ticket = self._issue_control(staged)
        return ticket, staged.logits, staged.report

    def commit(self, ticket, b):
        staged = self._staged if ticket is self._pending else None
        out = super().commit(ticket, b)
        if staged is not None:
            self._publish_staged(staged)
        self._staged = None
        return out

    def discard(self, ticket):
        out = super().discard(ticket)
        self._drop_staged()
        return out

    @_accounted
    def deliberate(self) -> dict:
        """Internal progress without a byte: reads, refinement, revision and publications; no ticket."""
        self._live()
        need(self._pending is None, 'deliberation at action boundaries only')
        need(self._h is not None, 'nothing to deliberate on')
        staged = self._drive(executor.control_pass(self, deliberate=True))
        self._publish_staged(staged)
        self.control_counters['deliberations'] += 1
        return staged.report

    # ------------------------------------------------------------- persistence
    def control_snapshot(self) -> dict:
        return {'memory': self.memory_snapshot(), 'register': self.register.copy(),
                'counters': self.control_counters.copy(), 'ledger': self.control_ledger.copy(self.control_ledger.session),
                'orientation_revision': self.orientation_revision}

    def control_restore(self, snapshot: dict) -> None:
        self.memory_restore(snapshot['memory'])
        self.register = snapshot['register'].copy()
        self.control_counters = snapshot['counters'].copy()
        sequence = self.control_ledger.sequence              # sequence numbers are never reused
        self.control_ledger = snapshot['ledger'].copy(self.control_ledger.session)
        self.control_ledger.sequence = max(sequence, self.control_ledger.sequence)
