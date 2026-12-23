"""One drone: a ``TowerSession`` over a view of the shared tower with its own resident context.

The APRA evidence bank is built lazily: at first use, or just before the first
append or eviction, always from the admission pages, so it is bit-identical to
the bank the reference builds at admission. A drone that never recurs and never
changes its context builds none.

The session's contracts (single-use tickets, revisions, protected columns,
rejection accounting) are the predecessor's and are inherited unchanged. The
``lean_*`` methods perform the same bookkeeping around kernel results computed
in batches outside the session; the runtime calls them only when the matching
``can_*`` predicate holds and otherwise calls the reference method, which raises
and accounts for the rejection itself.
"""
from __future__ import annotations

import collections
import copy

import torch

from elpis_ooda.runtime import need
from elpis_tower.config import MAX_REASONING_HOPS
from elpis_tower.interfaces.candidates import OVERLAP
from ooda_dev.session import ActionTicket

from ..evidence import hop_transform
from ..session import RECENT_BYTES, TowerSession, _CoreView


class AuthorityBoundary:
    """One full authority revalidation per admission batch instead of one per drone.

    The revalidation verifies every parameter against the captured pins and
    value digests, so the re-capture the single-drone path performs afterwards
    would store identical pins and is skipped."""

    def __init__(self, tower):
        self.tower, self.depth = tower, 0

    def __enter__(self):
        if not self.depth:
            self.tower.authority.revalidate()
        self.depth += 1
        return self

    def __exit__(self, kind, value, trace):
        self.depth -= 1
        return False


class _Projected:
    """The HARP module with a precomputed query projection (for one resident read)."""

    training = False

    def __init__(self, harp, q):
        self._harp, self._q = harp, q

    def project_query(self, z):
        return self._q

    def __getattr__(self, name):
        return getattr(self._harp, name)


class DroneView:
    """The model surface one drone's session drives: the shared tower plus this drone's carrier."""

    def __init__(self, tower, carrier, boundary: AuthorityBoundary):
        self.tower, self.resident, self.harp, self._boundary = tower, carrier, tower.harp, boundary

    def __getattr__(self, name):
        return getattr(self.tower, name)

    def publish_resident(self, pages):
        need(self.tower.harp is not None and not self.tower.training,
             'resident publication requires frozen eval with HARP')
        with self._boundary:
            return self.resident.admit(self.tower.harp, pages, authority=self.tower.authority)

    def retire_resident(self):
        self.resident.retire()


class Recurrence:
    """``EvidenceRefiner.interpret`` for one drone, one hop per ``step`` (the ``Interpretation.forward`` loop)."""

    @torch.no_grad()
    def __init__(self, refiner, h: torch.Tensor, bank, hops, transform):
        model = refiner.interpretation
        hops = hops or refiner.hops
        z = h[:, None, :]
        position = bank.provider.end
        if z.shape != (1, 1, model.dim) or type(position) != int or type(hops) != int or not 1 <= hops <= MAX_REASONING_HOPS:
            raise ValueError('serial query/hop geometry')
        self.model, self.bank, self.hops, self.transform, self.position = model, bank, hops, transform, position
        self.z, self.address = z, model.head.coarse_query(z)
        self.visited: list = []
        self.seed = None
        self.done = False
        self._candidates = None

    @property
    def retrieved(self) -> bool:
        return self._candidates is not None

    @torch.no_grad()
    def step(self) -> bool:
        """One hop; returns True while further hops may follow."""
        return self.retrieve() and self.interpret()

    @torch.no_grad()
    def retrieve(self) -> bool:
        """The hop's address proposal and candidate read; False when no candidate is left."""
        provider = self.bank.provider
        latent = getattr(provider, 'latent_aware', False)
        c = (provider(self.seed, tuple(self.visited), self.z, self.address) if latent
             else provider(self.seed, tuple(self.visited))).to(self.z.device).check(self.position, self.model.vocab)
        if latent and any(int(at) in self.visited for at in c.starts.tolist()):
            raise ValueError('provider revisited address')
        c = c.without(self.visited)
        if not c.starts.numel():
            self.done = True
            return False
        self._candidates = c, provider.prior if latent else None
        return True

    @torch.no_grad()
    def interpret(self) -> bool:
        """The hop over the retrieved candidates."""
        c, prior = self._candidates
        self._candidates = None
        with hop_transform(self.transform):
            self.z, self.address, pick, _ = self.model._hop(self.z, self.address, self.bank.view, c, self.position,
                                                            False, prior)
        self.visited.append(int(c.starts[pick]))
        self.seed = c.tokens[pick, OVERLAP:].detach().cpu()
        self.done = len(self.visited) >= self.hops
        return not self.done

    @property
    def latent(self) -> torch.Tensor:
        return self.z[:, 0]

    @property
    def path(self) -> tuple:
        return tuple(self.visited)


class DroneSession(TowerSession):
    def __init__(self, view: DroneView, pool, *, temporal=None, profile: str = 'one', specialized: bool = False):
        super().__init__(view, 1, profile, temporal=temporal, specialized=specialized)
        self.pool = pool
        self._pending_evidence = None       # (admission pages, their content key) until the bank is built

    # ------------------------------------------------------------- evidence bank
    @property
    def has_evidence(self) -> bool:
        return self.resident_evidence is not None or self._pending_evidence is not None

    def materialize_evidence(self) -> None:
        # not after a weight transition: the reference's bank is stale then and never read
        if self._pending_evidence is not None and self._weight_generation == self.model.authority.generation:
            with torch.no_grad():
                self.resident_evidence = self.pool.evidence(self.model.evidence,
                                                            self.model.core.backbone.embed.weight,
                                                            self._pending_evidence)
            self._pending_evidence = None

    def _evidence_bank(self):
        self.materialize_evidence()
        need(self._pending_evidence is None, 'evidence bank stale: weight generation changed; re-admit')
        return super()._evidence_bank()

    def fork(self) -> 'DroneSession':
        """A session continuing from this one's state over a fork of its context (idle boundary only)."""
        need(self._pending is None, 'a pending action blocks forking')
        self._live()
        carrier = self.model.resident.fork()
        child = DroneSession.__new__(DroneSession)
        child.__dict__.update(self.__dict__)
        child.model = DroneView(self.model.tower, carrier, self.model._boundary)
        child.core = _CoreView(self.model.tower, self.core.specialized)
        state = copy.copy(self._s)
        state.cells, state.tails = [c.clone() for c in self._s.cells], [t.clone() for t in self._s.tails]
        if getattr(state, 'history', None) is not None:
            state.history = state.history.clone()
        child._s = state
        child._h = None if self._h is None else self._h.clone()
        child.recent = bytearray(self.recent)
        child.rejection_log = collections.deque(self.rejection_log, maxlen=self.rejection_log.maxlen)
        if self.resident_evidence is not None:
            child.resident_evidence = self.resident_evidence.fork(carrier)
        if self._pending_evidence is not None:
            child._pending_evidence = (self._pending_evidence[0], carrier)     # the same admitted pages
        return child

    def ingest_resident(self, data: bytes) -> int:
        self.materialize_evidence()         # before the append: admission pages stay their own batch
        return super().ingest_resident(data)

    def evict_oldest(self, count: int) -> int:
        self.materialize_evidence()
        return super().evict_oldest(count)

    def revisions(self):
        report = super().revisions()
        if self._pending_evidence is not None:
            report['evidence_pages_encoded'] = self._pending_evidence[0]     # as built at admission
        return report

    def retire(self):
        evidence = self.resident_evidence
        super().retire()                    # raises, keeping everything, while an action is pending
        self._pending_evidence = None
        if evidence is not None:
            evidence.close()

    # ------------------------------------------------------------- predicates
    def live(self) -> bool:
        carrier = self.model.resident
        return not self.closed and carrier.pages is not None and carrier.generation == self.model_resident_generation()

    def can_prepare(self) -> bool:
        return self.live() and self._pending is None and self._h is not None and not self._has_code

    def can_refine(self) -> bool:
        ev = self.evidence
        return (self.live() and self._pending is None and ev is not None
                and ev.context_revision == self.resident_context_revision
                and ev.address_epoch == self.model.resident.address_epoch
                and ev.weight_generation == self.model.authority.generation)

    def can_commit(self, ticket, byte: int) -> bool:
        return (self.live() and isinstance(ticket, ActionTicket) and not ticket.used and ticket is self._pending
                and ticket.weight_generation == self.model.authority.generation
                and ticket.decision_revision == self.decision_revision
                and (not ticket.evidence_bound
                     or (ticket.context_revision == self.resident_context_revision
                         and ticket.address_epoch == self.model.resident.address_epoch))
                and 0 <= byte <= 255)

    def publication(self):
        """The publication a commit or ingress boundary would consume now (``_temporal_boundary``)."""
        p = None if self.temporal is None else self.temporal.latest()
        return None if p is None or p.sequence <= self._consumed_publication else p

    # ------------------------------------------------------------- batched transactions
    def _require(self, operation: str, ok: bool, message: str) -> None:
        if not ok:
            self.rejections += 1
            self.rejection_log.append((operation, message))
            raise RuntimeError(message)

    def _consume(self, publication) -> None:
        if publication is not None:
            self._consumed_publication = publication.sequence
            self.conditionings += 1

    def _advance_state(self, cells, tails, history, count: int):
        state = copy.copy(self._s)
        state.cells, state.tails = [cells], [tails]
        state.position = self._s.position + count
        if history is not None:
            state.history = history
        return state

    def lean_prepare(self, finite: bool):
        """``prepare`` after the batched canonical decision."""
        self._require('prepare', finite, 'finite logits')
        self.corrections += int(self.profile == 'fixed')
        self.decision_revision += 1
        self._pending = ActionTicket(object(), self._ticket_serial, self.decision_revision,
                                     self.model.authority.generation, self.resident_context_revision,
                                     self.model.resident.address_epoch, False)
        self._ticket_serial += 1
        return self._pending

    def lean_prepare_refined(self, finite: bool):
        self._require('prepare_refined', finite, 'finite logits')
        self.refined_preparations += 1
        self.decision_revision += 1
        return self._issue(True)

    def lean_prepare_recurrent(self, finite: bool, path: tuple):
        self._require('prepare_recurrent', finite, 'finite logits')
        self.recurrent_preparations += 1
        self.decision_revision += 1
        ticket = self._issue(True)
        self.last_evidence_path = path
        return ticket

    def lean_commit(self, ticket, byte: int, h, cells, tails, history, finite: bool, protected: bool, publication):
        """``commit`` after the batched canonical ERSA step."""
        self._require('commit', finite, 'commit state')
        self._require('commit', protected, 'protected columns')
        self._s, self._h, self._pending = self._advance_state(cells, tails, history, 1), h, None
        self.commits += 1
        ticket.used = True
        self.evidence = None
        self.action_revision += 1
        self.orientation_revision += 1
        self._consume(publication)
        self.recent.append(byte)
        del self.recent[:-RECENT_BYTES]

    def lean_admit(self, data: bytes, h, cells, tails, history, finite: bool, publication):
        """The orientation half of ``observe_external`` after the batched chunked encode."""
        self._require('admit', finite, 'admission state')
        self._s, self._h = self._advance_state(cells, tails, history, len(data)), h
        self._last_id += 1
        self.admissions += 1
        self.observed += len(data)
        self.orientation_revision += 1
        self._consume(publication)
        self.recent.extend(data)
        del self.recent[:-RECENT_BYTES]

    def publish_initial(self, pages) -> None:
        """The resident half of ``admit_initial``."""
        need(not self.closed and getattr(self, '_resident_generation', None) is None and self.position == 0,
             'initial admission only')
        self._resident_generation = self.model.publish_resident(pages)

    def adopt_initial(self, prefix: torch.Tensor, h, cells, tails, history, publication) -> int:
        """The bookkeeping of ``admit_initial`` for a prefix state computed one byte at a time outside."""
        count = prefix.numel()
        if count:
            self._s, self._h = self._advance_state(cells, tails, history, count), h
            self._last_id = count - 1
            self.admissions += count
            self.observed += count
        self.orientation_revision += count
        self._consume(publication)
        self._weight_generation = self.model.authority.generation
        self._remember(prefix.long())
        if self.model.evidence is not None:
            self._pending_evidence = self.model.resident.evidence_source()
        self.full_context_admissions += 1
        return self._resident_generation

    def observe_projected(self, prefix, cursor: int, q: torch.Tensor):
        """``observe`` with the query projection computed in a batch."""
        view = self.model
        view.harp = _Projected(view.tower.harp, q)
        try:
            return self.observe(prefix, cursor=cursor)
        finally:
            view.harp = view.tower.harp
