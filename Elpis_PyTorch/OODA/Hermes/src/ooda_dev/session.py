"""Real Session ownership for the consolidated candidate.

Subclasses the canonical ``elpis_ooda.runtime.Session`` so admission, the
exactly-once commit, protected-coordinate preservation and the serialized
owner semantics remain the qualified canonical arithmetic. Adds, without
modifying canonical behavior:

* Explicit revision model: weight_generation, orientation_revision,
  decision_revision, action_revision, resident context_revision, address epoch,
  committed position.
* Single-use, revision-bound ``ActionTicket`` issuance. Tickets are produced
  ONLY by the validated prepare paths; no caller publishes an action by
  assigning private Session fields through the public interface. (Direct
  private-attribute access remains an acknowledged Python escape hatch,
  documented in ARCHITECTURE.md.)
* Resident Observe: bounded carrier readout producing evidence tagged with its
  resident context revision and address epoch; observation never advances the
  committed byte position.
* Refined preparation: anchored APRA evidence-conditioned decision hypotheses
  (DECISIONS.md item 8 keeps this experimental until utility is measured).
* Exception safety: a failed commit leaves no partial advancement because the
  canonical commit validates the cloned state before publication; failed
  resident reads expose no partially initialized evidence.
* Retirement invalidates derived publications and pending capabilities; stale
  capabilities are rejected, not silently re-bound.
"""
from __future__ import annotations

import torch

from elpis_ooda.runtime import Session, need


class ActionTicket:
    """Single-use action authority bound to explicit revisions."""

    __slots__ = ('serial', 'decision_revision', 'weight_generation', 'context_revision',
                 'address_epoch', 'evidence_bound', 'used', '_raw')

    def __init__(self, raw, serial, decision_revision, weight_generation,
                 context_revision, address_epoch, evidence_bound):
        self._raw = raw
        self.serial = serial
        self.decision_revision = decision_revision
        self.weight_generation = weight_generation
        self.context_revision = context_revision
        self.address_epoch = address_epoch
        self.evidence_bound = evidence_bound
        self.used = False

    def note(self):
        return {'serial': self.serial, 'decision_revision': self.decision_revision,
                'weight_generation': self.weight_generation, 'context_revision': self.context_revision,
                'address_epoch': self.address_epoch, 'evidence_bound': self.evidence_bound,
                'used': self.used}


class Evidence:
    """A bounded resident evidence product with explicit dependency tags."""

    __slots__ = ('code', 'selection', 'context_revision', 'address_epoch', 'weight_generation', 'cursor')

    def __init__(self, code, selection, context_revision, address_epoch, weight_generation, cursor):
        self.code = code
        self.selection = selection
        self.context_revision = context_revision
        self.address_epoch = address_epoch
        self.weight_generation = weight_generation
        self.cursor = cursor

    def note(self):
        return {'selection': self.selection, 'context_revision': self.context_revision,
                'address_epoch': self.address_epoch, 'weight_generation': self.weight_generation,
                'cursor': self.cursor}


class OODASession(Session):
    """Canonical serialized owner plus explicit revisions, tickets and resident operations."""

    def __init__(self, model, batch=1, profile='one'):
        need(model.harp is not None, 'OODASession requires the unified model with HARP')
        super().__init__(model.core, batch, profile)
        self.model = model
        self.closed = False
        self.orientation_revision = 0
        self.decision_revision = 0
        self.action_revision = 0
        self.evidence = None
        self._ticket_serial = 0
        self.observe_calls = 0
        self.refined_preparations = 0

    # ------------------------------------------------------------- liveness
    @property
    def resident_context_revision(self):
        return self.model.resident.context_revision

    @property
    def hidden(self):
        """Current recurrent hidden state (batch,128); None before first admission."""
        return self._h

    def _live(self):
        need(not self.closed, 'session retired')
        c = self.model.resident
        need(c.pages is not None, 'no resident context')
        need(c.generation == self.model_resident_generation(), 'stale session generation')

    def model_resident_generation(self):
        # The session binds to the carrier generation at initial publication.
        return getattr(self, '_resident_generation', None)

    # ------------------------------------------------------------- admission
    @torch.no_grad()
    def admit(self, packet_id, x, code=None):
        """Canonical external admission at an explicit boundary, with authority revalidation."""
        self._live()
        self.model.authority.revalidate()
        super().admit(packet_id, x, code)
        self.orientation_revision += 1

    @torch.no_grad()
    def admit_initial(self, pages, prefix):
        """Initial publication: resident HARP once, then canonical prefix admission."""
        need(not self.closed and getattr(self, '_resident_generation', None) is None and self.position == 0,
             'initial admission only')
        gen = self.model.publish_resident(pages)
        self._resident_generation = gen
        for i in range(prefix.numel()):
            super().admit(i, prefix[i:i + 1].long().reshape(1, 1))
        self.orientation_revision += prefix.numel()
        return gen

    # ------------------------------------------------------------- resident Observe
    @torch.no_grad()
    def observe(self, prefix, cursor=24, requested=True):
        """Bounded resident query. Publishes tagged evidence; never advances position.

        Production does not reject on stale prior evidence: a fresh observation
        simply supersedes it. Staleness is enforced at consumption
        (prepare_refined) and at commitment, where dependency tags are checked.
        """
        self._live()
        need(requested is True, 'unrequested Observe')
        need(self._pending is None, 'observe during a pending action')
        c = self.model.resident
        selection, code = c.read(self.model.harp, prefix, self._h, generation=c.generation,
                                 requested=True, cursor=cursor, authority=self.model.authority)
        self.evidence = Evidence(code, selection, c.context_revision, c.address_epoch,
                                 self.model.authority.generation, cursor)
        self.observe_calls += 1
        return selection

    # ------------------------------------------------------------- preparation
    def _issue(self, evidence_bound):
        raw = object()
        self._pending = ActionTicket(raw, self._ticket_serial, self.decision_revision,
                                     self.model.authority.generation, self.resident_context_revision,
                                     self.model.resident.address_epoch, evidence_bound)
        self._ticket_serial += 1
        return self._pending

    @torch.no_grad()
    def prepare(self):
        """Canonical decision hypothesis (no resident evidence). Issues one ticket."""
        self._live()
        need(self._pending is None, 'pending boundary')
        raw_logits_ticket, logits = super().prepare()
        # super().prepare() bound a raw object ticket; replace with the validated wrapper.
        self.decision_revision += 1
        self._pending = ActionTicket(raw_logits_ticket, self._ticket_serial, self.decision_revision,
                                     self.model.authority.generation, self.resident_context_revision,
                                     self.model.resident.address_epoch, False)
        self._ticket_serial += 1
        return self._pending, logits

    @torch.no_grad()
    def prepare_refined(self):
        """Evidence-conditioned anchored hypothesis. Requires a current observation."""
        self._live()
        need(self._pending is None, 'pending boundary')
        ev = self.evidence
        need(ev is not None, 'no resident evidence; observe first')
        need(ev.context_revision == self.resident_context_revision, 'stale evidence: resident context changed')
        need(ev.address_epoch == self.model.resident.address_epoch, 'stale evidence: address epoch changed')
        need(ev.weight_generation == self.model.authority.generation, 'stale evidence: weight generation changed')
        from .apra import refine_state
        z = refine_state(self.model.core, self._h, ev.code)
        logits = self.model.read(z)
        need(torch.isfinite(logits).all(), 'finite logits')
        self.refined_preparations += 1
        self.decision_revision += 1
        self._issue(True)
        return self._pending, logits.clone()

    # ------------------------------------------------------------- discard / commit
    def _validate_ticket(self, ticket):
        need(isinstance(ticket, ActionTicket), 'a validated ActionTicket is required')
        need(not ticket.used, 'ticket already used')
        need(ticket is self._pending, 'stale ticket')
        need(ticket.weight_generation == self.model.authority.generation, 'ticket weight generation stale')
        need(ticket.decision_revision == self.decision_revision, 'ticket decision revision stale')
        if ticket.evidence_bound:
            need(ticket.context_revision == self.resident_context_revision, 'ticket resident context stale')
            need(ticket.address_epoch == self.model.resident.address_epoch, 'ticket address epoch stale')

    def discard(self, ticket):
        self._live()
        self._validate_ticket(ticket)
        super().discard(ticket)
        self.evidence = None
        self.decision_revision += 1

    @torch.no_grad()
    def commit(self, ticket, b):
        """Exactly-once action commitment. Canonical state advance; feedback only after commit."""
        self._live()
        self._validate_ticket(ticket)
        super().commit(ticket, b)
        ticket.used = True
        self.evidence = None
        self.action_revision += 1
        self.orientation_revision += 1

    # ------------------------------------------------------------- lifecycle
    @torch.no_grad()
    def reset_active(self):
        """Explicit new-request boundary: zero associative content, keep protected storage."""
        self._live()
        self.core.backbone.reset_active(self._s)
        self._h = None
        self.evidence = None
        self.orientation_revision += 1

    def retire(self):
        """Retire the session and its resident context. Stale capabilities are rejected."""
        need(self._pending is None, 'a pending action blocks retirement')
        self.closed = True
        self.evidence = None
        self._resident_generation = None
        self.model.retire_resident()

    # ------------------------------------------------------------- diagnostics
    def revisions(self):
        return {
            'weight_generation': self.model.authority.generation,
            'orientation_revision': self.orientation_revision,
            'decision_revision': self.decision_revision,
            'action_revision': self.action_revision,
            'resident_context_revision': self.resident_context_revision,
            'address_epoch': self.model.resident.address_epoch,
            'position': self.position,
            'admissions': self.admissions,
            'commits': self.commits,
            'discards': self.discards,
            'observes': self.observe_calls,
            'refined_preparations': self.refined_preparations,
        }

    def state_bytes(self):
        return super().state_bytes()