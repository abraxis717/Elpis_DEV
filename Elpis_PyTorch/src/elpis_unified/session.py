"""Dependency-driven OODA session over the unified tower.

``TowerSession`` is a successor of the qualified ``ooda_dev.OODASession``:
exactly-once tickets, protected-coordinate conservation, explicit revisions and
resident Observe are inherited. It adds

* routing of orientation and decision through the tower (lexical fusion and any
  modulation the tower owns) by handing the conserved ``Session`` arithmetic a
  view of the tower instead of the bare core;
* a per-action dependency graph (``hypothesize``): only the products the chosen
  policy consumes are computed, and side work is scheduled as independent jobs;
* bounded incremental observation of new external input at action boundaries;
* resident APRA evidence recurrence over exact bytes, with an address bank built
  once at admission and extended with appended pages only;
* temporal conditioning: the latest valid publication of a ``TemporalChannel``
  is consumed once, at the next commit or ingress boundary, as protected
  replacement of the ERSA state; no publication means no change, and the byte
  path never waits for the temporal lane;
* counters for admissions, observations, retrievals, revisions, commitments and
  rejected (stale, repeated or out-of-boundary) operations.

There is no Observe -> Orient -> Decide -> Act barrier: a direct action uses the
committed orientation alone, and full-context page encoding happens at initial
admission only. One session owns the model's resident context.

Two behaviours are deliberately stricter or safer than the predecessor:
``reset_active`` refuses while an action is pending, and a pending ticket made
stale by a context or weight change can still be discarded (the predecessor
rejects both commit and discard, leaving the session unusable).
"""
from __future__ import annotations

import collections
import contextlib
import functools

import torch

from elpis_ooda.runtime import Session, need
from ooda_dev.carrier import KEY_BYTES, PAGE, PENDING_SEAL_LIMIT
from ooda_dev.decode import DEFAULT_TAU
from ooda_dev.scheduler import Job, Scheduler
from ooda_dev.session import ActionTicket, OODASession

from .evidence import ResidentEvidence

POLICIES = ('direct', 'refined', 'adaptive', 'recurrent')
RECENT_BYTES = 64


def _accounted(fn):
    """Count rejected operations (stale, repeated, out-of-boundary or unauthorised)."""
    @functools.wraps(fn)
    def wrapper(self, *args, **kwargs):
        try:
            return fn(self, *args, **kwargs)
        except RuntimeError as exc:
            self.rejections += 1
            self.rejection_log.append((fn.__name__, str(exc)))
            raise
    return wrapper


class _BackboneView:
    """The ``core.backbone`` surface ``Session`` drives, routed through the tower."""

    def __init__(self, tower, specialized: bool):
        self.tower, self.specialized = tower, specialized
        self.pending_signal: float | None = None    # applied once, to the next encoded boundary

    def new_state(self, batch: int = 1):
        return self.tower.new_state(batch)

    def encode(self, x, state):
        tower = self.tower
        if self.pending_signal is not None:
            signal, self.pending_signal = self.pending_signal, None
            tower.condition(state, torch.full((state.batch,), signal))
        if self.specialized and x.shape[1] == 1 and state.batch == 1 and tower.plan is not None \
                and tower.lexical is None and not tower.modulated():
            return tower.encode_byte(x, state)      # traced exact T=1 specialization
        return tower.encode_bytes(x, state)

    def get(self, state, index: int):
        return self.tower.core.backbone.get(state, index)

    def reset_active(self, state):
        self.tower.core.backbone.reset_active(state)
        if self.tower.lexical is not None:
            state.history = self.tower.lexical.new_history(state.batch, self.tower.device)


class _CoreView:
    def __init__(self, tower, specialized: bool):
        self.tower, self.specialized = tower, specialized
        self.backbone = _BackboneView(tower, specialized)

    def decision(self, h, profile, code=None):
        return self.tower.decision(h, profile, code, allow_plan=self.specialized)


class TowerSession(OODASession):
    def __init__(self, tower, batch: int = 1, profile: str = 'one', *, specialized: bool = False, temporal=None,
                 batched_admission: bool = False):
        """``specialized`` serves direct hypotheses and commits from the traced inference
        plan when one is installed; the default is the canonical eager arithmetic.
        ``batched_admission`` encodes the initial prefix in chunks instead of one byte at a
        time: the same accounting, state equal to float32 rounding, several times faster."""
        need(not tower.training and all(not p.requires_grad for p in tower.parameters()), 'frozen eval tower')
        super().__init__(tower, batch, profile)
        self.core = _CoreView(tower, specialized)
        self._s = tower.new_state(batch)
        self.recent = bytearray()
        self.resident_evidence: ResidentEvidence | None = None
        self.full_context_admissions = 0
        self.incremental_observations = 0
        self.incremental_pages = 0
        self.recurrent_preparations = 0
        self.absent_cues = 0
        self.temporal = temporal
        self.batched_admission = batched_admission
        self.conditionings = 0
        self._consumed_publication = 0
        self.rejections = 0
        self.rejection_log = collections.deque(maxlen=64)
        self._weight_generation = None

    # ------------------------------------------------------------- helpers
    def _remember(self, x: torch.Tensor) -> None:
        if self._s.batch == 1:
            self.recent.extend(x.reshape(-1).tolist())
            del self.recent[:-RECENT_BYTES]

    def _stamp(self) -> tuple:
        """Revision of every input a decision graph depends on."""
        return (self.position, self.commits, self.orientation_revision, self.resident_context_revision,
                self.model.resident.address_epoch, self.model.authority.generation)

    def _code(self):
        return self.core.backbone.get(self._s, 0) if self._has_code else None

    def _evidence_bank(self) -> ResidentEvidence:
        bank = self.resident_evidence
        need(bank is not None, 'evidence recurrence requires a tower with an evidence component')
        need(self._weight_generation == self.model.authority.generation,
             'evidence bank stale: weight generation changed; re-admit')
        pages = self.model.resident.pages
        if len(pages) != bank.count:
            bank.extend(pages)          # appended outside the session: encode only those
        return bank

    @contextlib.contextmanager
    def _temporal_boundary(self):
        """Apply the latest unconsumed publication to the state advanced inside this
        boundary; consume it only if the boundary succeeds."""
        publication = None if self.temporal is None else self.temporal.latest()
        if publication is not None and publication.sequence <= self._consumed_publication:
            publication = None
        view = self.core.backbone
        view.pending_signal = None if publication is None else publication.signal
        try:
            yield
        finally:
            view.pending_signal = None
        if publication is not None:
            self._consumed_publication = publication.sequence
            self.conditionings += 1

    # ------------------------------------------------------------- admission
    @_accounted
    def admit(self, packet_id, x, code=None):
        with self._temporal_boundary():
            super().admit(packet_id, x, code)
        self._remember(x)

    @_accounted
    def admit_initial(self, pages, prefix):
        """Initial external context admission: the only full-context page encoding."""
        with self._temporal_boundary():
            if self.batched_admission:
                generation = self._admit_initial_batched(pages, prefix)
            else:
                generation = super().admit_initial(pages, prefix)
        self._weight_generation = self.model.authority.generation
        self._remember(prefix.long())
        if self.model.evidence is not None:
            with torch.no_grad():
                self.resident_evidence = self._new_resident_evidence()
        self.full_context_admissions += 1
        return generation

    def _new_resident_evidence(self) -> ResidentEvidence:
        return ResidentEvidence(self.model.evidence, self.model.core.backbone.embed.weight, self.model.resident.pages)

    @torch.no_grad()
    def _admit_initial_batched(self, pages, prefix):
        """``OODASession.admit_initial`` with the prefix admitted across one boundary."""
        need(not self.closed and getattr(self, '_resident_generation', None) is None and self.position == 0,
             'initial admission only')
        generation = self.model.publish_resident(pages)
        self._resident_generation = generation
        count = prefix.numel()
        if count:
            Session.admit(self, 0, prefix.long().reshape(1, count))     # encodes in 64-byte chunks
            self._last_id = count - 1                                   # one packet per byte, as canonical
            self.admissions += count - 1
        self.orientation_revision += count
        return generation

    @torch.no_grad()
    def ingest_resident(self, data: bytes) -> int:
        """Append external bytes to resident context (encodes only the new pages).

        Allowed while a direct hypothesis is pending, since it does not depend on
        resident context; evidence-bound tickets become stale."""
        self._live()
        carrier = self.model.resident
        need(self._weight_generation == self.model.authority.generation,
             'resident context stale: weight generation changed; re-admit')
        need(isinstance(data, (bytes, bytearray)) and len(data) > 0, 'external bytes')
        before = len(carrier.pages)
        step = PENDING_SEAL_LIMIT * PAGE // 2
        for at in range(0, len(data), step):
            part = bytes(data[at:at + step])
            if len(carrier._pending_pages) + (len(carrier._tail) + len(part)) // PAGE > PENDING_SEAL_LIMIT:
                carrier.seal(self.model.harp)
            carrier.feed(self.model.harp, part)
        added = len(carrier.pages) - before
        if self.resident_evidence is not None:
            self.resident_evidence.extend(carrier.pages)
        self.incremental_pages += added
        return added

    def observe_external(self, data: bytes, *, resident: bool = True) -> int:
        """Incremental observation of new external input at an action boundary:
        bounded ERSA admission plus (by default) a resident append."""
        need(self._pending is None, 'external input is admitted at action boundaries only')
        need(self._s.batch == 1, 'incremental observation is single-stream')
        need(isinstance(data, (bytes, bytearray)) and len(data) > 0, 'external bytes')
        self.admit(self._last_id + 1, torch.tensor(list(data), dtype=torch.long).reshape(1, -1))
        added = self.ingest_resident(data) if resident else 0
        self.incremental_observations += 1
        return added

    @torch.no_grad()
    def seal(self) -> int:
        self._live()
        return self.model.resident.seal(self.model.harp)

    @torch.no_grad()
    def evict_oldest(self, count: int) -> int:
        self._live()
        need(self._pending is None, 'eviction is a boundary operation')
        carrier = self.model.resident
        carrier.seal(self.model.harp)
        retained = carrier.evict_oldest(count)
        if count and self.resident_evidence is not None:
            self.resident_evidence.evict(carrier.pages, count)
        return retained

    # ------------------------------------------------------------- Observe / Decide
    @_accounted
    def observe(self, prefix, cursor=24, requested=True):
        return super().observe(prefix, cursor=cursor, requested=requested)

    @_accounted
    def prepare(self):
        return super().prepare()

    @_accounted
    @torch.no_grad()
    def prepare_refined(self):
        """Anchored APRA hypothesis conditioned on the current resident evidence."""
        self._live()
        need(self._pending is None, 'pending boundary')
        ev = self.evidence
        need(ev is not None, 'no resident evidence; observe first')
        need(ev.context_revision == self.resident_context_revision, 'stale evidence: resident context changed')
        need(ev.address_epoch == self.model.resident.address_epoch, 'stale evidence: address epoch changed')
        need(ev.weight_generation == self.model.authority.generation, 'stale evidence: weight generation changed')
        logits = self.model.refined_logits(self._h, ev.code)
        need(torch.isfinite(logits).all(), 'finite logits')
        self.refined_preparations += 1
        self.decision_revision += 1
        self._issue(True)
        return self._pending, logits.clone()

    @_accounted
    @torch.no_grad()
    def prepare_recurrent(self, hops=None):
        """APRA evidence recurrence: bounded hops over exact resident bytes."""
        self._live()
        need(self._pending is None, 'pending boundary')
        need(self._h is not None and len(self._h) == 1 and len(self.recent) > 0,
             'recurrent refinement requires an admitted single stream')
        bank = self._evidence_bank()
        bank.query = torch.tensor([list(self.recent)], dtype=torch.long)
        z, trace = self.model.evidence.interpret(self._h, bank.view, bank.provider, bank.provider.end, hops=hops,
                                                 transform=self.model.hop_transform())
        logits = self.model.act(self.model.finish(self._h, z))
        need(torch.isfinite(logits).all(), 'finite logits')
        self.recurrent_preparations += 1
        self.decision_revision += 1
        self._issue(True)
        self.last_evidence_path = trace['path']
        return self._pending, logits.clone()

    # ------------------------------------------------------------- dependency graph
    def _resident_job(self, prefix, cursor):
        try:
            self.observe(prefix, cursor=cursor)
        except LookupError:            # absent cue: no resident evidence exists
            self.absent_cues += 1
            self.evidence = None
            return False
        return True

    def hypothesize(self, policy: str = 'direct', *, prefix=None, cursor: int = 24, tau: float = DEFAULT_TAU,
                    hops=None, side_jobs=(), reverse: bool = False, on_publish=None):
        """Next-action hypothesis as a dependency graph over the committed state.

        ======== ===========================================================
        direct    decide <- orientation (no Observe at all)
        refined   resident <- orientation;  decide <- resident
        adaptive  assess <- orientation; resident <- assess (below ``tau`` only);
                  decide <- assess, resident
        recurrent decide <- orientation (evidence hops read resident bytes)
        ======== ===========================================================

        ``side_jobs`` are independent ``Job``s with no edge into the decision;
        their order relative to it does not change the result. Returns
        ``(ticket, logits, report)``.
        """
        need(policy in POLICIES, 'unknown policy')
        self._live()
        need(self._pending is None and self._h is not None, 'prepare boundary')
        stamp = self._stamp()
        route = {'name': policy}
        jobs = [Job('orientation', (), lambda: self._h, stamp)]
        if policy in ('refined', 'adaptive') and prefix is None:
            need(len(self.recent) >= KEY_BYTES, 'resident query needs a 24-byte prefix')
            prefix = torch.tensor(list(self.recent[-KEY_BYTES:]), dtype=torch.uint8)

        if policy == 'direct':
            jobs.append(Job('decide', ('orientation',), lambda h: self.prepare(), stamp))
        elif policy == 'recurrent':
            jobs.append(Job('decide', ('orientation',), lambda h: self.prepare_recurrent(hops), stamp))
        elif policy == 'refined':
            def decide_refined(found):
                if found:
                    return self.prepare_refined()
                route['name'] = 'direct-fallback'
                return self.prepare()
            jobs.append(Job('resident', ('orientation',), lambda h: self._resident_job(prefix, cursor), stamp))
            jobs.append(Job('decide', ('resident',), decide_refined, stamp))
        else:
            @torch.no_grad()
            def assess(h):
                logits = self.core.decision(h, self.profile, self._code())
                top = logits.topk(2, -1).values
                return float((top[:, 0] - top[:, 1]).min()), logits.argmax(-1)

            def resident(assessed):
                return assessed[0] < tau and self._resident_job(prefix, cursor)

            @torch.no_grad()
            def decide_adaptive(assessed, found):
                if found and not torch.equal(
                        self.model.refined_logits(self._h, self.evidence.code).argmax(-1), assessed[1]):
                    route['name'] = 'adaptive-refined'
                    return self.prepare_refined()
                route['name'] = 'adaptive-direct'
                return self.prepare()
            jobs.append(Job('assess', ('orientation',), assess, stamp))
            jobs.append(Job('resident', ('assess',), resident, stamp))
            jobs.append(Job('decide', ('assess', 'resident'), decide_adaptive, stamp))

        try:
            out, trace, cancelled = Scheduler().run(jobs + list(side_jobs), stamp, self._stamp,
                                                    reverse=reverse, on_publish=on_publish)
            need('decide' in out, 'decision cancelled')
        except BaseException:
            if self._pending is not None:
                self.discard(self._pending)
            raise
        ticket, logits = out['decide']
        return ticket, logits, {'policy': policy, 'route': route['name'], 'jobs': trace, 'cancelled': cancelled,
                                'side': {j.name: out.get(j.name) for j in side_jobs}}

    # ------------------------------------------------------------- Act / lifecycle
    @_accounted
    def discard(self, ticket):
        """Release the pending hypothesis. Never publishes, so stale tickets may be discarded."""
        need(not self.closed, 'session retired')
        need(isinstance(ticket, ActionTicket) and not ticket.used and ticket is self._pending, 'stale ticket')
        Session.discard(self, ticket)
        self.evidence = None
        self.decision_revision += 1

    @_accounted
    def commit(self, ticket, b):
        with self._temporal_boundary():
            super().commit(ticket, b)
        self._remember(b)

    def step(self, policy: str = 'direct', *, byte=None, **kwargs):
        """One action: hypothesis, then exactly-once commitment of ``byte`` (default argmax)."""
        need(self._s.batch == 1, 'step is single-stream')
        ticket, logits, report = self.hypothesize(policy, **kwargs)
        chosen = int(logits[0].argmax()) if byte is None else int(byte)
        self.commit(ticket, torch.tensor([[chosen]], dtype=torch.long))
        return chosen, report

    def generate(self, count: int, policy: str = 'direct', **kwargs) -> bytes:
        return bytes(self.step(policy, **kwargs)[0] for _ in range(count))

    @_accounted
    def reset_active(self):
        need(self._pending is None, 'a pending action blocks reset')
        super().reset_active()
        self.recent.clear()
        self._consumed_publication = 0      # the new request may apply the current publication

    @_accounted
    def retire(self):
        super().retire()
        self.resident_evidence = None
        self.recent.clear()

    # ------------------------------------------------------------- accounting
    def revisions(self):
        report = super().revisions()
        carrier = self.model.resident
        bank = self.resident_evidence
        report.update({
            'full_context_admissions': self.full_context_admissions,
            'incremental_observations': self.incremental_observations,
            'incremental_pages': self.incremental_pages,
            'resident_retrievals': self.observe_calls,
            'recurrent_preparations': self.recurrent_preparations,
            'evidence_bank_retrievals': 0 if bank is None else bank.provider.calls,
            'evidence_pages_encoded': 0 if bank is None else bank.pages_encoded,
            'absent_cues': self.absent_cues,
            'rejections': self.rejections,
            'temporal_conditionings': self.conditionings,
            'carrier_publications': carrier.publications,
            'carrier_appends': carrier.appends,
        })
        return report

    def state_bytes(self):
        history = getattr(self._s, 'history', None)
        return super().state_bytes() + (0 if history is None else history.numel() * history.element_size()) \
            + len(self.recent)
