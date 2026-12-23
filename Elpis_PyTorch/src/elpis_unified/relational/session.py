"""Serving: deterministic execution of the learned relational proposals.

A relational action runs the drone's own frozen operators: the substrate proposes
(hard decisions, ``logit > 0``), the executor validates each proposal against the
session's revisions and budget, ``carrier.read`` performs the resident read with
the constructed query, ``refine_state`` refines, and the integrated latent goes
through Decode into an ordinary single-use ticket. Commitment is the session's.

One pass is a generator of compute requests (``orient``, ``hop``, ``act`` — see
``kernels.py``) with the drone's bookkeeping between them, so a single session and
the swarm runtime execute the same code and differ only in batching.

Published results live in the drone's register, tagged with the context revision,
address epoch and weight generation they were built from; a stale register reads
as empty. ``deliberate`` and ``observe_relational`` publish without preparing or
committing any byte. A rejected proposal or an absent cue falls back to direct
action and is counted.
"""
from __future__ import annotations

import collections

import torch

from elpis_ooda.runtime import need

from ..session import TowerSession, _BackboneView, _CoreView, _accounted
from . import faculties as ops
from .contracts import Proposal, Revisions, validate
from .kernels import RelationalKernels


class _RelationalBackbone(_BackboneView):
    """The session's recurrent surface: records the geometry at each conditioning boundary and applies
    a pending stimulation to the next single-byte step."""

    def __init__(self, tower, specialized: bool):
        super().__init__(tower, specialized)
        self.geometry_readout = None
        self.pending_stimulus = None

    def encode(self, x, state):
        if self.pending_signal is not None:
            signal, self.pending_signal = self.pending_signal, None
            self.tower.condition(state, torch.full((state.batch,), signal))
            self.geometry_readout = self.tower.geometry.addressed(state.cells[0]).flatten(1).clone()
        if self.pending_stimulus is not None and x.shape == (state.batch, 1):
            stimulus, self.pending_stimulus = self.pending_stimulus, None
            return ops.orient_step(self.tower, x, state, stimulus)[:, None, :]
        return super().encode(x, state)


class RelationalCore(_CoreView):
    def __init__(self, tower, specialized: bool):
        self.tower, self.specialized = tower, specialized
        self.backbone = _RelationalBackbone(tower, specialized)


class Register:
    """One drone's published results: a value and the revisions it was built from."""

    __slots__ = ('value', 'tags', 'publications', 'invalidations')

    def __init__(self, width: int, device=None):
        self.value = torch.zeros(1, width, device=device)
        self.tags = None
        self.publications = 0
        self.invalidations = 0

    def read(self, tags: tuple) -> torch.Tensor:
        if self.tags is not None and self.tags != tags:
            self.value = torch.zeros_like(self.value)
            self.tags = None
            self.invalidations += 1
        return self.value

    def publish(self, value: torch.Tensor, tags: tuple) -> None:
        self.value = value.detach().clone()
        self.tags = tags
        self.publications += 1

    def copy(self) -> 'Register':
        out = Register(self.value.shape[-1], self.value.device)
        out.value, out.tags = self.value.clone(), self.tags
        out.publications, out.invalidations = self.publications, self.invalidations
        return out


class RelationalPass:
    """The relational pass over a ``TowerSession``'s current orientation."""

    def _relational_init(self, publish_temporal: bool) -> None:
        self.publish_temporal = publish_temporal
        self.register = Register(self.model.relational.config.register_width, self.model.device)
        self.signal = None                       # the last consumed publication
        self.relational_actions = 0
        self.relational_counters = collections.Counter()

    # ------------------------------------------------------------- bookkeeping
    def _relational_revisions(self) -> Revisions:
        return Revisions(self.position, self.resident_context_revision, self.model.resident.address_epoch,
                         self.model.authority.generation)

    def _register_tags(self) -> tuple:
        return (self.resident_context_revision, self.model.resident.address_epoch, self.model.authority.generation)

    def _cue(self) -> torch.Tensor:
        cue = self.model.relational.config.namespace.encode()
        return torch.tensor(list(cue) + [0] * 16, dtype=torch.uint8)

    def _consume_publication_signal(self) -> None:
        publication = None if self.temporal is None else self.temporal.latest()
        if publication is not None and publication.sequence == self._consumed_publication:
            self.signal = publication.signal

    def _retrieve(self, relation: str, u: torch.Tensor, hop: int):
        """Validate one query proposal and run the resident read; None when rejected or absent."""
        source = 'orient' if relation == 'orient.query' else 'decide'
        config = self.model.relational.config
        current = self._relational_revisions()
        proposal = Proposal(relation, source, 'observe', u, current, hop=hop, cue=config.namespace.encode())
        self.relational_counters['proposals'] += 1
        reason = validate(proposal, current, max_hops=config.max_hops, enabled=config.relationships)
        if reason is not None:
            self.relational_counters['rejected'] += 1
            self.rejection_log.append((relation, reason))
            return None
        carrier = self.model.resident
        try:
            selected, code = carrier.read(self.model.harp, self._cue(), u, generation=carrier.generation,
                                          requested=True, cursor=config.cursor, authority=self.model.authority)
        except LookupError:
            self.relational_counters['absent_cues'] += 1
            return None
        self.relational_counters['retrievals'] += 1
        return selected, code

    # ------------------------------------------------------------- the pass
    def relational_pass(self):
        """A generator: yields ``('orient', h)`` and ``('hop', (h, code, base))``, returns the plan with the
        inputs of the integration. Publications of this position are made after its recall."""
        cfg = self.model.relational.config
        enabled = cfg.enabled
        h = self._h
        self._consume_publication_signal()
        oriented = yield 'orient', h
        plan = {'hops': 0, 'pages': [], 'z': oriented['z0'], 'correct': h.new_zeros(1, cfg.width),
                'evidence_value': None, 'gate_e': False, 'stimulus': None}
        read = None
        if enabled('orient.route') and bool(oriented['route'][0, 0] > 0):
            read = self._retrieve('orient.query', oriented['u'], 0)
        if read is not None:
            selected, code = read
            first = yield 'hop', (h, code, h)
            self.relational_counters['refinements'] += 1
            plan.update(hops=1, z=first['z'], evidence_value=first['value'], stimulus=first['stimulus'])
            plan['pages'].append(selected)
            if enabled('decide.correct'):
                plan['correct'] = first['correct']
            plan['gate_e'] = enabled('observe.publish') and bool(first['gate'][0, 0] > 0)
            if cfg.max_hops >= 2 and enabled('decide.continue') and bool(first['continue'][0, 0] > 0):
                second_read = self._retrieve('decide.query', first['u'], 1)
                if second_read is not None:
                    selected2, code2 = second_read
                    second = yield 'hop', (h, code2, first['z'])
                    self.relational_counters['refinements'] += 1
                    plan.update(hops=2, z=second['z'], evidence_value=second['value'])
                    plan['pages'].append(selected2)
                    if enabled('decide.correct'):
                        plan['correct'] = second['correct']
        # recall what was published before this position, then publish this position's results
        tags = self._register_tags()
        recalled = self.register.read(tags)
        geometry = self.core.backbone.geometry_readout
        geometry = h.new_zeros(1, 128) if geometry is None else geometry
        signal = self.signal if self.publish_temporal else None
        publication = torch.tensor([[0.0 if signal is None else signal, 0.0 if signal is None else 1.0]],
                                   dtype=h.dtype, device=h.device)
        plan['inputs'] = (plan['z'], oriented['guide'], plan['correct'], geometry, publication, recalled.clone())
        if enabled('orient.publish') and bool(oriented['gate'][0, 0] > 0):
            self.register.publish(oriented['value'], tags)
        if plan['gate_e']:
            self.register.publish(plan['evidence_value'], tags)
        return plan

    def finish_relational(self, plan: dict, finite: bool):
        """The bookkeeping of one relational hypothesis: issue its single-use ticket."""
        if not finite:
            self.rejections += 1
            self.rejection_log.append(('prepare_relational', 'finite logits'))
            raise RuntimeError('finite logits')
        self.relational_actions += 1
        self.decision_revision += 1
        ticket = self._issue(plan['hops'] > 0)
        if plan['stimulus'] is not None:
            self.core.backbone.pending_stimulus = plan['stimulus']
        return ticket

    def relational_report(self) -> dict:
        report = {f'relational_{k}': v for k, v in sorted(self.relational_counters.items())}
        report.update(relational_actions=self.relational_actions, publications=self.register.publications,
                      register_invalidations=self.register.invalidations)
        return report


class RelationalSession(RelationalPass, TowerSession):
    """A ``TowerSession`` that can also act relationally (policy ``'relational'``)."""

    def __init__(self, tower, *, temporal=None, publish_temporal: bool = True, profile: str = 'one',
                 specialized: bool = False):
        need(tower.relational is not None, 'the tower has no relational substrate')
        TowerSession.__init__(self, tower, 1, profile, temporal=temporal, specialized=specialized)
        self.core = RelationalCore(tower, specialized)
        self.kernels = RelationalKernels(tower, exact=True)        # the arithmetic batched drones share
        self._relational_init(publish_temporal)

    def _drive(self, generator):
        """Run a pass, computing each request for this drone alone."""
        value = None
        while True:
            try:
                kind, data = generator.send(value)
            except StopIteration as stop:
                return stop.value
            value = getattr(self.kernels, kind)([data])[0]

    @_accounted
    def prepare_relational(self):
        """A relational hypothesis: ``(ticket, logits, report)``."""
        self._live()
        need(self._pending is None, 'pending boundary')
        need(self._h is not None and len(self._h) == 1, 'relational action requires an admitted single stream')
        plan = self._drive(self.relational_pass())
        logits, finite = self.kernels.act([plan['inputs']])[0]
        ticket = self.finish_relational(plan, finite)
        return ticket, logits, {'hops': plan['hops'], 'pages': plan['pages']}

    @_accounted
    def deliberate(self) -> dict:
        """Internal evolution without a byte request: retrieve, refine and publish on the current
        orientation. No ticket is issued, nothing is committed, the recurrent state is unchanged."""
        self._live()
        need(self._pending is None, 'deliberation at action boundaries only')
        need(self._h is not None, 'nothing to deliberate on')
        before = self.register.publications
        plan = self._drive(self.relational_pass())
        self.relational_counters['deliberations'] += 1
        return {'hops': plan['hops'], 'pages': plan['pages'], 'published': self.register.publications - before}

    def observe_relational(self, data: bytes) -> None:
        """Admit external bytes one at a time, running the publications of each position (independent
        observation processing: no action, no commitment, no resident append)."""
        need(self._pending is None, 'external input is admitted at action boundaries only')
        for byte in bytes(data):
            self.observe_external(bytes((byte,)), resident=False)
            self._drive(self.relational_pass())

    def step(self, policy: str = 'direct', *, byte=None, **kwargs):
        if policy != 'relational':
            return super().step(policy, byte=byte, **kwargs)
        ticket, logits, report = self.prepare_relational()
        chosen = int(logits[0].argmax()) if byte is None else int(byte)
        self.commit(ticket, torch.tensor([[chosen]], dtype=torch.long))
        return chosen, report

    def revisions(self):
        report = super().revisions()
        report.update(self.relational_report())
        return report
