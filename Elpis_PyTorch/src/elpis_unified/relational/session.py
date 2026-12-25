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
from . import evolution
from . import faculties as ops
from . import operands as opn
from .contracts import Proposal, Revisions, validate
from .kernels import RelationalKernels


class _RelationalBackbone(_BackboneView):
    """The session's recurrent surface: records the geometry at each conditioning boundary and applies
    a pending stimulation to the next single-byte step."""

    def __init__(self, tower, specialized: bool):
        super().__init__(tower, specialized)
        self.geometry_readout = None
        self.pending_stimulus = None
        self.pending_latent = None               # payload of an internal transition not yet run
        self.kernels = None                      # the session's, for a transition applied at a commit

    def encode(self, x, state):
        if self.pending_latent is not None:      # the internal transition precedes whatever comes next
            payload, self.pending_latent = self.pending_latent, None
            (self.kernels or RelationalKernels(self.tower, exact=True)).apply_latent(state, payload)
        if self.pending_signal is not None:
            signal, self.pending_signal = self.pending_signal, None
            self.tower.condition(state, torch.full((state.batch,), signal))
            self.geometry_readout = self.tower.geometry.addressed(state.cells[0]).flatten(1).clone()
        if self.pending_stimulus is not None and x.shape == (state.batch, 1):
            stimulus, self.pending_stimulus = self.pending_stimulus, None
            if isinstance(stimulus, tuple):          # extension: (evidence stimulus, feedback value, gate)
                return evolution.step_serial(self.tower, x, state, *stimulus)[:, None, :]
            return ops.orient_step(self.tower, x, state, stimulus)[:, None, :]
        return super().encode(x, state)


class RelationalCore(_CoreView):
    def __init__(self, tower, specialized: bool):
        self.tower, self.specialized = tower, specialized
        self.backbone = _RelationalBackbone(tower, specialized)


class Register:
    """One drone's published results: a value, a retained operand and the revisions they were built from."""

    __slots__ = ('value', 'tags', 'publications', 'invalidations', 'operand', 'operand_tags', 'retentions')

    def __init__(self, width: int, device=None):
        self.value = torch.zeros(1, width, device=device)
        self.tags = None
        self.publications = 0
        self.invalidations = 0
        self.operand = None                      # uint8 [16] identity, or None
        self.operand_tags = None
        self.retentions = 0

    def read_operand(self, tags: tuple):
        if self.operand is not None and self.operand_tags != tags:
            self.operand, self.operand_tags = None, None
            self.invalidations += 1
        return self.operand

    def retain(self, operand: torch.Tensor, tags: tuple) -> None:
        self.operand = operand.detach().clone()
        self.operand_tags = tags
        self.retentions += 1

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
        out.operand = None if self.operand is None else self.operand.clone()
        out.operand_tags, out.retentions = self.operand_tags, self.retentions
        return out


class RelationalPass:
    """The relational pass over a ``TowerSession``'s current orientation."""

    def _relational_init(self, publish_temporal: bool) -> None:
        self.publish_temporal = publish_temporal
        self.register = Register(self.model.relational.config.register_width, self.model.device)
        self.signal = None                       # the last consumed publication
        self.latent_position = None              # the position whose internal transition is pending or done
        self.latent_tags = None                  # the revisions the pending transition was built from
        self.evolved = None                      # (position, orientation) of the last internal transition
        self.reflected_position = None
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
            options = dict(generation=carrier.generation, requested=True, cursor=config.cursor,
                           authority=self.model.authority)
            if config.extension is None:
                selected, code = carrier.read(self.model.harp, self._cue(), u, **options)
            else:
                selected, code = carrier.read_bounded(self.model.harp, self._cue(), u,
                                                      limit=config.extension.candidate_limit, **options)
        except LookupError:
            self.relational_counters['absent_cues'] += 1
            return None
        self.relational_counters['retrievals'] += 1
        return selected, code

    # ------------------------------------------------------------- the pass
    def relational_pass(self, orientation=None):
        """A generator: yields ``('orient', h)`` and ``('hop', (h, code, base))``, returns the plan with the
        inputs of the integration. Publications of this position are made after its recall."""
        if self.model.relational.config.extension is not None:
            return (yield from self._extended_pass(orientation))
        need(orientation is None, 'internal reflection is an extension relationship')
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

    # ------------------------------------------------------------- the extended pass
    def _operand_encoder(self):
        return opn.shared_encoder(self.model, self.model.relational.config.namespace.encode())

    def _window(self, ext):
        """``(window embeddings [1, 128 * window], window operands [S, 16], valid [1, S])``."""
        embed = self.model.core.backbone.embed.weight
        recent = list(self.recent)
        frames = [embed[recent[-1 - k]] if k < len(recent) else embed.new_zeros(128) for k in range(ext.window)]
        window = torch.cat(frames)[None]
        spans = torch.zeros(len(ext.spans()), opn.KEY_WIDTH, dtype=torch.uint8)
        valid = torch.zeros(1, len(ext.spans()), dtype=torch.bool)
        for i, (offset, length) in enumerate(ext.spans()):
            end = len(recent) - offset
            if end - length >= 0:
                valid[0, i] = True
                spans[i, :length] = torch.tensor(recent[end - length:end], dtype=torch.uint8)
        return window, spans, valid

    def _lookup(self, operand: torch.Tensor, hop: int, relation: str):
        """One operand lookup through the frozen read (R14F: optionally verified against the operand's bytes)."""
        u = self._operand_encoder().queries(operand[None]).to(self.model.dtype)
        read = self._retrieve(relation, u, hop)
        ext = self.model.relational.config.extension
        if read is None or not ext.verify_top_k:
            return read
        return self._verify(read, u, operand, ext.verify_top_k)

    def _verify(self, read, u: torch.Tensor, operand: torch.Tensor, top_k: int):
        """Among the ``top_k`` ranked same-cue pages, the first whose key bytes are the operand's."""
        carrier = self.model.resident
        cue = int(carrier.cue(self._cue()))
        segmented = hasattr(carrier, 'gather')
        cand = torch.as_tensor(carrier.candidates(cue)) if segmented else carrier.cue_candidates(cue)
        keys = carrier.gather('keys', cand.numpy()) if segmented else carrier.keys[cand]
        scores = keys @ self.model.harp.project_query(u)[0]
        ranking = cand[scores.argsort(descending=True, stable=True)[:top_k]].tolist()   # ties: candidate order
        for i in ranking:
            page = (torch.from_numpy(carrier.page_rows(cand.new_tensor([i]).numpy())[0]) if segmented
                    else carrier.pages[i])
            if torch.equal(page[8:24], operand.to(page.dtype)):
                return read if i == read[0] else self._verified_read(carrier, i, page)
        return read

    def _verified_read(self, carrier, index: int, page: torch.Tensor):
        self.relational_counters['verified_corrections'] += 1
        return index, carrier.codes[page[self.model.relational.config.cursor].long()][None].clone()

    def _extended_pass(self, orientation=None):
        config = self.model.relational.config
        ext = config.extension
        enabled = config.enabled
        h = self._h if orientation is None else orientation
        self._consume_publication_signal()
        window, spans, valid = self._window(ext)
        oriented = yield 'orient', (h, window, valid)
        tags = self._register_tags()
        operand = self.register.read_operand(tags)          # what was retained before this position
        plan = {'hops': 0, 'pages': [], 'z': oriented['z0'], 'correct': h.new_zeros(1, config.width),
                'evidence_value': None, 'gate_e': False, 'stimulus': None, 'observed': None}
        sources = ext.sources()
        source = sources[int(oriented['lookup'][0].argmax())] if ext.enabled('orient.lookup') else 'learned'
        if ext.random_selection:
            raise RuntimeError('random selection is an evaluation control, not a serving policy')
        if ext.fixed_sources and ext.enabled('orient.lookup'):
            fixed = ext.fixed_sources[0]
            source = fixed if bool(torch.isfinite(oriented['lookup'][0, sources.index(fixed)])) else 'learned'
        read = None
        if enabled('orient.route') and bool(oriented['route'][0, 0] > 0):
            read = self._source_read(source, 0, 'orient.query', oriented.get('u'), spans, operand, None)
        if read is not None:
            selected, code = read
            first = yield 'hop', (h, code, h)
            self.relational_counters['refinements'] += 1
            plan.update(hops=1, z=first['z'], evidence_value=first['value'])
            if selected is not None:
                plan['pages'].append(selected)
                if source != 'register':
                    plan['observed'] = selected
            plan['stimulus'] = first['stimulus']
            if enabled('decide.correct'):
                plan['correct'] = first['correct']
            plan['gate_e'] = enabled('observe.publish') and bool(first['gate'][0, 0] > 0)
            if ext.enabled('observe.retain') and source != 'register' and selected is not None \
                    and bool(first['retain_value'][0, 0] > 0):
                value, ok = self._value_operand(selected)
                if ok:
                    plan['retain_value'] = value
            if config.max_hops >= 2 and enabled('decide.continue') and bool(first['continue'][0, 0] > 0):
                source2 = ext.sources2()[int(self._lookup2_choice(ext, first, selected, valid))] \
                    if ext.enabled('decide.lookup') else 'learned'
                if ext.fixed_sources and ext.enabled('decide.lookup'):
                    source2 = ext.fixed_sources[1]
                value = self._value_operand(selected)[0] if source2 == 'value' else None
                second_read = self._source_read(source2, 1, 'decide.query', first['u'], spans, operand, value)
                if second_read is not None:
                    selected2, code2 = second_read
                    second = yield 'hop', (h, code2, first['z'])
                    self.relational_counters['refinements'] += 1
                    plan.update(hops=2, z=second['z'], evidence_value=second['value'])
                    if selected2 is not None:
                        plan['pages'].append(selected2)
                    if enabled('decide.correct'):
                        plan['correct'] = second['correct']
        recalled = self.register.read(tags)
        geometry = self.core.backbone.geometry_readout
        geometry = h.new_zeros(1, 128) if geometry is None else geometry
        signal = self.signal if self.publish_temporal else None
        publication = torch.tensor([[0.0 if signal is None else signal, 0.0 if signal is None else 1.0]],
                                   dtype=h.dtype, device=h.device)
        inputs = [plan['z'], oriented['guide'], plan['correct'], geometry, publication, recalled.clone()]
        if ext.enabled('state.operand') or ext.enabled('state.copy'):
            held = torch.zeros(opn.KEY_WIDTH, dtype=torch.uint8) if operand is None else operand
            gate = h.new_zeros(1, 1)
            direction = h.new_zeros(1, 128)
            if ext.enabled('state.copy'):
                direction = opn.operand_embedding(self.model, held[None]).to(h.dtype)
                direction = direction / (direction.pow(2).mean(-1, keepdim=True) + 1e-12).sqrt()
                direction = direction * (direction.pow(2).sum(-1, keepdim=True) > 0)
                gate = (oriented['copy_gate'] > 0).to(h.dtype)
            inputs += [opn.operand_codes(self.model, held[None]).to(h.dtype), gate, direction]
        plan['inputs'] = tuple(inputs)
        if enabled('orient.publish') and bool(oriented['gate'][0, 0] > 0):
            self.register.publish(oriented['value'], tags)
        if plan['gate_e']:
            self.register.publish(plan['evidence_value'], tags)
        if ext.enabled('orient.retain') and bool(valid.any()) and bool(oriented['retain_gate'][0, 0] > 0):
            self.register.retain(spans[int(oriented['retain_span'][0].argmax())], tags)
        if plan.get('retain_value') is not None:
            self.register.retain(plan['retain_value'], tags)
        plan['pending'] = self._stimulus_of(ext, plan, oriented)
        return plan

    def _source_read(self, source, hop, relation, u, spans, operand, value):
        """``(page, code)`` of the chosen source, ``(None, zeros)`` for an empty register operand, or None."""
        if source == 'learned':
            return self._retrieve(relation, u, hop)
        if source == 'register':
            if operand is None:
                return None, torch.zeros(1, 128, dtype=self.model.dtype)
            return self._lookup(operand, hop, relation)
        if source == 'value':
            return None if value is None or int(value[0]) == 0 else self._lookup(value, hop, relation)
        index = self.model.relational.config.extension.spans().index(tuple(map(int, source[4:].split('.'))))
        return self._lookup(spans[index], hop, relation)

    def _value_operand(self, selected: int):
        """``(operand, present)`` of the selected resident page's value field."""
        page = self.model.resident.pages[selected:selected + 1]
        value, ok = opn.value_operand(page[None], torch.zeros(1, 1, dtype=torch.long))
        return value[0, 0], bool(ok)

    def _lookup2_choice(self, ext, first, selected, valid):
        has_value = selected is not None and self._value_operand(selected)[1]
        mask = torch.cat((torch.tensor([True, has_value, True]), valid[0]))
        return first['lookup2'][0].masked_fill(~mask, float('-inf')).argmax()

    def _stimulus_of(self, ext, plan, oriented):
        """``(evidence stimulus, feedback value, gate)`` this position proposes, or None."""
        value = gate = None
        if ext.stimulus_control == 'fixed':
            value = self._h @ evolution.fixed_projection(self.model.config.seed, self.model.dtype)
            gate = torch.ones(1, dtype=self._h.dtype)
        elif ext.enabled('orient.stimulate') and bool(oriented['stimulus_gate'][0, 0] > 0):
            value = oriented['stimulus_value']
            gate = torch.ones(1, dtype=self._h.dtype)
        obs = plan['stimulus']
        if value is None and obs is None:
            return None
        return obs, value, gate

    def _pend(self, pending) -> None:
        """Hand a proposed stimulation to the recurrence: with ``orient.evolve`` as an internal transition
        (at most one per position), otherwise added to the next byte."""
        if pending is None:
            return
        ext = self.model.relational.config.extension
        if pending[1] is not None:
            self.relational_counters['stimulations'] += 1
        if ext.enabled('orient.evolve'):
            if self.latent_position == self.position:
                return
            self.latent_position = self.position
            self.latent_tags = self._register_tags()
            self.core.backbone.pending_latent = evolution.latent_payload(self.model, *pending)
        else:
            self.core.backbone.pending_stimulus = pending

    def finish_relational(self, plan: dict, finite: bool):
        """The bookkeeping of one relational hypothesis: issue its single-use ticket."""
        if not finite:
            self.rejections += 1
            self.rejection_log.append(('prepare_relational', 'finite logits'))
            raise RuntimeError('finite logits')
        self.relational_actions += 1
        self.decision_revision += 1
        ticket = self._issue(plan['hops'] > 0)
        if self.model.relational.config.extension is not None:
            self._pend(plan['pending'])
        elif plan['stimulus'] is not None:
            self.core.backbone.pending_stimulus = plan['stimulus']
        return ticket

    # ------------------------------------------------------------- internal evolution
    def _reject_stale_transition(self) -> None:
        """A transition built from an older context, address epoch or weight generation is dropped."""
        backbone = self.core.backbone
        if backbone.pending_latent is not None and self.latent_tags != self._register_tags():
            backbone.pending_latent = None
            self.relational_counters['stale_transitions'] += 1

    def commit(self, ticket, b):
        self._reject_stale_transition()
        return super().commit(ticket, b)

    def observe_external(self, data, **kwargs):
        self._reject_stale_transition()
        return super().observe_external(data, **kwargs)

    def internal_transition(self):
        """A generator running the pending internal transition, if any, as a ``latent`` request."""
        self._reject_stale_transition()
        backbone = self.core.backbone
        if backbone.pending_latent is None:
            return 0
        cells, tail, orientation = yield 'latent', (self._s.cells[0], self._s.tails[0], backbone.pending_latent)
        state = self._clone()
        state.cells, state.tails = [cells], [tail]
        need(bool(torch.isfinite(cells).all()) and torch.equal(cells[..., :3], self._s.cells[0][..., :3]),
             'internal transition state')
        self._s = state
        backbone.pending_latent = None
        self.evolved = (self.position, orientation)
        self.relational_counters['internal_transitions'] += 1
        return 1

    def internal_evolution(self, reflect: bool = False):
        """Bounded internal computation without a byte request. The pending transition runs (at most one per
        position). With ``reflect``, one relational pass then starts from the evolved orientation: a query,
        retrieval, refinement and publications (at most once per position). No ticket, commit or admission.

        The trained policy makes the transition; reflection rounds are not trained and are off by default."""
        self._live()
        need(self._h is not None, 'nothing to evolve from')
        self._consume_publication_signal()                  # a temporal publication is taken if present
        report = {'latent_transitions': (yield from self.internal_transition()), 'reflections': 0, 'hops': 0,
                  'pages': [], 'published': 0}
        if reflect and self.evolved is not None and self.evolved[0] == self.position \
                and self.reflected_position != self.position:
            self.reflected_position = self.position
            before = self.register.publications + self.register.retentions
            plan = yield from self.relational_pass(self.evolved[1])
            self.relational_counters['reflections'] += 1
            report.update(reflections=1, hops=plan['hops'], pages=plan['pages'],
                          published=self.register.publications + self.register.retentions - before)
        return report

    @_accounted
    def reset_active(self):
        """A new request: the recurrent state and the relational state built from it are discarded."""
        super().reset_active()
        self.register = Register(self.model.relational.config.register_width, self.model.device)
        self.latent_position = self.evolved = self.reflected_position = None
        self.core.backbone.pending_stimulus = self.core.backbone.pending_latent = None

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
        # the arithmetic batched drones share; ``specialized`` also traces it (bit-identical)
        self.kernels = RelationalKernels(tower, exact=True, graph='traced' if specialized else 'eager')
        self.core.backbone.kernels = self.kernels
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
    def evolve(self, *, reflect: bool = False) -> dict:
        """``internal_evolution`` for this session."""
        return self._drive(self.internal_evolution(reflect))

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
            plan = self._drive(self.relational_pass())
            if self.model.relational.config.extension is not None:
                self._pend(plan['pending'])          # independent observation stimulates as acting does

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
