"""R13 forward pass: the R12 plan structure with stimulation of the frozen recurrence, operand lookups,
operand retention and recall, and copying.

With no extension relationship the arithmetic is ``forward.run``'s, bit for bit (``q13_reference``).
New interventions: ``relation:<name>`` for every extension relationship; ``register`` neutralizes both
the vector register and the retained operands.

Operand contracts (identical at training and serving):

* window spans come from the input bytes; value operands from the value field of the first retrieval;
* only operands observed in the input stream are retained (a lookup whose source is the register never
  feeds a retention), so retention has no circular dependency;
* operand lookups rank pages exactly (hard selection); the R12 learned query keeps its relaxation.
"""
from __future__ import annotations

import dataclasses
import math

import torch
from torch.nn import functional as F

from . import faculties as ops
from . import forward
from . import operands as opn
from elpis_tower.components.ersa.kernel import delta_step, read_cells
from ooda_dev.carrier import ResidentCarrier

EXTENSION_GATES = ('stimulate', 'retain_o', 'retain_e', 'copy')


@dataclasses.dataclass
class Trace(forward.Trace):
    copy_gate: torch.Tensor | None = None       # [B, T]
    copy_value: torch.Tensor | None = None      # [B, T, 128] unit-RMS copy direction
    lookup: torch.Tensor | None = None          # [B, T, S] first-lookup source probabilities
    lookup2: torch.Tensor | None = None
    stimulate: torch.Tensor | None = None       # [B, T] stimulation gate
    retain_o: torch.Tensor | None = None
    retain_e: torch.Tensor | None = None
    value_o: torch.Tensor | None = None         # [B, T, register] values the publications would write
    value_e: torch.Tensor | None = None


def plan_logits(tower, trace) -> torch.Tensor:
    """``[3, B, T, 256]`` with the copy relationship, if any."""
    cfg = tower.relational.config
    delta = ops.capped(tower.relational.integrate(trace.z, trace.messages), trace.z, cfg.integrate_cap)
    if getattr(trace, 'copy_value', None) is not None:
        rms = trace.z.pow(2).mean(-1, keepdim=True).sqrt()
        delta = delta + trace.copy_gate[None, ..., None] * rms * trace.copy_value[None]
    return ops.decode(tower, trace.z + delta)


def act(tower, z: torch.Tensor, messages: torch.Tensor, copy_gate=None, copy_value=None) -> torch.Tensor:
    """Decode of one latent with its messages and copy: logits."""
    delta = ops.capped(tower.relational.integrate(z, messages), z, tower.relational.config.integrate_cap)
    if copy_value is not None:
        delta = delta + copy_gate[..., None] * z.pow(2).mean(-1, keepdim=True).sqrt() * copy_value
    return ops.decode(tower, z + delta)


def embedding_rms(tower) -> torch.Tensor:
    """The mean row RMS of the frozen byte embedding: the reference of a byte-free stimulation."""
    return tower.core.backbone.embed.weight.detach().pow(2).mean(-1).sqrt().mean()


def latent_payload(tower, stimulus, value, gate) -> torch.Tensor:
    """The input of a latent transition: the stimulation components, each capped against the frozen
    embedding's RMS as a next-byte stimulation is capped against that byte's embedding. ``[B, 128]``."""
    parts = []
    reference = embedding_rms(tower)
    cap = tower.relational.config.stimulus_cap
    if stimulus is not None:
        parts.append(ops.capped(stimulus, reference.expand_as(stimulus), cap))
    if value is not None:
        parts.append(gate[:, None] * ops.capped(value, reference.expand_as(value), cap))
    return sum(parts)


def latent_step(tower, state, payload: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """The frozen recurrence applied to a latent input instead of an embedded byte: no byte, no position
    advance. ``weight [B]`` in [0, 1] is whether it happens (exact selection at 0 and 1). Returns the
    transition's mixed output (the channel block over it is the evolved orientation)."""
    block = tower.core.backbone.blocks[0]
    cells, tail = state.cells[0], state.tails[0]
    mixed, after, new_tail = _recur(block, payload[:, None, :], cells, tail)
    w = weight[:, None, None, None]
    state.cells = [w * after + (1 - w) * cells]
    w = weight[:, None, None]
    state.tails = [None if new_tail is None else w * new_tail + (1 - w) * tail]
    return mixed


def _recur(block, z: torch.Tensor, cells: torch.Tensor, tail):
    """One position of the frozen recurrence on input ``z [B, 1, 128]``: ``(read mixed into z, cells, tail)``."""
    ersa = block.ersa
    active = torch.cat((torch.zeros_like(cells[..., :3]), cells[..., 3:]), -1)
    query, key, stored, retain, erase, write, opened, new_tail = ersa.signals(block.norm(z), tail)
    after = delta_step(active, key[:, 0], stored[:, 0], retain=retain[:, 0], erase=erase[:, 0], write=write[:, 0])
    read = read_cells(after, query[:, 0])
    if ersa.read_norm:
        read = read * torch.rsqrt(read.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    if opened is not None:
        read = read * opened[:, 0][..., None]
    mixed = z + ersa.out(read.flatten(-2))[:, None, :]
    return mixed, torch.cat((cells[..., :3], after[..., 3:]), -1), new_tail


def step_serial(tower, x: torch.Tensor, state, stimulus: torch.Tensor | None = None,
                value: torch.Tensor | None = None, gate: torch.Tensor | None = None) -> torch.Tensor:
    """One recurrent step ``x [B, 1]`` through the frozen block with the one-position serial recurrence
    (the chunked kernel's arithmetic for T=1, without its batching overhead; equal to float32 rounding).

    ``stimulus`` (already weighted, R12 ``observe.stimulate``) and ``gate * value`` are added to the input
    embedding, each capped at ``stimulus_cap`` times the embedding's RMS. ``h [B, 128]``."""
    model = tower.core.backbone
    cap = tower.relational.config.stimulus_cap
    z = model.embed(x)
    if tower.lexical is not None and tower.lexical.enabled:
        z, state.history = tower.lexical(z, x, state.history)
    reference = z
    if stimulus is not None:
        z = z + ops.capped(stimulus[:, None, :], reference, cap)
    if value is not None:
        z = z + gate[:, None, None] * ops.capped(value[:, None, :], reference, cap)
    block = model.blocks[0]
    mixed, cells, new_tail = _recur(block, z, state.cells[0], state.tails[0])
    h = mixed + block.channel(block.channel_norm(mixed))
    state.cells = [cells]
    state.tails = [new_tail]
    state.position += 1
    return h[:, 0]


def fixed_projection(seed: int, dtype=torch.float32) -> torch.Tensor:
    """The frozen random map of the fixed-stimulation control (not a parameter)."""
    g = torch.Generator().manual_seed(seed * 7919 + 13)
    return (torch.randn(128, 128, generator=g) / math.sqrt(128)).to(dtype)


def _bernoulli(p: torch.Tensor, generator) -> torch.Tensor:
    return (torch.rand(p.shape, generator=generator, device=p.device) < p).to(p.dtype)


def run(tower, ep, *, routes: forward.Routes = forward.Routes(), decisions: str = 'soft', oracle_pages: bool = False,
        ablate=frozenset(), generator: torch.Generator | None = None, gate_temperature: float = 1.0,
        stimulate_timing: str = 'learned', encoder: opn.OperandEncoder | None = None, relax=frozenset(),
        orientation: tuple | None = None) -> Trace:
    """Execute every plan of episode ``ep`` with the extension relationships of ``tower``. ``relax`` keeps
    some decision parts relaxed under hard execution (R14C diagnosis of the soft-hard gap; never served):
    'retrieval', 'retention', 'source', 'publication', 'copy', 'route'."""
    if decisions not in forward.DECISIONS:
        raise ValueError(f'decisions in {forward.DECISIONS}')
    unknown = [a for a in ablate if a not in forward.INTERVENTIONS and not a.startswith('relation:')]
    if unknown:
        raise ValueError(f'unknown intervention {unknown}')
    if stimulate_timing not in ('learned', 'oracle', 'always'):
        raise ValueError('stimulation timing is learned, oracle or always')
    sub = tower.relational
    cfg = sub.config
    ext = cfg.extension
    B, T = ep.x.shape

    def enabled(name):
        return cfg.enabled(name) and f'relation:{name}' not in ablate

    def extended(name):
        return ext is not None and ext.enabled(name) and f'relation:{name}' not in ablate

    keys = ops.page_keys(tower, ep.pages)
    codes = ops.byte_codes(tower)
    values = ep.pages[:, :, cfg.cursor].long()
    mask = ops.cue_mask(ep.pages, cfg.namespace.encode())
    pages = ep.pages
    if 'evidence_substitution' in ablate:
        keys, values, mask, pages = keys.roll(1, 0), values.roll(1, 0), mask.roll(1, 0), pages.roll(1, 0)

    def retrieve(u, hop, step=None, hard=None, operand=None):
        hard = decisions == 'hard' and 'retrieval' not in relax if hard is None else hard
        if oracle_pages:
            gold = ep.gold[..., hop] if step is None else ep.gold[:, step:step + 1, hop]
            if gold.shape[1] != u.shape[1]:                      # several candidates per position
                gold = gold.repeat_interleave(u.shape[1] // gold.shape[1], dim=1)
            code = codes[torch.gather(values, 1, gold.clamp_min(0))] * (gold >= 0)[..., None]
            index = gold
        else:
            ranked = ops.scores(tower, u, keys, mask)
            code, index = ops.read(ranked, values, codes, hard=hard, temperature=cfg.temperature)
            if operand is not None and hard and ext is not None and ext.verify_top_k:
                index = _verified(ranked, index, pages, operand, ext.verify_top_k)
                code = codes[torch.gather(values, 1, index.clamp_min(0))] * (index >= 0)[..., None]
        if 'harp' in ablate:
            code = torch.zeros_like(code)
        if 'harp_permute' in ablate:
            code = code.roll(1, 0)
        if 'resident' in ablate:
            code, index = torch.zeros_like(code), torch.full_like(index, -1)
        return code, index

    def perturbed(u):
        if 'query_noise' in ablate:
            noise = torch.randn(u.shape, generator=generator, dtype=u.dtype, device=u.device)
            u = u + 0.5 * u.norm(dim=-1, keepdim=True) / math.sqrt(u.shape[-1]) * noise
        return u

    randomly = ext is not None and ext.random_selection
    if set(relax) - {'retrieval', 'retention', 'source', 'publication', 'copy', 'route'}:
        raise ValueError('unknown decision part')

    def how(part):
        return 'soft' if part in relax else decisions

    def gate_value(logit, oracle=None, part=None):
        """A publication-like gate: oracle, or the learned relaxation / threshold / sample."""
        if oracle is not None:
            return oracle.to(tower.dtype)
        if randomly:
            return _bernoulli(torch.full_like(logit, routes.probabilities[2]), generator)
        if how(part) == 'soft':
            return torch.sigmoid(logit / gate_temperature)
        if decisions == 'hard':
            return (logit > 0).to(logit.dtype)
        p = torch.sigmoid(logit)
        sample = _bernoulli(p.detach(), generator)
        return sample + p - p.detach() if decisions == 'st' else sample

    # --------------------------------------------------------------- orientation
    stimulates = ext is not None and ext.stimulates() and 'relation:orient.stimulate' not in ablate
    observes = enabled('observe.stimulate')
    stimulate_gates = None
    if orientation is not None:                       # precomputed (R14 memory policies)
        h, geometry = orientation
    elif ext is None and observes:
        if decisions not in ('soft', 'hard'):
            raise ValueError('stimulation is defined for soft and hard decisions')
        h, geometry, _ = forward._stimulated(tower, ep, retrieve, perturbed, decisions, enabled)
    elif stimulates or observes:
        h, geometry, stimulate_gates = _evolve(tower, ep, retrieve, perturbed, decisions, enabled, extended,
                                               gate_value, generator, stimulate_timing)
    else:
        h, geometry = ops.orient(tower, ep.x, ep.signal)
    if 'ersa_recurrence' in ablate:
        state = tower.new_state(B * T)
        if ep.signal is not None:
            tower.condition(state, ep.signal.repeat_interleave(T))
        h = tower.orient(ep.x.reshape(B * T, 1), state).reshape(B, T, -1)
    if 'ersa' in ablate:
        h = h.roll(1, 0)

    def zero_message():
        return h.new_zeros(B, T, cfg.width)

    def message(head, **values_):
        return sub.emit(head, **values_) if enabled(head) else zero_message()

    # --------------------------------------------------------------- operands of the input stream
    lookups = extended('orient.lookup') or extended('decide.lookup') or extended('orient.retain')
    window = None
    spans = span_valid = None
    if ext is not None and (lookups or extended('observe.retain') or extended('state.operand')
                            or extended('state.copy')):
        spans, span_valid = opn.window_spans(ep.x, ext.spans())
        encoder = encoder or opn.OperandEncoder(tower, cfg.namespace.encode())
        embed = tower.core.backbone.embed.weight
        frames = [torch.cat((embed.new_zeros(B, min(k, T), 128), embed[ep.x[:, :max(T - k, 0)]]), 1)
                  for k in range(ext.window)]
        window = torch.cat(frames, -1)                                    # [B, T, 128 * window]

    # --------------------------------------------------------------- orientation-sourced relationships
    oriented = sub.emit_many(('orient.route', 'orient.route.value', 'orient.query', 'orient.guide',
                              'orient.publish', 'orient.publish.gate'), h=h)
    route_logit = oriented['orient.route'][..., 0]
    utility = oriented['orient.route.value']
    u1 = perturbed(h + oriented['orient.query'] if enabled('orient.query') else h)
    m_guide = oriented['orient.guide'] if enabled('orient.guide') else zero_message()
    go_logit = oriented['orient.publish.gate'][..., 0]
    v_orient = oriented['orient.publish']

    orient_faculty = sub.faculties['orient']

    def ext_emit(faculty, relation, **values_):
        return sub.extension.emit(sub.faculties[faculty], relation, values_)

    # retention gates: the orientation keeps a window operand, chosen by its own head
    g_ro = h.new_zeros(B, T)
    keep = None                                                            # [B, T, S] span kept by orient.retain
    if extended('orient.retain'):
        out = ext_emit('orient', 'orient.retain', h=h, window=window)['orient.retain.gate']
        keep_logits = out[..., 1:].masked_fill(~span_valid, float('-inf'))
        keep_logits = torch.where(span_valid.any(-1, keepdim=True), keep_logits, torch.zeros_like(keep_logits))
        keep = _choose(keep_logits, how('retention'))
        oracle = ep.write_o if (routes.writes or routes.mode) == 'oracle' else None
        g_ro = gate_value(out[..., 0], oracle, 'retention') * span_valid.any(-1)

    # --------------------------------------------------------------- the retrieval decision (depends on h only)
    def decide(logit, oracle, fixed, chance):
        if routes.mode == 'oracle':
            return oracle.to(h.dtype)
        if routes.mode == 'fixed':
            return torch.full_like(logit, float(fixed))
        if routes.mode == 'random':
            return _bernoulli(torch.full_like(logit, chance), generator)
        if how('route') == 'soft' and routes.commitment == 'soft':
            return torch.sigmoid(logit if routes.temperature == 1 else logit / routes.temperature)
        if decisions == 'hard':
            return (logit > 0).to(logit.dtype)
        p = torch.sigmoid(logit)
        behaviour = (1 - routes.explore) * p.detach() + routes.explore / 2 if routes.explore else p.detach()
        sample = _bernoulli(behaviour, generator)
        return sample + p - p.detach() if decisions in ('st', 'soft') else sample

    def first_hop():
        if not enabled('orient.route'):
            return torch.zeros_like(route_logit), None
        if routes.mode == 'value':
            cost = utility.detach() + routes.cost * torch.tensor([0.0, 1.0, 2.0], device=h.device)
            if cfg.max_hops < 2:
                cost[..., 2] = float('inf')
            choice_ = cost.argmin(-1)
            return (choice_ >= 1).to(h.dtype), choice_
        return decide(route_logit, ep.hops >= 1, routes.hops >= 1, routes.probabilities[0]), None

    early = first_hop() if extended('observe.retain') else None

    # --------------------------------------------------------------- hop 1: retrieve, refine, interpret
    def evidence(code):
        if not enabled('observe.evidence'):
            return torch.zeros_like(h)
        return ops.capped(sub.emit('observe.evidence', code=code, h=h), h, cfg.evidence_cap)

    z0 = h if 'apra_all' in ablate else ops.neutral(tower, h)

    def refine(base, code):
        z, d = ops.refine(tower, base, evidence(code))
        if 'apra' in ablate or 'apra_all' in ablate:
            return z0, torch.zeros_like(d)
        if 'apra_permute' in ablate:
            neutral, d = z - d, d.roll(1, 0)
            return neutral + d, d
        return z, d

    span_queries = span_reads = None
    if lookups:
        flat = spans.reshape(-1, spans.shape[-1])
        queries = encoder.queries(flat).to(h.dtype).reshape(B, T * spans.shape[2], -1)
        span_queries = queries
        code_s, index_s = retrieve(queries, 0, hard=True, operand=flat.reshape(B, -1, flat.shape[-1]))
        span_reads = (code_s.reshape(B, T, spans.shape[2], -1), index_s.reshape(B, T, spans.shape[2]))

    pi1 = None
    if extended('orient.lookup'):
        logits = ext_emit('orient', 'orient.lookup', h=h, window=window)['orient.lookup']
        code_l, index_l = retrieve(u1, 0)
        n = spans.shape[2]
        # input-stream sources first: they decide what observe.retain may keep
        stream_valid = torch.cat((torch.ones(B, T, 1, dtype=torch.bool), span_valid), -1)
        stream = logits[..., :1 + n].masked_fill(~stream_valid, float('-inf'))
        stream_pi = _choose(stream, how('source'))
        # the source choice depends on h alone (the register source is always available)
        all_logits = logits.masked_fill(~torch.cat((stream_valid, torch.ones(B, T, 1, dtype=torch.bool)), -1),
                                        float('-inf'))
        if ext.fixed_sources or randomly:
            pi1 = _control_choice(ext, all_logits, 0, generator)
            stream_pi = pi1[..., :1 + n] * (pi1[..., :1 + n].sum(-1, keepdim=True) > 0)
        else:
            pi1 = _choose(all_logits, how('source'))
        stream_codes = torch.cat((code_l[:, :, None], span_reads[0]), 2)
        stream_index = torch.cat((index_l[:, :, None], span_reads[1]), 2)
        stream_best = stream_pi.detach().argmax(-1)
        observed_index = torch.gather(stream_index, 2, stream_best[..., None])[..., 0]
    else:
        code_l, index_l = retrieve(u1, 0)
        observed_index = index_l

    # observed value operand of the first input-stream retrieval, and the retention of it
    value_bytes = value_valid = None
    g_re = h.new_zeros(B, T)
    if ext is not None and (extended('observe.retain') or extended('decide.lookup')):
        value_bytes, value_valid = opn.value_operand(pages, observed_index)

    register_reads = None
    alpha = None
    slots = None
    if ext is not None and (extended('observe.retain') or extended('orient.retain')):
        if extended('observe.retain'):
            observed_code = codes[torch.gather(values, 1, observed_index.clamp_min(0))]
            gate_logit = ext_emit('observe', 'observe.retain', code=observed_code, h=h)['observe.retain.gate'][..., 0]
            oracle = ep.write_e if (routes.writes or routes.mode) == 'oracle' else None
            g_re = gate_value(gate_logit, oracle, 'retention') * value_valid * early[0]     # only after a retrieval
            if pi1 is not None:             # a value reached through the register is not re-retained
                g_re = g_re * (1 - pi1[..., -1])
        S = spans.shape[2]
        kept = keep if keep is not None else torch.zeros(B, T, S, dtype=h.dtype)
        slot_bytes = torch.cat((spans, (value_bytes if value_bytes is not None
                                        else torch.zeros(B, T, opn.KEY_WIDTH, dtype=torch.uint8))[:, :, None]), 2)
        slots = slot_bytes.reshape(B, T * (S + 1), opn.KEY_WIDTH)
        current = h.new_zeros(B, T * (S + 1))
        recalled_alpha = []
        for t in range(T):
            recalled_alpha.append(current)
            if keep is not None:
                new = torch.zeros_like(current)
                new[:, t * (S + 1):t * (S + 1) + S] = kept[:, t]
                current = current + g_ro[:, t, None] * (new - current)
            if extended('observe.retain'):
                new = torch.zeros_like(current)
                new[:, t * (S + 1) + S] = 1.0
                current = current + g_re[:, t, None] * (new - current)
        alpha = torch.stack(recalled_alpha, 1)                              # [B, T, slots]
        if 'register' in ablate:
            alpha = torch.zeros_like(alpha)
        if extended('orient.lookup') or extended('decide.lookup'):
            queries = encoder.queries(slots.reshape(-1, opn.KEY_WIDTH)).to(h.dtype).reshape(B, slots.shape[1], -1)
            code_r, index_r = retrieve(queries, 0, hard=True, operand=slots)
            register_reads = (code_r, index_r)

    def register_source(valid_like):
        """The register-operand lookup: the alpha-weighted reads of the retained operands."""
        if register_reads is None:
            zero = h.new_zeros(B, T, 128)
            return zero, valid_like.new_full((B, T), -1)
        code_r, index_r = register_reads
        code = torch.einsum('btk,bkd->btd', alpha, code_r)
        best = alpha.argmax(-1)
        return code, torch.where(alpha.sum(-1) > 0, torch.gather(index_r, 1, best), torch.full_like(best, -1))

    if extended('orient.lookup'):
        reg_code, reg_index = register_source(index_l)
        candidates = torch.cat((stream_codes, reg_code[:, :, None]), 2)
        indices = torch.cat((stream_index, reg_index[:, :, None]), 2)
        code1 = torch.einsum('bts,btsd->btd', pi1, candidates)
        index1 = torch.gather(indices, 2, pi1.detach().argmax(-1)[..., None])[..., 0]
    else:
        code1, index1 = code_l, index_l
    z1, d1 = refine(h, code1)
    decided = sub.emit_many(('decide.continue', 'decide.correct', 'decide.query'), d=d1, z=z1, h=h)
    continue_logit = decided['decide.continue'][..., 0]
    m1 = decided['decide.correct'] if enabled('decide.correct') else zero_message()
    u2 = perturbed(h + decided['decide.query'] if enabled('decide.query') else h)
    published = sub.emit_many(('observe.publish', 'observe.publish.gate'), code=code1, h=h)
    v1, ge_logit = published['observe.publish'], published['observe.publish.gate'][..., 0]

    # --------------------------------------------------------------- hop 2
    pi2 = None
    if cfg.max_hops >= 2:
        if extended('decide.lookup'):
            logits2 = ext_emit('decide', 'decide.lookup', d=d1, z=z1, h=h)['decide.lookup']
            code_u, index_u = retrieve(u2, 1)
            value2, value2_valid = opn.value_operand(pages, index1)
            qv = encoder.queries(value2.reshape(-1, opn.KEY_WIDTH)).to(h.dtype).reshape(B, T, -1)
            code_v, index_v = retrieve(qv, 1, hard=True, operand=value2)
            reg_code, reg_index = register_source(index_u)
            n = spans.shape[2]
            code_s2, index_s2 = retrieve(span_queries, 1, hard=True, operand=spans.reshape(B, -1, spans.shape[-1]))
            candidates = torch.cat((code_u[:, :, None], code_v[:, :, None], reg_code[:, :, None],
                                    code_s2.reshape(B, T, n, -1)), 2)
            indices = torch.cat((index_u[:, :, None], index_v[:, :, None], reg_index[:, :, None],
                                 index_s2.reshape(B, T, n)), 2)
            valid = torch.cat((torch.ones(B, T, 1, dtype=torch.bool), value2_valid[..., None],
                               torch.ones(B, T, 1, dtype=torch.bool), span_valid), -1)
            masked2 = logits2.masked_fill(~valid, float('-inf'))
            pi2 = _control_choice(ext, masked2, 1, generator) if ext.fixed_sources or randomly \
                else _choose(masked2, how('source'))
            code2 = torch.einsum('bts,btsd->btd', pi2, candidates)
            index2 = torch.gather(indices, 2, pi2.detach().argmax(-1)[..., None])[..., 0]
        else:
            code2, index2 = retrieve(u2, 1)
        z2, d2 = refine(z1, code2)
        m2 = message('decide.correct', d=d2, z=z2, h=h)
        v2 = sub.emit('observe.publish', code=code2, h=h)
    else:
        z2, m2, v2, index2 = z1, m1, v1, torch.full_like(index1, -1)

    # --------------------------------------------------------------- geometry and temporal interpretation
    if 'geometry' in ablate:
        geometry = torch.zeros_like(geometry)
    if 'geometry_permute' in ablate:
        geometry = geometry.roll(1, 0)
    m_geometry = message('geometry.condition', a=geometry[:, None, :].expand(B, T, -1))
    signal = torch.zeros(B, dtype=h.dtype, device=h.device)
    present = torch.zeros(B, dtype=h.dtype, device=h.device)
    if ep.published and ep.signal is not None and 'temporal' not in ablate:
        signal, present = ep.signal.to(h.dtype), torch.ones_like(signal)
    if 'temporal_permute' in ablate:
        signal = signal.roll(1, 0)
    publication = torch.stack((signal, present), -1)[:, None, :].expand(B, T, 2)
    m_temporal = message('temporal.condition', s=publication)

    # --------------------------------------------------------------- decisions
    p_hop2 = routes.probabilities[1]
    p1, choice = early if early is not None else first_hop()
    if cfg.max_hops < 2 or not enabled('decide.continue') or not enabled('orient.route'):
        p2 = torch.zeros_like(p1)
    elif routes.mode == 'value':
        p2 = (choice == 2).to(h.dtype)
    else:
        p2 = decide(continue_logit, ep.hops >= 2, routes.hops >= 2, p_hop2)

    writes = routes.writes or {'oracle': 'oracle', 'random': 'random'}.get(routes.mode, 'learned')

    def publish(logit, oracle, relation):
        if not enabled(relation) or writes == 'never':
            return torch.zeros_like(logit)
        if writes == 'oracle':
            return oracle.to(h.dtype)
        if writes == 'random':
            return _bernoulli(torch.full_like(logit, routes.probabilities[2]), generator)
        if writes == 'fixed':             # the fixed rule: evidence whenever retrieved, orientation at position 0
            if relation == 'observe.publish':
                return torch.ones_like(logit)
            fixed = torch.zeros_like(logit)
            fixed[:, 0] = 1.0
            return fixed
        if how('publication') == 'soft':
            return torch.sigmoid(logit / gate_temperature)
        if decisions == 'hard':
            return (logit > 0).to(logit.dtype)
        p = torch.sigmoid(logit)
        sample = _bernoulli(p.detach(), generator)
        return sample + p - p.detach() if decisions == 'st' else sample

    g_orient = publish(go_logit, ep.write_o, 'orient.publish')
    g_evidence = p1 * publish(ge_logit, ep.write_e, 'observe.publish')
    v_evidence = v1 + p2[..., None] * (v2 - v1)

    # --------------------------------------------------------------- the register (published results)
    register = h.new_zeros(B, cfg.register_width)
    recalled = []
    for t in range(T):
        recalled.append(register)
        register = register + g_orient[:, t, None] * (v_orient[:, t] - register)
        register = register + g_evidence[:, t, None] * (v_evidence[:, t] - register)
    recalled = torch.stack(recalled, 1)
    if 'register' in ablate:
        recalled = torch.zeros_like(recalled)
    m_recall = message('state.recall', r=recalled)
    if extended('state.operand') and alpha is not None:
        operand_code = torch.einsum('btk,bkd->btd', alpha, opn.operand_codes(tower, slots).to(h.dtype))
        m_recall = m_recall + ext_emit('state', 'state.operand', r=recalled, operand=operand_code)['state.operand']

    copy_gate = copy_value = None
    if extended('state.copy') and alpha is not None:
        direction = torch.einsum('btk,bkd->btd', alpha, opn.operand_embedding(tower, slots).to(h.dtype))
        out = ext_emit('orient', 'state.copy', h=h)['state.copy.gate'][..., 0]
        copy_gate = gate_value(out, part='copy')
        copy_value = direction / (direction.pow(2).mean(-1, keepdim=True) + 1e-12).sqrt()
        copy_value = copy_value * (direction.pow(2).sum(-1, keepdim=True) > 0)

    shared = (m_guide, m_geometry, m_temporal, m_recall)
    messages = torch.stack([torch.cat((shared[0], m, *shared[1:]), -1) for m in (zero_message(), m1, m2)])
    z = torch.stack((z0, z1, z2))
    return Trace(z=z, messages=messages, p1=p1, p2=p2, write_o=g_orient, write_e=g_evidence,
                 logits={'route': route_logit, 'continue': continue_logit, 'write_o': go_logit, 'write_e': ge_logit},
                 values=utility, index=torch.stack((index1, index2), -1), h=h, copy_gate=copy_gate,
                 copy_value=copy_value, lookup=pi1, lookup2=pi2, stimulate=stimulate_gates, retain_o=g_ro,
                 retain_e=g_re, value_o=v_orient, value_e=v_evidence)


def _verified(ranked: torch.Tensor, index: torch.Tensor, pages: torch.Tensor, operand: torch.Tensor,
              top_k: int) -> torch.Tensor:
    """Per query ``[B, Q]``: among the ``top_k`` ranked candidates, the first whose key bytes (8..23) equal the
    operand's; the best ranked when none does. Equal scores (identical keys) are ordered as the contiguous
    carrier orders its candidates, so serving chooses the same page."""
    k = min(top_k, ranked.shape[-1])
    order = torch.stack([ResidentCarrier.cue(row).sort().indices for row in pages])    # the directory's order
    arranged = torch.gather(ranked, 2, order[:, None].expand_as(ranked))
    ranking = arranged.argsort(dim=-1, descending=True, stable=True)[..., :k]
    values = torch.gather(arranged, 2, ranking)                                        # [B, Q, k]
    top = torch.gather(order[:, None].expand_as(ranked), 2, ranking)
    index = torch.where(index >= 0, top[..., 0], index)
    keys = pages[:, :, 8:24]                                                           # [B, P, 16]
    picked = torch.gather(keys[:, None].expand(-1, top.shape[1], -1, -1), 2, top[..., None].expand(*top.shape, 16))
    match = (picked == operand[:, :, None].to(picked.dtype)).all(-1) & torch.isfinite(values)
    first = match.int().argmax(-1)
    chosen = torch.gather(top, 2, first[..., None])[..., 0]
    return torch.where(match.any(-1), chosen, index)


def _control_choice(ext, masked: torch.Tensor, hop: int, generator) -> torch.Tensor:
    """The fixed or random operand source of a control (the learned source where the fixed one is invalid)."""
    names = ext.sources() if hop == 0 else ext.sources2()
    valid = torch.isfinite(masked)
    if ext.fixed_sources:
        index = names.index(ext.fixed_sources[hop])
        chosen = torch.full(masked.shape[:-1], index)
        chosen = torch.where(valid[..., index], chosen, torch.full_like(chosen, names.index('learned')))
    else:
        noise = torch.rand(masked.shape, generator=generator).masked_fill(~valid, -1.0)
        chosen = noise.argmax(-1)
    return F.one_hot(chosen, len(names)).to(torch.float32)


def _choose(logits: torch.Tensor, decisions: str) -> torch.Tensor:
    """Source probabilities: the softmax while training, one-hot argmax when hard."""
    if decisions == 'hard':
        return F.one_hot(logits.argmax(-1), logits.shape[-1]).to(torch.float32)
    return torch.softmax(logits, -1)


def _evolve(tower, ep, retrieve, perturbed, decisions, enabled, extended, gate_value, generator, timing):
    """Orientation where each step's input is stimulated by relationships of the previous step: the R12
    evidence stimulation (gated by the route) and the R13 orientation feedback (its own gate and timing)."""
    sub = tower.relational
    cfg = sub.config
    ext = cfg.extension
    B, T = ep.x.shape
    state = tower.new_state(B)
    if ep.signal is not None:
        tower.condition(state, ep.signal)
    geometry = tower.geometry.addressed(state.cells[0]).flatten(1)
    feedback = extended('orient.stimulate')
    control = None if ext is None else ext.stimulus_control
    projection = fixed_projection(tower.config.seed, tower.dtype) if control == 'fixed' else None
    latent = ext is not None and ext.enabled('orient.evolve')     # apply at once, not with the next byte
    stimulus = value = gate = None
    outputs, gates = [], []
    for t in range(T):
        h = step_serial(tower, ep.x[:, t:t + 1], state, stimulus, value, gate)
        outputs.append(h)
        here = h[:, None, :]
        stimulus = value = gate = weight = None
        if enabled('observe.stimulate'):
            oriented = sub.emit_many(('orient.query', 'orient.route'), h=here)
            u = perturbed(here + oriented['orient.query'] if enabled('orient.query') else here)
            code, _ = retrieve(u, 0, t)
            logit = oriented['orient.route'][..., 0]
            weight = torch.sigmoid(logit) if decisions == 'soft' else (logit > 0).to(h.dtype)
            if not enabled('orient.route'):
                weight = torch.zeros_like(weight)
            stimulus = (weight[..., None] * sub.emit('observe.stimulate', code=code, h=here))[:, 0]
            weight = weight[:, 0]
        oracle = (ep.write_o[:, t] | ep.write_e[:, t]).to(h.dtype) if timing == 'oracle' else None
        if control is not None:
            value = h @ projection if control == 'fixed' else \
                torch.randn(B, 128, generator=generator, dtype=h.dtype)
            gate = torch.ones(B, dtype=h.dtype) if oracle is None else oracle
        elif feedback:
            out = sub.extension.emit(sub.faculties['orient'], 'orient.stimulate', {'h': h})
            value = out['orient.stimulate']
            gate = torch.ones(B, dtype=h.dtype) if timing == 'always' else \
                gate_value(out['orient.stimulate.gate'][..., 0], oracle)
        gates.append(gate if gate is not None else torch.zeros(B, dtype=h.dtype))
        if latent and (stimulus is not None or value is not None):
            if extended('orient.evolve'):                        # ablated: the stimulation is dropped
                off = (1 - (weight if weight is not None else 0)) * (1 - (gate if gate is not None else 0))
                latent_step(tower, state, latent_payload(tower, stimulus, value, gate), 1 - off)
            stimulus = value = gate = None
    return torch.stack(outputs, 1), geometry, torch.stack(gates, 1)
