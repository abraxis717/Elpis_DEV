"""Batched relational execution over episodes: for training and for hard evaluation.

Per position the substrate can act directly (plan 0), retrieve once and refine
(plan 1), or retrieve, refine, retrieve again with a query built from the
correction and refine again (plan 2); orientation and evidence results can be
published into the drone's register and recalled at later positions. Every plan is
computed here so that any routing method can weigh, sample or select them; what a
serving drone executes is only the selected plan (``session.py``), and the
accounting of operations reports the selected plan, not this.

Interventions (``ablate``) change one faculty or relationship and nothing else:

    ersa                  orientation permuted across rows
    ersa_recurrence       orientation from a fresh state at every position
    harp, harp_permute    retrieved codes zeroed / permuted across rows
    evidence_substitution another row's pages
    query_noise           noise on the constructed queries
    apra, apra_permute    refinement corrections zeroed / permuted
    apra_all              APRA removed from the direct latent too
    geometry(_permute)    conditioned geometric state zeroed / permuted
    temporal(_permute)    publication removed / permuted
    register              nothing recalled
    relation:<name>       one relationship disabled
    resident              every resident read returns no page: zero code and index -1 (R14)
    memory                explicit memory reads return zero (R14, ``memory_forward``)
"""
from __future__ import annotations

import dataclasses
import math

import torch

from . import faculties as ops

DECISIONS = ('soft', 'hard', 'st', 'sample')
INTERVENTIONS = ('ersa', 'ersa_recurrence', 'harp', 'harp_permute', 'evidence_substitution', 'query_noise', 'apra',
                 'apra_permute', 'apra_all', 'geometry', 'geometry_permute', 'temporal', 'temporal_permute',
                 'register', 'resident', 'memory')


@dataclasses.dataclass(frozen=True)
class Routes:
    """Who decides: the learned routers, the learned utility estimate, the oracle plan, a fixed plan or chance."""
    mode: str = 'learned'                        # learned | value | oracle | fixed | random
    hops: int = 0                                # fixed
    writes: str | None = None                    # learned | oracle | never
    probabilities: tuple = (0.25, 0.5, 0.05)     # random: hop 1, hop 2 given hop 1, a publication
    cost: float = 0.0                            # value routing: price of one hop
    explore: float = 0.0                         # floor on sampled retrieval and continuation decisions
    commitment: str = 'soft'                     # R14C training: 'st' samples routes in soft passes (straight-through)
    temperature: float = 1.0                     # R14C training: of the route probabilities in soft passes

    def __post_init__(self):
        if self.mode not in ('learned', 'value', 'oracle', 'fixed', 'random'):
            raise ValueError('unknown routing mode')
        if self.commitment not in ('soft', 'st') or not self.temperature > 0:
            raise ValueError('route commitment')


@dataclasses.dataclass
class Trace:
    z: torch.Tensor                  # [3, B, T, 128] latent of each plan before integration
    messages: torch.Tensor           # [3, B, T, messages]
    p1: torch.Tensor                 # [B, T] retrieval decision (probability, sample or indicator)
    p2: torch.Tensor                 # [B, T] second hop given a retrieval
    write_o: torch.Tensor            # [B, T] orientation publication used
    write_e: torch.Tensor            # [B, T] evidence publication used
    logits: dict                     # raw decision logits
    values: torch.Tensor             # [B, T, 3] estimated utility (predicted loss) per plan
    index: torch.Tensor              # [B, T, 2] selected page per hop (-1 none)
    h: torch.Tensor

    def plan_probabilities(self) -> torch.Tensor:
        return torch.stack((1 - self.p1, self.p1 * (1 - self.p2), self.p1 * self.p2))

    def plan(self) -> torch.Tensor:
        """The selected plan per position (hard decisions)."""
        first = self.p1 > 0.5
        return first.long() + (first & (self.p2 > 0.5)).long()


def act(tower, z: torch.Tensor, messages: torch.Tensor) -> torch.Tensor:
    """Decode integration of one latent and its messages: logits."""
    delta = ops.capped(tower.relational.integrate(z, messages), z, tower.relational.config.integrate_cap)
    return ops.decode(tower, z + delta)


def plan_logits(tower, trace: Trace) -> torch.Tensor:
    """``[3, B, T, 256]``."""
    return act(tower, trace.z, trace.messages)


def selected_logits(tower, trace: Trace) -> torch.Tensor:
    """``[B, T, 256]`` of the selected plan."""
    plan = trace.plan()
    logits = plan_logits(tower, trace)
    return torch.gather(logits, 0, plan[None, :, :, None].expand(1, *logits.shape[1:]))[0]


def _bernoulli(p: torch.Tensor, generator) -> torch.Tensor:
    return (torch.rand(p.shape, generator=generator, device=p.device) < p).to(p.dtype)


def run(tower, ep, *, routes: Routes = Routes(), decisions: str = 'soft', oracle_pages: bool = False,
        ablate=frozenset(), generator: torch.Generator | None = None, gate_temperature: float = 1.0,
        orientation: tuple | None = None, stimulus_mode: str | None = None) -> Trace:
    """Execute every plan of episode ``ep`` (see ``fixtures.Episode``) on ``tower``. ``orientation`` is a
    precomputed ``(h, geometry)`` (R14 memory policies); None computes it here. ``stimulus_mode`` sets how the
    evidence stimulation is weighted (R14C): None follows ``decisions`` (R13), 'soft' the route probability,
    'hard' the served threshold, 'st' the threshold with a straight-through gradient, 'st_bounded' the same
    with the gate applied to the capped payload, 'annealed' the
    probability sharpened by ``gate_temperature``."""
    if decisions not in DECISIONS:
        raise ValueError(f'decisions in {DECISIONS}')
    unknown = [a for a in ablate if a not in INTERVENTIONS and not a.startswith('relation:')]
    if unknown:
        raise ValueError(f'unknown intervention {unknown}')
    sub = tower.relational
    cfg = sub.config
    B, T = ep.x.shape

    def enabled(name):
        return cfg.enabled(name) and f'relation:{name}' not in ablate

    keys = ops.page_keys(tower, ep.pages)
    codes = ops.byte_codes(tower)
    values = ep.pages[:, :, cfg.cursor].long()
    mask = ops.cue_mask(ep.pages, cfg.namespace.encode())
    if 'evidence_substitution' in ablate:
        keys, values, mask = keys.roll(1, 0), values.roll(1, 0), mask.roll(1, 0)

    scored: dict = {}                                  # the ranking of each hop's read (training supervision)

    def retrieve(u, hop, step=None):
        if oracle_pages:
            gold = ep.gold[..., hop] if step is None else ep.gold[:, step:step + 1, hop]
            code = codes[torch.gather(values, 1, gold.clamp_min(0))] * (gold >= 0)[..., None]
            index = gold
        else:
            scored[hop] = ops.scores(tower, u, keys, mask)
            code, index = ops.read(scored[hop], values, codes, hard=decisions == 'hard',
                                   temperature=cfg.temperature)
        if 'harp' in ablate:
            code = torch.zeros_like(code)
        if 'harp_permute' in ablate:
            code = code.roll(1, 0)
        if 'resident' in ablate:
            code, index = torch.zeros_like(code), torch.full_like(index, -1)
        return code, index

    stimulus_record = None

    def perturbed(u):
        if 'query_noise' in ablate:
            noise = torch.randn(u.shape, generator=generator, dtype=u.dtype, device=u.device)
            u = u + 0.5 * u.norm(dim=-1, keepdim=True) / math.sqrt(u.shape[-1]) * noise
        return u

    # --------------------------------------------------------------- orientation
    if orientation is not None:
        h, geometry = orientation
    elif cfg.enabled('observe.stimulate') and 'relation:observe.stimulate' not in ablate:
        if decisions not in ('soft', 'hard'):
            raise ValueError('stimulation is defined for soft and hard decisions')
        h, geometry, executed = _stimulated(tower, ep, retrieve, perturbed, decisions, enabled, stimulus_mode,
                                            gate_temperature)
        stimulus_record = executed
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

    # --------------------------------------------------------------- orientation-sourced relationships
    oriented = sub.emit_many(('orient.route', 'orient.route.value', 'orient.query', 'orient.guide',
                              'orient.publish', 'orient.publish.gate'), h=h)
    route_logit = oriented['orient.route'][..., 0]
    utility = oriented['orient.route.value']
    u1 = perturbed(h + oriented['orient.query'] if enabled('orient.query') else h)
    m_guide = oriented['orient.guide'] if enabled('orient.guide') else zero_message()
    go_logit = oriented['orient.publish.gate'][..., 0]
    v_orient = oriented['orient.publish']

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

    code1, index1 = retrieve(u1, 0)
    z1, d1 = refine(h, code1)
    decided = sub.emit_many(('decide.continue', 'decide.correct', 'decide.query'), d=d1, z=z1, h=h)
    continue_logit = decided['decide.continue'][..., 0]
    m1 = decided['decide.correct'] if enabled('decide.correct') else zero_message()
    u2 = perturbed(h + decided['decide.query'] if enabled('decide.query') else h)
    published = sub.emit_many(('observe.publish', 'observe.publish.gate'), code=code1, h=h)
    v1, ge_logit = published['observe.publish'], published['observe.publish.gate'][..., 0]

    # --------------------------------------------------------------- hop 2
    extra_logits: dict = {}
    if cfg.max_hops >= 2:
        code2, index2 = retrieve(u2, 1)
        z2, d2 = refine(h if cfg.second_hop == 'from_neutral' else z1, code2)
        m2 = message('decide.correct', d=d2, z=z2, h=h)
        if cfg.second_hop == 'message':
            m2 = m2 + sub.second_hop(d2)
        elif cfg.second_hop == 'content':
            extra_logits['content2'] = sub.second_hop(d2) @ tower.core.backbone.embed.weight.T
        if 1 in scored:
            extra_logits['scores2'] = scored[1] * cfg.temperature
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
    def decide(logit, oracle, fixed, chance):
        if routes.mode == 'oracle':
            return oracle.to(h.dtype)
        if routes.mode == 'fixed':
            return torch.full_like(logit, float(fixed))
        if routes.mode == 'random':
            return _bernoulli(torch.full_like(logit, chance), generator)
        if decisions == 'soft' and routes.commitment == 'soft':
            return torch.sigmoid(logit if routes.temperature == 1 else logit / routes.temperature)
        if decisions == 'hard':
            return (logit > 0).to(logit.dtype)
        p = torch.sigmoid(logit)
        behaviour = (1 - routes.explore) * p.detach() + routes.explore / 2 if routes.explore else p.detach()
        sample = _bernoulli(behaviour, generator)
        return sample + p - p.detach() if decisions in ('st', 'soft') else sample

    p_hop1, p_hop2 = routes.probabilities[0], routes.probabilities[1]
    if not enabled('orient.route'):
        p1 = torch.zeros_like(route_logit)
    elif routes.mode == 'value':
        cost = utility.detach() + routes.cost * torch.tensor([0.0, 1.0, 2.0], device=h.device)
        if cfg.max_hops < 2:
            cost[..., 2] = float('inf')
        choice = cost.argmin(-1)
        p1 = (choice >= 1).to(h.dtype)
    else:
        p1 = decide(route_logit, ep.hops >= 1, routes.hops >= 1, p_hop1)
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
        if decisions == 'soft':                       # annealed towards the serving threshold during training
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
        recalled.append(register)                       # only what was published before this position
        register = register + g_orient[:, t, None] * (v_orient[:, t] - register)
        register = register + g_evidence[:, t, None] * (v_evidence[:, t] - register)
    recalled = torch.stack(recalled, 1)
    if 'register' in ablate:
        recalled = torch.zeros_like(recalled)
    m_recall = message('state.recall', r=recalled)

    shared = (m_guide, m_geometry, m_temporal, m_recall)
    messages = torch.stack([torch.cat((shared[0], m, *shared[1:]), -1) for m in (zero_message(), m1, m2)])
    z = torch.stack((z0, z1, z2))
    return Trace(z=z, messages=messages, p1=p1, p2=p2, write_o=g_orient, write_e=g_evidence,
                 logits={'route': route_logit, 'continue': continue_logit, 'write_o': go_logit, 'write_e': ge_logit,
                         **extra_logits, **({} if stimulus_record is None else {'stimulus_rms': stimulus_record})},
                 values=utility, index=torch.stack((index1, index2), -1), h=h)


def _stimulated(tower, ep, retrieve, perturbed, decisions, enabled, mode=None, temperature: float = 1.0):
    """Orientation where each step's input is stimulated by the previous step's retrieval: the
    recurrence is unchanged and gradients pass through it (``observe.stimulate``). Also returns the executed
    stimulus RMS relative to the input embedding's, ``[B, T]``."""
    sub = tower.relational
    B, T = ep.x.shape
    state = tower.new_state(B)
    if ep.signal is not None:
        tower.condition(state, ep.signal)
    geometry = tower.geometry.addressed(state.cells[0]).flatten(1)
    stimulus, gate, outputs, executed = None, None, [], []
    embed = tower.core.backbone.embed.weight
    cap = tower.relational.config.stimulus_cap
    for t in range(T):
        with torch.no_grad():
            z = embed[ep.x[:, t:t + 1]]
            added = torch.zeros_like(z) if stimulus is None else ops.capped(stimulus[:, None, :], z, cap)
            added = added if gate is None else gate * added
            executed.append(added.pow(2).mean(-1).sqrt() / z.pow(2).mean(-1).sqrt().clamp_min(1e-12))
        h = ops.orient_step(tower, ep.x[:, t:t + 1], state, stimulus, gate)
        outputs.append(h)
        here = h[:, None, :]
        oriented = sub.emit_many(('orient.query', 'orient.route'), h=here)
        u = perturbed(here + oriented['orient.query'] if enabled('orient.query') else here)
        code, _ = retrieve(u, 0, t)
        logit = oriented['orient.route'][..., 0]
        chosen = mode or ('soft' if decisions == 'soft' else 'hard')
        if chosen == 'soft':
            weight = torch.sigmoid(logit)
        elif chosen == 'annealed':
            weight = torch.sigmoid(logit / temperature)
        else:
            weight = (logit > 0).to(h.dtype)
            if chosen in ('st', 'st_bounded'):
                p = torch.sigmoid(logit)
                weight = weight + (p - p.detach())
        if not enabled('orient.route'):
            weight = torch.zeros_like(weight)
        payload = sub.emit('observe.stimulate', code=code, h=here)
        if chosen == 'st_bounded':                      # same forward values; the gate follows the cap
            stimulus, gate = payload[:, 0], weight[..., None]
        else:
            stimulus = (weight[..., None] * payload)[:, 0]
    return torch.stack(outputs, 1), geometry, torch.cat(executed, 1)
