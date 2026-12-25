"""Frozen-faculty training of the relational substrate, routing objectives and evaluation.

The optimizer owns the relational parameters only (``joint=True`` is a separate,
explicitly labelled experimental arm that trains every tower parameter). The
frozen parameters and buffers are hashed before and after training. Gradients
reach relational interfaces through the frozen differentiable operations; the
orientation itself is recomputed without a graph only because nothing trainable
feeds it (with ``observe.stimulate`` it is differentiated step by step).

Routing methods (``TrainSpec.method``), all over the same plan space
(act, one hop, two hops; publications relaxed):

    expected    the exact expectation of the loss over the plan distribution
    gumbel      straight-through Gumbel-softmax over plans; one mixed latent is decoded
    reinforce   sampled plans, score-function gradient for the routers with a baseline;
                publications credited with the later positions' losses (delayed credit)
    value       every plan trained equally; a utility head regresses each plan's loss
                and routing takes the cheapest estimate

Serving always takes hard decisions. ``evaluate`` reports hard performance, the
probability-weighted (soft) performance beside it, and the operations of the
selected plans.
"""
from __future__ import annotations

import dataclasses
import math

import torch
from torch.nn import functional as F

from ..checkpoint import cpu_state, state_digest
from . import calibration, credit, evolution, fixtures, fixtures13, forward

SCHEMA = 'elpis-relational-trainer/1'
METHODS = ('expected', 'gumbel', 'reinforce', 'value')
BUFFERS = ('core.backbone.walsh', 'geometry.key')          # deterministic operator tables
# (fraction of the steps, keys on the resident pages): retrieval starts with one candidate, where the value
# path can be learned, and ranking among candidates grows from there; evaluation always uses 16
CURRICULUM = ((0.0, 1), (0.15, 2), (0.3, 4), (0.45, 8), (0.6, 16))


def need(ok, msg):
    if not bool(ok):
        raise RuntimeError(msg)


@dataclasses.dataclass(frozen=True)
class TrainSpec:
    steps: int = 3000
    lr: float = 3e-3
    weight_decay: float = 0.01
    betas: tuple = (0.9, 0.999)
    grad_clip: float = 1.0
    method: str = 'expected'
    cost: float = 0.0                 # price of one hop (retrieval and refinement)
    write_cost: float = 0.0
    entropy: float = 0.02             # routing entropy bonus, annealed away over the first half
    explore: float = 0.2              # floor on every plan's training weight, so no path is starved...
    explore_final: float = 0.02       # ...annealed to this over the first 80% of the steps
    gate_temperature: float = 0.1     # publication gates anneal from temperature 1 to this (serving thresholds)
    families: tuple = fixtures.TRAIN_MIX
    routes: forward.Routes = forward.Routes()
    oracle_pages: bool = False        # controlled interfaces: the gold page instead of the query
    ablate: tuple = ()                # interventions held during training (trained-without controls)
    joint: bool = False               # arm F: every tower parameter trains
    value_weight: float = 1.0
    curriculum: tuple = CURRICULUM    # ((fraction of steps, resident keys), ...); () uses full contexts
    # families the curriculum applies to: with one resident key, the memory families could be answered by
    # retrieving at the question mark, a strategy that turns wrong as soon as there are two keys
    curriculum_families: tuple = ('lookup', 'chain')
    seed: int = 40001
    stimulate_timing: str = 'learned'        # learned | oracle | always (extension stimulation)
    stimulate_cost: float = 0.0              # price of one stimulated step
    calibration: tuple = ()                  # interface inputs to condition (relational/calibration.py)
    credit: str | None = None                # None | 'counterfactual' publication credit
    credit_samples: int = 4
    credit_gate_weight: float = 1.0
    credit_content_weight: float = 0.5
    content_weight: float = 0.5              # R14E 'content' successor: second-page value from the correction
    hop2_page_weight: float = 0.0            # R14E: the second query's page scores against the gold page
    stimulus_commitment: str | None = None   # R14C: evidence stimulation weighting in training (see forward.run)
    route_commitment: str | None = None      # R14C: retrieval decisions in training; None: probabilities
    span_supervision: float = 0.0            # R14F: the first lookup against the complete identity span
    span_anneal: bool = False                # annealed to zero by mid-training (curriculum arm)

    def __post_init__(self):
        object.__setattr__(self, 'families', tuple(self.families))
        object.__setattr__(self, 'ablate', tuple(self.ablate))
        object.__setattr__(self, 'calibration', tuple(self.calibration))
        object.__setattr__(self, 'curriculum', tuple((float(a), int(b)) for a, b in self.curriculum))
        object.__setattr__(self, 'betas', tuple(float(b) for b in self.betas))
        object.__setattr__(self, 'curriculum_families', tuple(self.curriculum_families))
        need(self.method in METHODS, f'method in {METHODS}')
        need(self.steps >= 1 and self.lr > 0 and self.cost >= 0 and self.entropy >= 0, 'training spec')
        need(0 <= self.explore_final <= self.explore < 1, 'exploration floor')
        need(0 < self.gate_temperature <= 1, 'gate temperature')
        need(self.stimulate_timing in ('learned', 'oracle', 'always'), 'stimulation timing')
        need(self.stimulus_commitment in (None, 'soft', 'st', 'st_bounded', 'annealed'), 'stimulus commitment')
        need(self.route_commitment in (None, 'st', 'annealed'), 'route commitment')
        need(self.route_commitment is None or self.method == 'expected', 'route commitment with expected loss')
        need(self.credit in (None, 'counterfactual'), 'publication credit')

    def to_dict(self) -> dict:
        out = dataclasses.asdict(self)
        out['routes']['probabilities'] = list(out['routes']['probabilities'])
        out['families'], out['ablate'] = list(self.families), list(self.ablate)
        out['calibration'] = list(self.calibration)
        out['curriculum'] = [list(c) for c in self.curriculum]
        out['betas'] = list(self.betas)
        out['curriculum_families'] = list(self.curriculum_families)
        return out

    @classmethod
    def from_dict(cls, data: dict) -> 'TrainSpec':
        routes = dict(data['routes'])
        routes['probabilities'] = tuple(routes['probabilities'])
        return cls(**{**data, 'routes': forward.Routes(**routes)})


def ownership(tower, joint: bool = False) -> dict:
    """Which parameters train: the relational substrate (and, only in the joint arm, the faculties)."""
    groups = {'trainable': [], 'frozen': []}
    for name, p in tower.named_parameters():
        train = name.startswith('relational.') or joint
        groups['trainable' if train else 'frozen'].append(name)
    return groups


def frozen_digest(tower, names) -> str:
    """SHA-256 over the named parameters and buffers (their values, dtypes and shapes)."""
    state = cpu_state(tower)
    picked = {n: state[n] for n in names}
    for name, buffer in tower.named_buffers():
        if name in BUFFERS:
            picked[name] = buffer.detach().cpu()
    return state_digest(picked)


def uses_evolution(tower, spec: TrainSpec) -> bool:
    """Whether a run needs the R13 forward pass; otherwise it is exactly the R12 one."""
    return (tower.relational.config.extension is not None or spec.routes.writes == 'fixed'
            or spec.credit is not None)


def _plan_logits(tower, trace):
    module = evolution if isinstance(trace, evolution.Trace) else forward
    return module.plan_logits(tower, trace)


def plan_cost(spec: TrainSpec, device) -> torch.Tensor:
    return spec.cost * torch.tensor([0.0, 1.0, 2.0], device=device)[:, None, None]


def _bernoulli_entropy(p: torch.Tensor) -> torch.Tensor:
    p = p.clamp(1e-6, 1 - 1e-6)
    return -(p * p.log() + (1 - p) * (1 - p).log())


def _ce(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Per-position cross entropy for ``logits [..., B, T, 256]``."""
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.expand(logits.shape[:-1]).reshape(-1),
                           reduction='none').reshape(logits.shape[:-1])


class Objective:
    """The loss of one episode under one routing method."""

    def __init__(self, tower, spec: TrainSpec):
        self.tower, self.spec = tower, spec
        self.baseline: dict = {}                      # reinforce: running mean loss per family

    def decisions(self) -> str:
        return 'sample' if self.spec.method == 'reinforce' else 'soft'

    def temperature(self, step: int) -> float:
        through = min(1.0, step / max(1.0, 0.8 * self.spec.steps))
        return self.spec.gate_temperature ** through

    def floor(self, step: int) -> float:
        spec = self.spec
        through = min(1.0, step / max(1.0, 0.8 * spec.steps))
        return spec.explore + (spec.explore_final - spec.explore) * through

    def __call__(self, ep, trace, step: int, generator) -> tuple:
        spec, tower = self.spec, self.tower
        mask = ep.mask.float()
        positions = mask.sum().clamp_min(1.0)
        anneal = max(0.0, 1.0 - step / max(1.0, spec.steps / 2))
        learned = spec.routes.mode in ('learned', 'value')
        entropy = 0.0
        if learned and spec.entropy and anneal and spec.method != 'reinforce':
            p1, p2 = trace.p1, trace.p2
            if spec.route_commitment == 'st':           # sampled decisions: the entropy of their probabilities
                p1, p2 = torch.sigmoid(trace.logits['route']), torch.sigmoid(trace.logits['continue'])
            entropy = -spec.entropy * anneal * (_bernoulli_entropy(p1).mean() + _bernoulli_entropy(p2).mean())
        metrics = {}
        floor = self.floor(step) if learned else 0.0
        if spec.method == 'reinforce' and learned:
            loss = self._reinforce(ep, trace, mask, positions, anneal, floor, metrics)
        else:
            if spec.method == 'gumbel' and learned:
                loss = self._gumbel(ep, trace, mask, positions, floor, generator, metrics)
            else:
                ce = _ce(_plan_logits(tower, trace), ep.y)                            # [3, B, T]
                probabilities = trace.plan_probabilities()
                expected = (probabilities * ce).sum(0)
                if spec.method == 'value' and learned:
                    task = (ce.mean(0) * mask).sum() / positions
                    target = ce.detach()
                    regression = ((trace.values.permute(2, 0, 1) - target) ** 2 * mask).sum() / (3 * positions)
                    loss = task + spec.value_weight * regression
                    metrics['value_mse'] = float(regression.detach())
                    writes = spec.write_cost * (trace.write_o + trace.write_e).mean()
                    loss = loss + writes
                else:
                    weighted = expected if not floor else (1 - floor) * expected + floor * ce.mean(0)
                    task = (weighted * mask).sum() / positions
                    compute = (probabilities * plan_cost(spec, ce.device)).sum(0).mean()
                    writes = spec.write_cost * (trace.write_o + trace.write_e).mean()
                    loss = task + compute + writes
                    stimulate = getattr(trace, 'stimulate', None)
                    if spec.stimulate_cost and stimulate is not None:
                        loss = loss + spec.stimulate_cost * stimulate.mean()
                    if spec.credit == 'counterfactual':
                        terms = credit.publication_credit(tower, ep, trace, generator, samples=spec.credit_samples)
                        loss = loss + spec.credit_gate_weight * terms['gate'] + spec.credit_content_weight * terms['content']
                        metrics['credit_positive'] = float(terms['positive'])
                metrics['task'] = float(task.detach())
        if spec.span_supervision and getattr(trace, 'lookup', None) is not None:
            loss = loss + self._span_supervision(ep, trace, step, metrics)
        if 'content2' in trace.logits or spec.hop2_page_weight:
            loss = loss + self._second_hop_supervision(ep, trace, step, metrics)
        return loss + entropy, metrics

    def _span_supervision(self, ep, trace, step: int, metrics):
        """Training-only supervision of the first operand source: the complete identity before the query mark."""
        spec = self.spec
        anneal = max(0.0, min(1.0, 2 * (1 - 2 * step / max(1.0, spec.steps)))) if spec.span_anneal else 1.0
        ext = self.tower.relational.config.extension
        at = ep.mask & (ep.x == fixtures.ASK)
        if not anneal or not at.any():
            return 0.0
        letters = (ep.x >= 65) & (ep.x <= 90)
        length = torch.zeros_like(ep.x)
        run = torch.zeros(len(ep.x), dtype=torch.long)
        for t in range(ep.x.shape[1]):                       # letters ending just before t
            length[:, t] = run
            run = torch.where(letters[:, t], run + 1, torch.zeros_like(run))
        spans = ext.spans()
        index = {(o, n): 1 + i for i, (o, n) in enumerate(spans)}
        usable = at & (length >= 1) & (length <= ext.span_length)
        if not usable.any():
            return 0.0
        gold = torch.tensor([index[(1, int(n))] for n in length[usable]])
        picked = trace.lookup[usable].gather(1, gold[:, None])[:, 0]
        loss = -(picked.clamp_min(1e-9)).log().mean()
        metrics['span_supervision'] = float(loss.detach())
        return anneal * spec.span_supervision * loss

    def _second_hop_supervision(self, ep, trace, step: int, metrics):
        """Training-only supervision of the second hop (R14E), annealed to zero over the second half."""
        spec = self.spec
        anneal = max(0.0, min(1.0, 2 * (1 - step / max(1.0, spec.steps))))
        at = ep.mask & (ep.hops == 2)
        if not anneal or not at.any():
            return 0.0
        total = 0.0
        if 'content2' in trace.logits:
            page = torch.gather(ep.pages[:, :, self.tower.relational.config.cursor].long(), 1,
                                ep.gold[..., 1].clamp_min(0))
            total = total + spec.content_weight * F.cross_entropy(trace.logits['content2'][at], page[at])
        if spec.hop2_page_weight and 'scores2' in trace.logits:
            scores = trace.logits['scores2'][at]
            total = total + spec.hop2_page_weight * F.cross_entropy(scores, ep.gold[..., 1][at])
        metrics['second_hop_supervision'] = float(total.detach()) if torch.is_tensor(total) else 0.0
        return anneal * total

    def _gumbel(self, ep, trace, mask, positions, floor, generator, metrics):
        spec = self.spec
        log_p = ((1 - floor) * trace.plan_probabilities() + floor / 3).clamp_min(1e-9).log()   # [3, B, T]
        noise = -torch.log(-torch.log(torch.rand(log_p.shape, generator=generator).clamp(1e-9, 1 - 1e-9)))
        soft = torch.softmax(log_p + noise, 0)
        hard = F.one_hot(soft.argmax(0), 3).permute(2, 0, 1).to(soft.dtype)
        y = hard + soft - soft.detach()
        z = (y[..., None] * trace.z).sum(0)
        messages = (y[..., None] * trace.messages).sum(0)
        ce = _ce(forward.act(self.tower, z, messages), ep.y)
        task = (ce * mask).sum() / positions
        compute = (trace.plan_probabilities() * plan_cost(spec, ce.device)).sum(0).mean()
        writes = spec.write_cost * (trace.write_o + trace.write_e).mean()
        metrics['task'] = float(task.detach())
        return task + compute + writes

    def _reinforce(self, ep, trace, mask, positions, anneal, floor, metrics):
        spec = self.spec
        route, cont = trace.logits['route'], trace.logits['continue']
        first = trace.p1.detach() > 0.5                               # the sampled (exploring) actions
        second = first & (trace.p2.detach() > 0.5)
        plan = first.long() + second.long()
        with torch.no_grad():                                         # importance weight under the floor
            weight = torch.ones_like(route)
            for logit, taken, ran in ((route, first, None), (cont, second, first)):
                p = torch.sigmoid(logit)
                q = (1 - floor) * p + floor / 2
                ratio = torch.where(taken, p / q.clamp_min(1e-9), (1 - p) / (1 - q).clamp_min(1e-9))
                weight = weight * (ratio if ran is None else torch.where(ran, ratio, torch.ones_like(ratio)))
        z = torch.gather(trace.z, 0, plan[None, :, :, None].expand(1, *trace.z.shape[1:]))[0]
        messages = torch.gather(trace.messages, 0, plan[None, :, :, None].expand(1, *trace.messages.shape[1:]))[0]
        ce = _ce(forward.act(self.tower, z, messages), ep.y)                          # [B, T]
        task = (ce * mask).sum() / positions
        cost = spec.cost * plan.float()
        signal = ce.detach() * mask + cost                                           # credit of this position
        key = ep.family
        baseline = self.baseline.get(key)
        if baseline is None:
            baseline = self.baseline[key] = signal.mean()
        self.baseline[key] = 0.9 * baseline + 0.1 * signal.mean()
        log_p = F.logsigmoid(route) * first + F.logsigmoid(-route) * (~first)
        log_p = log_p + first * (F.logsigmoid(cont) * second + F.logsigmoid(-cont) * (~second))
        router = (weight * (signal - baseline) * log_p).mean()
        # publications are credited with the losses of the positions after them (delayed utility)
        future = torch.flip(torch.cumsum(torch.flip(ce.detach() * mask, (1,)), 1), (1,)) - ce.detach() * mask
        horizon = mask.sum(1, keepdim=True).clamp_min(1.0)
        advantage = future / horizon - (future / horizon).mean(0, keepdim=True)
        writes = 0.0
        for gate, logit, ran in ((trace.write_o, trace.logits['write_o'], None),
                                 (trace.write_e, trace.logits['write_e'], first)):
            chosen = gate.detach() > 0.5
            log_w = F.logsigmoid(logit) * chosen + F.logsigmoid(-logit) * (~chosen)
            if ran is not None:
                log_w = log_w * ran
            writes = writes + ((advantage + spec.write_cost * chosen) * log_w).mean()
        entropy = -spec.entropy * anneal * (_bernoulli_entropy(torch.sigmoid(route)).mean()
                                            + _bernoulli_entropy(torch.sigmoid(cont)).mean())
        metrics['task'] = float(task.detach())
        metrics['baseline'] = float(baseline)
        return task + router + writes + entropy


class FrozenTrainer:
    """Trains ``tower.relational`` on fixture episodes with every faculty frozen."""

    def __init__(self, tower, spec: TrainSpec):
        need(tower.relational is not None, 'the tower has no relational substrate')
        self.tower, self.spec = tower, spec
        tower.set_mode(False)
        if spec.calibration:                  # from the frozen weights as they now are (also on resume)
            self.calibration_report = calibration.calibrate(tower, spec.calibration,
                                                            streams=self.calibration_streams())
        self.groups = ownership(tower, spec.joint)
        trainable = set(self.groups['trainable'])
        for name, p in tower.named_parameters():
            p.requires_grad_(name in trainable)
        self.parameters = [p for n, p in tower.named_parameters() if n in trainable]
        self.optimizer = torch.optim.AdamW(self.parameters, lr=spec.lr, weight_decay=spec.weight_decay,
                                           betas=spec.betas)
        self.frozen_names = self.groups['frozen']
        self.digest_before = frozen_digest(tower, self.frozen_names)
        self.objective = Objective(tower, spec)
        self.step_count = 0

    def calibration_streams(self) -> list:
        """Inputs only (never targets), from the trained families."""
        return [fixtures13.FAMILIES[f](calibration.SEED + i, rows=16).x
                for i, f in enumerate(dict.fromkeys(self.spec.families))]

    def context_size(self, step: int) -> int | None:
        size = None
        for fraction, keys in self.spec.curriculum:
            if step >= fraction * self.spec.steps:
                size = keys
        return size

    def episode(self, step: int):
        size = self.context_size(step)
        family = self.spec.families[step % len(self.spec.families)]
        if size is None or size >= len(fixtures.KEYS) or family not in self.spec.curriculum_families:
            options = {}
        else:
            options = {'size': size}
        return fixtures13.training_episode(self.spec.seed, step, self.spec.families, **options)

    def backward(self, ep, step: int) -> dict:
        """Accumulate the gradient of one episode (no optimizer step)."""
        spec = self.spec
        generator = torch.Generator().manual_seed(spec.seed * 1_000_003 + step)
        self.optimizer.zero_grad(set_to_none=True)
        routes = spec.routes
        if spec.method == 'reinforce' and routes.mode == 'learned':
            routes = dataclasses.replace(routes, explore=self.objective.floor(step))
        elif spec.route_commitment == 'st' and routes.mode == 'learned':
            routes = dataclasses.replace(routes, commitment='st', explore=self.objective.floor(step))
        elif spec.route_commitment == 'annealed' and routes.mode == 'learned':
            routes = dataclasses.replace(routes, temperature=self.objective.temperature(step))
        options = dict(routes=routes, decisions=self.objective.decisions(), oracle_pages=spec.oracle_pages,
                       ablate=frozenset(spec.ablate), generator=generator,
                       gate_temperature=self.objective.temperature(step))
        if uses_evolution(self.tower, spec):
            trace = evolution.run(self.tower, ep, stimulate_timing=spec.stimulate_timing, **options)
        else:
            trace = forward.run(self.tower, ep, stimulus_mode=spec.stimulus_commitment, **options)
        loss, metrics = self.objective(ep, trace, step, generator)
        need(torch.isfinite(loss), 'non-finite loss')
        loss.backward()
        metrics.update(loss=float(loss.detach()), family=ep.family,
                       p_hop1=float(trace.p1.detach().mean()), p_hop2=float((trace.p1 * trace.p2).detach().mean()))
        return metrics

    def step(self) -> dict:
        metrics = self.backward(self.episode(self.step_count), self.step_count)
        norm = torch.nn.utils.clip_grad_norm_(self.parameters, self.spec.grad_clip)
        need(math.isfinite(float(norm)), 'non-finite gradient')
        self.optimizer.step()
        self.step_count += 1
        metrics.update(grad_norm=float(norm), step=self.step_count)
        return metrics

    def train(self, steps: int | None = None, log=None) -> list:
        history = []
        for _ in range(self.spec.steps - self.step_count if steps is None else steps):
            history.append(self.step())
            if log is not None:
                log(history[-1])
        return history

    def frozen_conservation(self) -> dict:
        after = frozen_digest(self.tower, self.frozen_names)
        return {'before': self.digest_before, 'after': after, 'unchanged': after == self.digest_before,
                'frozen_parameters': sum(p.numel() for n, p in self.tower.named_parameters()
                                         if n in set(self.frozen_names)),
                'trainable_parameters': sum(p.numel() for p in self.parameters)}

    # ------------------------------------------------------------ checkpoints
    def state_dict(self) -> dict:
        trainable = {n: v for n, v in cpu_state(self.tower).items() if n in set(self.groups['trainable'])}
        return {'schema': SCHEMA, 'spec': self.spec.to_dict(), 'tower_config': self.tower.config.to_dict(),
                'trainable': trainable, 'optimizer': self.optimizer.state_dict(), 'step': self.step_count,
                'frozen_digest': self.digest_before,
                'baseline': {k: float(v) for k, v in self.objective.baseline.items()}}

    def save(self, path) -> None:
        torch.save(self.state_dict(), path)

    @classmethod
    def load(cls, path, tower) -> 'FrozenTrainer':
        """Resume on a tower with the same frozen weights (checked by digest)."""
        payload = torch.load(path, map_location='cpu', weights_only=True)
        need(payload.get('schema') == SCHEMA, 'not a relational trainer checkpoint')
        need(tower.config.to_dict() == payload['tower_config'], 'tower configuration differs from the checkpoint')
        trainer = cls(tower, TrainSpec.from_dict(payload['spec']))
        need(trainer.digest_before == payload['frozen_digest'], 'frozen faculties differ from the checkpoint')
        state = tower.state_dict()
        state.update(payload['trainable'])
        tower.load_state_dict(state)
        trainer.optimizer.load_state_dict(payload['optimizer'])
        trainer.step_count = payload['step']
        trainer.objective.baseline = {k: torch.tensor(v) for k, v in payload['baseline'].items()}
        return trainer

    def close(self):
        """Back to frozen evaluation (a controlled weight transition for sessions)."""
        return self.tower.seal_inference()

    # ------------------------------------------------------------- attribution
    def gradient_report(self) -> dict:
        """Gradient norm per faculty substrate and per relationship head (last backward)."""
        sub = self.tower.relational
        faculties, heads = {}, {}
        for name, f in sub.faculties.items():
            squares = sum(float(p.grad.square().sum()) for p in f.parameters() if p.grad is not None)
            faculties[name] = math.sqrt(squares)
            for head, module in f.heads.items():
                grads = [p.grad for p in module.parameters() if p.grad is not None]
                heads[head] = math.sqrt(sum(float(g.square().sum()) for g in grads)) if grads else None
        experts = {}
        for name, block in sub.expert_blocks().items():
            if block.up.grad is not None:
                experts[name] = (block.up.grad.flatten(1).square().sum(1)
                                 + block.down.grad.flatten(1).square().sum(1)).sqrt().tolist()
        outside = [n for n, p in self.tower.named_parameters()
                   if n in set(self.frozen_names) and p.grad is not None and float(p.grad.abs().sum()) > 0]
        return {'faculty': faculties, 'relationship_head': heads, 'experts': experts,
                'frozen_parameters_with_gradient': outside}


# ---------------------------------------------------------------- evaluation
@torch.no_grad()
def evaluate(tower, episodes, *, routes: forward.Routes | None = None, ablate=(), oracle_pages: bool = False,
             decisions: str = 'hard', generator=None, gate_temperature: float = 1.0, stimulate_timing: str = 'learned',
             encoder=None) -> dict:
    """Held-out measurement with hard execution of the selected plans.

    Per kind of scored position: accuracy, cross entropy, the probability-weighted
    accuracy over plans (soft) and the plan distribution; over all positions: hops,
    publications, unnecessary and missing hops against the oracle plan."""
    routes = routes or forward.Routes()
    totals: dict = {}
    ops = {'positions': 0, 'hops': 0.0, 'writes': 0.0, 'unnecessary': 0, 'missing': 0, 'plan_correct': 0,
           'stimulations': 0.0, 'retentions': 0.0}
    usage = {'plan_counts': [0, 0, 0]}
    extended = tower.relational.config.extension is not None or routes.writes == 'fixed'

    def execute(ep, mode):
        options = dict(routes=routes, decisions=mode, oracle_pages=oracle_pages, ablate=frozenset(ablate),
                       generator=generator, gate_temperature=gate_temperature)
        if extended:
            return evolution.run(tower, ep, stimulate_timing=stimulate_timing, encoder=encoder, **options)
        return forward.run(tower, ep, **options)

    for ep in episodes:
        trace = execute(ep, decisions)
        logits = _plan_logits(tower, trace)                                      # [3, B, T, 256]
        plan = trace.plan()
        selected = torch.gather(logits, 0, plan[None, :, :, None].expand(1, *logits.shape[1:]))[0]
        ce = _ce(selected, ep.y)
        correct = selected.argmax(-1) == ep.y
        # soft: the probability-weighted accuracy of every plan's prediction
        soft_trace = execute(ep, 'soft') if routes.mode == 'learned' else None
        if soft_trace is not None:
            soft_logits = _plan_logits(tower, soft_trace)
            soft_correct = (soft_trace.plan_probabilities() * (soft_logits.argmax(-1) == ep.y)).sum(0)
        else:
            soft_correct = correct.float()
        for kind in ep.kind[ep.mask].unique().tolist():
            at = ep.mask & (ep.kind == kind)
            entry = totals.setdefault(fixtures13.KINDS[kind], {'n': 0, 'correct': 0.0, 'soft': 0.0, 'ce': 0.0,
                                                               'hops': 0.0, 'horizon': {}})
            entry['n'] += int(at.sum())
            entry['correct'] += float(correct[at].sum())
            entry['soft'] += float(soft_correct[at].sum())
            entry['ce'] += float(ce[at].sum())
            entry['hops'] += float(plan[at].sum())
            if kind in (fixtures.REGISTER, fixtures.REGISTER_LOOKUP, fixtures.DELAYED, fixtures.COMPOSED,
                        fixtures13.RECALL_LOOKUP, fixtures13.RECALL_CHAIN, fixtures13.UPDATE):
                for lo, hi in ((1, 2), (3, 8), (9, 16), (17, 31), (32, 63), (64, 127), (128, 255)):
                    near = at & (ep.horizon >= lo) & (ep.horizon <= hi)
                    if near.any():
                        bucket = entry['horizon'].setdefault(f'{lo}-{hi}', [0.0, 0])
                        bucket[0] += float(correct[near].sum())
                        bucket[1] += int(near.sum())
        ops['positions'] += plan.numel()
        ops['hops'] += float(plan.sum())
        ops['writes'] += float(trace.write_o.sum() + trace.write_e.sum())
        if getattr(trace, 'stimulate', None) is not None:
            ops['stimulations'] += float(trace.stimulate.sum())
        for name in ('retain_o', 'retain_e'):
            if getattr(trace, name, None) is not None:
                ops['retentions'] += float(getattr(trace, name).sum())
        ops['unnecessary'] += int((plan > ep.hops).sum())
        ops['missing'] += int((plan < ep.hops).sum())
        ops['plan_correct'] += int((plan == ep.hops).sum())
        for k in range(3):
            usage['plan_counts'][k] += int((plan == k).sum())
    kinds = {}
    for name, e in totals.items():
        kinds[name] = {'n': e['n'], 'accuracy': e['correct'] / e['n'], 'soft_accuracy': e['soft'] / e['n'],
                       'ce': e['ce'] / e['n'], 'hops': e['hops'] / e['n'],
                       'horizon_accuracy': {k: v[0] / v[1] for k, v in e['horizon'].items()}}
    n = sum(e['n'] for e in totals.values())
    return {'kinds': kinds,
            'accuracy': sum(e['correct'] for e in totals.values()) / max(n, 1),
            'ce': sum(e['ce'] for e in totals.values()) / max(n, 1),
            'soft_accuracy': sum(e['soft'] for e in totals.values()) / max(n, 1),
            'hops_per_position': ops['hops'] / ops['positions'],
            'publications_per_position': ops['writes'] / ops['positions'],
            'stimulations_per_position': ops['stimulations'] / ops['positions'],
            'retentions_per_position': ops['retentions'] / ops['positions'],
            'unnecessary_hop_rate': ops['unnecessary'] / ops['positions'],
            'missing_hop_rate': ops['missing'] / ops['positions'],
            'destination_accuracy': ops['plan_correct'] / ops['positions'],
            'plan_counts': usage['plan_counts']}
