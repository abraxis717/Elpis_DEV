"""R14: frozen-faculty training of the explicit-memory controller, and hard held-out evaluation.

Training runs every operation hard (sampled with an exploration floor, straight-through gradients), so the
discrete semantics are serving's. Credit for an operation can come from

    supervision     the fixture's oracle operations, in training only, annealed to zero;
    delayed         the task loss through the differentiable memory;
    cf_write        counterfactual write/no-write: the loss of later positions with a sampled write gate flipped;
    cf_read         counterfactual read/no-read: each position's loss with the read on and off.

Without a memory configuration the trainer is the R12/R13 one on the R14 families (reference and indirect arms).
"""
from __future__ import annotations

import dataclasses
import math

import torch
from torch.nn import functional as F

from . import calibration, evolution, fixtures, fixtures14, forward, memory_forward as mf
from .memory_control import KEY_SOURCES, VALUE_SOURCES
from .training import FrozenTrainer, TrainSpec, _ce, need

SCHEMA = 'elpis-memory-trainer/1'


@dataclasses.dataclass(frozen=True)
class MemorySpec(TrainSpec):
    supervision: float = 1.0
    supervision_end: float = 0.75            # fraction of the steps at which operation supervision is gone
    positive_weight: float = 4.0             # of an operation that the oracle performs (gates are rare)
    credit_write: bool = True
    credit_read: bool = True
    credit_samples: int = 8                  # counterfactual write positions per row
    credit_weight: float = 0.5
    memory_cost: float = 0.01                # price of one write, erase or read
    immediate_only: bool = False             # supervision only: no task gradient into operation decisions
    price_value_retrieval: bool = False      # a write of a retrieved value costs a retrieval (``cost``), like a hop
    memory_explore: float = 0.2
    memory_explore_final: float = 0.02
    loads: tuple = ((0.0, (1,)), (0.2, (1, 2)), (0.4, (2, 3, 4)))     # (fraction of steps, store loads)
    random_rates: tuple = ()                 # write, erase, read rates of the random-operation arm
    stages: tuple = ()                       # ((fraction of steps, families), ...); () trains ``families`` throughout

    def __post_init__(self):
        super().__post_init__()
        object.__setattr__(self, 'loads', tuple((float(a), tuple(int(n) for n in b)) for a, b in self.loads))
        object.__setattr__(self, 'random_rates', tuple(float(r) for r in self.random_rates))
        object.__setattr__(self, 'stages', tuple((float(a), tuple(str(f) for f in b)) for a, b in self.stages))
        need(self.supervision >= 0 and 0 < self.supervision_end <= 1 and self.credit_samples >= 1, 'memory spec')
        need(not self.stages or (self.stages[0][0] == 0 and all(g and set(g) <= set(fixtures14.FAMILIES)
                                                               for _, g in self.stages)), 'training stages')


def training_episode(seed: int, step: int, families: tuple, loads: tuple, steps: int, size: int | None = None):
    """One training episode; store families take a load from the curriculum stage of ``step``."""
    need(0 <= step < fixtures.HELD_OFFSET, 'training step outside the training seed range')
    family = families[step % len(families)]
    options: dict = {}
    if family in fixtures14.STORE_FAMILIES:
        allowed = loads[0][1]
        for fraction, group in loads:
            if step >= fraction * steps:
                allowed = group
        options['load'] = allowed[(step // len(families)) % len(allowed)]
    elif family in ('lookup', 'chain') and size is not None and size < len(fixtures.KEYS):
        options['size'] = size
    return fixtures14.FAMILIES[family](seed * 1_000_000 + step, **options)


def oracle_rates(spec: MemorySpec, episodes: int = 200) -> tuple:
    """Mean write, erase and read rates of the oracle on the training mix."""
    totals = torch.zeros(3, dtype=torch.float64)
    for step in range(episodes):
        ep = training_episode(spec.seed, step, spec.families, spec.loads, spec.steps)
        totals += torch.stack([ep.ops[k].double().mean() for k in ('write', 'erase', 'read')])
    return tuple((totals / episodes).tolist())


def supervision_loss(record: mf.Record, ep, spec: MemorySpec, controller: str) -> dict:
    """Operation supervision on the learned logits (the copy gate is learned by every non-oracle controller)."""
    logits, ops = record.props.logits, ep.ops
    out = {}
    # copy on at reads, off at the other scored positions; erased answers are skipped (the controller cannot know
    # before reading that the read will be empty, and an empty read contributes nothing anyway)
    scope = ((ops['read'] | ep.mask) & ~((ep.y == fixtures14.NULL) & ep.mask)).float()
    out['copy'] = (F.binary_cross_entropy_with_logits(logits['copy'][..., 0], ops['read'].float(), reduction='none')
                   * scope).sum() / scope.sum().clamp_min(1)
    if controller != 'learned':
        return out
    weight = torch.tensor(spec.positive_weight)
    for name in ('write', 'erase', 'read'):
        out[name] = F.binary_cross_entropy_with_logits(logits[f'{name}_gate'][..., 0], ops[name].float(),
                                                       pos_weight=weight)
    for head, at, target in (('write_key', ops['write'] | ops['erase'], ops['key']),
                             ('write_value', ops['write'], ops['value']), ('read_key', ops['read'], ops['read_key'])):
        if at.any():
            out[head] = F.cross_entropy(logits[head][at], target[at])
    return out


def _selected_plan(trace) -> tuple:
    plan = trace.plan()
    pick = lambda t: torch.gather(t, 0, plan[None, :, :, None].expand(1, *t.shape[1:]))[0]   # noqa: E731
    return pick(trace.z), pick(trace.messages)


@torch.no_grad()
def _position_losses(tower, ep, z, base_messages, estimate, read, copy) -> torch.Tensor:
    """``[K, B, T]`` scored loss of the selected plan for each of ``K`` variants ``estimate [K, B, T, 128]``,
    ``read [K, B, T]``."""
    K, B, T = read.shape
    flat = lambda x: x.reshape(K * B, *x.shape[2:])                            # noqa: E731
    rows = lambda x: x.repeat(K, *([1] * (x.dim() - 1)))                       # noqa: E731
    message, gate, direction = mf.readout(tower.relational.memory, flat(estimate), flat(read), rows(copy))
    width = message.shape[-1]
    base = rows(base_messages)
    messages = torch.cat((base[..., :-width], base[..., -width:] + message), -1)
    logits = evolution.act(tower, rows(z), messages, gate, direction)
    return (_ce(logits, rows(ep.y)) * rows(ep.mask).float()).reshape(K, B, T)


def credit_loss(tower, ep, trace, record: mf.Record, spec: MemorySpec, generator) -> dict:
    """Counterfactual credit for the write and read gates; only the gate logits receive gradient."""
    logits = record.props.logits
    B, T = ep.x.shape
    z, base = _selected_plan(record.base)
    z, base = z.detach(), base.detach()
    copy = record.props.copy.detach()
    estimate = record.estimate.detach()
    read = record.props.read.detach().round()
    out = {}
    if spec.credit_read:
        on, off = _position_losses(tower, ep, z, base, torch.stack((estimate, estimate)),
                                   torch.stack((torch.ones(B, T), torch.zeros(B, T))), copy)
        delta = on - off
        useful = (delta.abs() > 1e-4).float()
        weight = delta.abs().clamp(max=5.0) * useful
        loss = F.binary_cross_entropy_with_logits(logits['read_gate'][..., 0], (delta < 0).float(), reduction='none')
        out['cf_read'] = (loss * weight).sum() / useful.sum().clamp_min(1)
    if spec.credit_write:
        factual = record.props.write.detach().round()
        write_logit = logits['write_gate'][..., 0]
        K = min(spec.credit_samples, T)
        positions = torch.multinomial(torch.sigmoid(write_logit.detach()) + 0.1, K, generator=generator)   # [B, K]
        rows = torch.arange(B)
        flipped = factual.repeat(K, 1, 1)
        for j in range(K):
            flipped[j, rows, positions[:, j]] = 1 - factual[rows, positions[:, j]]
        with torch.no_grad():
            others = mf.counterfactual(tower, record, flipped)
        variants = torch.cat((estimate[None], others))
        losses = _position_losses(tower, ep, z, base, variants, read.expand(K + 1, B, T), copy)
        later = (torch.arange(T)[None, None, :] >= positions.T[:, :, None]).float()           # [K, B, T]
        change = ((losses[:1] - losses[1:]) * later).sum(-1).T                               # [B, K]
        on = torch.gather(factual, 1, positions) > 0.5
        deltas = torch.where(on, change, -change)                    # loss with the write minus without
        useful = (deltas.abs() > 1e-4).float()
        weight = deltas.abs().clamp(max=5.0) * useful
        loss = F.binary_cross_entropy_with_logits(torch.gather(write_logit, 1, positions), (deltas < 0).float(),
                                                  reduction='none')
        out['cf_write'] = (loss * weight).sum() / useful.sum().clamp_min(1)
        out['cf_write_useful'] = useful.mean().detach()
    return out


class MemoryTrainer(FrozenTrainer):
    """Trains the relational substrate (with the R14 controller) on the memory families, faculties frozen."""

    def __init__(self, tower, spec: MemorySpec):
        super().__init__(tower, spec)
        self.memory = tower.relational.config.memory
        if self.memory is not None and self.memory.controller == 'random' and not spec.random_rates:
            self.spec = spec = dataclasses.replace(spec, random_rates=oracle_rates(spec))
            self.objective.spec = spec

    def calibration_streams(self) -> list:
        return [fixtures14.FAMILIES[f](calibration.SEED + i, rows=16).x
                for i, f in enumerate(dict.fromkeys(self.spec.families))]

    def families_at(self, step: int) -> tuple:
        families = self.spec.families
        for fraction, group in self.spec.stages:
            if step >= fraction * self.spec.steps:
                families = group
        return families

    def episode(self, step: int):
        spec = self.spec
        return training_episode(spec.seed, step, self.families_at(step), spec.loads, spec.steps,
                                self.context_size(step))

    def clipping_groups(self) -> list:
        """The controller's parameters and the rest, each clipped on its own: operation gradients pass through
        reads divided by the small embedding scale and must not scale down the other relationships' updates."""
        memory = {id(p) for p in (self.tower.relational.memory.parameters() if self.memory is not None else ())}
        groups = [[p for p in self.parameters if id(p) in memory], [p for p in self.parameters if id(p) not in memory]]
        return [g for g in groups if g]

    def step(self) -> dict:
        metrics = self.backward(self.episode(self.step_count), self.step_count)
        norms = [torch.nn.utils.clip_grad_norm_(group, self.spec.grad_clip) for group in self.clipping_groups()]
        need(all(math.isfinite(float(n)) for n in norms), 'non-finite gradient')
        self.optimizer.step()
        self.step_count += 1
        metrics.update(grad_norm=[round(float(n), 4) for n in norms], step=self.step_count)
        return metrics

    def supervision_weight(self, step: int) -> float:
        spec = self.spec
        if spec.immediate_only:
            return spec.supervision
        end = spec.supervision_end * spec.steps
        if step >= end:
            return 0.0
        return spec.supervision * min(1.0, 2 * (1 - step / end))       # full for half of the window, then down

    def explore_floor(self, step: int) -> float:
        spec = self.spec
        through = min(1.0, step / max(1.0, 0.8 * spec.steps))
        return spec.memory_explore + (spec.memory_explore_final - spec.memory_explore) * through

    def backward(self, ep, step: int) -> dict:
        if self.memory is None:
            return super().backward(ep, step)
        spec = self.spec
        generator = torch.Generator().manual_seed(spec.seed * 1_000_003 + step)
        self.optimizer.zero_grad(set_to_none=True)
        learned = self.memory.controller == 'learned'
        trace, record = mf.run(self.tower, ep, routes=spec.routes, decisions=self.objective.decisions(),
                               mode='sample', floor=self.explore_floor(step), generator=generator,
                               ablate=frozenset(spec.ablate), oracle_pages=spec.oracle_pages,
                               gate_temperature=self.objective.temperature(step),
                               rates=spec.random_rates or None, detach=spec.immediate_only)
        loss, metrics = self.objective(ep, trace, step, generator)
        props = record.props
        operations = (props.write + props.erase + props.read).mean()
        if learned:
            loss = loss + spec.memory_cost * operations
            if spec.price_value_retrieval:
                retrievals = props.write * props.write_value[..., VALUE_SOURCES.index('retrieved')]
                loss = loss + spec.cost * retrievals.mean()
        weight = self.supervision_weight(step)
        if weight and self.memory.controller != 'oracle':
            terms = supervision_loss(record, ep, spec, self.memory.controller)
            loss = loss + weight * sum(terms.values())
            metrics['supervision'] = float(sum(terms.values()).detach())
        if learned and not spec.immediate_only and (spec.credit_write or spec.credit_read):
            terms = credit_loss(self.tower, ep, trace, record, spec, generator)
            credit = sum(v for k, v in terms.items() if k in ('cf_read', 'cf_write'))
            loss = loss + spec.credit_weight * credit
            metrics['credit'] = float(credit.detach()) if torch.is_tensor(credit) else 0.0
            if 'cf_write_useful' in terms:
                metrics['cf_write_useful'] = float(terms['cf_write_useful'])
        need(torch.isfinite(loss), 'non-finite loss')
        loss.backward()
        with torch.no_grad():
            metrics.update(loss=float(loss.detach()), family=ep.family, writes=float(props.write.mean()),
                           erases=float(props.erase.mean()), reads=float(props.read.mean()),
                           p_hop1=float(trace.p1.detach().mean()),
                           p_hop2=float((trace.p1 * trace.p2).detach().mean()))
        return metrics

    def state_dict(self) -> dict:
        return {**super().state_dict(), 'schema': SCHEMA}

    @classmethod
    def load(cls, path, tower) -> 'MemoryTrainer':
        payload = torch.load(path, map_location='cpu', weights_only=True)
        need(payload.get('schema') == SCHEMA, 'not a memory trainer checkpoint')
        need(tower.config.to_dict() == payload['tower_config'], 'tower configuration differs from the checkpoint')
        trainer = cls(tower, MemorySpec.from_dict(payload['spec']))
        need(trainer.digest_before == payload['frozen_digest'], 'frozen faculties differ from the checkpoint')
        state = tower.state_dict()
        state.update(payload['trainable'])
        tower.load_state_dict(state)
        trainer.optimizer.load_state_dict(payload['optimizer'])
        trainer.step_count = payload['step']
        return trainer


# ------------------------------------------------------------------ evaluation
def _execute(tower, ep, mode: str, ablate, rates, routes, generator, oracle_pages):
    """``(trace, record or None)`` of one held-out episode with hard (or soft, for reporting) decisions."""
    if tower.relational.config.memory is not None:
        return mf.run(tower, ep, routes=routes, decisions=mode, mode=mode, ablate=frozenset(ablate),
                      rates=rates, generator=generator, oracle_pages=oracle_pages, gate_temperature=1.0)
    options = dict(routes=routes, decisions=mode, oracle_pages=oracle_pages, ablate=frozenset(ablate),
                   generator=generator, gate_temperature=1.0)
    if tower.relational.config.extension is not None:
        return evolution.run(tower, ep, **options), None
    return forward.run(tower, ep, **options), None


def _logits(tower, trace) -> torch.Tensor:
    module = evolution if isinstance(trace, evolution.Trace) else forward
    return module.plan_logits(tower, trace)


class _Operations:
    """Per operation type: performed at oracle positions (and with the oracle's operands), and elsewhere."""

    def __init__(self):
        self.counts = {k: [0, 0, 0, 0] for k in ('write', 'erase', 'read')}   # oracle, hit, strict, other
        self.positions = 0

    def add(self, record: mf.Record, ep) -> None:
        props, ops = record.props, ep.ops
        self.positions += ep.x.numel()
        key = props.write_key.argmax(-1)
        value = props.write_value.argmax(-1)
        read_key = props.read_key.argmax(-1)
        same = {'write': (key == ops['key']) & (value == ops['value']), 'erase': key == ops['key'],
                'read': read_key == ops['read_key']}
        done = {'write': props.write > 0.5, 'erase': (props.erase > 0.5) & (props.write <= 0.5),
                'read': props.read > 0.5}
        for name, c in self.counts.items():
            oracle = ops[name]
            c[0] += int(oracle.sum())
            c[1] += int((done[name] & oracle).sum())
            c[2] += int((done[name] & oracle & same[name]).sum())
            c[3] += int((done[name] & ~oracle).sum())

    def report(self) -> dict:
        out = {}
        for name, (oracle, hit, strict, other) in self.counts.items():
            out[name] = {'oracle_positions': oracle, 'necessary_recall': hit / oracle if oracle else None,
                         'operand_agreement': strict / oracle if oracle else None,
                         'unnecessary_rate': other / max(1, self.positions)}
        return out


@torch.no_grad()
def evaluate(tower, names, seed: int, *, ablate=(), rates=None, oracle_pages: bool = False, soft: bool = False,
             routes: forward.Routes | None = None, episodes: dict | None = None,
             evaluation: dict = fixtures14.EVALUATION) -> dict:
    """Held-out accuracy of each evaluation entry with hard execution (``soft`` adds the relaxation beside it),
    per scored kind, memory operations against the oracle's, hops, and exactness of the reads."""
    routes = routes or forward.Routes()
    generator = torch.Generator().manual_seed(seed + 97)
    out = {}
    for name in names:
        items = fixtures14.heldout(name, seed, evaluation) if episodes is None else episodes[name]
        totals = {'n': 0, 'correct': 0.0, 'soft': 0.0, 'ce': 0.0, 'hops': 0.0, 'positions': 0, 'unnecessary_hops': 0,
                  'missing_hops': 0, 'reads': 0, 'exact_reads': 0}
        kinds: dict = {}
        operations = _Operations()
        for ep in items:
            trace, record = _execute(tower, ep, 'hard', ablate, rates, routes, generator, oracle_pages)
            logits = _logits(tower, trace)
            plan = trace.plan()
            selected = torch.gather(logits, 0, plan[None, :, :, None].expand(1, *logits.shape[1:]))[0]
            correct = selected.argmax(-1) == ep.y
            ce = _ce(selected, ep.y)
            if soft:
                relaxed, _ = _execute(tower, ep, 'soft', ablate, rates, routes, generator, oracle_pages)
                soft_correct = (relaxed.plan_probabilities() * (_logits(tower, relaxed).argmax(-1) == ep.y)).sum(0)
                totals['soft'] += float(soft_correct[ep.mask].sum())
            totals['n'] += int(ep.mask.sum())
            totals['correct'] += float(correct[ep.mask].sum())
            totals['ce'] += float(ce[ep.mask].sum())
            totals['hops'] += float(plan.sum())
            totals['positions'] += plan.numel()
            totals['unnecessary_hops'] += int((plan > ep.hops).sum())
            totals['missing_hops'] += int((plan < ep.hops).sum())
            for kind in ep.kind[ep.mask].unique().tolist():
                at = ep.mask & (ep.kind == kind)
                entry = kinds.setdefault(fixtures14.KINDS[kind], [0.0, 0])
                entry[0] += float(correct[at].sum())
                entry[1] += int(at.sum())
            if record is not None:
                operations.add(record, ep)
                embedding = tower.core.backbone.embed.weight
                at = ep.ops['read'] & ep.mask
                if at.any():
                    want = embedding[ep.y[at]] * (ep.y[at] != fixtures14.NULL)[:, None]
                    error = (record.estimate[at] - want).abs().amax(-1)
                    totals['reads'] += int(at.sum())
                    totals['exact_reads'] += int((error < 1e-4).sum())
        entry = {'n': totals['n'], 'accuracy': totals['correct'] / max(1, totals['n']),
                 'ce': totals['ce'] / max(1, totals['n']), 'hops_per_position': totals['hops'] / totals['positions'],
                 'unnecessary_hop_rate': totals['unnecessary_hops'] / totals['positions'],
                 'missing_hop_rate': totals['missing_hops'] / totals['positions'],
                 'kinds': {k: {'accuracy': v[0] / v[1], 'n': v[1]} for k, v in kinds.items()}}
        if soft:
            entry['soft_accuracy'] = totals['soft'] / max(1, totals['n'])
        if tower.relational.config.memory is not None:
            entry['operations'] = operations.report()
            entry['exact_read_rate'] = totals['exact_reads'] / totals['reads'] if totals['reads'] else None
        out[name] = entry
    return out


def mean_accuracy(report: dict, names) -> float:
    return sum(report[n]['accuracy'] for n in names) / len(names)


ACCURACY_NAMES = ('assoc1', 'assoc2', 'assoc4', 'overwrite', 'erase', 'register', 'retain16', 'retain128',
                  'register_lookup', 'delayed', 'memory_mixed')
__all__ = ['ACCURACY_NAMES', 'KEY_SOURCES', 'MemorySpec', 'MemoryTrainer', 'VALUE_SOURCES', 'evaluate',
           'mean_accuracy', 'oracle_rates', 'supervision_loss', 'credit_loss', 'training_episode']
