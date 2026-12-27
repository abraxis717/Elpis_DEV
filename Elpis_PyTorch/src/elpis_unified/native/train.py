"""Staged training of the native interfaces. The R13 direct path and every frozen operator are never updated.

Stages (R16K): each faculty alone on labelled inputs, pairs, full composition with annealed teaching, then
self-generated trajectories (the labelled program read as an expert at whatever states the policy reaches), then
joint consolidation. ``joint_plan`` is the matched from-scratch comparison. Supervision is the program; no
labelled depth or revision position ever controls an autonomous rollout.
"""
from __future__ import annotations

import copy
import dataclasses
import math

import torch
from torch.nn import functional as F

from ..relational import faculties as ops
from ..relational.training import frozen_digest
from . import engine, tasks

CHAINS = ('tchain', 'chase', 'walk', 'counted', 'relation', 'lookup', 'chain', 'inverse', 'multi', 'tchain')
COMPUTE = ('equal', 'sum', 'larger', 'three', 'negq', 'conflict', 'join', 'shared')
# register chains (register_chase, register_chain) are held out of training: they are the composition gate
MEMORY = ('register_lookup', 'delayed', 'register', 'assoc', 'overwrite', 'erase', 'retain', 'held', 'pair')
DIRECT = ('local', 'temporal', 'geometric')
OTHER = ('select', 'accum', 'movedq', 'redirect', 'unresolved', 'tchain', 'counted', 'multi')
ALL = CHAINS + COMPUTE + MEMORY + DIRECT + OTHER
ALL_OWNERS = ('orient', 'memory', 'composer', 'observe', 'apra', 'decide', 'revision', 'output', 'compute')
ALL_LOSSES = ('engage', 'memory_gate', 'memory_operand', 'operation', 'operand', 'status', 'output', 'answer')


@dataclasses.dataclass(frozen=True)
class Stage:
    name: str
    steps: int
    owners: tuple
    losses: tuple
    mix: tuple
    teacher: tuple = (1.0, 1.0)          # probability of executing the labelled choice, linear over the stage
    depth: int = 16                      # longest trained chain
    credit: str = 'program'              # operation labels: the program, or counterfactual outcomes
    lr_end: float = 1.0                  # learning rate at the end of the stage, as a fraction (linear)
    pool: int = 0                        # isolation: episodes harvested once, then minibatches of the owner's inputs
    replay: int = 0                      # every ``replay``-th step draws from all families
    adaptive: bool = False               # draw families in proportion to their recent loss
    floor: float = 0.1                   # ... plus this, so learned families keep being practised


def plan(scale: float = 1.0) -> tuple:
    """The progressive sequence; ``scale`` multiplies every stage's steps."""
    s = lambda n: max(1, int(n * scale))                                                   # noqa: E731
    return (
        Stage('s2_route', s(600), ('orient', 'memory'), ('engage', 'memory_gate', 'memory_operand'), ALL, depth=4),
        Stage('s2_harp', s(600), ('composer', 'observe'), ('operand', 'status'), CHAINS + ('redirect',), depth=4),
        Stage('s2_decide', s(600), ('decide',), ('operation',), ALL, depth=8),
        Stage('s2_bind', s(1200), ('compute', 'output'), ('output', 'answer'), COMPUTE + ('select', 'accum'), depth=4),
        Stage('s2_revise', s(400), ('revision', 'composer', 'decide'), ('operand', 'operation'),
              ('movedq', 'redirect'), depth=4),
        Stage('s3_harp_apra', s(800), ('composer', 'observe', 'apra', 'decide', 'output'),
              ('operand', 'status', 'operation', 'output', 'answer'), CHAINS, depth=8),
        Stage('s3_ersa', s(800), ('memory', 'composer', 'output', 'orient'),
              ('memory_gate', 'memory_operand', 'operand', 'output', 'answer', 'engage'), MEMORY, depth=8),
        Stage('s3_apra_decode', s(800), ('apra', 'observe', 'compute', 'output'), ('status', 'output', 'answer'),
              ('accum',) + COMPUTE, depth=4),
        Stage('s4_compose', s(3000), ALL_OWNERS, ALL_LOSSES, ALL, teacher=(1.0, 0.3)),
        Stage('s5_auto', s(2400), tuple(o for o in ALL_OWNERS if o != 'observe'), ALL_LOSSES, ALL,
              teacher=(0.0, 0.0)),
        Stage('s6_joint', s(2000), ALL_OWNERS, ALL_LOSSES, ALL, teacher=(0.0, 0.0), lr_end=0.1),
    )


def joint_plan(scale: float = 1.0) -> tuple:
    """Joint training from scratch with the same total number of updates."""
    total = sum(st.steps for st in plan(scale))
    return (Stage('joint_anneal', int(total * 0.6), ALL_OWNERS, ALL_LOSSES, ALL, teacher=(1.0, 0.0)),
            Stage('joint_auto', total - int(total * 0.6), ALL_OWNERS, ALL_LOSSES, ALL, teacher=(0.0, 0.0),
                  lr_end=0.1))


FIXES = ('compute', 'memory', 'replay', 'adaptive')          # PROTOCOL_AMENDMENT_1
ROUND2 = FIXES + ('output', 'floor')                        # PROTOCOL_AMENDMENT_2
ROUND3 = ROUND2 + ('late',)                                  # PROTOCOL_AMENDMENT_3
ROUND4 = ROUND2 + ('preserve',)                              # PROTOCOL_AMENDMENT_5
REPRESENTATION = ('orient', 'observe')   # what downstream interfaces read; fixed once learned
POOL_BASE = 400_000                      # pool episodes use training seeds no update step reaches


def corrective_plan(scale: float = 1.0, fixes: tuple = FIXES) -> tuple:
    """PROTOCOL_AMENDMENT_1: ``plan`` with isolation of the compute and memory interfaces on their own inputs, the
    compute head's own loss, replay in the narrow stages and loss-proportional sampling in composition."""
    s = lambda n: max(1, int(n * scale))                                                   # noqa: E731
    stages = []
    for stage in plan(scale):
        if 'compute' in fixes and 'compute' in stage.owners and 'answer' in stage.losses:
            stage = dataclasses.replace(stage, losses=stage.losses + ('compute',))
        if 'replay' in fixes and stage.name.startswith(('s2_', 's3_')):
            stage = dataclasses.replace(stage, replay=3)
        if 'adaptive' in fixes and stage.name.startswith(('s4_', 's5_', 's6_')):
            stage = dataclasses.replace(stage, adaptive=True, floor=0.25 if 'floor' in fixes else 0.1)
        if 'preserve' in fixes and stage.name == 's2_harp':   # every record type before observe is fixed
            stage = dataclasses.replace(stage, mix=stage.mix + ('negq', 'conflict'))
        if 'preserve' in fixes and stage.name in ('s3_apra_decode', 's4_compose', 's5_auto', 's6_joint'):
            stage = dataclasses.replace(stage, owners=tuple(o for o in stage.owners if o not in REPRESENTATION))
        stages.append(stage)
        if stage.name == 's2_route' and 'memory' in fixes:
            stages.append(Stage('s2_memory', s(3000), ('memory',), ('memory_gate', 'memory_operand'),
                                MEMORY + ('local', 'tchain', 'equal'), depth=4, pool=400))
        isolation = Stage('s2_compute', s(4000), ('compute',), ('compute',),
                          tuple(f for f in COMPUTE if f != 'larger') + ('accum',), depth=4, pool=600)
        if stage.name == 's2_bind' and 'compute' in fixes and 'late' not in fixes:
            stages.append(isolation)
        if stage.name == 's3_apra_decode' and 'compute' in fixes and 'late' in fixes:
            stages.append(dataclasses.replace(isolation, name='s3_compute'))    # after the hypothesis is learned
        if stage.name == 's3_apra_decode' and 'output' in fixes:
            stages.append(Stage('s3_output', s(3000), ('output',), ('output',),
                                tuple(dict.fromkeys(f for f in ALL if f not in DIRECT)), depth=8, pool=600))
    return tuple(stages)


def episode(family: str, seed: int, rows: int, depth: int, step: int, names: tuple | None = None):
    """One training episode of ``family`` with chains up to ``depth``; ``names`` replaces the identity bytes of the
    families that take them (the others keep their own)."""
    upto = tuple(range(1, depth + 1))
    options: dict = {}
    if family == 'tchain':
        options = {'depths': upto, 'variant': 'mixed'}
    elif family == 'chase':
        options = {'depths': upto, 'symbols': False}
    elif family in ('walk', 'counted'):
        options = {'counts': upto}
    elif family == 'accum':
        options = {'depths': tuple(range(2, max(3, min(depth, 6) + 1)))}
    elif family == 'switchq':
        options = {'depths': tuple(range(3, max(4, min(depth, 6) + 1)))}
    elif family in ('assoc', 'overwrite', 'erase'):
        options = {'load': 1 + step % 4}
    if names is not None and family in tasks.NEW:
        options['names'] = names
    return tasks.make(family, tasks.episode_seed(seed, 'train', step), rows, **options)


def owner_of(name: str) -> str:
    """The faculty that owns a native parameter (projections are owned by their user)."""
    head, rest = name.split('.', 1)
    return rest.split('.')[0] if head in ('byte', 'h', 'count') else head


class Trainer:
    def __init__(self, tower, stages: tuple, seed: int, *, lr: float = 2e-3, rows: int = 8, clip: float = 1.0):
        module = getattr(tower.relational, 'native', None)
        if module is None:
            raise ValueError('attach the native interfaces first')
        self.tower, self.stages, self.seed = tower, stages, seed
        self.lr = lr
        self.rows, self.clip = rows, clip
        tower.set_mode(False)
        for p in tower.parameters():
            p.requires_grad_(False)
        prefix = 'relational.native.'
        self.named = [(n[len(prefix):], p) for n, p in tower.named_parameters() if n.startswith(prefix)]
        self.frozen_names = [n for n, _ in tower.named_parameters() if not n.startswith(prefix)]
        self.digest_before = frozen_digest(tower, self.frozen_names)
        self.optimizer = torch.optim.AdamW([p for _, p in self.named], lr=lr, weight_decay=0.0)
        self.step_count = 0
        self.priority: dict = {}                 # family -> recent loss, for loss-proportional sampling
        self._pool: tuple | None = None

    @property
    def total(self) -> int:
        return sum(s.steps for s in self.stages)

    def stage_at(self, step: int) -> tuple:
        for i, stage in enumerate(self.stages):
            if step < stage.steps:
                return i, stage, step
            step -= stage.steps
        raise ValueError('training is complete')

    def family_at(self, stage) -> str:
        step = self.step_count
        if stage.replay and step % stage.replay == stage.replay - 1:
            return ALL[(step // stage.replay) % len(ALL)]
        if stage.adaptive:
            names = tuple(dict.fromkeys(stage.mix))
            top = max(self.priority.values(), default=1.0) or 1.0
            weight = torch.tensor([stage.floor + self.priority.get(n, top) / top for n in names])
            g = torch.Generator().manual_seed(self.seed * 999_983 + step)
            return names[int(torch.multinomial(weight, 1, generator=g))]
        return stage.mix[step % len(stage.mix)]

    def step(self) -> dict:
        index, stage, inside = self.stage_at(self.step_count)
        for name, p in self.named:
            p.requires_grad_(owner_of(name) in stage.owners)
        for group in self.optimizer.param_groups:
            group['lr'] = self.lr * (1.0 + (stage.lr_end - 1.0) * inside / max(1, stage.steps - 1))
        self.optimizer.zero_grad(set_to_none=True)
        losses = engine.Losses()
        if stage.pool:
            family, teacher = self._isolated(index, stage, losses), 1.0
        else:
            family = self.family_at(stage)
            ep = self.draw(family, self.rows, stage.depth, self.step_count)
            teacher = stage.teacher[0] + (stage.teacher[1] - stage.teacher[0]) * inside / max(1, stage.steps - 1)
            opt = engine.Options(teacher=teacher, supervise=True, seed=self.seed * 1_000_003 + self.step_count)
            if stage.credit == 'counterfactual':
                self._counterfactual(ep, opt, losses)
            else:
                engine.run_episode(self.tower, ep, opt, losses)
        parts = {k: losses.mean(k) for k in stage.losses if k in losses.items}
        metrics = {'stage': stage.name, 'family': family, 'teacher': round(teacher, 3),
                   **{k: float(v.detach()) for k, v in parts.items()}}
        total = sum(parts.values()) if parts else None
        if parts and not stage.pool:
            value = float(sum(v.detach() for v in parts.values()))
            self.priority[family] = 0.7 * self.priority.get(family, value) + 0.3 * value
        if total is not None and total.requires_grad:
            if not torch.isfinite(total):
                raise RuntimeError('non-finite loss')
            total.backward()
            norm, by_owner = 0.0, {}
            for name, p in self.named:
                if p.grad is not None:
                    size = float(torch.nn.utils.clip_grad_norm_([p], self.clip)) ** 2
                    norm += size
                    by_owner[owner_of(name)] = by_owner.get(owner_of(name), 0.0) + size
            metrics.update({f'grad_{k}': math.sqrt(v) for k, v in by_owner.items()})
            if not math.isfinite(norm):
                raise RuntimeError('non-finite gradient')
            metrics['norm'] = math.sqrt(norm)
            self.optimizer.step()
        self.step_count += 1
        return metrics

    def draw(self, family: str, rows: int, depth: int, step: int):
        """The training episode at index ``step``; regimes that change the data override this one method."""
        return episode(family, self.seed, rows, depth, step)

    def _harvest(self, index: int, stage) -> tuple:
        """The owner's inputs and targets under supplied operands (compute, output) or from the frozen
        orientation (memory). Nothing upstream of the trained owner changes within the stage, so a resume rebuilds
        it exactly."""
        collected: list = []
        for i in range(stage.pool):
            family = stage.mix[i % len(stage.mix)]
            ep = self.draw(family, 16, stage.depth, POOL_BASE + 1000 * index + i)
            with torch.no_grad():
                owner = stage.owners[0]
                if owner in ('compute', 'output'):
                    caught: dict = {owner: []}
                    engine.run_episode(self.tower, ep, engine.options(
                        oracle=('engage', 'memory', 'ops', 'keys', 'status'), collect=caught))
                    collected += caught[owner]
                else:
                    h = ops.orient(self.tower, ep.x, ep.signal)[0]
                    x = ep.x
                    x3 = torch.stack((x, F.pad(x[:, :-1], (1, 0)), F.pad(x[:, :-2], (2, 0))), -1)
                    gold = [ep.ops[k] for k in ('write', 'erase', 'read', 'key', 'value', 'read_key')]
                    collected.append(tuple(v.flatten(0, 1) for v in (h, x3, ep.memory_care, *gold)))
        return tuple(torch.cat([c[k] for c in collected]) for k in range(len(collected[0])))

    def _isolated(self, index: int, stage, losses) -> str:
        if self._pool is None or self._pool[0] != index:
            self._pool = (index, self._harvest(index, stage))
        data = self._pool[1]
        g = torch.Generator().manual_seed(self.seed * 1_000_003 + self.step_count)
        module = self.tower.relational.native
        emb = self.tower.core.backbone.embed.weight
        if 'output' in stage.owners:
            pick = torch.randint(len(data[0]), (512,), generator=g)
            *inputs, valid, computed = (v[pick] for v in data)
            point = module.point(emb, *inputs)
            losses.add('output', engine.set_ce(point, valid), computed.long())
        elif 'compute' in stage.owners:
            pick = torch.randint(len(data[0]), (256,), generator=g)
            r, slots, nslot, window, attr, z, y = (v[pick] for v in data)
            out = module.relation(emb, r, slots, nslot, window, attr, z)
            out = out / out.pow(2).mean(-1, keepdim=True).clamp_min(1e-12).sqrt()
            losses.add('compute', F.cross_entropy(self.tower.act(out) * engine.ANSWER_SCALE, y, reduction='none'))
        else:
            pick = torch.randint(len(data[0]), (1024,), generator=g)
            h, x3, care, *gold = (v[pick] for v in data)
            logits = module.memory_ops(emb, h, x3)
            engine.memory_supervision(logits, dict(zip(('write', 'erase', 'read', 'key', 'value', 'read_key'), gold)),
                                      care, losses)
        return f'pool:{stage.name}'

    def _counterfactual(self, ep, opt, losses) -> None:
        """Operation credit from outcomes: at one decision, force each legal operation from the same state, let
        the policy recompute everything after it, and teach the best one. Program labels for operations are not
        used; the other losses are unchanged."""
        event = self.step_count % 4
        tables, batch, _, gen = engine.prepare_episode(self.tower, ep, opt, losses)
        if not len(batch['h0']):                 # no position of this batch needs control: nothing to branch
            return
        with torch.no_grad():
            scores, legal = [], None
            for op in range(6):
                out = engine.act(self.tower, tables, batch,
                                 dataclasses.replace(opt, teacher=0.0, probe_event=event, force_op=op), None, gen)
                answerable = batch['status'] == 0
                resolved = out['status'] == engine.RESOLVED
                ce = torch.nn.functional.cross_entropy(out['logits'], batch['y'], reduction='none')
                penalty = math.log(256.0)
                loss = torch.where(answerable, torch.where(resolved, ce, penalty),
                                   torch.where(resolved, penalty, 0.0))
                scores.append(loss + 1e-3 * out['reads'])           # ties prefer the cheaper outcome
                legal = out['probe']['legal']
            table = torch.stack(scores, 1).masked_fill(~legal, float('inf'))
        rows = engine.Losses()                              # the same self-generated state the branches started from
        out = engine.act(self.tower, tables, batch, dataclasses.replace(opt, teacher=0.0, probe_event=event), rows,
                         gen)
        rows.items.pop('operation', None)
        for name, items in rows.items.items():
            losses.items.setdefault(name, []).extend(items)
        at = out['probe']['rows']
        if out['probe']['logits'] is not None and at.any():
            logits = out['probe']['logits'][at].masked_fill(~legal[at], -1e9)
            losses.add('operation', torch.nn.functional.cross_entropy(logits, table[at].argmin(-1), reduction='none'),
                       table[at].argmin(-1))

    def stage_done(self) -> str | None:
        """The stage that the last step completed, if any."""
        done = 0
        for stage in self.stages:
            done += stage.steps
            if self.step_count == done:
                return stage.name
        return None

    def frozen_conservation(self) -> dict:
        after = frozen_digest(self.tower, self.frozen_names)
        return {'before': self.digest_before, 'after': after, 'unchanged': after == self.digest_before,
                'frozen_and_direct_path_parameters': sum(p.numel() for n, p in self.tower.named_parameters()
                                                         if n in set(self.frozen_names)),
                'native_parameters': sum(p.numel() for _, p in self.named)}

    def state_dict(self) -> dict:
        return {'config': self.tower.relational.native.config.to_dict(), 'seed': self.seed,
                'step': self.step_count, 'frozen_digest': self.digest_before,
                'native': {n: p.detach().clone() for n, p in self.named},
                'optimizer': copy.deepcopy(self.optimizer.state_dict()), 'priority': dict(self.priority)}

    def load_state_dict(self, payload: dict) -> None:
        if payload['frozen_digest'] != self.digest_before:
            raise ValueError('frozen faculties or the direct path differ from the checkpoint')
        with torch.no_grad():
            for name, p in self.named:
                p.copy_(payload['native'][name])
        self.optimizer.load_state_dict(payload['optimizer'])
        self.step_count = payload['step']
        self.priority = dict(payload.get('priority', {}))
