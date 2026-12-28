"""Staged R20 training. Conditional eligibility, per-owner clipping and checkpoint resume are R19's Trainer; the
episodes, environment, program and the independent count-interpretation loss are R20's.

Stages: s1 interfaces, s2 relational binding, s3 composition (transformations through APRA), s4 persistent
objectives, s5 recovery, s6 autonomous schedule, s7 joint consolidation. Every third batch of s1-s5 is drawn from all
families. The held-out register chain is never sampled.
"""
from __future__ import annotations

from pathlib import Path

import torch
from torch.nn import functional as F

from ...native import tasks, train as native_train
from ...native.engine import Losses
from ...recurrent import data as r15
from .. import executor
from ..program import included
from ..train import Stage, Trainer, direct_bytes, episode_of as r19_episode
from . import tasks as tasks20
from .env import R20Env
from .program import R20Teacher

WEIGHTS = {'operation': 1.0, 'operand': 1.0, 'status': 0.5, 'orient_key': 0.5, 'orient_value': 0.5,
           'orient_read': 0.5, 'output': 1.0, 'compute': 0.5, 'answer': 0.5, 'retain': 0.2, 'persist': 0.2,
           'transform_operand': 0.5, 'transform': 1.0, 'count': 0.5}
R19_ALL = tuple(dict.fromkeys(native_train.ALL)) + tasks20.NEW18
ALL = R19_ALL + tasks20.NEW20
INTERFACES = ('equal', 'sum', 'diff', 'order', 'larger', 'register', 'lookup', 'spell')
BINDING = ('equal', 'three', 'shared', 'negq', 'multi', 'pickby', 'order', 'conflict', 'recx', 'tchain', 'relation',
           'register_lookup', 'absent')
COMPOSITION = ('sum', 'diff', 'cond', 'three', 'join', 'accum', 'comp2', 'comp3', 'recx', 'counted', 'walk', 'movedq',
               'select', 'equal', 'relation')
PERSISTENCE = ('spell', 'again', 'compare_prev', 'multibyte')
RECOVERY = ('altrel', 'fallback', 'unresolved', 'tchain', 'absent')


def plan(scale: float = 1.0) -> tuple:
    s = lambda n: max(1, int(n * scale))                                                   # noqa: E731
    return (Stage('s1_interfaces', s(600), INTERFACES, teacher=(1.0, 0.8), depth=2, replay=3),
            Stage('s2_binding', s(800), BINDING, teacher=(0.9, 0.6), depth=3, replay=3),
            Stage('s3_composition', s(1000), COMPOSITION, teacher=(0.8, 0.4), depth=4, replay=3),
            Stage('s4_persistence', s(400), PERSISTENCE, teacher=(0.8, 0.2), depth=4, replay=3),
            Stage('s5_recovery', s(400), RECOVERY, teacher=(0.8, 0.2), depth=4, replay=3),
            Stage('s6_autonomous', s(1500), ALL, teacher=(0.5, 0.0), depth=4, adaptive=1.0),
            Stage('s7_joint', s(1300), ALL, teacher=(0.0, 0.0), depth=4, lr_end=0.1, adaptive=1.0))


def rehearsal_plan(steps: int = 1200) -> tuple:
    """Consolidation of a trained checkpoint: every family, each predecessor family listed three times against once for
    a new one, so most batches rehearse the predecessor's capabilities (Amendment 3)."""
    return (Stage('s8_rehearsal', steps, R19_ALL * 3 + tasks20.NEW20, teacher=(0.5, 0.0), depth=4, lr_end=0.1,
                  adaptive=1.0),)


def counted_plan(steps: int = 600) -> tuple:
    """Regime C: continue a trained checkpoint on complete counted execution through depth 16."""
    return (Stage('c16_counted', steps, ('counted', 'walk', 'counted', 'tchain'), teacher=(0.6, 0.0), depth=16,
                  lr_end=0.3, replay=3),)


def episode_of(family: str, seed: int, rows: int, depth: int, step: int, generator: torch.Generator):
    s = tasks.episode_seed(seed, 'train', step)
    if family in tasks20.MAKERS:
        return tasks20.MAKERS[family](s, rows)
    if family in ('relation', 'walk') and float(torch.rand((), generator=generator)) < 0.7:
        options = {'counts': tuple(range(1, min(depth, 4) + 1))} if family == 'walk' else {}
        return tasks.make(family, s, rows, symbols=False, **options)
    if family == 'counted' and depth > 4:
        return tasks.make(family, s, rows, counts=tuple(range(1, depth + 1)), cycle=24)
    return r19_episode(family, seed, rows, min(depth, 4) if family != 'counted' else depth, step)


def env_of(tower, ep, include=None, **options) -> R20Env:
    if 'direct' not in options.get('ablate', ()):
        options.setdefault('direct', direct_bytes(tower, ep))
    return R20Env(tower, ep.x, ep.pages, pages2=ep.pages2, switch=ep.switch, signal=ep.signal, include=include,
                  **options)


def count_batch(generator: torch.Generator, size: int = 32) -> tuple:
    """Independent count interpretation: count bytes and their counts, other bytes and 0."""
    half = size // 2
    counts = torch.randint(0, len(r15.COUNTS), (half,), generator=generator)
    others = torch.randint(1, 256, (half,), generator=generator)
    table = torch.zeros(256, dtype=torch.long)
    table[torch.tensor(r15.COUNTS)] = torch.arange(1, len(r15.COUNTS) + 1)
    bytes_ = torch.cat((torch.tensor(r15.COUNTS)[counts], others))
    return bytes_, table[bytes_]


class R20Trainer(Trainer):
    def __init__(self, tower, seed: int, *, lr: float = 3e-3, weight_decay: float = 0.01, rows: int = 8,
                 filler: float = 0.25, count_aux: bool = True, variation: bool = True, log: Path | None = None):
        self.tower, self.banks, self.seed = tower, tower.relational.r20, seed
        tower.requires_grad_(False)
        self.banks.requires_grad_(True)
        self.lr, self.rows, self.filler, self.log = lr, rows, filler, log
        self.count_aux, self.variation = count_aux, variation
        self.relabel_rate = 1.0
        self.opt = torch.optim.AdamW(self.banks.parameters(), lr=lr, weight_decay=weight_decay, betas=(0.9, 0.98))
        self.gen = torch.Generator().manual_seed(seed)
        self.step = 0
        self.recent: dict = {}

    def batch(self, family: str, depth: int):
        ep = episode_of(family, self.seed, self.rows, depth, self.step, self.gen)
        if self.variation:
            ep = tasks20.vary(ep, family, self.gen)
        return ep

    def losses_of(self, ep, teacher_rate: float) -> tuple:
        env = env_of(self.tower, ep, included(ep, self.filler, self.gen))
        teacher = R20Teacher(env, ep, tasks20.annotate(ep))
        losses = Losses()
        executor.run(self.banks.controller, env, teacher=teacher, force_ops=teacher_rate, losses=losses,
                     generator=self.gen)
        means = {k: losses.mean(k) for k in losses.items}
        if self.count_aux and self.banks.cfg.count_match:
            bytes_, target = count_batch(self.gen)
            si = self.banks['si']
            emb = self.tower.core.backbone.embed.weight.detach()
            means['count'] = F.cross_entropy(si.count_value(si.byte(emb, bytes_)), target)
        return means, env

    def train_step(self, ep, teacher_rate: float, lr_scale: float = 1.0) -> dict:
        means, env = self.losses_of(ep, teacher_rate)
        total = sum(WEIGHTS[k] * v for k, v in means.items())
        for group in self.opt.param_groups:
            group['lr'] = self.lr * lr_scale
        self.opt.zero_grad(set_to_none=True)
        total.backward()
        self.update()
        out = {k: round(float(v.detach()), 4) for k, v in means.items()}
        out['total'] = round(float(total.detach()), 4)
        out['events'] = int(env.events.sum())
        out['transactions'] = int(env.include.sum())
        return out
