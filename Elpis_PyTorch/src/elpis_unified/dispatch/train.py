"""Staged training of the R19 banks over the frozen components (R19 section 12).

Only bank parameters that took part in a batch's computation receive a gradient; the optimizer skips every other
parameter (no decay, no moment or step change). Gradients are clipped per owner, so one bank's gradient magnitude
never rescales another's update.

Stages: B component interfaces, C pairwise controller-component, D recurrent depth 1-4, E teacher-to-autonomous
schedule, F joint with replay. Stage A (the synthetic reference task) is ``synthetic.py``.
"""
from __future__ import annotations

import dataclasses
import json
import time
from pathlib import Path

import torch

from ..native import evaluate as native_evaluate, tasks, train as native_train
from ..native.engine import Losses
from ..si import tasks as tasks18
from . import executor
from .banks import OWNERS
from .native_env import Env
from .program import Teacher, included, relabel

# loss weights; every name is averaged per category and then over categories before weighting
WEIGHTS = {'operation': 1.0, 'operand': 1.0, 'status': 0.5, 'orient_key': 0.5, 'orient_value': 0.5,
           'orient_read': 0.5, 'output': 1.0, 'compute': 0.5, 'answer': 0.5, 'retain': 0.2}
ALL = tuple(dict.fromkeys(native_train.ALL)) + tasks18.NEW18
INTERFACES = ('lookup', 'assoc', 'equal', 'accum', 'local', 'register')
PAIRS = ('lookup', 'chain', 'tchain', 'assoc', 'overwrite', 'register_lookup', 'delayed', 'accum', 'equal', 'sum',
         'local', 'temporal', 'select', 'retain')


@dataclasses.dataclass(frozen=True)
class Stage:
    name: str
    steps: int
    mix: tuple
    teacher: tuple = (1.0, 1.0)          # probability of executing the labelled operation and arguments, linear
    depth: int = 4
    lr_end: float = 1.0
    replay: int = 0                      # every ``replay``-th batch draws from all families
    adaptive: float = 0.0                # weight of recent loss in the family draw (0: uniform)


def plan(scale: float = 1.0) -> tuple:
    s = lambda n: max(1, int(n * scale))                                                   # noqa: E731
    return (Stage('b_interfaces', s(600), INTERFACES, depth=2),
            Stage('c_pairs', s(1400), PAIRS, teacher=(1.0, 0.8), depth=3, replay=4),
            Stage('d_recurrent', s(3000), ALL, teacher=(0.9, 0.5), depth=4, adaptive=1.0),
            Stage('e_schedule', s(3000), ALL, teacher=(0.5, 0.0), depth=4, adaptive=1.0),
            Stage('f_joint', s(2000), ALL, teacher=(0.0, 0.0), depth=4, lr_end=0.1, adaptive=1.0))


def episode_of(family: str, seed: int, rows: int, depth: int, step: int):
    if family in tasks18.NEW18:
        options = {} if family == 'multibyte' else {'depths': tuple(range(1, min(depth, 3) + 1))}
        return tasks18.make(family, tasks.episode_seed(seed, 'train', step), rows, **options)
    return native_train.episode(family, seed, rows, depth, step)


def direct_bytes(tower, ep) -> torch.Tensor:
    """The selected R13 direct path's byte at every position (frozen; it reads no label)."""
    with torch.no_grad():
        return native_evaluate.direct(tower, ep).argmax(-1)


def env_of(tower, ep, include=None, **options) -> Env:
    if 'direct' not in options.get('ablate', ()):
        options.setdefault('direct', direct_bytes(tower, ep))
    return Env(tower, ep.x, ep.pages, pages2=ep.pages2, switch=ep.switch, signal=ep.signal, include=include, **options)


def parameters(banks) -> dict:
    return {o: [p for n, p in banks.named_parameters() if n.startswith(o + '.')] for o in OWNERS}


class Trainer:
    def __init__(self, tower, seed: int, *, lr: float = 3e-3, weight_decay: float = 0.01, rows: int = 8,
                 filler: float = 0.25, relabel_rate: float = 1.0, log: Path | None = None):
        self.tower, self.banks, self.seed = tower, tower.relational.r19, seed
        tower.requires_grad_(False)
        self.banks.requires_grad_(True)
        self.lr, self.rows, self.filler, self.relabel_rate, self.log = lr, rows, filler, relabel_rate, log
        self.opt = torch.optim.AdamW(self.banks.parameters(), lr=lr, weight_decay=weight_decay, betas=(0.9, 0.98))
        self.gen = torch.Generator().manual_seed(seed)
        self.step = 0
        self.recent: dict = {}                              # family -> running loss

    def family(self, stage: Stage, i: int) -> str:
        mix = ALL if stage.replay and i % stage.replay == stage.replay - 1 else stage.mix
        if stage.adaptive:
            known = [self.recent.get(f) for f in mix]
            default = max([v for v in known if v is not None], default=1.0)
            weight = torch.tensor([0.3 + stage.adaptive * (default if v is None else v) for v in known])
        else:
            weight = torch.ones(len(mix))
        return mix[int(torch.multinomial(weight, 1, generator=self.gen))]

    def batch(self, family: str, depth: int):
        ep = episode_of(family, self.seed, self.rows, depth, self.step)
        if float(torch.rand((), generator=self.gen)) < self.relabel_rate:
            ep = relabel(ep, self.gen)
        return ep

    def train_step(self, ep, teacher_rate: float, lr_scale: float = 1.0) -> dict:
        env = env_of(self.tower, ep, included(ep, self.filler, self.gen))
        teacher = Teacher(env, ep)
        losses = Losses()
        executor.run(self.banks.controller, env, teacher=teacher, force_ops=teacher_rate, losses=losses,
                     generator=self.gen)
        means = {k: losses.mean(k) for k in losses.items}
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

    def update(self) -> None:
        """Clip each owner's present gradients on their own, then step (parameters without a gradient are
        untouched)."""
        for params in parameters(self.banks).values():
            present = [p for p in params if p.grad is not None]
            if present:
                torch.nn.utils.clip_grad_norm_(present, 1.0)
        self.opt.step()

    def run(self, stage: Stage, *, checkpoint: Path | None = None, every: int = 0) -> None:
        start = time.time()
        for i in range(stage.steps):
            frac = i / max(1, stage.steps - 1)
            teacher = stage.teacher[0] + (stage.teacher[1] - stage.teacher[0]) * frac
            family = self.family(stage, i)
            stats = self.train_step(self.batch(family, stage.depth), teacher,
                                    1.0 + (stage.lr_end - 1.0) * frac)
            self.step += 1
            main = stats.get('operation', 0.0) + stats.get('answer', 0.0) + stats.get('operand', 0.0)
            self.recent[family] = main if family not in self.recent else 0.9 * self.recent[family] + 0.1 * main
            if self.log is not None and (i % 25 == 0 or i == stage.steps - 1):
                with open(self.log, 'a') as handle:
                    handle.write(json.dumps({'stage': stage.name, 'i': i, 'step': self.step, 'family': family,
                                             'teacher': round(teacher, 3), 'seconds': round(time.time() - start, 1),
                                             **stats}) + '\n')
            if checkpoint is not None and every and (i + 1) % every == 0:
                self.save(checkpoint)
        if checkpoint is not None:
            self.save(checkpoint)

    def state(self) -> dict:
        return {'banks': self.banks.state_dict(), 'optimizer': self.opt.state_dict(), 'step': self.step,
                'generator': self.gen.get_state(), 'recent': dict(self.recent), 'config': self.banks.cfg.to_dict()}

    def save(self, path: Path) -> None:
        torch.save(self.state(), path)

    def load(self, state: dict) -> None:
        self.banks.load_state_dict(state['banks'])
        self.opt.load_state_dict(state['optimizer'])
        self.step, self.recent = state['step'], dict(state['recent'])
        self.gen.set_state(state['generator'])
