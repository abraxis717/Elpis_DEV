"""Run and train a built scaled model on the structured tasks (Category A) through the unchanged executor."""
from __future__ import annotations

import contextlib
import dataclasses
from pathlib import Path

import torch
from torch.nn import functional as F

from ..dispatch import executor
from ..dispatch.banks import OWNERS
from ..dispatch.program import included
from ..dispatch.r20 import tasks as tasks20
from ..dispatch.r20.env import R20Env
from ..dispatch.r20.evaluate import env_of
from ..dispatch.r20.program import R20Teacher
from ..dispatch.r20.train import WEIGHTS, Losses, R20Trainer, count_batch
from ..dispatch.evaluate import MODES
from .experts import balance_loss, layers_of
from .substrate import ScaledController, modules_of, owner_of


def run(tower, ep, *, mode: str = 'autonomous', ablate: frozenset = frozenset(), trace: list | None = None) -> R20Env:
    force_ops, force_args, stop = MODES[mode]
    device = tower.core.backbone.embed.weight.device
    if device.type != 'cpu':
        ep = to_device(ep, device)
    with torch.no_grad(), on(device):
        env = env_of(tower, ep, ablate=ablate)
        teacher = None if mode == 'autonomous' else R20Teacher(env, ep, tasks20.annotate(ep))
        executor.run(ScaledController(tower), env, teacher=teacher, force_ops=force_ops,
                     force_args=None if teacher is None else force_args, force_stop=stop, trace=trace,
                     generator=torch.Generator(device).manual_seed(0))
    return env


def to_device(obj, device):
    """``obj`` with every tensor (in dataclasses, dicts and lists) on ``device``."""
    if torch.is_tensor(obj):
        return obj.to(device)
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return dataclasses.replace(obj, **{f.name: to_device(getattr(obj, f.name), device)
                                           for f in dataclasses.fields(obj) if f.init})
    if isinstance(obj, dict):
        return {k: to_device(v, device) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(to_device(v, device) for v in obj)
    return obj


def on(device):
    """Make ``device`` the default for new tensors; nothing on the CPU, where the override would cost every call."""
    device = torch.device(device)
    return contextlib.nullcontext() if device.type == 'cpu' else device


def autocast(precision: str, device: str = 'cpu'):
    if precision == 'bf16':
        return torch.autocast(device, dtype=torch.bfloat16)
    if precision == 'fp16':
        return torch.autocast(device, dtype=torch.float16)
    return contextlib.nullcontext()


class ScaleTrainer(R20Trainer):
    """R20's trainer over the interface and substrate trees: one AdamW; a parameter without a gradient (an unrouted
    faculty or expert) is untouched; each owner clipped on its own; the routers' balance objective added."""

    def __init__(self, tower, seed: int, *, lr: float = 1e-3, weight_decay: float = 0.01, rows: int = 8,
                 filler: float = 0.25, log: Path | None = None, precision: str = 'fp32', variation: bool = True,
                 checkpointing: bool = False):
        self.tower, self.seed, self.banks = tower, seed, tower.relational.r20
        self.modules = modules_of(tower)
        tower.requires_grad_(False)
        self.modules.requires_grad_(True)
        self.lr, self.rows, self.filler, self.log, self.precision = lr, rows, filler, log, precision
        self.count_aux, self.variation = True, variation
        self.relabel_rate = 1.0
        self.checkpointing = checkpointing
        self.device = next(self.modules.parameters()).device
        self.opt = torch.optim.AdamW(self.modules.parameters(), lr=lr, weight_decay=weight_decay, betas=(0.9, 0.98))
        self.gen = torch.Generator().manual_seed(seed)                 # episodes are generated on the CPU
        self.device_gen = self.gen if self.device.type == 'cpu' else torch.Generator(self.device).manual_seed(seed)
        self.step = 0
        self.recent: dict = {}
        self.balance = tower.relational.r21.cfg.balance

    def losses_of(self, ep, teacher_rate: float) -> tuple:
        for layer in layers_of(self.tower.relational.r21):
            layer.collect = []
        keep = included(ep, self.filler, self.gen)
        count = count_batch(self.gen) if self.count_aux and self.banks.cfg.count_match else None
        if self.device.type != 'cpu':
            ep, keep, count = to_device((ep, keep, count), self.device)
        with on(self.device):
            env = env_of(self.tower, ep, keep)
            teacher = R20Teacher(env, ep, tasks20.annotate(ep))
            losses = Losses()
            with autocast(self.precision, self.device.type):
                executor.run(ScaledController(self.tower, self.checkpointing), env, teacher=teacher,
                             force_ops=teacher_rate, losses=losses, generator=self.device_gen)
            means = {k: losses.mean(k) for k in losses.items}
            if count is not None:
                bytes_, target = count
                si = self.banks['si']
                emb = self.tower.core.backbone.embed.weight.detach()
                means['count'] = F.cross_entropy(si.count_value(si.byte(emb, bytes_)), target)
        balance = balance_loss(self.tower.relational.r21)
        if balance is not None and self.balance > 0:
            means['balance'] = balance * self.balance
        for layer in layers_of(self.tower.relational.r21):
            layer.collect = None
        return means, env

    def total(self, means: dict) -> torch.Tensor:
        return sum(WEIGHTS.get(k, 1.0) * v for k, v in means.items())

    def train_step(self, ep, teacher_rate: float, lr_scale: float = 1.0) -> dict:
        means, env = self.losses_of(ep, teacher_rate)
        total = self.total(means)
        for group in self.opt.param_groups:
            group['lr'] = self.lr * lr_scale
        self.opt.zero_grad(set_to_none=True)
        with on(self.device):
            total.backward()
            self.update()
        out = {k: round(float(v.detach()), 4) for k, v in means.items()}
        out['total'] = round(float(total.detach()), 4)
        out['events'] = int(env.events.sum())
        out['transactions'] = int(env.include.sum())
        return out

    def update(self) -> None:
        by_owner = {o: [] for o in OWNERS}
        for name, p in self.modules.named_parameters():
            if p.grad is not None:
                by_owner[owner_of(name)].append(p)
        for params in by_owner.values():
            if params:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
        self.opt.step()

    def resume_state(self) -> dict:
        """What exact continuation needs besides the weights and the optimizer."""
        return {'step': self.step, 'generator': self.gen.get_state(),
                'device_generator': self.device_gen.get_state(), 'recent': dict(self.recent)}

    def resume(self, state: dict) -> None:
        self.step, self.recent = state['step'], dict(state['recent'])
        self.gen.set_state(state['generator'])
        self.device_gen.set_state(state['device_generator'])

    def state(self) -> dict:
        return {'modules': self.modules.state_dict(), 'optimizer': self.opt.state_dict(), 'step': self.step,
                'generator': self.gen.get_state(), 'recent': dict(self.recent),
                'config': self.tower.relational.r21.cfg.to_dict()}

    def load(self, state: dict) -> None:
        self.modules.load_state_dict(state['modules'])
        self.opt.load_state_dict(state['optimizer'])
        self.step, self.recent = state['step'], dict(state['recent'])
        self.gen.set_state(state['generator'])
