"""R20 evaluation in the R16 record format (the same scorer as R13-R19). Autonomous runs construct no teacher and no
annotation; supplied modes are diagnostics."""
from __future__ import annotations

import torch

from ...native import evaluate as native_evaluate
from .. import executor
from ..banks import ACT, BIND, MISS, OBSERVE, RECALL, REFINE, REVISE
from ..evaluate import MODES, report as report19
from . import tasks as tasks20
from .banks import COMBINE
from .env import R20Env
from .program import R20Teacher
from .train import env_of

COGNITIVE = (RECALL, OBSERVE, BIND, REFINE, REVISE, MISS, COMBINE)


def run(tower, ep, *, mode: str = 'autonomous', ablate: frozenset = frozenset(), state_ablation: str | None = None,
        trace: list | None = None, objective: dict | None = None) -> R20Env:
    force_ops, force_args, stop = MODES[mode]
    with torch.no_grad():
        env = env_of(tower, ep, ablate=ablate, objective=objective)
        teacher = None if mode == 'autonomous' else R20Teacher(env, ep, tasks20.annotate(ep))
        executor.run(tower.relational.r20.controller, env, teacher=teacher, force_ops=force_ops,
                     force_args=None if teacher is None else force_args, force_stop=stop, trace=trace,
                     state_ablation=state_ablation, generator=torch.Generator().manual_seed(0))
    return env


def report(env: R20Env, ep) -> dict:
    out = report19(env, ep)
    out['engaged'] = torch.isin(env.ops_log, torch.tensor(COGNITIVE)).any(1).view(ep.x.shape)
    return out


def records(tower, ep, *, graph0: int = 0, **options) -> dict:
    env = run(tower, ep, **options)
    base = torch.zeros(*ep.x.shape, 256)
    return native_evaluate.records(tower, ep, out=report(env, ep), base=base, graph0=graph0)


def entries(tower, suite: dict, seed: int, split: str, *, ci: bool = True, **options) -> tuple:
    out, raw = {}, {}
    for name, make in suite.items():
        parts = [records(tower, ep, graph0=100_000 * k, **options) for k, ep in enumerate(make(seed, split))]
        raw[name] = native_evaluate.merge(parts)
        out[name] = native_evaluate.summarize(raw[name], ci=ci)
    return out, raw


__all__ = ['COGNITIVE', 'ACT', 'env_of', 'run', 'report', 'records', 'entries']
