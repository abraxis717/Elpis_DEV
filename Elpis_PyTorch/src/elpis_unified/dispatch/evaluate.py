"""Evaluation in the R16 record format (the same scorer and metrics as R13-R18). Autonomous runs construct no
teacher, so no label can reach execution; supplied-operation, argument and stopping modes are diagnostics."""
from __future__ import annotations

import torch

from ..native import evaluate as native_evaluate
from . import executor, train
from .banks import ACT, BIND, MISS, OBSERVE, RECALL, REFINE, REVISE
from .native_env import Env
from .program import Teacher

MODES = {'autonomous': (0.0, 0.0, ()), 'supplied_ops': (1.0, 0.0, ()), 'supplied_args': (0.0, 1.0, ()),
         'supplied_both': (1.0, 1.0, ()), 'supplied_stopping': (0.0, 0.0, (ACT, MISS))}
# the R16 record's 'engaged' (the control path was taken) includes a memory recall; byte-level memory writes do not
COGNITIVE = (RECALL, OBSERVE, BIND, REFINE, REVISE, MISS)


def run(tower, ep, *, mode: str = 'autonomous', ablate: frozenset = frozenset(), state_ablation: str | None = None,
        trace: list | None = None) -> Env:
    force_ops, force_args, stop = MODES[mode]
    with torch.no_grad():
        env = train.env_of(tower, ep, ablate=ablate)
        teacher = None if mode == 'autonomous' else Teacher(env, ep)
        executor.run(tower.relational.r19.controller, env, teacher=teacher, force_ops=force_ops,
                     force_args=None if teacher is None else force_args, force_stop=stop, trace=trace,
                     state_ablation=state_ablation, generator=torch.Generator().manual_seed(0))
    return env


def report(env: Env, ep) -> dict:
    """The ``run_episode`` report the shared scorer reads."""
    rows = ep.mask.reshape(-1).nonzero()[:, 0]
    cognitive = torch.isin(env.ops_log, torch.tensor(COGNITIVE)).any(1)
    action = {'status': env.outcome[rows], 'reads': env.reads[rows], 'keys': env.keys_log[rows],
              'status_pred': env.status_pred[rows], 'status_gold': env.status_gold[rows], 'logits': env.logits[rows],
              'ops': env.ops_log[rows], 'revised': env.revisions[rows]}
    return {'engaged': cognitive.view(ep.x.shape), 'rows': rows, 'action': action}


def records(tower, ep, *, graph0: int = 0, **options) -> dict:
    env = run(tower, ep, **options)
    base = torch.zeros(*ep.x.shape, 256)
    return native_evaluate.records(tower, ep, out=report(env, ep), base=base, graph0=graph0)


def entries(tower, suite: dict, seed: int, split: str, *, ci: bool = True, **options) -> tuple:
    """``{name: summary}`` and ``{name: record}`` over entries of ``(seed, split) -> [episodes]``."""
    out, raw = {}, {}
    for name, make in suite.items():
        parts = []
        for k, ep in enumerate(make(seed, split)):                   # R16's episode numbering, so records pair
            parts.append(records(tower, ep, graph0=100_000 * k, **options))
        raw[name] = native_evaluate.merge(parts)
        out[name] = native_evaluate.summarize(raw[name], ci=ci)
    return out, raw
