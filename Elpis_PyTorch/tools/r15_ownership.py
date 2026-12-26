#!/usr/bin/env python3
"""Who owns every trainable tensor, which task families move it, and what one control event costs.

  r15_ownership.py --cache DIR --seed 40001 [--arm r15] [--out evidence/R15/PARAMETER_OWNERSHIP.json]

Gradients are those of one training batch per family at the end of training; the update is the distance from
the seeded initial value. MACs count nn.Linear multiplications only, for one row of each operation.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / p) for p in ('src', 'Tower/src', 'OODA/src', 'OODA/Hermes/src', 'UCB/src', 'tools')]

import torch
from torch import nn

import r15_experiments as ex
from elpis_unified.recurrent import core, train


def owner(name: str) -> str:
    parts = name.split('.')
    if parts[:2] == ['relational', 'control']:
        return f'control/{parts[2]}'
    if '.memory.' in name:
        return 'memory'
    if parts[:2] == ['relational', 'faculties']:
        return f'faculty/{parts[2]}'
    return '/'.join(parts[:2])


def macs(tower, call) -> int:
    """Multiplications of the linear layers one call runs."""
    total, hooks = [0], []

    def count(module, inputs, output):
        total[0] += module.in_features * module.out_features * (output.numel() // module.out_features)

    for m in tower.modules():
        if isinstance(m, nn.Linear):
            hooks.append(m.register_forward_hook(count))
    with torch.no_grad():
        call()
    for h in hooks:
        h.remove()
    return total[0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', type=Path, required=True)
    ap.add_argument('--seed', type=int, default=40001)
    ap.add_argument('--arm', default='r15')
    ap.add_argument('--out', type=Path, default=ROOT / 'evidence/R15/PARAMETER_OWNERSHIP.json')
    args = ap.parse_args()
    torch.set_num_threads(1)
    path = ex.checkpoint(args.cache.resolve(), args.arm, args.seed)
    payload = torch.load(path, map_location='cpu', weights_only=False)
    settings = {**payload['control'], **payload['spec']}
    initial = {n: p.detach().clone() for n, p in ex.build(args.seed, settings).named_parameters()}
    tower = ex.build(args.seed, settings)
    spec = ex.spec_of(args.seed, {k: v for k, v in payload['spec'].items() if k != 'seed'})
    trainer = train.Trainer(tower, spec)
    trainer.load_state_dict(payload)
    step = payload['step'] - 1

    moved: dict = {n: [] for n, _ in trainer.named}
    for family in dict.fromkeys(spec.mix):
        ep = train.training_episode(dataclasses.replace(spec, mix=(family,), stage_end=0.0), step)
        trainer.optimizer.zero_grad(set_to_none=True)
        loss, _ = trainer.forward(ep, step)
        if loss.requires_grad:
            loss.backward()
        for n, p in trainer.named:
            if p.grad is not None and float(p.grad.abs().max()) > 0:
                moved[n].append(family)

    rows = []
    for n, p in trainer.named:
        delta = (p.detach() - initial[n]).pow(2).mean().sqrt()
        rows.append({'name': n, 'owner': owner(n), 'shape': list(p.shape), 'count': p.numel(),
                     'update_rms': float(delta), 'initial_rms': float(initial[n].pow(2).mean().sqrt()),
                     'families_with_gradient': moved[n]})
    by_owner: dict = {}
    for r in rows:
        got = by_owner.setdefault(r['owner'], {'tensors': 0, 'parameters': 0, 'with_gradient': 0, 'updated': 0})
        got['tensors'] += 1
        got['parameters'] += r['count']
        got['with_gradient'] += r['count'] * bool(r['families_with_gradient'])
        got['updated'] += r['count'] * (r['update_rms'] > 0)

    n, width = 1, tower.relational.config.width
    h = torch.zeros(n, 128)
    ctl = tower.relational.control
    mem = torch.zeros(n, width)
    obs = torch.zeros(n, ctl.facts.in_features)
    a = torch.zeros(n, ctl.bridge.in_features)
    messages = {k: torch.zeros(n, width) for k in ('guide', 'geometry', 'temporal', 'recall', 'correct')}
    cost = {'orient_decide': macs(tower, lambda: core.orient_decide(tower, h + 1, mem, obs)),
            'query': macs(tower, lambda: core.query(tower, a + 1)),
            'evidence': macs(tower, lambda: core.evidence(tower, h + 1, h + 1)),
            'refine': macs(tower, lambda: core.refine(tower, ctl.config.base, h + 1, h + 1, h + 1)),
            'decide': macs(tower, lambda: core.decide(tower, h + 1, h + 1, h + 1, a + 1, obs, h + 1)),
            'act': macs(tower, lambda: core.act(tower, h + 1, messages, torch.zeros(n, 1), h + 1, obs,
                                                torch.zeros(n, dtype=torch.long)))}
    report = {'arm': args.arm, 'seed': args.seed, 'checkpoint_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
              'trainable': sum(r['count'] for r in rows),
              'trainable_with_gradient': sum(r['count'] for r in rows if r['families_with_gradient']),
              'frozen': sum(p.numel() for name, p in tower.named_parameters()
                            if name in set(trainer.frozen_names)),
              'buffers': {name: list(b.shape) for name, b in tower.named_buffers()},
              'frozen_digest': trainer.frozen_conservation(), 'owners': by_owner,
              'linear_macs_per_row': cost, 'tensors': rows}
    ex.save_json(args.out, report)
    print({k: report[k] for k in ('trainable', 'trainable_with_gradient', 'frozen')}, cost)


if __name__ == '__main__':
    main()
