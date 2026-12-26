#!/usr/bin/env python3
"""Why the mixed training missed its floors: measured on a trained seed-1 checkpoint, on training batches only.

  r15_diagnose.py --cache DIR [--arm cal_lr1e-3] [--out evidence/R15/calibration_diagnosis.json]

Reports, per training family, the non-memory gradient norm by module and its largest tensors, whether the
training forward and the hard evaluator make the same source decision on the same batch, and how often that
decision asks for a query where the label requires one.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / p) for p in ('src', 'Tower/src', 'OODA/src', 'OODA/Hermes/src', 'UCB/src', 'tools')]

import torch

import r15_experiments as ex
from elpis_unified.recurrent import core, data, evaluate, train


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', type=Path, required=True)
    ap.add_argument('--arm', default='cal_lr1e-3')
    ap.add_argument('--out', type=Path, default=ROOT / 'evidence/R15/calibration_diagnosis.json')
    args = ap.parse_args()
    torch.set_num_threads(1)
    path = ex.checkpoint(args.cache.resolve(), args.arm, 1)
    payload = torch.load(path, map_location='cpu', weights_only=False)
    tower = ex.build(1, {**payload['control'], **payload['spec']})
    spec = ex.spec_of(1, {k: v for k, v in payload['spec'].items() if k != 'seed'})
    trainer = train.Trainer(tower, spec)
    trainer.load_state_dict(payload)
    step = payload['step'] - 1

    seen = []
    original = core.orient_decide

    def spy(*a):
        out = original(*a)
        seen.append(out['source'].detach().clone())
        return out

    core.orient_decide = spy
    families = {}
    for family in dict.fromkeys(spec.mix):
        only = dataclasses.replace(spec, mix=(family,))
        ep = train.training_episode(only, step)
        trainer.optimizer.zero_grad(set_to_none=True)
        seen.clear()
        loss, metrics = trainer.forward(ep, step)
        trained = seen[0]
        loss.backward()
        other = {n: float(p.grad.norm()) for n, p in trainer.named if p.grad is not None and '.memory.' not in n}
        row = {'loss': round(float(loss.detach()), 3), 'gradient_norm': round(math.sqrt(sum(v * v for v in
               other.values())), 1), 'largest': [[round(v, 1), n] for v, n in
                                                 sorted(((v, n) for n, v in other.items()), reverse=True)[:3]],
               'first_read_hit': round(metrics.get('first_read_hit', float('nan')), 3)}
        seen.clear()
        with torch.no_grad():
            out = evaluate.run(tower, ep, evaluate.Options())
        row['source_logits_train_eval_max_difference'] = float((trained - seen[0]).abs().max())
        needs = ep.mask & (ep.depth > 0) & ((ep.source & (data.LOCAL | data.RECALLED)) > 0)
        if needs.any():
            chosen = trained.argmax(-1).reshape(needs.shape)[needs]
            row['query_positions'] = int(needs.sum())
            row['query_positions_answered_directly'] = int((chosen == 0).sum())
            row['direct_positions'] = int((ep.mask & (ep.depth == 0)).sum())
        families[family] = row
        print(family, row['gradient_norm'], row.get('query_positions_answered_directly'), flush=True)
    core.orient_decide = original
    ex.save_json(args.out, {'arm': args.arm, 'seed': 1, 'step': payload['step'], 'grad_clip': spec.grad_clip,
                            'checkpoint_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                            'families': families})


if __name__ == '__main__':
    main()
