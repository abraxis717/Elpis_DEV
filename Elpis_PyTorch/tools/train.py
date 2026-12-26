#!/usr/bin/env python3
"""Reduced-scale training runner over the synthetic assay fixtures (resumable).

    python -B tools/train.py --task retrieval --steps 200 --out reports/runs/retrieval
    python -B tools/train.py --task mixed --steps 500 --experts orient,cross --out reports/runs/mixed
    python -B tools/train.py --task mixed --steps 800 --out reports/runs/mixed --resume

Writes ``config.json``, ``metrics.jsonl`` and ``checkpoint.pt`` under ``--out``
(``reports/`` is git-ignored; run directories hold weights and are never committed).
Every batch is a function of (task, seed, step), so a resumed run is the same
computation as an uninterrupted one.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--task', default='mixed')
    parser.add_argument('--steps', type=int, default=200, help='total optimizer steps (absolute, for --resume)')
    parser.add_argument('--seed', type=int, default=40001)
    parser.add_argument('--out', required=True)
    parser.add_argument('--rows', type=int, default=8)
    parser.add_argument('--accumulate', type=int, default=1)
    parser.add_argument('--lr', type=float, default=3e-3)
    parser.add_argument('--experts', default='', help='comma-separated expert sites')
    parser.add_argument('--disable', default='', help='comma-separated component ablations')
    parser.add_argument('--eval-every', type=int, default=50)
    parser.add_argument('--resume', action='store_true')
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    import torch

    from elpis_unified import EvidenceRefinerConfig, ExpertConfig, TowerConfig, UnifiedTower, assays
    from elpis_unified.training import Trainer, TrainingConfig

    known = [*assays.TASKS, *assays.VARIANTS]
    if args.task != 'mixed' and args.task not in known:
        raise SystemExit(f'unknown task {args.task!r}; choose from mixed, {", ".join(known)}')
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    checkpoint = out / 'checkpoint.pt'
    if args.resume:
        trainer = Trainer.load(checkpoint)
    else:
        sites = tuple(s for s in args.experts.split(',') if s)
        config = TowerConfig(seed=args.seed, evidence=EvidenceRefinerConfig(),
                             experts=ExpertConfig(sites=sites) if sites else None)
        training = TrainingConfig(lr=args.lr, tbptt=assays.TBPTT,
                                  disable=tuple(s for s in args.disable.split(',') if s))
        trainer = Trainer(UnifiedTower(config), training)
    (out / 'config.json').write_text(json.dumps({**{k: v for k, v in vars(args).items() if k != 'resume'},
                                                 'tower': trainer.tower.config.to_dict()}, indent=1) + '\n')
    tasks = list(assays.TASKS) if args.task == 'mixed' else [args.task]
    held = {task: assays.heldout(task, args.seed) for task in tasks}
    start = time.monotonic()
    with open(out / 'metrics.jsonl', 'a' if args.resume else 'w') as log:
        while trainer.step_count < args.steps:
            step = trainer.step_count
            batches = [assays.training_batch(args.task, args.seed, step * args.accumulate + i, args.rows)
                       for i in range(args.accumulate)]
            report = trainer.step(batches)
            entry = {'step': trainer.step_count, 'loss': report['loss'], 'grad_norm': report['grad_norm']}
            if trainer.step_count % args.eval_every == 0 or trainer.step_count == args.steps:
                entry['held'] = {task: assays.measure(trainer, task, held[task]) for task in tasks}
                entry['memory'] = trainer.memory_report()
                entry['seconds'] = round(time.monotonic() - start, 2)
                print(json.dumps(entry), flush=True)
                trainer.save(checkpoint)
            log.write(json.dumps(entry) + '\n')
    trainer.save(checkpoint)
    return 0


if __name__ == '__main__':
    sys.exit(main())
