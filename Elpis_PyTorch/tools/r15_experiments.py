#!/usr/bin/env python3
"""R15 experiments (CPU, deterministic, one thread per run). See evidence/R15/PROTOCOL.md.

  r15_experiments.py train ARM SEED --cache DIR [--set key=value ...]
  r15_experiments.py evaluate ARM SEED --cache DIR [--split dev|test] [--suite calibration|full]
  r15_experiments.py interventions SEED --cache DIR
  r15_experiments.py calibrate --cache DIR [--jobs 3]
  r15_experiments.py pipeline ARM SEED --cache DIR          train (if needed), test evaluation, interventions
  r15_experiments.py confirm --cache DIR [--jobs 4] [--arms a,b] [--set key=value ...]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / p) for p in ('src', 'Tower/src', 'OODA/src', 'OODA/Hermes/src', 'UCB/src', 'tools')]

SEEDS = (40001, 7, 123)
STEPS = 12000
# arm -> overrides of the training spec and of the control configuration
ARMS = {'r15': {}, 'r15_entangled': {'transition': 'entangled'}, 'r15_copy': {'transition': 'copy'},
        'r15_d2': {'max_depth': 2}, 'r15_d4': {'max_depth': 4}, 'r15_annealed': {'supervision_end': 0.75},
        'r15_nolabels': {'labels': 'answer'}, 'r14_balanced': {}}
CALIBRATION = {'base': {}, 'lr1e-3': {'lr': 1e-3}, 'costtogo': {'labels': 'costtogo'},
               'recursive': {'base': 'recursive'}, 'gated': {'base': 'gated'}, 'price': {'price': 0.05},
               'price_late': {'price': 0.05, 'price_start': 0.6}}
# the dated follow-up (evidence/R15/PROTOCOL_FOLLOWUP_2026-12-26.md), declared after every run above failed
FOLLOWUP = {'f_balanced': {'lr': 1e-3, 'balance': True}, 'f_tensor': {'lr': 1e-3, 'clip': 'tensor'},
            'f_balanced_tensor': {'lr': 1e-3, 'balance': True, 'clip': 'tensor'},
            'f_staged': {'lr': 1e-3, 'balance': True, 'clip': 'tensor', 'stage_end': 1 / 3}}
CONTROL_KEYS = ('base', 'transition')
# R14 integrated ran without the publication register (evidence/R14); the R14 arms keep that configuration
R14_RELATIONSHIPS = ['orient.route', 'orient.query', 'orient.guide', 'observe.evidence', 'decide.correct',
                     'decide.continue', 'decide.query', 'geometry.condition', 'temporal.condition']


def save_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1, sort_keys=True) + '\n')


def overrides(pairs) -> dict:
    out = {}
    for pair in pairs or []:
        key, value = pair.split('=', 1)
        try:
            out[key] = json.loads(value)
        except ValueError:
            out[key] = value
    return out


def build(seed: int, settings: dict):
    from elpis_unified import TowerConfig, UnifiedTower
    from elpis_unified.recurrent import adapters, config
    from elpis_unified.relational import RelationalConfig
    tower = UnifiedTower(TowerConfig(seed=seed, relational=RelationalConfig(dense_hidden=64, memory={})))
    control = {k: settings[k] for k in CONTROL_KEYS if k in settings}
    adapters.attach(tower, config.ControlConfig(**control))
    return tower


def spec_of(seed: int, settings: dict):
    from elpis_unified.recurrent import train
    fields = {k: v for k, v in settings.items() if k not in CONTROL_KEYS and k != 'steps'}
    return train.Spec(seed=seed, steps=settings.get('steps', STEPS), **fields)


def checkpoint(cache: Path, name: str, seed: int) -> Path:
    return cache / f'{name}-{seed}.pt'


def load_tower(cache: Path, name: str, seed: int):
    import torch
    payload = torch.load(checkpoint(cache, name, seed), map_location='cpu', weights_only=False)
    tower = build(seed, {**payload['control'], **payload['spec']})
    named = dict(tower.named_parameters())
    with torch.no_grad():
        for n, v in payload['trainable'].items():
            named[n].copy_(v)
    tower.set_mode(False)
    return tower, payload


# ------------------------------------------------------------------ training
def train_run(name: str, seed: int, cache: Path, settings: dict) -> dict:
    import torch
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    from elpis_unified.recurrent import train
    if name == 'r14_balanced':
        return train_r14(seed, cache, settings)
    started = time.perf_counter()
    tower = build(seed, settings)
    trainer = train.Trainer(tower, spec_of(seed, settings))
    spec = trainer.spec
    curve, window = [], []
    for _ in range(spec.steps):
        window.append(trainer.step())
        if trainer.step_count % max(1, spec.steps // 20) == 0:
            keys = ('loss', 'answer', 'address', 'address0', 'next', 'source', 'memory', 'chain_hit', 'integrate',
                    'publish', 'price', 'reorient', 'norm', 'memory_norm')
            point = {'step': trainer.step_count, 'seconds': round(time.perf_counter() - started, 1)}
            for k in keys:
                got = [m[k] for m in window if k in m]
                if got:
                    point[k] = round(sum(got) / len(got), 4)
            curve.append(point)
            window = []
    cache.mkdir(parents=True, exist_ok=True)
    state = trainer.state_dict()
    torch.save(state, checkpoint(cache, name, seed))
    report = {'arm': name, 'seed': seed, 'spec': spec.to_dict(), 'control': state['control'], 'curve': curve,
              'seconds': round(time.perf_counter() - started, 1), 'frozen': trainer.frozen_conservation(),
              'checkpoint_sha256': hashlib.sha256(checkpoint(cache, name, seed).read_bytes()).hexdigest()}
    save_json(cache / f'{name}-{seed}.train.json', report)
    return report


def train_r14(seed: int, cache: Path, settings: dict) -> dict:
    """The R14 architecture (no adapters) on the R15 data mix, step budget and balanced round robin, with R14's
    own trainer and supervision; chains it cannot express are capped at two reads by the curriculum."""
    import torch

    from elpis_unified import TowerConfig, UnifiedTower
    from elpis_unified.recurrent import train
    from elpis_unified.relational import RelationalConfig, memory_training as mt
    import r14_experiments as r14
    started = time.perf_counter()
    spec15 = train.Spec(seed=seed, steps=settings.get('steps', STEPS), max_depth=2,
                        stage_end=settings.get('stage_end', 0.0))       # the same curriculum on the same data
    mt.training_episode = lambda s, step, families, loads, steps, size=None: train.training_episode(spec15, step)
    tower = UnifiedTower(TowerConfig(seed=seed, relational=RelationalConfig(
        dense_hidden=64, memory={}, relationships=R14_RELATIONSHIPS)))
    base = r14.integrated_train({'steps': spec15.steps, 'lr': settings.get('lr', 3e-3), 'supervision_end': 1.0,
                                 'qualified_memory': True}, spec15.steps)
    base.pop('curriculum_families', None)
    base['memory_cost'] = 0.05
    routes = base.get('routes')
    from elpis_unified.relational import forward
    if routes:
        routes = {**routes}
        if 'probabilities' in routes:
            routes['probabilities'] = tuple(routes['probabilities'])
        base['routes'] = forward.Routes(**routes)
    trainer = mt.MemoryTrainer(tower, mt.MemorySpec(seed=seed, **base))
    curve, window = [], []
    for _ in range(spec15.steps):
        window.append(trainer.step())
        if trainer.step_count % max(1, spec15.steps // 20) == 0:
            got = [m['loss'] for m in window if 'loss' in m]
            curve.append({'step': trainer.step_count, 'loss': round(sum(got) / max(1, len(got)), 4)})
            window = []
    cache.mkdir(parents=True, exist_ok=True)
    torch.save(tower.relational.state_dict(), checkpoint(cache, 'r14_balanced', seed))
    report = {'arm': 'r14_balanced', 'seed': seed, 'curve': curve, 'spec': trainer.spec.to_dict(),
              'seconds': round(time.perf_counter() - started, 1), 'frozen': trainer.frozen_conservation(),
              'trainable': tower.relational.parameter_report().get('trainable')}
    save_json(cache / f'r14_balanced-{seed}.train.json', report)
    return report


# ------------------------------------------------------------------ orchestration
def spawn(jobs: list, parallel: int, log_dir: Path) -> None:
    """Run ``(label, argv)`` jobs, at most ``parallel`` at once, each logging to its own file."""
    log_dir.mkdir(parents=True, exist_ok=True)
    pending, running = list(jobs), {}
    env = {**os.environ, 'OMP_NUM_THREADS': '1', 'PYTHONDONTWRITEBYTECODE': '1'}
    while pending or running:
        while pending and len(running) < parallel:
            label, argv = pending.pop(0)
            log = open(log_dir / f'{label}.log', 'w')
            running[label] = (subprocess.Popen([sys.executable, '-B', __file__, *argv], stdout=log, stderr=log,
                                               env=env), time.perf_counter(), log)
            print('start', label, flush=True)
        time.sleep(5)
        for label in list(running):
            proc, t0, log = running[label]
            if proc.poll() is not None:
                log.close()
                print('done', label, 'exit', proc.returncode, int(time.perf_counter() - t0), 's', flush=True)
                del running[label]


# the predeclared hard floors of the selection rule: entry, kind of position, threshold
FLOORS = {'one_read': ('lookup', 'lookup1', 0.85), 'two_read': ('chain', 'lookup2', 0.70),
          'register': ('register', 'register', 0.95), 'chase_d4': ('chase_d4', 'chase', 0.85),
          'redirect': ('redirect', 'redirect', 0.70)}


def select(cache: Path, names: list) -> dict:
    """The predeclared rule over the seed-1 dev results: floors passed, worst family, macro mean, fewer reads."""
    runs = {}
    for n in names:
        path = cache / f'cal_{n}-1-dev-calibration.json'
        entries = json.loads(path.read_text())['entries']
        acc = {e: v['correct'] for e, v in entries.items()}
        got = {k: entries[e]['by_kind'][kind]['correct'] for k, (e, kind, _) in FLOORS.items()}
        trained = json.loads((cache / f'cal_{n}-1.train.json').read_text())
        runs[n] = {'settings': CALIBRATION.get(n, FOLLOWUP.get(n)), 'floors': got,
                   'floors_passed': [k for k, v in got.items() if v >= FLOORS[k][2]],
                   'worst': round(min(acc.values()), 4), 'worst_family': min(acc, key=acc.get),
                   'macro': round(sum(acc.values()) / len(acc), 4),
                   'reads_mean': round(sum(v['reads_mean'] for v in entries.values()) / len(entries), 3),
                   'seconds': trained['seconds'], 'checkpoint_sha256': trained['checkpoint_sha256'],
                   'result_sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
    order = sorted(runs, key=lambda n: (-len(runs[n]['floors_passed']), -runs[n]['worst'], -runs[n]['macro'],
                                        runs[n]['reads_mean']))
    return {'split': 'dev', 'seed': 1, 'floors': {k: {'entry': e, 'kind': kind, 'at_least': v}
                                                  for k, (e, kind, v) in FLOORS.items()},
            'order': order, 'runs': runs, 'selected': order[0], 'selected_settings': runs[order[0]]['settings']}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('command', choices=('train', 'evaluate', 'interventions', 'calibrate', 'select', 'confirm', 'pipeline'))
    ap.add_argument('names', nargs='*')
    ap.add_argument('--cache', type=Path, required=True)
    ap.add_argument('--set', action='append', dest='sets')
    ap.add_argument('--jobs', type=int, default=3)
    ap.add_argument('--split', default='test')
    ap.add_argument('--suite', default='full')
    ap.add_argument('--arms')
    ap.add_argument('--label')
    ap.add_argument('--out', type=Path)
    args = ap.parse_args()
    cache, extra = args.cache.resolve(), overrides(args.sets)
    if args.command == 'train':
        arm, seed = args.names[0], int(args.names[1])
        settings = {**ARMS.get(arm, CALIBRATION.get(arm, FOLLOWUP.get(arm, {}))), **extra}
        report = train_run(args.label or arm, seed, cache, settings)
        print(json.dumps({k: report[k] for k in ('arm', 'seed', 'seconds', 'frozen')}, default=str))
    elif args.command == 'pipeline':
        import r15_evaluation
        arm, seed = args.names[0], int(args.names[1])
        if arm not in ('r13', 'r14') and not checkpoint(cache, arm, seed).exists():   # never retrain an arm
            train_run(arm, seed, cache, {**extra, **ARMS[arm]})          # an arm's named factor wins
        r15_evaluation.run(cache, arm, seed, split='test', suite='full')
        if arm == 'r15':
            r15_evaluation.interventions(cache, seed)
    elif args.command == 'evaluate':
        import r15_evaluation
        arm, seed = args.names[0], int(args.names[1])
        r15_evaluation.run(cache, arm, seed, split=args.split, suite=args.suite)
    elif args.command == 'interventions':
        import r15_evaluation
        r15_evaluation.interventions(cache, int(args.names[0]), arm=args.label or 'r15')
    elif args.command == 'calibrate':
        names = args.arms.split(',') if args.arms else list(CALIBRATION)
        sets = [x for pair in (args.sets or []) for x in ('--set', pair)]
        jobs = [(f'cal_{n}', ['train', n, '1', '--cache', str(cache), '--label', f'cal_{n}', *sets]) for n in names]
        spawn(jobs, args.jobs, cache / 'logs')
        spawn([(f'eval_cal_{n}', ['evaluate', f'cal_{n}', '1', '--cache', str(cache), '--split', 'dev', '--suite',
                                  'calibration']) for n in names], args.jobs, cache / 'logs')
    elif args.command == 'select':
        names = args.arms.split(',') if args.arms else list(CALIBRATION)
        report = select(cache, names)
        save_json(args.out or ROOT / 'evidence/R15/calibration.json', report)
        print(json.dumps({k: report[k] for k in ('order', 'selected', 'selected_settings')}))
    else:
        arms = args.arms.split(',') if args.arms else list(ARMS)
        sets = [x for pair in (args.sets or []) for x in ('--set', pair)]
        jobs = [(f'{a}_{s}', ['pipeline', a, str(s), '--cache', str(cache), *sets]) for a in arms for s in SEEDS]
        spawn(jobs, args.jobs, cache / 'logs')


if __name__ == '__main__':
    main()
