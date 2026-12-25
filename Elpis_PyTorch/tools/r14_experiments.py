#!/usr/bin/env python3
"""R14 experiments: explicit ERSA memory control against the R13 reference, faculties frozen.

    python -B tools/r14_experiments.py --study calibration --cache DIR --out DIR
    python -B tools/r14_experiments.py --study memory,credit --cache DIR --out DIR
    python -B tools/r14_experiments.py --run '{...}' --cache DIR      # one configuration, JSON on stdout

One run is one process with one thread and deterministic algorithms. Completed runs of an existing study file
whose sources are unchanged are kept. Relational weights go to ``--cache`` and are never published. The
training settings of the memory studies are the ones ``calibration`` selects on seed 1 (predeclared grid).
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))

import relational_experiments as r12  # noqa: E402

SEEDS = (40001, 7, 123)
CALIBRATION_SEED = 1
COMPACT = {'dense_hidden': 64}
HOP_COST = 0.05                                   # the R13 selection, not re-selected
PUBLICATIONS = ('orient.publish', 'observe.publish', 'state.recall')
GRID = {'lr': (1e-3, 3e-3), 'steps': (2000, 4000), 'supervision_end': (0.5, 0.75)}
ABLATIONS = ('memory', 'resident', 'ersa')
ABLATION_ENTRIES = ('assoc4', 'register', 'retain16', 'register_lookup', 'delayed', 'memory_mixed', 'overwrite',
                    'local', 'lookup')
SOFT_ENTRIES = ('assoc4', 'register_lookup', 'delayed', 'memory_mixed')
CALIBRATION_ENTRIES = ('assoc1', 'assoc2', 'assoc4', 'overwrite', 'erase', 'register', 'retain16', 'retain128',
                       'register_lookup', 'delayed', 'memory_mixed', 'local', 'lookup', 'assoc8', 'assoc16')
CRITERION = CALIBRATION_ENTRIES[:11]              # the memory entries
CONTEXT_MIX = ('contextual', 'contextual', 'assoc', 'local', 'lookup')


def relational_config(memory: dict | None = None, extension: dict | None = None, *, publications: bool = False,
                      drop=()) -> dict:
    """The compact R13 relationships; memory arms drop the publication register so recall goes through memory."""
    from elpis_unified.relational.config import RelationalConfig
    removed = set(drop) | (set() if publications or memory is None else set(PUBLICATIONS))
    config = {**COMPACT, 'relationships': [r for r in RelationalConfig().relationships if r not in removed]}
    if memory is not None:
        config['memory'] = memory
    if extension is not None:
        config['extension'] = extension
    return config


def cfg(name: str, seed: int, relational: dict, train: dict, evaluation: dict, *, save: bool = True,
        condition: str = 'random') -> dict:
    out = {'name': f'{name}/{condition}/seed{seed}', 'label': name, 'seed': seed, 'condition': condition,
           'arm': 'relational', 'relational': relational, 'train': train, 'eval': evaluation}
    if save:
        out['save'] = f'{name}-{condition}-{seed}.pt'
    return out


def memory_train(settings: dict, **extra) -> dict:
    from elpis_unified.relational import fixtures14
    return {'families': list(fixtures14.MEMORY_MIX), 'curriculum_families': ['lookup'], 'cost': HOP_COST,
            'steps': settings['steps'], 'lr': settings['lr'], 'supervision_end': settings['supervision_end'], **extra}


def memory_eval(**extra) -> dict:
    from elpis_unified.relational import fixtures14
    return {'entries': [n for n in fixtures14.EVALUATION if not n.startswith('contextual')],
            'ablations': list(ABLATIONS),
            'ablation_entries': list(ABLATION_ENTRIES), 'soft_entries': list(SOFT_ENTRIES), **extra}


# ------------------------------------------------------------------ one run
def run(config: dict, cache: Path) -> dict:
    import torch

    from elpis_unified.relational import accounting, forward, memory_training as mt
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    started = time.perf_counter()
    tower = r12.build_tower(config, cache)
    seed, train = config['seed'], dict(config.get('train', {}))
    if 'routes' in train:
        train['routes'] = forward.Routes(**{**train['routes'], **(
            {'probabilities': tuple(train['routes']['probabilities'])} if 'probabilities' in train['routes'] else {})})
    spec = mt.MemorySpec(seed=seed, **train)
    trainer = mt.MemoryTrainer(tower, spec)
    spec = trainer.spec
    out: dict = {'config': config, 'parameters': {'total': sum(p.numel() for p in tower.parameters())}}
    if config.get('load'):
        tower.relational.load_state_dict(torch.load(cache / config['load'], map_location='cpu', weights_only=True))
    curve, window = [], []
    for _ in range(0 if config.get('load') else spec.steps):
        window.append(trainer.step())
        if trainer.step_count % max(1, spec.steps // 10) == 0:
            mean = lambda k: round(sum(m[k] for m in window if k in m) / max(1, sum(k in m for m in window)), 4)  # noqa
            point = {'step': trainer.step_count, **{k: mean(k) for k in
                     ('loss', 'writes', 'erases', 'reads', 'supervision', 'credit', 'cf_write_useful', 'p_hop1')
                     if any(k in m for m in window)}}
            curve.append(point)
            window = []
    out['training'] = {'curve': curve, 'seconds': round(time.perf_counter() - started, 1), 'spec': spec.to_dict()}
    out['frozen'] = trainer.frozen_conservation()
    report = tower.relational.parameter_report()
    out['parameters'].update(relational=sum(v['total'] for v in report.values()), by_part=report,
                             trainable=sum(p.numel() for p in trainer.parameters),
                             active_per_route=accounting.active_parameters(tower))
    trainer.optimizer.zero_grad(set_to_none=True)
    trainer.close()
    if config.get('save') and not config.get('load'):
        cache.mkdir(parents=True, exist_ok=True)
        torch.save(tower.relational.state_dict(), cache / config['save'])
    out['evaluation'] = evaluate_run(tower, config, spec, seed)
    out['seconds'] = round(time.perf_counter() - started, 1)
    return out


def evaluate_run(tower, config: dict, spec, seed: int) -> dict:
    from elpis_unified.relational import memory_training as mt
    wanted = config.get('eval', {})
    rates = spec.random_rates or None
    entries = wanted.get('entries', ())
    soft = set(wanted.get('soft_entries', ()))
    out = {'held_out': {}}
    for name in entries:
        out['held_out'].update(mt.evaluate(tower, (name,), seed, rates=rates, soft=name in soft))
    ablations = {}
    chosen = [n for n in wanted.get('ablation_entries', ()) if n in entries]
    for intervention in wanted.get('ablations', ()):
        if intervention == 'memory' and tower.relational.config.memory is None:
            continue
        report = mt.evaluate(tower, chosen, seed, ablate=(intervention,), rates=rates)
        ablations[intervention] = {n: {'accuracy': report[n]['accuracy'],
                                       'kinds': report[n]['kinds']} for n in chosen}
    out['ablations'] = ablations
    return out


# ------------------------------------------------------------------ studies
def calibration_studies(settings=None) -> list:
    out = []
    for lr in GRID['lr']:
        for steps in GRID['steps']:
            for end in GRID['supervision_end']:
                name = f'calibrate_lr{lr:g}_steps{steps}_end{end:g}'
                out.append(cfg(name, CALIBRATION_SEED, relational_config(memory={}),
                               memory_train({'lr': lr, 'steps': steps, 'supervision_end': end}),
                               {'entries': list(CALIBRATION_ENTRIES)}, save=True))
    return out


def select(result: dict) -> dict:
    """The calibration's choice: the best seed-1 mean accuracy over the memory entries (ties: fewer steps)."""
    scored = []
    for run_ in result['runs']:
        if run_.get('error'):
            continue
        held = run_['evaluation']['held_out']
        score = sum(held[n]['accuracy'] for n in CRITERION) / len(CRITERION)
        spec = run_['training']['spec']
        scored.append((round(score, 4), -spec['steps'], -spec['lr'],
                       {'lr': spec['lr'], 'steps': spec['steps'], 'supervision_end': spec['supervision_end']},
                       run_['config']['name']))
    best = max(scored, key=lambda s: s[:3])
    return {'settings': best[3], 'score': best[0], 'run': best[4],
            'table': {s[4]: s[0] for s in sorted(scored, reverse=True)}}


def memory_studies(settings: dict) -> list:
    """R14D: the same mix, seeds, steps and hop cost for every arm."""
    learned = lambda **memory: relational_config(memory=memory)           # noqa: E731
    train = memory_train(settings)
    arms = {
        'mem_reference': (relational_config(publications=True), train),
        'mem_indirect': (relational_config(extension={'relationships': ['orient.stimulate']}, publications=True),
                         train),
        'mem_fixed': (learned(controller='fixed'), train),
        'mem_oracle': (learned(controller='oracle'), train),
        'mem_exact': (learned(), train),
        'mem_dense': (learned(addressing='dense'), train),
        'mem_random': (learned(controller='random'), train),
        'mem_noaccess': (learned(read_access=False), train),
        'mem_augment': (learned(policy='augment'), train),
        'mem_override': (learned(policy='override'), train),
    }
    return [cfg(label, s, rc, t, memory_eval()) for label, (rc, t) in arms.items() for s in SEEDS]


def credit_studies(settings: dict) -> list:
    """R14D temporal credit: the principal with one source of operation credit at a time (the principal itself,
    'combined', is mem_exact)."""
    base = memory_train(settings)
    arms = {
        'credit_immediate': {**base, 'immediate_only': True},
        'credit_delayed': {**base, 'supervision': 0.0, 'credit_write': False, 'credit_read': False},
        'credit_cfwrite': {**base, 'supervision': 0.0, 'credit_read': False},
        'credit_cfread': {**base, 'supervision': 0.0, 'credit_write': False},
    }
    return [cfg(label, s, relational_config(memory={}), train, memory_eval()) for label, train in arms.items()
            for s in SEEDS]


def temporal_studies(settings: dict) -> list:
    """R14G: contextual two-byte identities; dense addresses composed from bounded history."""
    train = {**memory_train(settings), 'families': list(CONTEXT_MIX), 'loads': [[0.0, [1, 2]], [0.3, [2, 3, 4]]]}
    entries = ['contextual', 'contextual_reversed', 'contextual_shared', 'assoc4', 'retain16', 'local']
    evaluation = {'entries': entries, 'ablations': ['memory'], 'ablation_entries': ['contextual']}
    arms = {name: dict(addressing='dense', temporal=name) for name in
            ('present', 'displaced', 'multiscale', 'subspaces', 'history_control')}
    return [cfg(f'temporal_{label}', s, relational_config(memory=memory), train, evaluation)
            for label, memory in arms.items() for s in SEEDS]


def frozen_studies(settings: dict) -> list:
    """R14I: the principal on synthetically pretrained faculties, with and without fixed input calibration."""
    train = memory_train(settings)
    calibrated = {**train, 'calibration': ['h', 'd', 'z']}
    out = []
    for label, t in (('frozen_pretrained', train), ('frozen_calibrated', calibrated)):
        out += [cfg(label, s, relational_config(memory={}), t, memory_eval(), condition='pretrained') for s in SEEDS]
    return out


STUDIES = {'calibration': calibration_studies, 'memory': memory_studies, 'credit': credit_studies,
           'temporal': temporal_studies, 'frozen': frozen_studies}


def launch(config: dict, cache: Path) -> dict:
    proc = subprocess.run([sys.executable, '-B', __file__, '--run', json.dumps(config), '--cache', str(cache)],
                          capture_output=True, text=True, env=r12.child_env(), timeout=6 * 3600)
    if proc.returncode:
        return {'config': config, 'error': (proc.stdout + proc.stderr)[-4000:]}
    return json.loads(proc.stdout.strip().splitlines()[-1])


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--study', default=None, help='comma-separated study names')
    parser.add_argument('--only', default=None, help='comma-separated label prefixes')
    parser.add_argument('--run', default=None)
    parser.add_argument('--cache', required=True)
    parser.add_argument('--out', default=str(ROOT / 'evidence' / 'R14' / 'runs'))
    parser.add_argument('--workers', type=int, default=1)
    args = parser.parse_args(argv)
    cache = Path(args.cache)
    sys.path[:0] = [str(ROOT / p) for p in r12.PATHS]
    if args.run:
        print(json.dumps(run(json.loads(args.run), cache)))
        return 0
    from harness import environment, git_head                                   # noqa: E402
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    head = git_head()
    studies = args.study.split(',')
    settings = None
    if studies != ['calibration']:
        settings = select(json.loads((out / 'calibration.json').read_text()))['settings']
    queue, reports = [], {}
    for name in studies:
        path = out / f'{name}.json'
        report = json.loads(path.read_text()) if path.is_file() else {'runs': []}
        kept = [r for r in report['runs'] if not r.get('error') and r12.same_sources(r.get('commit', ''))]
        report.update(study=name, environment=environment(), runs=kept, settings=settings)
        if name == 'calibration':
            report['grid'] = {k: list(v) for k, v in GRID.items()}
        reports[name] = (path, report)
        done = {r['config']['name'] for r in kept}
        for config in STUDIES[name](settings):
            if config['name'] in done or args.only and not config['label'].startswith(tuple(args.only.split(','))):
                continue
            queue.append((name, config))

    def save(name):
        path, report = reports[name]
        if name == 'calibration' and report['runs']:
            report['selected'] = select(report)
        report['git'] = git_head()
        path.write_text(json.dumps(report, indent=1) + '\n')

    total = len(queue)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(launch, config, cache): name for name, config in queue}
        for done_, future in enumerate(concurrent.futures.as_completed(futures), 1):
            name, result = futures[future], future.result()
            result['commit'] = head['commit']
            reports[name][1]['runs'].append(result)
            save(name)
            held = result.get('evaluation', {}).get('held_out', {})
            print(json.dumps({'done': f'{done_}/{total}', 'study': name, 'name': result['config']['name'],
                              'seconds': result.get('seconds'),
                              'accuracy': {k: round(v['accuracy'], 3) for k, v in held.items()},
                              'error': result.get('error', '')[-800:]}), flush=True)
    return 0


if __name__ == '__main__':
    sys.path.insert(0, str(ROOT / 'qualification'))
    sys.exit(main())
