"""R19 experiments: training, autonomous and diagnostic evaluation, causal interventions, small overfit,
first-divergence localization and optimizer isolation. Entries and scorer are those of R16-R18, so records are
paired with theirs episode by episode (split 'dev' for screen, 'test' for full).

    python -B tools/r19_experiments.py train --seed 7 --cache DIR [--arm base] [--scale 1.0]
    python -B tools/r19_experiments.py evaluate --seed 7 --cache DIR --suite full [--mode autonomous]
    python -B tools/r19_experiments.py interventions --seed 7 --cache DIR
    python -B tools/r19_experiments.py localize --seed 7 --cache DIR --suite screen
    python -B tools/r19_experiments.py overfit --seed 7 --out FILE [--families a,b]
    python -B tools/r19_experiments.py isolation --seed 7 --out FILE
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))

from elpis_unified.config import TowerConfig                                  # noqa: E402
from elpis_unified.relational.config import RelationalConfig                  # noqa: E402
from elpis_unified.tower import UnifiedTower                                  # noqa: E402
from elpis_unified.dispatch import banks as banks19                           # noqa: E402
from elpis_unified.dispatch import evaluate, isolation, localize, train       # noqa: E402
from elpis_unified.dispatch.config import R19Config                           # noqa: E402

ARMS = {'base': {}, 'gru_controller': {'controller': 'gru'}, 'attn_res': {'depth': 'attn_res'},
        'gru_update': {'update': 'gru'}, 'no_latch': {'latch': False}}
OVERFIT = {'direct': 'local', 'lookup': 'lookup', 'register_recall': 'register', 'register_to_lookup':
           'register_lookup', 'two_operand_selection': 'equal', 'multi_hop_chain': 'tchain', 'accumulation': 'accum',
           'missing_evidence': 'unresolved', 'revision': 'movedq', 'delayed_recall': 'delayed'}
INTERVENTION_ENTRIES = ('r13_local', 'r13_lookup', 'r13_register', 'r14_register_lookup', 'r14_delayed',
                        'r14_assoc4', 'tchain_d4', 'tchain_d8', 'tchain_missing', 'equal', 'sum', 'select', 'movedq',
                        'accum_d3', 'again')
INTERVENTIONS = {
    'intact': {},
    'state_reset': {'state_ablation': 'reset'},
    'state_permute': {'state_ablation': 'permute'},
    'no_latch': {'state_ablation': 'no_latch'},
    'remove_observe_publications': {'ablate': frozenset({'record', 'previous'})},
    'remove_orient_publications': {'ablate': frozenset({'recall'})},
    'remove_decide_publications': {'ablate': frozenset({'hypothesis', 'operand0', 'operand1', 'operand2', 'operand3'})},
    'remove_commit_publication': {'ablate': frozenset({'commit'})},
    'destination_replaced': {'ablate': frozenset({'destination'})},
    'identity_permuted': {'ablate': frozenset({'identity_perm'})},
    'identity_features_removed': {'ablate': frozenset({'identity'})},
    'harp_removed': {'ablate': frozenset({'harp'})},
    'harp_permuted': {'ablate': frozenset({'harp_perm'})},
    'ersa_removed': {'ablate': frozenset({'ersa'})},
    'ersa_permuted': {'ablate': frozenset({'ersa_perm'})},
    'apra_removed': {'ablate': frozenset({'apra'})},
    'apra_permuted': {'ablate': frozenset({'apra_perm'})},
    'revision_removed': {'ablate': frozenset({'revise'})},
    'slots_removed': {'ablate': frozenset({'slots'})},
    'supplied_operands': {'mode': 'supplied_both', 'ablate': frozenset({'free_output'})},
    'supplied_operations': {'mode': 'supplied_ops'},
    'supplied_arguments': {'mode': 'supplied_args'},
    'supplied_both': {'mode': 'supplied_both'},
    'supplied_stopping': {'mode': 'supplied_stopping'},
}


def build(seed: int, arm: str = 'base'):
    """The frozen tower of ``seed`` (the R16-R18 frozen weights) with R19 banks attached."""
    tower = UnifiedTower(TowerConfig(seed=seed, relational=RelationalConfig(dense_hidden=64)))
    tower.set_mode(False)
    banks19.attach(tower, R19Config(**ARMS[arm]))
    return tower


def checkpoint(cache: Path, arm: str, seed: int) -> Path:
    return cache / f'{arm}-{seed}.pt'


def load(cache: Path, arm: str, seed: int):
    tower = build(seed, arm)
    state = torch.load(checkpoint(cache, arm, seed), map_location='cpu', weights_only=False)
    tower.relational.r19.load_state_dict(state['banks'])
    return tower


def suite_of(name: str) -> tuple:
    import r18_experiments as r18
    return r18.entries_of(name), {'screen': 'dev', 'full': 'test', 'sealed': 'sealed'}[name]


def battery(tower, seed: int) -> dict:
    """Small probes, one per capability (interference tracking between stages)."""
    import r16_experiments as r16
    report, _ = evaluate.entries(tower, r16.battery_entries(), seed, 'dev', ci=False)
    return {name: {'correct': r.get('correct'), 'operands': r.get('operand_selection')} for name, r in report.items()}


def cmd_train(a) -> int:
    torch.set_num_threads(1)
    a.cache.mkdir(parents=True, exist_ok=True)
    tower = build(a.seed, a.arm)
    log = a.cache / f'train-{a.arm}-{a.seed}.jsonl'
    trainer = train.Trainer(tower, a.seed, rows=a.rows, log=log)
    started = time.time()
    history = a.cache / f'battery-{a.arm}-{a.seed}.json'
    seen = json.loads(history.read_text()) if history.exists() else {}
    for stage in train.plan(a.scale):
        done = a.cache / f'{a.arm}-{a.seed}-{stage.name}.pt'
        if done.exists():
            trainer.load(torch.load(done, map_location='cpu', weights_only=False))
            continue
        partial = a.cache / f'{a.arm}-{a.seed}-{stage.name}.partial.pt'
        trainer.run(stage, checkpoint=partial, every=500)
        partial.rename(done)
        seen[stage.name] = {'seconds': round(time.time() - started, 1), 'step': trainer.step,
                            'battery': battery(tower, a.seed)}
        history.write_text(json.dumps(seen, indent=1))
    trainer.save(checkpoint(a.cache, a.arm, a.seed))
    info = {'arm': a.arm, 'seed': a.seed, 'scale': a.scale, 'steps': trainer.step,
            'seconds': round(time.time() - started, 1), 'parameters': banks19.ownership(tower.relational.r19),
            'config': tower.relational.r19.cfg.to_dict()}
    (a.cache / f'{a.arm}-{a.seed}.train.json').write_text(json.dumps(info, indent=1))
    print('done', a.arm, a.seed, info['seconds'], 's')
    return 0


def cmd_evaluate(a) -> int:
    import numpy as np
    torch.set_num_threads(1)
    tower = load(a.cache, a.arm, a.seed)
    suite, split = suite_of(a.suite)
    if a.entries:
        suite = {k: suite[k] for k in a.entries.split(',')}
    started = time.time()
    report, raw = evaluate.entries(tower, suite, a.seed, split, mode=a.mode)
    out = {'arm': a.arm, 'seed': a.seed, 'split': split, 'mode': a.mode, 'entries': report,
           'seconds': round(time.time() - started, 1)}
    stem = f'{a.arm}-{a.seed}-{split}-{a.suite}' + ('' if a.mode == 'autonomous' else f'-{a.mode}')
    (a.cache / f'{stem}.json').write_text(json.dumps(out, sort_keys=True))
    flat = {f'{e}/{k}': v for e, rec in raw.items() for k, v in rec.items()}
    np.savez_compressed(a.cache / f'{stem}.npz', **flat)
    print(stem, out['seconds'], 's')
    return 0


def cmd_interventions(a) -> int:
    torch.set_num_threads(1)
    tower = load(a.cache, a.arm, a.seed)
    suite, split = suite_of('full')
    names = INTERVENTION_ENTRIES
    out = {'arm': a.arm, 'seed': a.seed, 'split': split, 'rows': a.rows, 'entries': {}, 'seconds': {}}
    import r16_experiments as r16
    for label, options in INTERVENTIONS.items():
        started = time.time()
        for name in names:
            parts, graph = [], 0
            for ep in suite[name](a.seed, split):
                ep = r16._first(ep, a.rows)
                parts.append(evaluate.records(tower, ep, graph0=graph, **options))
                graph += ep.rows()
            summary = evaluate.native_evaluate.summarize(evaluate.native_evaluate.merge(parts), ci=False)
            out['entries'].setdefault(name, {})[label] = {k: summary[k] for k in ('correct', 'joint', 'engaged',
                                                                                 'resolved', 'operand_selection')}
        out['seconds'][label] = round(time.time() - started, 1)
        print(label, out['seconds'][label], flush=True)
    (a.cache / f'{a.arm}-{a.seed}-interventions.json').write_text(json.dumps(out, sort_keys=True))
    return 0


def cmd_localize(a) -> int:
    torch.set_num_threads(1)
    tower = load(a.cache, a.arm, a.seed)
    suite, split = suite_of(a.suite)
    import r16_experiments as r16
    totals, out = collections.Counter(), {'arm': a.arm, 'seed': a.seed, 'split': split, 'entries': {}}
    for name, make in suite.items():
        entry = {'scored': 0, 'failed': 0, 'categories': collections.Counter(), 'examples': []}
        for ep in make(a.seed, split):
            result = localize.localize(tower, r16._first(ep, a.rows), examples=2)
            entry['scored'] += result['scored']
            entry['failed'] += result['failed']
            entry['categories'].update(result['categories'])
            entry['examples'] = (entry['examples'] + result['examples'])[:2]
        totals.update(entry['categories'])
        entry['categories'] = dict(entry['categories'])
        out['entries'][name] = entry
    out['totals'] = dict(totals.most_common())
    (a.cache / f'{a.arm}-{a.seed}-{split}-localize.json').write_text(json.dumps(out, indent=1))
    print(json.dumps(out['totals']))
    return 0


def cmd_overfit(a) -> int:
    """R19 section 13: 32 episodes per family, annealed supervision, autonomous score on the same episodes."""
    torch.set_num_threads(1)
    names = a.families.split(',') if a.families else list(OVERFIT)
    out = {'seed': a.seed, 'steps': a.steps, 'episodes_per_family': 32, 'families': {}}
    for name in names:
        family = OVERFIT[name]
        tower = build(a.seed)
        trainer = train.Trainer(tower, a.seed, relabel_rate=0.0)
        fixed = [train.episode_of(family, a.seed, 8, 2, k) for k in range(4)]
        started = time.time()
        for i in range(a.steps):
            trainer.train_step(fixed[i % 4], max(0.0, 1.0 - 1.5 * i / a.steps))
        scored = failed = 0
        categories, examples = collections.Counter(), []
        for ep in fixed:
            result = localize.localize(tower, ep, examples=2)
            scored += result['scored']
            failed += result['failed']
            categories.update(result['categories'])
            examples = (examples + result['examples'])[:2]
        out['families'][name] = {'family': family, 'scored': scored, 'correct': scored - failed,
                                 'first_divergence': dict(categories), 'examples': examples,
                                 'seconds': round(time.time() - started, 1)}
        print(name, f'{scored - failed}/{scored}', dict(categories), flush=True)
        if a.out:
            a.out.parent.mkdir(parents=True, exist_ok=True)
            a.out.write_text(json.dumps(out, indent=1) + '\n')
    return 0


def cmd_isolation(a) -> int:
    torch.set_num_threads(1)
    tower = build(a.seed)
    report = isolation.run(tower, a.seed, warm_steps=a.steps)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(report, indent=1) + '\n')
    print(json.dumps({n: c['pass'] for n, c in report['cases'].items()}),
          'resume', report['checkpoint_resume']['pass'], 'pass', report['pass'])
    return 0 if report['pass'] else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='command', required=True)
    for name in ('train', 'evaluate', 'interventions', 'localize', 'overfit', 'isolation'):
        p = sub.add_parser(name)
        p.add_argument('--seed', type=int, default=7)
        p.add_argument('--arm', default='base', choices=sorted(ARMS))
        p.add_argument('--cache', type=Path, default=Path('r19-cache'))
        p.add_argument('--out', type=Path)
    for name, p in sub.choices.items():
        if name == 'train':
            p.add_argument('--scale', type=float, default=1.0)
            p.add_argument('--rows', type=int, default=8)
        if name in ('evaluate', 'localize'):
            p.add_argument('--suite', default='screen', choices=('screen', 'full', 'sealed'))
        if name == 'evaluate':
            p.add_argument('--mode', default='autonomous', choices=sorted(evaluate.MODES))
            p.add_argument('--entries', default='')
        if name in ('interventions', 'localize'):
            p.add_argument('--rows', type=int, default=64)
        if name == 'overfit':
            p.add_argument('--steps', type=int, default=400)
            p.add_argument('--families', default='')
        if name == 'isolation':
            p.add_argument('--steps', type=int, default=24)
    args = ap.parse_args(argv)
    return {'train': cmd_train, 'evaluate': cmd_evaluate, 'interventions': cmd_interventions,
            'localize': cmd_localize, 'overfit': cmd_overfit, 'isolation': cmd_isolation}[args.command](args)


if __name__ == '__main__':
    raise SystemExit(main())
