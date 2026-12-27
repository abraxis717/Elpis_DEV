"""R17 H: the R16 predicates, unchanged, on an arm's full-schedule runs (checkpoints loaded by the R17 runner), then the
R17 floors against the paired parent and the plan's claim rules.

python -B tools/r17_gates.py ARM --cache DIR --r13 DIR --q16 RECEIPT --out FILE [--parent parent]

--cache holds, per seed 40001/7/123, for the arm and the parent: NAME-SEED.train.json, NAME-SEED-test-full,
NAME-SEED-sealed-sealed and NAME-SEED-interventions (.json/.npz), and direct-SEED-test-full. A claimed mechanism's
controls are compared where their test and sealed runs are present; missing ones are listed as not run.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'src')]

import r16_gates as r16                                                         # noqa: E402
import r17_experiments as experiments                                           # noqa: E402
from elpis_unified.recurrent.metrics import paired_difference                   # noqa: E402

r16.experiments = experiments                       # the R16 predicates, on checkpoints that carry R17 options

ROOT = HERE.parent
SEEDS = r16.SEEDS
SPLITS = {'test': 'test-full', 'sealed': 'sealed-sealed'}
MARGIN = 0.01
# cell, record entry, key, the parent value from which the cell counts as previously passing
CELLS = (('tchain_d8', 'tchain_d8', 'joint', 0.80),
         ('supplied_count_tchain_d16', 'supplied_count/tchain_d16', 'joint', 0.95),
         ('r14_delayed', 'r14_delayed', 'correct', 0.85), ('live', 'live', 'correct', 0.85),
         ('snapshot', 'snapshot', 'correct', 0.85), ('r14_register_lookup', 'r14_register_lookup', 'correct', 0.85),
         ('join', 'join', 'correct', 0.80), ('accum_d3', 'accum_d3', 'correct', 0.80),
         ('r13_local', 'r13_local', 'correct', 0.80))
AUTONOMOUS_D16 = 0.70


def records(runs, arm: str, seed: int, split: str, entry: str) -> dict | None:
    if '/' in entry:                                   # interventions are evaluated on the test split only
        return runs.records(f'{arm}-{seed}-interventions', entry) if split == 'test' else None
    return runs.records(f'{arm}-{seed}-{SPLITS[split]}', entry)


def value(rec, key) -> float | None:
    return None if rec is None else round(float(rec[key].mean()), 4)


def r16_gates(runs, mechanical, arm: str, gates: dict) -> dict:
    out = {'mechanical': r16.mechanical(mechanical, arm), 'representation': r16.representation(runs, arm, gates)}
    out = {k: {'status': r16.status(v), 'checks': v} for k, v in out.items()}
    for name in ('faculty', 'depth', 'composition', 'preservation'):
        out[name] = {}
        for seed in SEEDS:
            rows = getattr(r16, name)(runs, arm, seed, gates)
            out[name][str(seed)] = {'status': r16.status(rows), 'checks': rows}
    statuses = [out['mechanical']['status'], out['representation']['status']] + \
        [out[n][str(s)]['status'] for n in ('faculty', 'depth', 'composition', 'preservation') for s in SEEDS]
    out['all_groups_pass'] = all(s == 'PASS' for s in statuses)
    return out


def floors(runs, arm: str, parent: str) -> dict:
    out: dict = {}
    for split in SPLITS:
        out[split] = {}
        for seed in SEEDS:
            rows = []
            for cell, entry, key, passing in CELLS:
                mine, theirs = records(runs, arm, seed, split, entry), records(runs, parent, seed, split, entry)
                if mine is None or theirs is None:
                    rows.append({'cell': cell, 'verdict': 'NOT RUN'})
                    continue
                diff = paired_difference(mine, theirs, key)
                base = value(theirs, key)
                if base < passing:
                    verdict = 'NOT APPLICABLE (parent below passing)'
                elif diff['difference'] < -MARGIN:
                    verdict = 'FAIL'
                elif diff['low'] < -MARGIN:
                    verdict = 'INCONCLUSIVE'
                else:
                    verdict = 'PASS'
                rows.append({'cell': cell, 'value': value(mine, key), 'parent': base, **diff, 'verdict': verdict})
            d16 = value(records(runs, arm, seed, split, 'tchain_d16'), 'joint')
            if d16 is not None:
                rows.append({'cell': 'autonomous_tchain_d16', 'value': d16, 'floor': AUTONOMOUS_D16,
                             'parent': value(records(runs, parent, seed, split, 'tchain_d16'), 'joint'),
                             'verdict': 'PASS' if d16 >= AUTONOMOUS_D16 else 'FAIL'})
            out[split][str(seed)] = rows
    return out


def joined(runs, arm: str, seed: int, split: str, entries: list, key: str) -> dict | None:
    """The target entries' records as one set (graph ids kept distinct per entry)."""
    found = [(i, records(runs, arm, seed, split, e)) for i, e in enumerate(entries)]
    found = [(i, r) for i, r in found if r is not None]
    if not found:
        return None
    return {'graph': np.concatenate([r['graph'] + 10_000_000 * i for i, r in found]),
            'kind': np.concatenate([r['kind'] for _, r in found]),
            key: np.concatenate([r[key] for _, r in found])}


def removal(runs, arm: str, seed: int, targets: list) -> dict:
    """Each adapter removal: paired loss on the targets and on the other entries it was evaluated on."""
    report = runs.report(f'{arm}-{seed}-interventions')
    out = {}
    for label, entries in ({} if report is None else report['interventions']).items():
        if not label.startswith('remove_'):
            continue
        rows = {}
        for entry in entries:
            full = records(runs, arm, seed, 'test', entry)
            gone = records(runs, arm, seed, 'test', f'{label}/{entry}')
            if full is not None and gone is not None:
                rows[entry] = {'target': entry in targets, **paired_difference(full, gone, 'correct')}
        out[label] = rows
    return out


def removal_verdict(removals: dict, tolerance: float = 0.01) -> dict:
    """The plan's second half of a claim: removing an adapter must cost something on the targets in every seed, and
    nothing beyond ``tolerance`` elsewhere. The one-point tolerance is the floors' own; it was applied to this rule at
    analysis time."""
    cells = [(seed, label, entry, row) for seed, labels in removals.items() for label, rows in labels.items()
             for entry, row in rows.items()]
    hit = {seed for seed, _, _, row in cells if row['target'] and row['low'] > 0}
    other = [(row['difference'], seed, label, entry) for seed, label, entry, row in cells if not row['target']]
    worst = max(other) if other else (0.0, None, None, None)
    return {'targeted_loss_every_seed': bool(cells) and hit == set(removals),
            'irrelevant_stable': bool(cells) and worst[0] <= tolerance, 'tolerance': tolerance,
            'worst_irrelevant_loss': {'loss': worst[0], 'seed': worst[1], 'removal': worst[2], 'entry': worst[3]}}


def claims(runs, arm: str, plan: dict) -> dict:
    out: dict = {}
    for mechanism, spec in plan['primary_targets'].items():
        if arm not in spec['arms'] or 'entries' not in spec:
            continue
        entries, row = spec['entries'], {'entries': spec['entries'], 'controls': {}, 'not_run': []}
        for control in spec['controls']:
            table = {}
            for split in SPLITS:
                for seed in SEEDS:
                    mine = joined(runs, arm, seed, split, entries, 'correct')
                    theirs = joined(runs, control, seed, split, entries, 'correct')
                    if mine is not None and theirs is not None:
                        table.setdefault(split, {})[str(seed)] = {
                            'arm': value(mine, 'correct'), 'control': value(theirs, 'correct'),
                            **paired_difference(mine, theirs, 'correct')}
            if 'test' in table and len(table['test']) == len(SEEDS):
                row['controls'][control] = table
            else:
                row['not_run'].append(control)
        if row['controls']:
            mean = lambda c: np.mean([v['control'] for v in row['controls'][c]['test'].values()])   # noqa: E731
            best = max(row['controls'], key=mean)
            cells = [v for split in row['controls'][best].values() for v in split.values()]
            row['strongest_control'] = best
            row['gain_every_seed'] = all(v['difference'] > 0 for v in cells)
            row['lower_bound_every_seed'] = all(v['low'] > 0 for v in cells)
        row['removal'] = {str(seed): removal(runs, arm, seed, entries) for seed in SEEDS}
        row['removal_verdict'] = removal_verdict(row['removal'])
        row['established'] = bool(row.get('gain_every_seed') and row.get('lower_bound_every_seed')
                                  and row['removal_verdict']['targeted_loss_every_seed']
                                  and row['removal_verdict']['irrelevant_stable'])
        out[mechanism] = row
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('arm')
    parser.add_argument('--parent', default='parent')
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--r13', type=Path, required=True)
    parser.add_argument('--q16', type=Path, required=True, help='the q16_native receipt of the tested code')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    runs = r16.Runs(args.cache, ROOT / 'evidence' / 'R16')
    runs.r13 = args.r13
    mechanical = r16.Runs(args.cache, args.q16.parent)
    gates = json.loads((ROOT / 'evidence' / 'R16' / 'predeclared_gates.json').read_text())['gates']
    plan = json.loads((ROOT / 'evidence' / 'R17' / 'PLAN.json').read_text())
    out = {'arm': args.arm, 'parent': args.parent, 'q16_receipt': args.q16.name,
           'r16': r16_gates(runs, mechanical, args.arm, gates),
           'r16_parent': r16_gates(runs, mechanical, args.parent, gates),
           'floors': floors(runs, args.arm, args.parent), 'claims': claims(runs, args.arm, plan)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1, sort_keys=True) + '\n')
    groups = lambda g: {n: ''.join(g[n][str(s)]['status'][0] for s in SEEDS)                 # noqa: E731
                        for n in ('faculty', 'depth', 'composition', 'preservation')}
    failed = sum(r['verdict'] == 'FAIL' for split in out['floors'].values() for rows in split.values() for r in rows)
    print(json.dumps({'arm': args.arm, 'r16': groups(out['r16']), 'r16_parent': groups(out['r16_parent']),
                      'floor_fails': failed,
                      'claims': {m: {'strongest_control': c.get('strongest_control'),
                                     'established': c.get('established')} for m, c in out['claims'].items()}}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
