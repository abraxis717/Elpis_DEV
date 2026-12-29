"""R18 evidence derived from run records and measurements.

python -B tools/r18_report.py retention --confirm DIR --screen DIR --base DIR --out FILE
python -B tools/r18_report.py generalization --confirm DIR --identity FILE --out FILE
python -B tools/r18_report.py runtime --latency FILE --out DIR
python -B tools/r18_report.py refine --cache DIR --r13 DIR --base DIR --arms A,B --out FILE
python -B tools/r18_report.py ablations --cache SCREEN_DIR --r13 DIR --base DIR --out FILE

``retention``: the stage batteries every trained arm recorded (and the parent's last stage before continuation), with
representation drift per stage and, for the screens, per-owner update counts of the selective and preservation arms.
``generalization``: the confirmation test and sealed reports grouped by the property each entry probes. ``runtime``:
MEMORY.json, SWARM.json and BASELINE_RUNTIME.json from LATENCY.json (``r18_runtime.py report``). ``refine``: joint
accuracy with 1 to 16 bounded APRA refinements of each observation (an evaluation-only diagnostic). ``ablations``:
the mechanisms that did not advance from the screens, each removed from its own seed-1 checkpoint (development
split).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'src')]

SEEDS = (40001, 7, 123)
CONTINUATION = ('ct', 'combined', 'si_gru', 'suff', 'si_dest', 'identity', 'dense_matched', 'compute_matched')
SELECTIVE = ('ct', 'ct_preserve', 'sel', 'sel_nodelay', 'sel_preserve', 'si_gru', 'si_sel', 'si_sel_preserve')
EVALUATED = ('parent', 'factored', 'r13_direct', *CONTINUATION, 'scratch_combined')
REFINE_ENTRIES = ('accum_d3', 'accum_d4', 'movedq', 'tchain_d4', 'tchain_d8', 'tchain_d16')
REFINEMENTS = (1, 2, 4, 8, 12, 16)
ABLATIONS = (('si_dense', 'si'), ('si_attention', 'si_attention'), ('si_depth', 'si_depth'),
             ('si_history', 'si_history'), ('si_rec2', 'si_recurrence'), ('si_rec4', 'si_recurrence'),
             ('si_pair', 'si_pair'), ('si_gru', 'si'))
ABLATION_ENTRIES = ('works', 'lives', 'owner', 'register_chase', 'tchain_d8', 'tchain_d16', 'again', 'compare_prev',
                    'equal', 'join')


def read(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def battery_joint(stage: dict) -> dict:
    """A stage battery holds [correct, joint, operand selection] per probe."""
    return {probe: values[1] for probe, values in sorted(stage.items())}


def retention_of(record: dict, before: dict | None) -> dict:
    stages = list(record['battery'])
    out = {'stages': stages, 'joint': {s: battery_joint(record['battery'][s]) for s in stages},
           'drift': record.get('drift', {})}
    if before is not None:
        out['before'] = battery_joint(before)
        last = out['joint'][stages[-1]]
        out['fallen_from_parent'] = {p: {'parent': v, 'final': last[p]} for p, v in out['before'].items()
                                     if v is not None and v >= 0.98 and p in last and last[p] < v - 0.01}
    for key in ('updates_by_owner', 'preserved', 'preservation_skipped'):
        if key in record:
            out[key] = record[key]
    return out


def parent_stage(base: Path, seed: int) -> dict | None:
    record = read(base / f'parent-{seed}.train.json')
    return None if record is None else record['battery'][list(record['battery'])[-1]]


def retention(args) -> dict:
    out = {'probes': 'dev split, joint, measured after every stage', 'confirmation': {}, 'selective_screen': {},
           'from_scratch': {}}
    for arm in CONTINUATION:
        for seed in SEEDS:
            record = read(args.confirm / f'{arm}-{seed}.train.json')
            if record:
                out['confirmation'].setdefault(arm, {})[str(seed)] = retention_of(record, parent_stage(args.base, seed))
    for arm in SELECTIVE:
        record = read(args.screen / f'{arm}-1.train.json')
        if record:
            out['selective_screen'][arm] = retention_of(record, parent_stage(args.base, 1))
    for seed in SEEDS:
        record = read(args.confirm / f'scratch_combined-{seed}.train.json')
        parent = read(args.base / f'parent-{seed}.train.json')
        if record and parent:
            out['from_scratch'][str(seed)] = {
                'scratch_combined': {s: battery_joint(v) for s, v in record['battery'].items()},
                'parent': {s: battery_joint(v) for s, v in parent['battery'].items()}}
    return out


GROUPS = {
    'identity_familiar': ('equal', 'select', 'shared', 'sum', 'inverse', 'again', 'compare_prev'),
    'identity_fresh': ('equal_fresh', 'select_fresh', 'shared_fresh', 'sum_fresh', 'inverse_fresh', 'again_fresh',
                       'compare_prev_fresh', 'tchain_fresh'),
    'unseen_combinations': ('equal_unseen', 'multi_unseen', 'tchain_unseen', 'chase_unseen'),
    'register_chains': ('register_chase', 'r13_register', 'r13_register_chain', 'r13_register_lookup', 'r14_register',
                        'r14_register_chain', 'r14_register_lookup'),
    'depth_tchain': tuple(f'tchain_d{d}' for d in (1, 2, 3, 4, 6, 8, 12, 16)),
    'depth_chase': tuple(f'chase_d{d}' for d in (1, 2, 3, 4, 6, 8, 12, 16)),
    'depth_counted': tuple(f'counted_c{d}' for d in (1, 2, 3, 4, 6, 8, 12, 16)),
    'long_loop_missing': ('long17', 'tchain_long', 'tchain_loop', 'unresolved_loop', 'tchain_missing',
                          'unresolved_missing', 'works_missing'),
    'composition': ('works', 'lives', 'owned', 'owner', 'join', 'conflict', 'multi_d2', 'multi_d3'),
    'reversed_and_counterfactual': ('relation_reversed', 'inverse', 'inverse_fresh', 'pair', 'redirect'),
    'multibyte': ('multibyte', 'again', 'compare_prev'),
}


def generalization(args) -> dict:
    reports = {(a, s, split): read(args.confirm / f'{a}-{s}-{split}-{suite}.json') for a in EVALUATED for s in SEEDS
               for split, suite in (('test', 'full'), ('sealed', 'sealed'))}
    out = {'seeds': list(SEEDS), 'metric': 'joint, one value per seed in the order of seeds', 'groups': {},
           'segments': {}, 'sealed_macro': {}, 'sealed_entries': {}}
    for group, names in GROUPS.items():
        for name in names:
            row = {}
            for arm in EVALUATED:
                values = [None if reports[(arm, s, 'test')] is None else
                          reports[(arm, s, 'test')]['entries'].get(name, {}).get('joint') for s in SEEDS]
                if any(v is not None for v in values):
                    row[arm] = values
            if row:
                out['groups'].setdefault(group, {})[name] = row
    for arm in EVALUATED:
        got = [reports[(arm, s, 'test')] for s in SEEDS]
        if all(got) and got[0].get('segments'):
            out['segments'][arm] = {name: {part: [r['segments'][name][part] for r in got]
                                           for part in ('segment1', 'segment2')} for name in got[0]['segments']}
        sealed = [reports[(arm, s, 'sealed')] for s in SEEDS]
        if all(sealed):
            out['sealed_macro'][arm] = [round(sum(e['joint'] for e in r['entries'].values() if e.get('n'))
                                              / sum(1 for e in r['entries'].values() if e.get('n')), 4)
                                        for r in sealed]
            for name in sealed[0]['entries']:
                out['sealed_entries'].setdefault(name, {})[arm] = [r['entries'][name].get('joint') for r in sealed]
    identity = read(args.identity)
    if identity is not None:
        out['composer_identity_study'] = str(args.identity.name)
    return out


def runtime(args) -> None:
    latency = json.loads(args.latency.read_text())
    closed, memory_cells = latency['closed'], latency['memory']
    configs = sorted(memory_cells)
    memory = {'environment': latency['environment'], 'configs': {}}
    swarm = {'environment': latency['environment'], 'configs': {}, 'parity': latency['parity'],
             'session_ersa_sharing': latency['session']}
    for config in configs:
        cell = dict(memory_cells[config])
        cell['peak_rss_mb_by_swarm_size'] = {
            str(r['size']): r['peak_rss_mb'] for name, r in closed.items()
            if name.startswith(f'{config}_mixed_') and r['mode'] == 'packed' and r['threads'] == 1}
        memory['configs'][config] = cell
        rows = {}
        for name, r in closed.items():
            if not name.startswith(f'{config}_') or r['work'] != 'mixed':
                continue
            key = f"{r['mode']}_{r['size']}_{r['threads']}t"
            tick = r['tick_latency']
            rows[key] = {'bytes_per_s': r['bytes_per_s'], 'tick_p50_us': tick['p50_us'], 'tick_p99_us': tick['p99_us'],
                         'tick_max_us': tick['max_us'], 'over_1s': tick['over_1s'],
                         'amortized_byte_p50_us': round(tick['p50_us'] / r['size'], 1),
                         'accuracy_on_asked': r['accuracy_on_asked']}
        swarm['configs'][config] = {'cells': rows, 'largest_size_completed': max(
            r['size'] for name, r in closed.items() if name.startswith(f'{config}_'))}
    baseline = {'environment': latency['environment'],
                'single_drone': {r['work']: {**r['tick_latency'], 'cold_first_byte_us': r['cold_first_tick_us'],
                                             'bytes_per_s': r['bytes_per_s'],
                                             'engaged_per_byte': r['engaged_per_byte'],
                                             'reads_per_byte': r['reads_per_byte']}
                                 for name, r in closed.items()
                                 if name.startswith('off_') and r['size'] == 1 and r['mode'] == 'packed'},
                'components': {k: v for k, v in latency['components'].items() if k.startswith('off_')},
                'memory': memory_cells.get('off'), 'parity': latency['parity'].get('off'),
                'ersa_sharing': latency['session'].get('off')}
    args.out.mkdir(parents=True, exist_ok=True)
    for name, value in (('MEMORY.json', memory), ('SWARM.json', swarm), ('BASELINE_RUNTIME.json', baseline)):
        (args.out / name).write_text(json.dumps(value, indent=1, sort_keys=True) + '\n')


def refine(args) -> dict:
    import torch

    import r16_experiments as base16
    import r18_experiments as experiments
    from elpis_unified.native import engine

    torch.set_num_threads(1)
    entries = experiments.entries_of('full')
    out = {'split': 'test', 'entries': list(REFINE_ENTRIES), 'refinements': list(REFINEMENTS), 'arms': {}}
    for arm in args.arms.split(','):
        for seed in SEEDS:
            tower, _ = experiments.load(arm, seed, args.cache, args.r13, args.base)
            row = {}
            for k in REFINEMENTS:
                report, _ = base16.evaluate_entries(tower, {n: entries[n] for n in REFINE_ENTRIES}, seed, 'test',
                                                    opt=engine.options(refine_repeat=k), ci=False)
                row[str(k)] = {n: report[n]['joint'] for n in REFINE_ENTRIES}
                print(arm, seed, k, row[str(k)], flush=True)
            out['arms'].setdefault(arm, {})[str(seed)] = row
    return out


def ablations(args) -> dict:
    import torch

    import r16_experiments as base16
    import r18_experiments as experiments
    from elpis_unified.native import engine

    torch.set_num_threads(1)
    entries = experiments.entries_of('screen')
    probes = {n: entries[n] for n in ABLATION_ENTRIES}
    out = {'split': 'dev', 'seed': 1, 'entries': list(ABLATION_ENTRIES), 'arms': {}}
    for arm, name in ABLATIONS:
        tower, _ = experiments.load(arm, 1, args.cache, args.r13, args.base)
        row = {'ablation': name}
        for label, removed in (('with', ()), ('without', (name,))):
            report, _ = base16.evaluate_entries(tower, probes, 1, 'dev', opt=engine.options(ablate=removed), ci=False)
            row[label] = {n: report[n]['joint'] for n in ABLATION_ENTRIES}
        out['arms'][arm] = row
        print(arm, name, {n: (row['with'][n], row['without'][n]) for n in ABLATION_ENTRIES}, flush=True)
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command', choices=('retention', 'generalization', 'runtime', 'refine', 'ablations'))
    for name in ('confirm', 'screen', 'base', 'identity', 'latency', 'cache', 'r13', 'out'):
        parser.add_argument(f'--{name}', type=Path)
    parser.add_argument('--arms', default='parent,ct,combined,identity')
    args = parser.parse_args(argv)
    if args.command == 'runtime':
        runtime(args)
        return 0
    result = {'retention': retention, 'generalization': generalization, 'refine': refine,
              'ablations': ablations}[args.command](args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1, sort_keys=True) + '\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
