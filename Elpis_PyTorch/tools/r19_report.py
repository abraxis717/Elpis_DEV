"""Assemble the R19 evidence from the experiment records: capabilities, the carried-forward R16 gates and R18
targets and protected cells, paired comparisons with the R13/R16/R17/R18 arms evaluated on the same episodes,
interventions, localization and routing diagnostics.

    python -B tools/r19_report.py --cache R19_CACHE --r18 R18_CONFIRM_DIR --r13 R13 --out evidence/R19
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / 'src')]

import r16_gates                                                              # noqa: E402
import r19_experiments                                                        # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SEEDS = r16_gates.SEEDS
REFERENCES = ('r13_direct', 'parent', 'factored', 'ct', 'combined', 'si_gru', 'si_dest', 'dense_matched',
              'compute_matched')
CAPABILITY_REFERENCES = ('parent', 'factored', 'combined', 'si_gru')
# R19 intervention records under the labels the R16 gate functions read
R16_LABELS = {'supplied_both': 'oracle_all', 'supplied_operands': 'oracle_supported',
              'supplied_stopping': 'supplied_count', 'harp_removed': 'no_evidence', 'ersa_removed': 'no_memory',
              'slots_removed': 'no_slots', 'apra_removed': 'no_apra', 'revision_removed': 'no_feedback'}
CAPABILITIES = {
    'DIRECT': ('r13_local', 'r13_temporal', 'r13_geometric'), 'LOOKUP': ('r13_lookup', 'r14_lookup'),
    'TWO_HOP': ('r13_chain', 'tchain_d2'), 'DEPTH_4': ('tchain_d4',), 'DEPTH_8': ('tchain_d8',),
    'DEPTH_16': ('tchain_d16',), 'APRA_NATIVE_REFINEMENTS': ('counted_c1', 'counted_c2', 'counted_c4', 'counted_c8',
                                                             'counted_c16'),
    'REGISTER_RETENTION': ('r14_retain128', 'r14_retain512'),
    'REGISTER_CHAIN': ('r13_register_chain', 'r14_register_chain', 'register_chase'),
    'DELAYED_RECALL': ('r13_delayed', 'r14_delayed'), 'TEMPORAL_CREDIT': ('r14_register_lookup', 'r14_delayed'),
    'UNSEEN_IDENTITIES': ('tchain_unseen', 'equal_unseen', 'multi_unseen', 'tchain_fresh', 'equal_fresh',
                          'sum_fresh', 'select_fresh', 'inverse_fresh', 'shared_fresh'),
    'RELATIONAL_COMPOSITION': ('works', 'lives', 'owner', 'owned'),
    'REVISION': ('movedq', 'conflict'),
    'MISSING_EVIDENCE': ('tchain_missing', 'unresolved_missing', 'works_missing', 'unresolved_loop', 'tchain_loop'),
    'CARRIED_STATE': ('again', 'compare_prev', 'again_fresh', 'compare_prev_fresh'),
}


def read(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


class Records:
    def __init__(self, cache: Path, arm: str, seed: int, suite: str = 'full', split: str = 'test'):
        stem = f'{arm}-{seed}-{split}-{suite}'
        self.report = read(cache / f'{stem}.json')
        path = cache / f'{stem}.npz'
        self.data = dict(np.load(path)) if path.exists() else None

    def entry(self, name: str) -> dict | None:
        if self.data is None:
            return None
        rec = {k.split('/')[-1]: v for k, v in self.data.items() if k.rsplit('/', 1)[0] == name}
        return rec or None


def mean(values):
    values = [v for v in values if v is not None]
    return round(float(np.mean(values)), 4) if values else None


def capabilities(records: Records) -> dict:
    out = {}
    for name, entries in CAPABILITIES.items():
        cells = {e: records.report['entries'][e]['joint'] for e in entries if e in records.report['entries']}
        out[name] = {'joint_mean': mean(cells.values()), 'entries': cells}
    queries = [(int(rec['queries_right'].sum()), int(rec['queries_needed'].sum()))
               for rec in (records.entry(e) for e in records.report['entries'])]
    right = [r / n for r, n in queries if n]
    out['OPERAND_SELECTION'] = {'mean_over_entries': mean(right),
                                'pooled': round(sum(r for r, _ in queries) / max(1, sum(n for _, n in queries)), 4)}
    premature, overshoot, tp, fp, fn, needed, unneeded = [], [], 0, 0, 0, [], []
    for name in records.report['entries']:
        rec = records.entry(name)
        premature.append(float(rec['premature'].mean()))
        overshoot.append(float(rec['overshoot'].mean()))
        tp, fp, fn = tp + int(rec['terminal_tp'].sum()), fp + int(rec['terminal_fp'].sum()), \
            fn + int(rec['terminal_fn'].sum())
        need = rec['revisions_needed'] > 0
        needed += (rec['revisions'][need] > 0).tolist()
        unneeded += (rec['revisions'][~need] > 0).tolist()
    out['TERMINATION'] = {'premature_mean': mean(premature), 'overshoot_mean': mean(overshoot),
                          'terminal_precision': round(tp / (tp + fp), 4) if tp + fp else None,
                          'terminal_recall': round(tp / (tp + fn), 4) if tp + fn else None}
    out['REVISION']['revised_when_needed'] = mean(needed)
    out['REVISION']['revised_when_not_needed'] = mean(unneeded)
    return out


def paired(a: Records, b: Records, key: str = 'joint') -> dict:
    """Per shared entry, this arm minus the reference, paired by episode."""
    cells = {}
    for name in a.report['entries']:
        diff = r16_gates.paired(a.entry(name), b.entry(name), key) if b.data is not None else None
        if diff is not None:
            cells[name] = diff
    if not cells:
        return {'status': 'BLOCKED'}
    better = sorted(n for n, d in cells.items() if d['low'] > 0)
    worse = sorted(n for n, d in cells.items() if d['high'] < 0)
    order = sorted(cells, key=lambda n: cells[n]['difference'])
    return {'entries': len(cells), 'mean_difference': round(float(np.mean([d['difference'] for d in cells.values()])), 4),
            'significantly_better': len(better), 'significantly_worse': len(worse),
            'largest_losses': {n: cells[n]['difference'] for n in order[:8]},
            'largest_gains': {n: cells[n]['difference'] for n in order[::-1][:8]}}


def protected(ours: Records, parent: Records) -> dict:
    cells, fallen = 0, {}
    for name, entry in parent.report['entries'].items():
        if entry.get('joint') is None or entry['joint'] < 0.98 or name not in ours.report['entries']:
            continue
        cells += 1
        if ours.report['entries'][name]['joint'] - entry['joint'] < -0.01:
            fallen[name] = {'parent': entry['joint'], 'r19': ours.report['entries'][name]['joint']}
    return {'status': 'PASS' if not fallen else 'FAIL', 'cells': cells, 'fallen': fallen}


def restated(records: Records, interventions: dict, targets: dict) -> list:
    check, mean_ = r16_gates.check, r16_gates.mean
    selection = []
    for name in records.report['entries']:
        rec = records.entry(name)
        if int(rec['queries_needed'].sum()):
            selection.append(int(rec['queries_right'].sum()) / int(rec['queries_needed'].sum()))
    out = [check('operand_selection', round(float(np.mean(selection)), 4), targets['operand_selection'])]
    for depth in (4, 8, 16):
        out.append(check(f'autonomous_depth{depth}', mean_(records.entry(f'tchain_d{depth}'), 'joint'),
                         targets[f'autonomous_depth{depth}']))
    out.append(check('heldout_register_chain', mean_(records.entry('register_chase'), 'joint'),
                     targets['heldout_register_chain']))
    supplied = interventions.get('gate_cases', {}).get('supplied_stopping', {}).get('tchain_d16', {})
    out.append(check('supplied_count16', supplied.get('joint'), targets['supplied_count16']))
    entries = ('tchain_missing', 'unresolved_missing', 'works_missing')
    missing = [mean_(records.entry(e)) for e in entries]
    out.append(check('missing_support_unresolved', None if any(v is None for v in missing) else min(missing),
                     targets['missing_support_unresolved'], entries=dict(zip(entries, missing))))
    return out


def r16_view(cache: Path, r18: Path, work: Path, arm: str, seed: int) -> None:
    """Files named and labelled as the R16 gate functions read them."""
    for suffix in ('json', 'npz'):
        source = cache / f'{arm}-{seed}-test-full.{suffix}'
        if source.exists():
            shutil.copy(source, work / source.name)
        direct = r18 / f'r13_direct-{seed}-test-full.{suffix}'
        if direct.exists():
            shutil.copy(direct, work / f'direct-{seed}-test-full.{suffix}')
    path = cache / f'{arm}-{seed}-interventions.npz'
    if path.exists():
        data = dict(np.load(path))
        renamed = {}
        for key, value in data.items():
            label, rest = key.split('/', 1)
            renamed[f'{R16_LABELS.get(label, label)}/{rest}'] = value
        np.savez_compressed(work / f'{arm}-{seed}-interventions.npz', **renamed)
        shutil.copy(cache / f'{arm}-{seed}-interventions.json', work / f'{arm}-{seed}-interventions.json')


def r16_blocks(cache: Path, r18: Path, r13: Path, arm: str, seeds) -> dict:
    gates = json.loads((ROOT / 'evidence' / 'R16' / 'predeclared_gates.json').read_text())['gates']
    out: dict = {'faculty': {}, 'depth': {}, 'composition': {}, 'preservation': {}}
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        for seed in seeds:
            r16_view(cache, r18, work, arm, seed)
        runs = r16_gates.Runs(work, ROOT / 'evidence' / 'R16')
        runs.r13 = r13
        r16_gates.experiments.load = lambda c, a, s, _: (r19_experiments.load(cache, a, s, r13), {})
        if set(seeds) == set(SEEDS):
            rows = r16_gates.representation(runs, arm, gates)
            out['representation'] = {'status': r16_gates.status(rows), 'checks': rows}
        for name in ('faculty', 'depth', 'composition', 'preservation'):
            for seed in seeds:
                try:
                    rows = getattr(r16_gates, name)(runs, arm, seed, gates)
                    out[name][str(seed)] = {'status': r16_gates.status(rows), 'checks': rows}
                except (KeyError, TypeError) as exc:                      # a record the analogue does not produce
                    out[name][str(seed)] = {'status': 'BLOCKED', 'reason': f'{type(exc).__name__}: {exc}'}
    return out


def summarize_arm(cache: Path, r18: Path, r13: Path, arm: str, seeds) -> dict:
    targets = json.loads((ROOT / 'evidence' / 'R18' / 'PREDECLARED_GATES.json').read_text())['targets_restated']
    out: dict = {'seeds': {}}
    for seed in seeds:
        ours = Records(cache, arm, seed)
        if ours.report is None:
            out['seeds'][str(seed)] = {'status': 'BLOCKED: no evaluation'}
            continue
        interventions = read(cache / f'{arm}-{seed}-interventions.json') or {}
        references = {name: Records(r18, name, seed) for name in REFERENCES}
        rows = restated(ours, interventions, targets)
        block = {'train': read(cache / f'{arm}-{seed}.train.json'), 'battery_by_stage': read(cache / f'battery-{arm}-{seed}.json'),
                 'evaluation_seconds': ours.report['seconds'],
                 'mean_joint': mean(e['joint'] for e in ours.report['entries'].values()),
                 'mean_correct': mean(e['correct'] for e in ours.report['entries'].values()),
                 'capabilities': capabilities(ours),
                 'restated_targets': {'status': r16_gates.status(rows), 'checks': rows},
                 'protected_cells': protected(ours, references['parent']) if references['parent'].report else None,
                 'reference_mean_joint': {n: mean(e['joint'] for e in r.report['entries'].values())
                                          for n, r in references.items() if r.report},
                 'paired_vs': {n: paired(ours, r) for n, r in references.items() if r.report},
                 'reference_capabilities': {n: {k: v.get('joint_mean', v.get('mean_over_entries'))
                                                for k, v in capabilities(r).items()}
                                            for n, r in references.items() if r.data is not None and n in CAPABILITY_REFERENCES},
                 'entries': {e: {k: v[k] for k in ('correct', 'joint', 'operand_selection')}
                             for e, v in ours.report['entries'].items()}}
        sealed = read(cache / f'{arm}-{seed}-sealed-sealed.json')
        if sealed:
            others = {n: read(r18 / f'{n}-{seed}-sealed-sealed.json') for n in CAPABILITY_REFERENCES}
            block['sealed'] = {'mean_joint': mean(e['joint'] for e in sealed['entries'].values()),
                               'reference_mean_joint': {n: mean(v['joint'] for e, v in o['entries'].items()
                                                                if e in sealed['entries'])
                                                        for n, o in others.items() if o},
                               'entries': {e: v['joint'] for e, v in sealed['entries'].items()}}
        out['seeds'][str(seed)] = block
    out['r16_gates'] = r16_blocks(cache, r18, r13, arm, [s for s in seeds
                                                   if (cache / f'{arm}-{s}-test-full.json').exists()])
    return out


def interventions_of(cache: Path, arm: str, seeds) -> dict:
    out = {}
    for seed in seeds:
        report = read(cache / f'{arm}-{seed}-interventions.json')
        if not report:
            continue
        matrix = {}
        labels = list(next(iter(report['entries'].values())))
        for label in labels:
            entries = [e for e in report['entries']
                       if not (label.startswith('supplied') and e in r19_experiments.UNLABELLED)]
            drops = [report['entries'][e]['intact']['joint'] - report['entries'][e][label]['joint'] for e in entries]
            matrix[label] = {'mean_joint_drop': round(float(np.mean(drops)), 4), 'entries': len(entries),
                             'joint': {e: report['entries'][e][label]['joint'] for e in entries}}
        out[str(seed)] = {'rows': report['rows'], 'split': report['split'], 'interventions': matrix,
                          'gate_cases': report.get('gate_cases', {})}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', type=Path, required=True)
    ap.add_argument('--r18', type=Path, required=True)
    ap.add_argument('--r13', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args(argv)
    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=True)

    def dump(name, value):
        (args.out / name).write_text(json.dumps(value, indent=1) + '\n')
        print('wrote', name, flush=True)
    dump('CONFIRMATION.json', {'base': summarize_arm(args.cache, args.r18, args.r13, 'base', SEEDS),
                               'gru_controller': summarize_arm(args.cache, args.r18, args.r13, 'gru_controller', (40001,))})
    base40001, gru = Records(args.cache, 'base', 40001), Records(args.cache, 'gru_controller', 40001)
    if base40001.report and gru.report:
        dump('CONTROLLER_COMPARISON.json', {'seed': 40001, 'attention_minus_gru_joint': paired(base40001, gru),
                                            'attention_mean_joint': mean(e['joint'] for e in base40001.report['entries'].values()),
                                            'gru_mean_joint': mean(e['joint'] for e in gru.report['entries'].values())})
    dump('CAUSAL_INTERVENTIONS.json', {'base': interventions_of(args.cache, 'base', SEEDS),
                                       'gru_controller': interventions_of(args.cache, 'gru_controller', (40001,))})
    localization = {str(s): read(args.cache / f'base-{s}-dev-localize.json') for s in SEEDS}
    dump('FAILURE_LOCALIZATION.json', localization)
    dump('ROUTING_DIAGNOSTICS.json', {str(s): read(args.cache / f'base-{s}-diagnose.json') for s in SEEDS})
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
