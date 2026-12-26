"""Apply evidence/R16/predeclared_gates.json to the confirmation runs, per seed.

python -B tools/r16_gates.py --cache DIR --r13 DIR --evidence evidence/R16 --arm ARM

Writes gates.json, results.json and the per-topic summaries (competence, depth, composition, causality,
preservation, relational binding).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / 'src')]

import r16_experiments as experiments                                           # noqa: E402
from elpis_unified.recurrent.metrics import paired_difference                   # noqa: E402

SEEDS = (40001, 7, 123)


def read(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


class Runs:
    def __init__(self, cache: Path, evidence: Path):
        self.cache, self.evidence = cache, evidence
        self._npz: dict = {}

    def report(self, stem: str):
        return read(self.cache / f'{stem}.json')

    def records(self, stem: str, entry: str) -> dict | None:
        if stem not in self._npz:
            path = self.cache / f'{stem}.npz'
            self._npz[stem] = dict(np.load(path)) if path.exists() else {}
        data = self._npz[stem]
        rec = {k.split('/')[-1]: v for k, v in data.items() if k.rsplit('/', 1)[0] == entry}
        return rec or None


def mean(rec, key='correct'):
    return None if rec is None else round(float(rec[key].mean()), 4)


def check(name, value, floor=None, *, ceiling=None, **extra) -> dict:
    ok = None if value is None else (value >= floor if floor is not None else value <= ceiling)
    return {'check': name, 'value': value, 'ok': ok,
            **({'floor': floor} if floor is not None else {'ceiling': ceiling}), **extra}


def status(checks) -> str:
    if any(c['ok'] is None for c in checks):
        return 'BLOCKED'
    return 'PASS' if all(c['ok'] for c in checks) else 'FAIL'


def paired(a, b, key='correct', where=None) -> dict | None:
    if a is None or b is None:
        return None
    return paired_difference(a, b, key, where)


def mechanical(runs: Runs, arm: str) -> list:
    receipt = None
    for path in (runs.evidence / 'qualification' / 'R16' / 'q16_native.json', runs.evidence / 'q16_native.json'):
        if path.exists():
            receipt = read(path)
            break
    out = [{'check': 'q16_native', 'ok': None if receipt is None else receipt['checks_failed'] == 0}]
    for seed in SEEDS:
        train = read(runs.cache / f'{arm}-{seed}.train.json')
        frozen = None if train is None else train.get('frozen', {}).get('unchanged')
        stages = None if train is None else all(v['reloads_exactly'] for v in train.get('stage_checkpoints', {}).values())
        out += [{'check': f'frozen_unchanged_{seed}', 'ok': frozen},
                {'check': f'stage_checkpoints_reload_{seed}', 'ok': stages}]
    return out


def representation(runs: Runs, arm: str, gates: dict) -> list:
    spec = gates['representation']
    missed, reads = 0, 0
    for seed in SEEDS:
        for entry in ('tchain_d4', 'tchain_d8', 'tchain_d16', 'chase_d4', 'chase_d8', 'walk_c4', 'movedq', 'equal',
                      'sum', 'shared', 'join'):
            rec = runs.records(f'{arm}-{seed}-interventions', f'oracle_all/{entry}')
            if rec is None:
                continue
            where = rec['answerable'] == 1
            missed += int(rec['missed'][where].sum())
            reads += int(rec['reads'][where].sum())
    tower, _ = experiments.load(runs.cache, arm, SEEDS[0], runs.r13)
    with torch.no_grad():
        emb = tower.core.backbone.embed.weight
        unit = emb / emb.pow(2).mean(-1, keepdim=True).sqrt()
        decode = float((tower.act(unit).argmax(-1) == torch.arange(256)).float().mean())
    study = read(runs.evidence / 'ASSOCIATIVE_ADDRESSING.json')
    slots = None if study is None else study['variants']['slots']
    values = lambda key, sub=None: None if slots is None else min(                           # noqa: E731
        (min(m['recall_by_load']['seen'][str(n)] for n in (1, 2, 4, 8, 12, 16)) if key == 'recall' else
         m[key][sub] if sub else m[key]) for m in slots.values())
    return [check('exact_key_retrieval', round(1 - missed / reads, 4) if reads else None,
                  spec['exact_key_retrieval']['floor'], reads=reads),
            check('copy_decode_all_bytes', round(decode, 4), spec['copy_decode_all_bytes']['floor']),
            check('collision_free_recall', values('recall'), spec['collision_free_recall_within_capacity']['floor']),
            check('retention_512', values('retention', '512'), spec['retention_512']['floor']),
            check('selective_erasure', values('erasure_recall'), spec['selective_erasure']['floor']),
            check('unrelated_binding_preservation',
                  None if slots is None else min(min(m['unrelated_preserved_after_replacement'],
                                                     m['unrelated_preserved_after_erasure']) for m in slots.values()),
                  spec['unrelated_binding_preservation']['floor'])]


def faculty(runs: Runs, arm: str, seed: int, gates: dict) -> list:
    spec = gates['faculty']
    stem, cut = f'{arm}-{seed}-test-full', f'{arm}-{seed}-interventions'
    report = runs.report(stem)
    if report is None:
        return [check('evaluation', None, 1.0)]
    agree, total, tp, fp, fn, selection = 0, 0, 0, 0, 0, []
    for name in report['entries']:
        rec = runs.records(stem, name)
        agree += int((rec['engaged'] == rec['needed_control']).sum())
        total += len(rec['engaged'])
        tp, fp, fn = tp + int(rec['terminal_tp'].sum()), fp + int(rec['terminal_fp'].sum()), \
            fn + int(rec['terminal_fn'].sum())
        needed = int(rec['queries_needed'].sum())
        if needed:
            selection.append(int(rec['queries_right'].sum()) / needed)
    checks = [check('source_selection', round(agree / total, 4), spec['source_selection']['floor']),
              check('operand_selection', round(float(np.mean(selection)), 4), spec['operand_selection']['floor']),
              check('terminal_precision', round(tp / (tp + fp), 4) if tp + fp else None,
                    spec['terminal_precision']['floor']),
              check('terminal_recall', round(tp / (tp + fn), 4) if tp + fn else None,
                    spec['terminal_recall']['floor'])]
    for entry in spec['two_operand_supported']['entries']:
        checks.append(check(f'two_operand_supported_{entry}', mean(runs.records(cut, f'oracle_supported/{entry}')),
                            spec['two_operand_supported']['floor']))
    drop = spec['causal_contribution']['drop_min']
    for name, (label, entry) in spec['causal_contribution']['cases'].items():
        base, removed = runs.records(stem, entry), runs.records(cut, f'{label}/{entry}')
        joint, answer = paired(base, removed, 'joint'), paired(base, removed, 'correct')
        ok = None if joint is None else all(d['difference'] >= drop and d['low'] > 0 for d in (joint, answer))
        checks.append({'check': f'causal_{name}', 'ok': ok, 'joint_drop': joint, 'answer_drop': answer})
    return checks


def depth(runs: Runs, arm: str, seed: int, gates: dict) -> list:
    spec = gates['depth']
    stem, cut = f'{arm}-{seed}-test-full', f'{arm}-{seed}-interventions'
    checks = [check(f'supplied_count_{e}', mean(runs.records(cut, f'supplied_count/{e}'), 'joint'),
                    spec['supplied_count_16']['floor']) for e in spec['supplied_count_16']['entries']]
    checks += [check(f'autonomous_{e}', mean(runs.records(stem, e), 'joint'), floor)
               for e, floor in spec['autonomous'].items() if e != 'measure']
    return checks


def composition(runs: Runs, arm: str, seed: int, gates: dict) -> list:
    spec = gates['composition']
    stem = f'{arm}-{seed}-test-full'
    one = lambda name, key='correct': mean(runs.records(stem, name), key)                    # noqa: E731
    checks = [check('register_lookup', one('r14_register_lookup'), spec['register_lookup']['floor']),
              check('delayed', one('r14_delayed'), spec['delayed']['floor']),
              check('live', one('live'), spec['live']['floor']),
              check('snapshot', one('snapshot'), spec['snapshot']['floor']),
              check('heldout_register_chain', one('register_chase', 'joint'), spec['heldout_register_chain']['floor'])]
    checks += [check(f'multi_operand_{e}', one(e), spec['multi_operand']['floor'])
               for e in spec['multi_operand']['entries']]
    for name in spec['both_correct_pairs']['pairs']:
        base = runs.records(stem, name.replace('_relevant', '_base_relevant') if name.startswith('tchain') else
                            name.replace('_relevant', ''))
        edit = runs.records(stem, name)
        value = None if base is None or edit is None else \
            round(float((base['correct'].astype(bool) & edit['correct'].astype(bool)).mean()), 4)
        checks.append(check(f'both_correct_{name}', value, spec['both_correct_pairs']['floor']))
    for name in spec['irrelevant_invariance']['pairs']:
        base = runs.records(stem, name.replace('_irrelevant', '_base_irrelevant') if name.startswith('tchain') else
                            name.replace('_irrelevant', ''))
        edit = runs.records(stem, name)
        value = None if base is None or edit is None else round(float((base['pred'] == edit['pred']).mean()), 4)
        checks.append(check(f'invariance_{name}', value, spec['irrelevant_invariance']['floor']))
    checks += [check(f'unresolved_{e}', one(e), spec['missing_unresolved']['floor'])
               for e in spec['missing_unresolved']['entries']]
    return checks


def preservation(runs: Runs, arm: str, seed: int, gates: dict) -> list:
    spec = gates['preservation']
    stem = f'{arm}-{seed}-test-full'
    checks = []
    for entry in spec['r13_entries']:
        with_control, alone = runs.records(stem, entry), runs.records(f'direct-{seed}-test-full', entry)
        diff = paired(with_control, alone)
        checks.append(check(f'r13_{entry}', None if diff is None else diff['difference'], -spec['r13_margin'],
                            direct=mean(alone), with_control=mean(with_control), interval=diff))
    train = read(runs.cache / f'{arm}-{seed}.train.json')
    if train is None:
        return checks + [check('faculty_retention', None, 1.0)]
    order = [s['name'] for s in train['stages']]
    final = train['battery'][order[-1]]
    lost = {}
    for probe in final:
        best = max(train['battery'][s][probe][0] for s in order if s in train['battery'])
        if best >= 0.95 and final[probe][0] < best - spec['faculty_margin']:
            lost[probe] = {'best': best, 'final': final[probe][0]}
    checks.append({'check': 'qualified_faculties_retained', 'ok': not lost, 'lost': lost})
    return checks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--r13', type=Path, required=True)
    parser.add_argument('--evidence', type=Path, required=True)
    parser.add_argument('--arm', default='native')
    parser.add_argument('--joint', default='joint')
    parser.add_argument('--depth4', default='depth4')
    parser.add_argument('--out', type=Path, help='where to write (default: --evidence); inputs stay in --evidence')
    args = parser.parse_args()
    torch.set_num_threads(1)
    runs = Runs(args.cache, args.evidence)
    runs.r13 = args.r13
    gates = json.loads((args.evidence / 'predeclared_gates.json').read_text())['gates']
    out = {'arm': args.arm}
    for name, rows in (('mechanical', mechanical(runs, args.arm)),
                       ('representation', representation(runs, args.arm, gates))):
        out[name] = {'status': status(rows), 'checks': rows}
    per_seed = {'faculty': faculty, 'depth': depth, 'composition': composition, 'preservation': preservation}
    for name, fn in per_seed.items():
        out[name] = {}
        for seed in SEEDS:
            rows = fn(runs, args.arm, seed, gates)
            out[name][str(seed)] = {'status': status(rows), 'checks': rows}
    statuses = [out['mechanical']['status'], out['representation']['status']] + \
        [out[n][str(s)]['status'] for n in per_seed for s in SEEDS]
    out['selection'] = {'status': 'PASS' if all(s == 'PASS' for s in statuses) else 'FAIL',
                        'selected': 'R16 native control (opt-in candidate)' if all(s == 'PASS' for s in statuses)
                        else 'R13 compact stays selected'}
    target = args.out or args.evidence
    target.mkdir(parents=True, exist_ok=True)
    (target / 'gates.json').write_text(json.dumps(out, indent=1, sort_keys=True) + '\n')
    results = {}
    for arm in (args.arm, args.joint, args.depth4, 'direct'):
        for seed in SEEDS:
            report = runs.report(f'{arm}-{seed}-test-full')
            if report:
                results.setdefault(arm, {})[str(seed)] = {
                    k: {x: v for x, v in e.items() if x not in ('correct_low', 'correct_high')}
                    for k, e in report['entries'].items()}
    (target / 'results.json').write_text(json.dumps(results, sort_keys=True, separators=(',', ':')) + '\n')
    topics(runs, args.arm, out, target, args.depth4)
    print(json.dumps({'mechanical': out['mechanical']['status'], 'representation': out['representation']['status'],
                      **{n: {s: out[n][s]['status'] for s in out[n]} for n in per_seed},
                      'selection': out['selection']['status']}))


def topics(runs: Runs, arm: str, out: dict, evidence: Path, shallow: str = 'depth4') -> None:
    """The per-topic summaries of R16O, all derived from the same records."""
    def table(entries, keys=('correct', 'joint', 'operands_right', 'reads_mean', 'premature', 'overshoot')):
        values = {}
        for seed in SEEDS:
            report = runs.report(f'{arm}-{seed}-test-full')
            if report:
                values[str(seed)] = {e: {k: report['entries'][e].get(k) for k in keys}
                                     for e in entries if e in report['entries']}
        return values

    def cut(labels):
        values = {}
        for seed in SEEDS:
            report = runs.report(f'{arm}-{seed}-interventions')
            if report:
                values[str(seed)] = {f'{label}/{e}': {k: v.get(k) for k in ('correct', 'joint', 'operands_right',
                                                                           'reads_mean')}
                                     for label in labels for e, v in report['interventions'].get(label, {}).items()}
        return values

    depth_entries = [f'{f}_{k}' for f, k in (
        *[('tchain', f'd{d}') for d in (1, 2, 3, 4, 6, 8, 12, 16)],
        *[('counted', f'c{d}') for d in (1, 2, 3, 4, 6, 8, 12, 16)],
        *[('chase', f'd{d}') for d in (1, 2, 3, 4, 6, 8, 12, 16)],
        *[('walk', f'c{d}') for d in (1, 2, 4, 8, 16)])] + ['tchain_long', 'tchain_missing', 'tchain_loop', 'long17']
    depth4 = {}
    for seed in SEEDS:
        report = runs.report(f'{shallow}-{seed}-test-full')
        if report:
            depth4[str(seed)] = {e: report['entries'][e].get('joint') for e in depth_entries if e in report['entries']}
    write = lambda name, value: (evidence / name).write_text(json.dumps(value, indent=1, sort_keys=True) + '\n')  # noqa
    write('DEPTH_GENERALIZATION.json', {'trained_to_16': table(depth_entries), 'trained_to_4_joint': depth4,
                                        'supplied_count': cut(('supplied_count',)),
                                        'regimes': {'supplied_count': 'labelled read count', 'counted': 'visible count',
                                                    'tchain': 'evidence-terminated', 'tchain_missing': 'missing',
                                                    'tchain_loop': 'cycle', 'tchain_long': 'exhaustion at 16'}})
    write('SEMANTIC_COMPOSITION.json', {'entries': table(
        ['works', 'lives', 'owner', 'owned', 'works_relevant', 'works_irrelevant', 'lives_relevant',
         'lives_irrelevant', 'works_missing', 'relation_reversed', 'select', 'negq', 'inverse', 'conflict', 'movedq',
         'multi_d1', 'multi_d2', 'multi_d3', 'multi_unseen', 'tchain_unseen', 'equal_unseen', 'chase_unseen',
         'walk_cycle5', 'walk_cycle24', 'pair', 'redirect', 'register_chase', 'r13_register_chain',
         'r14_register_chain', 'live', 'snapshot'])})
    write('RELATIONAL_BINDING.json', {'entries': table(['join', 'equal', 'larger', 'sum', 'three', 'shared', 'negq',
                                                        'conflict']),
                                      'boundary_interventions': cut(('no_slots', 'no_evidence', 'oracle_engage',
                                                                     'oracle_ops', 'oracle_keys', 'oracle_output',
                                                                     'oracle_supported', 'oracle_all'))})
    write('CAUSAL_INTERVENTIONS.json', {'interventions': cut(tuple(experiments.intervention_plan()))})
    write('FACULTY_COMPETENCE.json', {str(s): out['faculty'][str(s)]['checks'] for s in SEEDS})
    stages = {}
    for seed in SEEDS:
        train = read(runs.cache / f'{arm}-{seed}.train.json')
        if train:
            stages[str(seed)] = {'order': [s['name'] for s in train['stages']], 'battery': train['battery']}
    write('COMPETENCE_PRESERVATION.json', {'per_stage_battery': stages,
                                           'gates': {str(s): out['preservation'][str(s)]['checks'] for s in SEEDS}})


if __name__ == '__main__':
    main()
