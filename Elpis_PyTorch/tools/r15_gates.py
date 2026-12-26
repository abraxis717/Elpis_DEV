#!/usr/bin/env python3
"""Aggregate the test-split runs and apply evidence/R15/predeclared_gates.json.

  r15_gates.py --cache DIR --evidence evidence/R15

Reads {arm}-{seed}-test-full.{json,npz}, {arm}-{seed}-interventions.{json,npz} and the training reports;
writes results.json, paired_comparisons.json, interventions.json and gates.json. Absent inputs make their
gates BLOCKED, never PASS.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / p) for p in ('src', 'Tower/src', 'OODA/src', 'OODA/Hermes/src', 'UCB/src', 'tools')]

import numpy as np  # noqa: E402

from elpis_unified.recurrent import data, metrics  # noqa: E402

SEEDS = (40001, 7, 123)
ARMS = ('r13', 'r14', 'r14_balanced', 'r15', 'r15_entangled', 'r15_copy', 'r15_d2', 'r15_d4', 'r15_annealed',
        'r15_nolabels')
KEEP = ('n', 'correct', 'correct_low', 'correct_high', 'joint', 'joint_low', 'joint_high', 'path', 'first_ok',
        'source_ok', 'route_recall', 'unnecessary', 'reads_mean', 'reads_needed', 'premature', 'overshoot',
        'unresolved', 'stop_precision', 'stop_recall', 'local_accuracy', 'first_failure')
R13_KINDS = ('local', 'lookup1', 'lookup2', 'register', 'register_lookup', 'delayed', 'temporal', 'geometric')


class Runs:
    def __init__(self, cache: Path):
        self.cache = cache
        self._records: dict = {}

    def report(self, stem: str) -> dict | None:
        path = self.cache / f'{stem}.json'
        return json.loads(path.read_text()) if path.exists() else None

    def records(self, stem: str, entry: str) -> dict | None:
        path = self.cache / f'{stem}.npz'
        if not path.exists():
            return None
        if stem not in self._records:
            self._records[stem] = np.load(path)
        z = self._records[stem]
        keys = [k for k in z.files if k.startswith(f'{entry}/')]
        return {k[len(entry) + 1:]: z[k] for k in keys} or None

    def full(self, arm: str, seed: int, entry: str) -> dict | None:
        return self.records(f'{arm}-{seed}-test-full', entry)


def subset(rec: dict, mask: np.ndarray) -> dict:
    return {k: v[mask] for k, v in rec.items()}


def main_questions(rec: dict) -> dict:
    local = rec['kind'] == data.KIND['local']
    return rec if local.all() else subset(rec, ~local)


def paired(a: dict, b: dict, key: str, where=None) -> dict:
    return metrics.paired_difference(a, b, key, where)


# ------------------------------------------------------------------ gates
def status(checks: list) -> str:
    values = [c.get('ok') for c in checks]
    if any(v is None for v in values):
        return 'BLOCKED'
    return 'PASS' if all(values) else 'FAIL'


def check(name: str, value, floor=None, *, ceiling=None, **extra) -> dict:
    ok = None if value is None else (value >= floor if floor is not None else value <= ceiling)
    return {'check': name, 'value': value, **({'floor': floor} if floor is not None else {'ceiling': ceiling}),
            'ok': ok, **extra}


def accuracy(runs: Runs, arm, seed, entry, key='correct', kind=None):
    rec = runs.full(arm, seed, entry)
    if rec is None:
        return None
    rec = main_questions(rec) if kind is None else subset(rec, rec['kind'] == data.KIND[kind])
    return round(float(rec[key].mean()), 4) if len(rec[key]) else None


def preservation(runs: Runs, gates: dict) -> dict:
    spec, out = gates['2_preservation'], {}
    r13_entries = ('local', 'lookup', 'chain', 'register', 'register_lookup', 'delayed', 'temporal', 'geometric')
    for seed in SEEDS:
        checks = []
        for kind in R13_KINDS:
            pooled = {}
            for arm in ('r13', 'r15'):
                got = [runs.full(arm, seed, f'r13_{e}') for e in r13_entries]
                if any(g is None for g in got):
                    pooled[arm] = None
                    continue
                values = np.concatenate([g['correct'][g['kind'] == data.KIND[kind]] for g in got])
                pooled[arm] = round(float(values.mean()), 4) if len(values) else None
            gap = None if None in pooled.values() else round(pooled['r15'] - pooled['r13'], 4)
            checks.append(check(f'r13_noninferior_{kind}', gap, -spec['r13_noninferiority']['margin'],
                                r13=pooled['r13'], r15=pooled['r15']))
        floors = spec['integrated_floors']
        checks += [check('one_read', accuracy(runs, 'r15', seed, 'r14_lookup', kind='lookup1'), floors['one_read']),
                   check('two_read', accuracy(runs, 'r15', seed, 'r14_chain', kind='lookup2'), floors['two_read'])]
        recs = [runs.full('r15', seed, e) for e in ('r14_lookup', 'r14_chain')]
        need = None if any(r is None for r in recs) else np.concatenate([r['reads'][r['depth'] > 0] > 0
                                                                       for r in recs])
        checks.append(check('route_recall', None if need is None else round(float(need.mean()), 4),
                            floors['route_recall']))
        recs = [runs.full('r15', seed, e) for e in ('r14_local', 'r14_register', 'r14_temporal', 'r14_geometric')]
        direct = None if any(r is None for r in recs) else np.concatenate(
            [r['reads'][(r['depth'] == 0) & (r['status_gold'] == 0)] > 0 for r in recs])
        checks.append(check('unnecessary_requests_direct', None if direct is None else round(float(direct.mean()), 4),
                            ceiling=floors['unnecessary_direct_max']))
        for name, entry in (('assoc_load4', 'r14_assoc4'), ('register', 'r14_register'),
                            ('retention_128', 'r14_retain128'), ('register_lookup', 'r14_register_lookup'),
                            ('delayed', 'r14_delayed'), ('erase', 'r14_erase'), ('overwrite', 'r14_overwrite'),
                            ('live', 'live'), ('snapshot', 'snapshot')):
            checks.append(check(name, accuracy(runs, 'r15', seed, entry), floors[name]))
        out[str(seed)] = {'status': status(checks), 'checks': checks,
                          'reported': {'assoc_load16': accuracy(runs, 'r15', seed, 'r14_assoc16'),
                                       'retention_512': accuracy(runs, 'r15', seed, 'r14_retain512'),
                                       'hard_soft_gap': 'undefined: the executor has no soft path'}}
    return out


def depth_gate(runs: Runs, gates: dict) -> dict:
    spec, out = gates['3_depth'], {}
    for seed in SEEDS:
        checks = []
        for entry, label in (('walk_c16', 'cyclic_16'), ('chase_d16', 'distinct_16')):
            rec = runs.records(f'r15-{seed}-interventions', f'supplied_start_count/{entry}')
            checks.append(check(f'supplied_count_and_start_{label}',
                                None if rec is None else round(float(main_questions(rec)['joint'].mean()), 4),
                                spec['supplied_count_with_start_joint_16']['floor']))
        for d, floor in spec['autonomous_joint_variable_depth'].items():
            checks.append(check(f'autonomous_variable_depth_{d}', accuracy(runs, 'r15', seed, f'chase_d{d}', 'joint'),
                                floor))
        regimes = {arm: {e: accuracy(runs, arm, seed, e, 'joint') for e in
                         ('chase_d1', 'chase_d2', 'chase_d3', 'chase_d4', 'chase_d8', 'chase_d12', 'chase_d16',
                          'walk_c4', 'walk_c8', 'walk_c16')} for arm in ('r15_d2', 'r15_d4', 'r15')}
        out[str(seed)] = {'status': status(checks), 'checks': checks,
                          'transfer': {'trained_to_2': regimes['r15_d2'], 'trained_to_4': regimes['r15_d4'],
                                       'trained_to_16': regimes['r15']}}
    return out


def pairs(runs: Runs, arm: str, seed: int, base: str, edited: str) -> dict | None:
    a, b = runs.full(arm, seed, base), runs.full(arm, seed, edited)
    if a is None or b is None:
        return None
    a, b = main_questions(a), main_questions(b)
    changed = a['y'] != b['y']
    both = (a['correct'] == 1) & (b['correct'] == 1)
    return {'pairs': int(len(a['y'])), 'changed': int(changed.sum()),
            'both_correct_changed': round(float(both[changed].mean()), 4) if changed.any() else None,
            'prediction_invariant': round(float((a['pred'] == b['pred'])[~changed].mean()), 4) if (~changed).any()
            else None}


def multi_byte(runs: Runs, arm: str, seed: int) -> float | None:
    rec = runs.full(arm, seed, 'pair')
    if rec is None:
        return None
    rec = main_questions(rec)
    ids, inverse = np.unique(rec['graph'], return_inverse=True)
    right = np.bincount(inverse, weights=rec['correct'])
    total = np.bincount(inverse)
    return round(float((right == total).mean()), 4)


def composition(runs: Runs, gates: dict) -> dict:
    spec, out = gates['4_composition'], {}
    for seed in SEEDS:
        checks = []
        for name, entry in (('register_chain', 'r14_register_chain'), ('register_chase', 'register_chase'),
                            ('relation_reversed', 'relation_reversed'), ('chase_unseen_nodes', 'chase_unseen'),
                            ('walk_unseen_cycle5', 'walk_cycle5'), ('walk_unseen_cycle24', 'walk_cycle24')):
            floor = spec['heldout_register_chain_joint' if name == 'register_chain' else 'heldout_semantic_joint']
            checks.append(check(f'heldout_{name}', accuracy(runs, 'r15', seed, entry, 'joint'), floor))
        pair_report = {}
        for base in ('works', 'lives'):
            changed = pairs(runs, 'r15', seed, base, f'{base}_relevant')
            same = pairs(runs, 'r15', seed, base, f'{base}_irrelevant')
            pair_report[base] = {'relevant': changed, 'irrelevant': same}
            checks.append(check(f'both_correct_change_pairs_{base}',
                                None if changed is None else changed['both_correct_changed'],
                                spec['both_correct_change_pairs']))
            checks.append(check(f'irrelevant_edit_invariance_{base}',
                                None if same is None else same['prediction_invariant'],
                                spec['irrelevant_edit_invariance']))
        for entry in ('works_missing', 'unresolved_missing', 'unresolved_loop', 'long17'):
            value = accuracy(runs, 'r15', seed, entry, 'unresolved')
            gated = entry in ('works_missing', 'unresolved_missing')
            item = check(f'unresolved_{entry}', value, spec['unresolved_on_missing_support'] if gated else 0.0)
            item['gated'] = gated
            checks.append(item)
        out[str(seed)] = {'status': status(checks), 'checks': checks, 'pairs': pair_report,
                          'multi_byte_exact': multi_byte(runs, 'r15', seed)}
    return out


def causality(runs: Runs, gates: dict) -> dict:
    spec, out = gates['5_causality'], {}
    cases = {'apra_transition_no_apra': ('chase_d4', 'no_apra'),
             'apra_transition_permuted_bridge': ('chase_d4', 'permuted_bridge'),
             'resident_access': ('r14_lookup', 'no_resident'),
             'explicit_memory': ('r14_register_lookup', 'no_memory'),
             'revision_feedback': ('redirect', 'no_feedback')}
    direct = {'no_apra': ('r14_local', 'r14_register'), 'no_resident': ('r14_local', 'r14_register'),
              'no_memory': ('r14_local',)}
    for seed in SEEDS:
        checks, drops = [], {}
        for name, (entry, label) in cases.items():
            base = runs.full('r15', seed, entry)
            cut = runs.records(f'r15-{seed}-interventions', f'{label}/{entry}')
            if base is None or cut is None:
                checks.append({'check': name, 'ok': None})
                continue
            where = main_questions_mask(base)
            if name == 'revision_feedback':                 # marked redirects only need the revision
                where = where & (base['depth'] == 2)
            joint, answer = paired(base, cut, 'joint', where), paired(base, cut, 'correct', where)
            drops[name] = {'joint': joint, 'answer': answer}
            ok = all(d['difference'] >= spec['drop_min'] and d['low'] > 0 for d in (joint, answer))
            checks.append({'check': name, 'ok': ok, 'joint_drop': joint, 'answer_drop': answer})
        for label, entries in direct.items():
            for entry in entries:
                base = runs.full('r15', seed, entry)
                cut = runs.records(f'r15-{seed}-interventions', f'{label}/{entry}')
                value = None
                if base is not None and cut is not None:
                    value = paired(base, cut, 'correct', main_questions_mask(base))['difference']
                checks.append(check(f'direct_control_{label}_{entry}', None if value is None else abs(value),
                                    ceiling=0.02))
        claim = {}
        for name, entry, kind in (('chain_two_read', 'r14_chain', 'lookup2'),
                                  ('register_chain', 'r14_register_chain', None)):
            a, b = runs.full('r15', seed, entry), runs.full('r14_balanced', seed, entry)
            if a is None or b is None:
                claim[name] = None
                continue
            where = a['kind'] == data.KIND[kind] if kind else main_questions_mask(a)
            claim[name] = paired(a, b, 'correct', where)
        gain = None if any(v is None for v in claim.values()) else all(v['low'] > 0 for v in claim.values())
        out[str(seed)] = {'status': status(checks), 'checks': checks,
                          'architecture_claim_vs_balanced_r14': {'differences': claim, 'positive': gain}}
    return out


def main_questions_mask(rec: dict) -> np.ndarray:
    local = rec['kind'] == data.KIND['local']
    return np.ones(len(local), bool) if local.all() else ~local


def results(runs: Runs) -> dict:
    out = {}
    for arm in ARMS:
        for seed in SEEDS:
            report = runs.report(f'{arm}-{seed}-test-full')
            if report is None:
                continue
            out.setdefault(arm, {})[str(seed)] = {
                'entries': {n: {k: s[k] for k in KEEP if k in s} for n, s in report['entries'].items()},
                'survival': {n: s['survival'] for n, s in report['entries'].items() if 'survival' in s},
                'checkpoint': {k: report[k] for k in ('checkpoint', 'sha256') if k in report}}
    return out


def witness_16(runs: Runs) -> dict:
    """Learned trajectories that made all sixteen reads (the scripted witness is in q15_control)."""
    out = {}
    for seed in SEEDS:
        long17, report = runs.full('r15', seed, 'long17'), runs.report(f'r15-{seed}-test-full')
        if long17 is None or report is None:
            continue
        reads = [runs.full('r15', seed, name)['reads'] for name in report['entries']]
        out[str(seed)] = {'questions': sum(len(r) for r in reads),
                          'questions_with_16_reads': int(sum((r == 16).sum() for r in reads)),
                          'long17_questions': len(long17['reads']),
                          'long17_reached_16': int((long17['reads'] == 16).sum()),
                          'long17_reached_16_and_unresolved': int(((long17['reads'] == 16)
                                                                   & (long17['unresolved'] == 1)).sum()),
                          'long17_unresolved': int(long17['unresolved'].sum())}
    return out


def comparisons(runs: Runs) -> dict:
    """R15 against the other arms on shared entries: paired answer and joint differences."""
    entries = ('r14_lookup', 'r14_chain', 'r14_register_chain', 'r14_register_lookup', 'chase_d4', 'chase_d16',
               'walk_c16', 'redirect', 'works')
    out = {}
    for other in ('r13', 'r14', 'r14_balanced', 'r15_entangled', 'r15_copy', 'r15_annealed', 'r15_nolabels'):
        for seed in SEEDS:
            for entry in entries:
                a, b = runs.full('r15', seed, entry), runs.full(other, seed, entry)
                if a is None or b is None:
                    continue
                where = main_questions_mask(a)
                out.setdefault(other, {}).setdefault(str(seed), {})[entry] = {
                    'answer': paired(a, b, 'correct', where), 'joint': paired(a, b, 'joint', where)}
    return out


def interventions(runs: Runs) -> dict:
    out = {}
    for seed in SEEDS:
        report = runs.report(f'r15-{seed}-interventions')
        if report is None:
            continue
        out[str(seed)] = {label: {e: {k: s[k] for k in KEEP if k in s} for e, s in entries.items()}
                          for label, entries in report['interventions'].items()}
    return out


def save(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1, sort_keys=True, default=float) + '\n')


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', type=Path, required=True)
    ap.add_argument('--evidence', type=Path, default=ROOT / 'evidence/R15')
    args = ap.parse_args()
    gates = json.loads((args.evidence / 'predeclared_gates.json').read_text())['gates']
    runs = Runs(args.cache)
    save(args.evidence / 'results.json', {**results(runs), 'learned_witness_16': witness_16(runs)})
    save(args.evidence / 'paired_comparisons.json', comparisons(runs))
    save(args.evidence / 'interventions.json', interventions(runs))
    out = {'2_preservation': preservation(runs, gates), '3_depth': depth_gate(runs, gates),
           '4_composition': composition(runs, gates), '5_causality': causality(runs, gates)}
    mechanics = []
    for suite in ('q15_control', 'q15_diagnosis'):
        path = args.evidence / 'qualification' / 'R15' / f'{suite}.json'    # the full run on committed code
        if not path.exists():
            path = args.evidence / f'{suite}.json'
        value = json.loads(path.read_text()) if path.exists() else None
        mechanics.append({'check': suite, 'ok': None if value is None else value['checks_failed'] == 0,
                          'receipt': str(path.relative_to(args.evidence))})
    for seed in SEEDS:
        for arm in ('r15',):
            path = args.cache / f'{arm}-{seed}.train.json'
            report = json.loads(path.read_text()) if path.exists() else None
            mechanics.append({'check': f'frozen_unchanged_{arm}_{seed}',
                              'ok': None if report is None else report['frozen']['unchanged']})
    out['1_mechanics'] = {'status': status(mechanics), 'checks': mechanics}
    per_gate = {g: {s: v['status'] for s, v in out[g].items()} for g in
                ('2_preservation', '3_depth', '4_composition', '5_causality')}
    qualified = out['1_mechanics']['status'] == 'PASS' and all(v == 'PASS' for g in per_gate.values()
                                                             for v in g.values())
    out['6_selection'] = {'status': 'PASS' if qualified else 'FAIL', 'per_gate': per_gate,
                          'selected': 'r15 research candidate (no default change)' if qualified
                          else 'R13 compact stays selected'}
    save(args.evidence / 'gates.json', out)
    print(json.dumps({'mechanics': out['1_mechanics']['status'], **per_gate, 'selection': out['6_selection']['status']}))


if __name__ == '__main__':
    main()
