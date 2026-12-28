"""Assemble the R20 confirmation results: R19-definition capabilities and every predeclared gate (PROTOCOL.md) per
seed, paired comparisons with R19 and the R18 references, assays, counted regimes and interventions.

    python -B tools/r20_report.py --records DIR --r19 DIR --assays DIR --r18 DIR --out evidence/R20

``--records`` holds ``TAG-SEED-test-full.json/.npz`` (and sealed) from ``r20_assays.py --suite``; ``--r19`` the
reproduced R19 records plus ``r19-SEED-test-full`` key records; ``--assays`` ``TAG-SEED-SPLIT.json``.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))

import r19_report as rep19                                                    # noqa: E402

SEEDS = (40001, 7, 123)
MULTI_ENTRIES = ('equal', 'larger', 'sum', 'three', 'shared', 'join', 'accum_d2', 'accum_d3', 'accum_d4')
MULTI_ASSAYS = ('diff', 'order', 'pickby', 'cond', 'recx')
THRESHOLDS = {'LOOKUP': 0.95, 'TWO_HOP': 0.95, 'TERMINAL_DEPTH_4': 0.99, 'TERMINAL_DEPTH_8': 0.99,
              'TERMINAL_DEPTH_16': 0.99, 'REGISTER_RETENTION': 0.98, 'DELAYED_RECALL': 0.98, 'TEMPORAL_CREDIT': 0.98,
              'REVISION': 0.98, 'OPERAND_SELECTION': 0.95, 'FIRST_KEY_ACCURACY': 0.95,
              'SECOND_KEY_GIVEN_CORRECT_FIRST': 0.95, 'HELDOUT_REGISTER_CHAIN': 0.85, 'UNSEEN_IDENTITIES': 0.85,
              'RELATIONAL_COMPOSITION': 0.85, 'MISSING_SUPPORT_UNRESOLVED': 0.95, 'IRRELEVANT_EDIT_INVARIANCE': 0.98,
              'MULTI_OPERAND_COMPUTATION': 0.90, 'COUNTED_DEPTH_8_TRAINED': 0.90, 'COUNTED_DEPTH_16_TRAINED': 0.85}
CAP_NAMES = {'TERMINAL_DEPTH_4': 'DEPTH_4', 'TERMINAL_DEPTH_8': 'DEPTH_8', 'TERMINAL_DEPTH_16': 'DEPTH_16',
             'HELDOUT_REGISTER_CHAIN': 'REGISTER_CHAIN', 'MISSING_EVIDENCE': 'MISSING_EVIDENCE'}


def read(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def value_of(cap: dict) -> float | None:
    return cap.get('joint_mean', cap.get('mean_over_entries'))


def capability_values(records: rep19.Records) -> dict:
    caps = rep19.capabilities(records)
    out = {k: value_of(v) for k, v in caps.items() if k != 'TERMINATION'}
    out['TERMINATION'] = caps['TERMINATION']
    out['REVISION_detail'] = {k: caps['REVISION'][k] for k in ('revised_when_needed', 'revised_when_not_needed')}
    return out


def keys_pooled(keys: dict) -> tuple:
    first, ft, second, st = (sum(v[k] for v in keys.values()) for k in ('first', 'first_total', 'second',
                                                                       'second_total'))
    return round(first / max(1, ft), 4), round(second / max(1, st), 4), {'first': [first, ft], 'second': [second, st]}


def invariance(assay: dict, keys: dict) -> tuple:
    """Filler-only pairs (assay) and R16's irrelevant resident edits: same answer and outcome."""
    same = total = 0
    parts = {}
    for name, row in assay['invariance'].items():
        same += round(row['filler_invariant'] * row['scored'])
        total += row['scored']
        parts[f'filler_{name}'] = row['filler_invariant']
    for a, b in (('tchain_base_irrelevant', 'tchain_irrelevant'), ('works', 'works_irrelevant')):
        if a in keys and b in keys:
            pairs = list(zip(keys[a]['answers'], keys[b]['answers'], keys[a]['outcomes'], keys[b]['outcomes']))
            hit = sum(x == y and u == v for x, y, u, v in pairs)
            same, total = same + hit, total + len(pairs)
            parts[f'edit_{b}'] = round(hit / max(1, len(pairs)), 4)
    return round(same / max(1, total), 4), parts


def gates(records: rep19.Records, keys: dict, assay: dict, counted: dict | None, reference: dict) -> list:
    caps = capability_values(records)
    entries = records.report['entries']
    first, second, counts = keys_pooled(keys)
    values = {name: caps.get(CAP_NAMES.get(name, name)) for name in THRESHOLDS}
    values['FIRST_KEY_ACCURACY'], values['SECOND_KEY_GIVEN_CORRECT_FIRST'] = first, second
    values['OPERAND_SELECTION'] = caps['OPERAND_SELECTION']
    missing = [entries[e]['correct'] for e in rep19.CAPABILITIES['MISSING_EVIDENCE'] if e in entries]
    values['MISSING_SUPPORT_UNRESOLVED'] = round(float(np.mean(missing)), 4) if missing else None
    values['IRRELEVANT_EDIT_INVARIANCE'], parts = invariance(assay, keys)
    multi = {e: entries[e]['joint'] for e in MULTI_ENTRIES if e in entries}
    multi.update({e: assay['families'][e]['joint'] for e in MULTI_ASSAYS if e in assay['families']})
    values['MULTI_OPERAND_COMPUTATION'] = round(float(np.mean(list(multi.values()))), 4)
    for d in (8, 16):
        values[f'COUNTED_DEPTH_{d}_TRAINED'] = None if counted is None else counted['counted'][f'c{d}']['exact']
    direct, was = caps['DIRECT'], reference['DIRECT']
    out = [{'gate': 'DIRECT', 'value': direct, 'reference': was, 'pass': abs(direct - was) <= 0.01}]
    detail = {'IRRELEVANT_EDIT_INVARIANCE': parts, 'MULTI_OPERAND_COMPUTATION': multi, 'FIRST_KEY_ACCURACY': counts}
    for name, threshold in THRESHOLDS.items():
        v = values[name]
        row = {'gate': name, 'value': v, 'threshold': threshold, 'pass': v is not None and v >= threshold}
        if name in detail:
            row['parts'] = detail[name]
        out.append(row)
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument('--records', type=Path, required=True)
    p.add_argument('--r19', type=Path, required=True)
    p.add_argument('--assays', type=Path, required=True)
    p.add_argument('--r18', type=Path, required=True)
    p.add_argument('--tag', default='r20')
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args(argv)
    result = {'tag': a.tag, 'seeds': {}}
    for seed in SEEDS:
        ours = rep19.Records(a.records, a.tag, seed)
        theirs = rep19.Records(a.r19, 'base', seed)
        keys = read(a.records / f'{a.tag}-{seed}-test-full.json')['keys']
        r19_keys = read(a.r19 / f'r19-{seed}-test-full.json')
        assay = read(a.assays / f'{a.tag}-{seed}-test.json')
        r19_assay = read(a.assays / f'r19-{seed}-test.json')
        counted = read(a.assays / f'{a.tag}c16-{seed}-test.json')
        reference = capability_values(theirs)
        parent = rep19.Records(a.r18, 'parent', seed)
        block = {'capabilities': capability_values(ours), 'r19_capabilities': reference,
                 'gates': gates(ours, keys, assay, counted, reference),
                 'mean_joint': rep19.mean(e['joint'] for e in ours.report['entries'].values()),
                 'r19_mean_joint': rep19.mean(e['joint'] for e in theirs.report['entries'].values()),
                 'paired_vs_r19': rep19.paired(ours, theirs),
                 'protected_vs_r19': rep19.protected(ours, theirs)}
        for name in ('parent', 'factored', 'combined', 'si_gru'):
            other = rep19.Records(a.r18, name, seed)
            if other.report:
                block.setdefault('paired_vs_references', {})[name] = rep19.paired(ours, other)
                block.setdefault('reference_mean_joint', {})[name] = rep19.mean(
                    e['joint'] for e in other.report['entries'].values())
        if parent.report:
            block['protected_vs_parent'] = rep19.protected(ours, parent)
        if r19_keys:
            f, s, c = keys_pooled(r19_keys['keys'])
            block['r19_key_accuracy'] = {'first': f, 'second_given_first': s, 'counts': c}
        block['entries'] = {e: {k: v[k] for k in ('correct', 'joint', 'operand_selection')}
                            for e, v in ours.report['entries'].items()}
        block['assays'] = {'r20': assay, 'r19': r19_assay, 'counted_trained': None if counted is None else counted['counted']}
        sealed = read(a.records / f'{a.tag}-{seed}-sealed-sealed.json')
        r19_sealed = read(a.r19 / f'base-{seed}-sealed-sealed.json')
        if sealed:
            block['sealed'] = {'mean_joint': rep19.mean(e['joint'] for e in sealed['entries'].values()),
                               'entries': {e: v['joint'] for e, v in sealed['entries'].items()}}
            if r19_sealed:
                block['sealed']['r19_mean_joint'] = rep19.mean(
                    v['joint'] for e, v in r19_sealed['entries'].items() if e in sealed['entries'])
        sealed_assay = read(a.assays / f'{a.tag}-{seed}-sealed.json')
        if sealed_assay:
            block['sealed_assays'] = sealed_assay
        result['seeds'][str(seed)] = block
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / 'CONFIRMATION.json').write_text(json.dumps(result, indent=1, sort_keys=True))
    for seed, block in result['seeds'].items():
        failed = [g['gate'] for g in block['gates'] if not g['pass']]
        print(seed, 'mean joint', block['mean_joint'], 'R19', block['r19_mean_joint'], 'failing', len(failed), failed)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
