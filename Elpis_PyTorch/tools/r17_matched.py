"""What each R17 arm adds, and which comparisons are budget-matched.

python -B tools/r17_matched.py --r13 DIR --out FILE.json --markdown FILE.md

Builds every arm in the plan (no checkpoint needed): added trainable parameters, multiply-accumulates of the added
matrices (one application each, so an upper bound where only some run: a top-1 expert pair counts both), training
compute, operation caps and private state. Arms of one group read the same inputs; a group is matched when added
parameters agree within 5%.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path

import torch

import r17_experiments as experiments
import r17_ownership as ownership

TOLERANCE = 0.05
GROUPS = {
    'z access (composer input)': ('zproj', 'rproj', 'zshuf'),
    'fixed mixers': ('reader_static', 'reader_mean', 'reader_last', 'reader_fixed'),
    'conditional query against concatenation': ('reader_cond', 'reader_concat'),
    'conditional against static query': ('reader_static', 'reader_cond'),
    'typed keys, static': ('reader_static', 'typed_static'),
    'typed keys, conditional': ('reader_cond', 'typed_cond'),
    'gates': ('reader_cond', 'gate_none', 'gate_constant', 'gate_grouped', 'gate_head'),
    'value anchor': ('reader_cond', 'anchor_reader', 'anchor_reader_nogate'),
    'attention block': ('reader_cond', 'attn_block', 'attn_noff', 'attn_onequery', 'attn_noattn'),
    'specialists, equal parameters': ('expert_pair', 'expert_matched'),
    'specialists, dense narrow': ('expert_pair', 'expert_narrow'),
    'credit and preservation': ('parent', 'replay', 'preserve', 'replay_preserve', 'preserve_features'),
    'optimizer': ('parent', 'normuon', 'normuon_cwd'),
}


def training_compute(regime: dict | None) -> str:
    regime = regime or {}
    notes = []
    if regime.get('preserve'):
        notes.append('extra forward passes (stored targets after each stage, one replay every fourth update)')
    if regime.get('optimizer'):
        notes.append('SVD polar factor per matrix and step')
    if regime.get('replay'):
        notes.append('same updates and rows, family mix differs')
    return '; '.join(notes) or 'same updates, rows and data order as the parent'


def measure(arm: str, r13: Path) -> dict:
    spec = experiments.spec_of(arm)
    tower, _ = experiments.build(1, experiments.r17_config(spec), r13)
    nat = tower.relational.native
    params = dict(nat.named_parameters())
    rows = ownership.inventory(nat, getattr(nat, 'r17', None), {n: p.detach() for n, p in params.items()})
    added = [r for r in rows if r['r17_addition']]
    macs: dict = {}
    for r in added:
        macs[r['owner']] = macs.get(r['owner'], 0) + r['macs_per_activation']
    cfg = dataclasses.asdict(nat.config)
    return {'native_parameters': sum(p.numel() for p in params.values()),
            'added_macs_by_owner': macs, 'added_macs': sum(macs.values()),
            'training_compute': training_compute(spec.get('regime')),
            'max_reads': cfg['max_reads'], 'max_events': cfg['max_events']}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--r13', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--markdown', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    arms = ['parent'] + sorted(a for a in experiments.plan()['arms'] if a != 'parent')
    measured = {a: measure(a, args.r13) for a in arms}
    base = measured['parent']['native_parameters']
    for row in measured.values():
        row['added_parameters'] = row['native_parameters'] - base
    caps = sorted({(r['max_reads'], r['max_events']) for r in measured.values()})
    groups = {}
    for name, members in GROUPS.items():
        counts = [measured[a]['added_parameters'] for a in members]
        spread = (max(counts) - min(counts)) / max(max(counts), 1)
        groups[name] = {'arms': list(members), 'added_parameters': counts, 'added_macs': [measured[a]['added_macs']
                                                                                      for a in members],
                        'relative_spread': round(spread, 4), 'parameter_matched': spread <= TOLERANCE}
    report = {'parent_native_parameters': base, 'tolerance': TOLERANCE, 'operation_caps_reads_events': caps,
              'persistent_private_state_added_bytes': 0,
              'transaction_scratch_bytes': {'reader arms': 2048, 'other arms': 0},
              'groups': groups, 'arms': measured}
    args.out.write_text(json.dumps(report, indent=1) + '\n')
    lines = ['# R17 matched budgets', '',
             f'Parent: {base:,} native trainable parameters. Every arm has the same operation caps '
             f'({caps[0][0]} reads, {caps[0][1]} events) and adds no persistent private state; reader arms use '
             '2,048 B of scratch per engaged row. A group is parameter-matched when added parameters agree within 5%. '
             'MACs count every added matrix once: the specialist pair runs one expert per event, so its active cost is '
             'about half its listed sum, which is what `expert_narrow` matches.',
             '', '| group | arm | added parameters | added MACs | training compute |', '|---|---|---|---|---|']
    for name, group in groups.items():
        label = name + ('' if group['parameter_matched'] else ' (unmatched)')
        for arm in group['arms']:
            row = measured[arm]
            lines.append(f'| {label} | {arm} | {row["added_parameters"]:,} | {row["added_macs"]:,} | '
                         f'{row["training_compute"]} |')
    args.markdown.write_text('\n'.join(lines) + '\n')
    print('matched', sum(g['parameter_matched'] for g in groups.values()), 'of', len(groups), 'groups', flush=True)


if __name__ == '__main__':
    main()
