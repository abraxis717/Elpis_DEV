"""R21 confirmation on new seeds: R20's capability definitions and predeclared gates, against R19 trained on the same
seeds (no R18 references exist for new seeds), plus sealed results and causal interventions.

    python -B tools/r21_report.py --seeds 1009,2027,3001 --records DIR --r19 DIR --assays DIR --interventions DIR \\
        --tag act_compute_s8 --counted-tag act_compute_s8c16 --out FILE

The record layouts are those of tools/r20_assays.py (suites, assays, counted, interventions) and
tools/r19_experiments.py evaluate (the R19 base records)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))

import r19_report as rep19                                                     # noqa: E402
import r20_report as rep20                                                     # noqa: E402


def causal(path: Path) -> dict | None:
    """Mean joint drop per intervention over the entries of the complete run."""
    data = rep20.read(path)
    if data is None:
        return None
    table = data['interventions']
    complete = table['complete']
    out = {}
    for name, entries in table.items():
        if name == 'complete':
            continue
        drops = {e: round(complete[e]['joint'] - v['joint'], 4) for e, v in entries.items()}
        out[name] = {'mean_joint_drop': rep19.mean(drops.values()),
                     'largest': dict(sorted(drops.items(), key=lambda kv: -kv[1])[:3])}
    return out


def seed_block(a, seed: int) -> dict:
    ours = rep19.Records(a.records, a.tag, seed)
    theirs = rep19.Records(a.r19, 'base', seed)
    keys = rep20.read(a.records / f'{a.tag}-{seed}-test-full.json')['keys']
    assay = rep20.read(a.assays / f'{a.tag}-{seed}-test.json')
    counted = rep20.read(a.assays / f'{a.counted_tag}-{seed}-test.json')
    reference = rep20.capability_values(theirs)
    block = {'capabilities': rep20.capability_values(ours), 'r19_capabilities': reference,
             'gates': rep20.gates(ours, keys, assay, counted, reference),
             'mean_joint': rep19.mean(e['joint'] for e in ours.report['entries'].values()),
             'r19_mean_joint': rep19.mean(e['joint'] for e in theirs.report['entries'].values()),
             'paired_vs_r19': rep19.paired(ours, theirs), 'protected_vs_r19': rep19.protected(ours, theirs),
             'multibyte': assay.get('multibyte'), 'recovery': assay.get('recovery'),
             'counted': None if counted is None else counted.get('counted')}
    r19_keys = rep20.read(a.r19 / f'r19-{seed}-test-full.json')
    if r19_keys:
        first, second, counts = rep20.keys_pooled(r19_keys['keys'])
        block['r19_key_accuracy'] = {'first': first, 'second_given_first': second, 'counts': counts}
    sealed = rep20.read(a.records / f'{a.tag}-{seed}-sealed-sealed.json')
    r19_sealed = rep20.read(a.r19 / f'base-{seed}-sealed-sealed.json')
    if sealed:
        block['sealed'] = {'mean_joint': rep19.mean(e['joint'] for e in sealed['entries'].values())}
        if r19_sealed:
            block['sealed']['r19_mean_joint'] = rep19.mean(
                v['joint'] for e, v in r19_sealed['entries'].items() if e in sealed['entries'])
    block['sealed_assays'] = rep20.read(a.assays / f'{a.tag}-{seed}-sealed.json')
    if a.interventions is not None:
        block['causal'] = causal(a.interventions / f'{a.tag}-{seed}.json')
    return block


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--seeds', required=True)
    p.add_argument('--records', type=Path, required=True)
    p.add_argument('--r19', type=Path, required=True)
    p.add_argument('--assays', type=Path, required=True)
    p.add_argument('--interventions', type=Path)
    p.add_argument('--tag', default='act_compute_s8')
    p.add_argument('--counted-tag', default='act_compute_s8c16')
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args(argv)
    result = {'tag': a.tag, 'seeds': {s: seed_block(a, int(s)) for s in a.seeds.split(',')}}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=1, sort_keys=True) + '\n')
    for seed, block in result['seeds'].items():
        failed = [g['gate'] for g in block['gates'] if not g['pass']]
        print(seed, 'mean joint', block['mean_joint'], 'R19', block['r19_mean_joint'], 'failing', len(failed), failed)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
