"""Paired per-entry comparison of two arms on one split, and the amendment-5 preservation criterion.

python -B tools/r16_compare.py --cache DIR --arm ARM --base BASE --split sealed --out FILE [--criterion]

Both arms must have been evaluated on the same split: a seed and split fix the records, so rows pair up.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / 'src')]

import r16_gates as gates                                                       # noqa: E402

TARGETS = ('works', 'lives', 'owned', 'owner', 'register_chase', 'r14_register_chain')   # PROTOCOL_AMENDMENT_5
RISE, FALL = 0.10, 0.10


def mean(values) -> float:
    return sum(values) / len(values)


def compare(cache: Path, arm: str, base: str, split: str, seeds) -> dict:
    runs = gates.Runs(cache, cache)
    reports = {s: runs.report(f'{arm}-{s}-{split}-full') for s in seeds}
    missing = [f'{a}-{s}' for a in (arm, base) for s in seeds if runs.report(f'{a}-{s}-{split}-full') is None]
    if missing:
        raise SystemExit(f'not evaluated on {split}: {missing}')
    entries = {}
    for name in reports[seeds[0]]['entries']:
        per_seed = {}
        for seed in seeds:
            a = runs.records(f'{arm}-{seed}-{split}-full', name)
            b = runs.records(f'{base}-{seed}-{split}-full', name)
            per_seed[str(seed)] = {'arm': gates.mean(a), 'base': gates.mean(b), **gates.paired(a, b)}
        entries[name] = {**{k: round(mean([v[k] for v in per_seed.values()]), 4)
                            for k in ('arm', 'base', 'difference')}, 'per_seed': per_seed}
    return {'arm': arm, 'base': base, 'split': split, 'seeds': list(seeds), 'entries': entries}


def criterion(result: dict) -> dict:
    entries = result['entries']
    rise = mean([entries[e]['difference'] for e in TARGETS])
    falls = {e: v['difference'] for e, v in entries.items() if v['difference'] < -FALL}
    return {'targets': list(TARGETS), 'mean_target_difference': round(rise, 4), 'rise_required': RISE,
            'largest_fall_allowed': FALL, 'entries_falling_more': falls,
            'supported': bool(rise >= RISE and not falls)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--arm', required=True)
    parser.add_argument('--base', required=True)
    parser.add_argument('--split', default='sealed')
    parser.add_argument('--seeds', default='40001,7,123')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--criterion', action='store_true', help='apply the amendment-5 success criterion')
    args = parser.parse_args()
    result = compare(args.cache, args.arm, args.base, args.split, tuple(int(s) for s in args.seeds.split(',')))
    if args.criterion:
        result['criterion'] = criterion(result)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1, sort_keys=True) + '\n')
    changed = sorted(((e, v['difference']) for e, v in result['entries'].items() if abs(v['difference']) >= 0.05),
                     key=lambda x: x[1])
    print(json.dumps({'entries': len(result['entries']), 'changed_by_5_points': changed,
                      **({'criterion': result['criterion']} if args.criterion else {})}))


if __name__ == '__main__':
    main()
