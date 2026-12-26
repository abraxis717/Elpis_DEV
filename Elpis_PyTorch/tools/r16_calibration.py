"""Calibration selection on seed 1 development graphs, exactly as PROTOCOL.md states it.

python -B tools/r16_calibration.py --cache DIR --out evidence/R16/CALIBRATION.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / 'src')]

from elpis_unified.native.interfaces import NativeConfig, NativeInterfaces     # noqa: E402

FLOORS = {'r13_lookup': 0.85, 'r13_chain': 0.85, 'tchain_d4': 0.85, 'r14_register_lookup': 0.85, 'live': 0.85,
          'equal': 0.80, 'sum': 0.80, 'tchain_missing': 0.95, 'movedq': 0.80}
CONFIGS = ('native', 'anchored', 'recursive', 'gated', 'interpretation', 'compact', 'expanded', 'large', 'slots2',
           'slots8', 'modulo', 'c_all', 'c_compute', 'c_memory', 'c_sampling',
           'c_all2')                                                  # c_*: PROTOCOL_AMENDMENTs 1 and 2
REGIMES = ('joint', 'joint_forced', 'joint_self', 'joint_answer', 'joint_cf', 'xl')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    runs = {}
    for arm in CONFIGS + REGIMES:
        report = args.cache / f'{arm}-1-dev-calibration.json'
        train = args.cache / f'{arm}-1.train.json'
        if not report.exists() or not train.exists():
            runs[arm] = {'status': 'not run'}
            continue
        entries = json.loads(report.read_text())['entries']
        train = json.loads(train.read_text())
        scores = {name: e['correct'] for name, e in entries.items()}
        passed = sorted(name for name, floor in FLOORS.items() if scores.get(name, 0.0) >= floor)
        worst = min(scores, key=scores.get)
        runs[arm] = {'floors_passed': passed, 'floor_values': {k: scores.get(k) for k in FLOORS},
                     'worst': scores[worst], 'worst_entry': worst,
                     'macro': round(sum(scores.values()) / len(scores), 4),
                     'reads_mean': round(sum(e['reads_mean'] for e in entries.values()) / len(entries), 3),
                     'scores': scores, 'scale': train.get('scale'), 'seconds': train.get('seconds'),
                     'parameters': NativeInterfaces(NativeConfig(**train['config'])).parameter_count(),
                     'checkpoint_sha256': train.get('checkpoint_sha256'),
                     'frozen_unchanged': train.get('frozen', {}).get('unchanged'),
                     'battery': train.get('battery')}
    eligible = [a for a in CONFIGS if 'macro' in runs.get(a, {})]
    rank = lambda a: (len(runs[a]['floors_passed']), runs[a]['worst'], runs[a]['macro'])       # noqa: E731
    best = max(eligible, key=rank)
    ties = [a for a in eligible if len(runs[a]['floors_passed']) == len(runs[best]['floors_passed'])
            and abs(runs[a]['macro'] - runs[best]['macro']) <= 0.01]
    selected = min(ties, key=lambda a: (runs[a]['parameters'], runs[a]['reads_mean'])) if ties else best
    out = {'seed': 1, 'split': 'dev', 'floors': FLOORS, 'order': sorted(eligible, key=rank, reverse=True),
           'best_by_rank': best, 'ties_with_best': ties, 'selected': selected, 'runs': runs}
    args.out.write_text(json.dumps(out, indent=1, sort_keys=True) + '\n')
    for a in out['order']:
        print(f"{a:16s} floors={len(runs[a]['floors_passed'])} worst={runs[a]['worst']:.3f} {runs[a]['worst_entry']:18s}"
              f" macro={runs[a]['macro']:.3f} params={runs[a]['parameters']}")
    print('selected', selected)


if __name__ == '__main__':
    main()
