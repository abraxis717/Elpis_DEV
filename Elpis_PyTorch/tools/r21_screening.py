"""R21 development screens as one record: each arm's development-split screen and assays against the R20 candidate.

    python -B tools/r21_screening.py --records DIR --out FILE ARM:SEED [ARM:SEED ...]

``DIR`` holds ``<arm>-<seed>-screen.json`` / ``-dev.json`` (tools/r20_assays.py ``--suite screen`` and ``--split dev``)
for the arm and for ``r20`` (the frozen candidate)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def mean(values):
    values = list(values)
    return round(sum(values) / len(values), 4) if values else None


def summary(records: Path, arm: str, seed: int) -> dict:
    screen = json.loads((records / f'{arm}-{seed}-screen.json').read_text())
    dev = json.loads((records / f'{arm}-{seed}-dev.json').read_text())
    keys = {}
    for k in ('first', 'second'):
        hit = sum(v[k] for v in screen['keys'].values())
        keys[k] = round(hit / max(1, sum(v[f'{k}_total'] for v in screen['keys'].values())), 4)
    return {'screen_mean_joint': mean(v['joint'] for v in screen['entries'].values()),
            'entries': {e: round(v['joint'], 4) for e, v in screen['entries'].items()}, 'key_accuracy': keys,
            'new_families': {k: round(v['joint'], 4) for k, v in dev['families'].items()},
            'multibyte': {k: v['correct'] for k, v in dev['multibyte']['by_kind'].items()},
            'filler_invariance': {k: round(v['filler_invariant'], 4) for k, v in dev['invariance'].items()}}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--records', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('arms', nargs='+', help='ARM:SEED')
    a = p.parse_args(argv)
    report = {'split': 'dev', 'rule': 'adopt only if the targeted capability improves and no screen entry falls by '
                                     'more than 0.05 on any screened seed', 'screens': []}
    for spec in a.arms:
        arm, seed = spec.rsplit(':', 1)
        ours, base = summary(a.records, arm, int(seed)), summary(a.records, 'r20', int(seed))
        fallen = {e: [base['entries'][e], v] for e, v in ours['entries'].items() if base['entries'][e] - v > 0.05}
        report['screens'].append({'arm': arm, 'seed': int(seed), 'candidate': ours, 'r20': base,
                                  'entries_fallen_more_than_0.05': fallen})
        print(arm, seed, base['screen_mean_joint'], '->', ours['screen_mean_joint'], 'fallen', fallen)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=1) + '\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
