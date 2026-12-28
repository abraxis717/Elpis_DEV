"""R20 experiments. R19 checkpoints load through the R19 tool; R20 commands are added beside them.

    python -B tools/r20_experiments.py coverage --seed 7 --cache DIR --r13 R13 --population screen --out FILE
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))

import r19_experiments as r19                                                 # noqa: E402
from elpis_unified.dispatch import diagnostics                                # noqa: E402


def population(name: str, seed: int, rows: int) -> list:
    """``[(entry, k, episode)]``: 'screen' is the development screen that first-divergence localization reads;
    'intervention' is R19's own intervention entries (test split)."""
    import r16_experiments as r16
    if name == 'screen':
        suite, split = r19.suite_of('screen')
        names = list(suite)
    else:
        suite, split = r19.suite_of('full')
        names = list(r19.INTERVENTION_ENTRIES)
    out = []
    for entry in names:
        if name == 'screen' and entry in r19.UNLABELLED:   # no labelled recall in these: no program to supply
            continue
        for k, ep in enumerate(suite[entry](seed, split)):
            out.append((entry, k, r16._first(ep, rows)))
    return out


def cmd_coverage(a) -> int:
    torch.set_num_threads(1)
    tower = r19.load(a.cache, a.arm, a.seed, a.r13)
    episodes = population(a.population, a.seed, a.rows)
    levels = tuple(a.levels.split(',')) if a.levels else tuple(diagnostics.LEVELS)
    started = time.time()
    result = diagnostics.ledger(tower, episodes, levels)
    result.update({'arm': a.arm, 'seed': a.seed, 'population': a.population, 'rows': a.rows,
                   'episodes': len(episodes), 'seconds': round(time.time() - started, 1)})
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result))
    print(a.population, a.seed, 'failed', result['failed_autonomous'], '/', result['eligible_episodes'])
    for name, row in result['levels'].items():
        print(f"  {name:32s} recovered {row['recovered']:5d} damaged {row['damaged']:4d} "
              f"replaced {row['relevant_incorrect_replaced']:5d} {row['classification']}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('coverage')
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--arm', default='base')
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--r13', type=Path, required=True)
    p.add_argument('--population', default='screen', choices=('screen', 'intervention'))
    p.add_argument('--rows', type=int, default=64)
    p.add_argument('--levels', default='')
    p.add_argument('--out', type=Path, required=True)
    p.set_defaults(run=cmd_coverage)
    a = parser.parse_args()
    return a.run(a)


if __name__ == '__main__':
    raise SystemExit(main())
