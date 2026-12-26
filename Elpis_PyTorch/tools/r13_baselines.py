#!/usr/bin/env python3
"""Unablated reference accuracy on the episodes the ablations were measured on (evaluation only).

The studies measured each ablation on the first two held-out batches but stored the unablated accuracy over
four, so a drop computed from the two mixes samples. This reloads every saved weight, recomputes the full
held-out result and one stored ablation (both must reproduce exactly), and records the unablated result on
the same two batches. Nothing is trained; weights stay local.

    python -B tools/r13_baselines.py --cache DIR [--studies credit,composition] \\
        --out evidence/R13/runs/intervention_baselines.json
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))

import r13_experiments as exp  # noqa: E402

r12 = exp.r12
RUNS = ROOT / 'evidence' / 'R13' / 'runs'
SCHEMA = 'elpis-r13-intervention-baselines/1'
KEPT = ('families', 'options', 'ablate_always', 'routes_mode')     # what the ablation episodes depend on


def study_runs(names) -> list:
    out = []
    for path in sorted(RUNS.glob('*.json')):
        data = json.loads(path.read_text())
        if str(data.get('schema', '')).startswith('elpis-relational-study') and (not names or path.stem in names):
            out += [(path.stem, run) for run in data['runs']]
    return out


def baseline(run: dict, cache: Path) -> dict:
    cfg = copy.deepcopy(run['config'])
    first = next(iter(run['interventions']))
    cfg['load'] = cfg.pop('save')
    cfg['eval'] = {k: v for k, v in cfg.get('eval', {}).items() if k in KEPT} | {'interventions': [first]}
    result = exp.run(cfg, cache)
    reproduced = (result['held_out_pooled'] == run['held_out_pooled']
                  and result['interventions'][first] == run['interventions'][first])
    return {'weights_sha256': hashlib.sha256((cache / cfg['load']).read_bytes()).hexdigest(),
            'checked_intervention': first, 'reproduced': reproduced,
            'frozen_unchanged': result['frozen']['unchanged'], 'baseline': result['interventions_baseline']}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--cache', required=True)
    parser.add_argument('--studies', default='', help='comma-separated run files (default: all)')
    parser.add_argument('--out', default=str(RUNS / 'intervention_baselines.json'))
    args = parser.parse_args(argv)
    sys.path[:0] = [str(ROOT / p) for p in r12.PATHS] + [str(ROOT / 'qualification')]
    import elpis_unified
    if not Path(elpis_unified.__file__).resolve().is_relative_to(ROOT):
        raise SystemExit(f'elpis_unified imported from {elpis_unified.__file__}, not from this worktree')
    from harness import environment, git_head

    cache, path = Path(args.cache), Path(args.out)
    head, started = git_head(), time.perf_counter()
    previous = json.loads(path.read_text()) if path.is_file() else {}
    entries = previous.get('runs', {})
    for study, run in study_runs([n for n in args.studies.split(',') if n]):
        cfg = run['config']
        key = f"{study}:{cfg['name']}"
        if 'error' in run or not run.get('interventions') or not cfg.get('save') or not (cache / cfg['save']).is_file():
            continue
        digest = hashlib.sha256((cache / cfg['save']).read_bytes()).hexdigest()
        kept = entries.get(key)
        if kept and kept['weights_sha256'] == digest and r12.same_sources(kept['commit']):
            continue
        entry = baseline(run, cache) | {'commit': head['commit']}
        entries[key] = entry
        print(json.dumps({'run': key, 'reproduced': entry['reproduced']}), flush=True)
        report = {'schema': SCHEMA, 'post_hoc': True, 'environment': environment(), 'git': head, 'runs': entries,
                  'seconds': round(time.perf_counter() - started, 1)}
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=1) + '\n')
    failed = [k for k, v in entries.items() if not (v['reproduced'] and v['frozen_unchanged'])]
    print(f'{len(entries)} runs, {len(failed)} not reproduced -> {path}')
    return 1 if failed or not entries else 0


if __name__ == '__main__':
    sys.exit(main())
