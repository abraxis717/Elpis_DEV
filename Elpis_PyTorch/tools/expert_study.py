#!/usr/bin/env python3
"""R11F: expert execution and accounting overhead per byte and in a swarm, against the R10 commit.

    python -B tools/expert_study.py          # -> evidence/R11/expert_runtime.json

The expert overhead of a variant is its median direct byte minus the same tree's
core byte; accounting is the overhead with accounting minus the overhead with
``instrument`` off. R11 defers accounting; its synchronization cost per byte is
measured separately (``flush``).
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from scheduler_study import PATHS, R10_COMMIT, specs  # noqa: E402


def build(config: str, threads: int):
    import torch

    from elpis_unified import ExpertConfig, TowerConfig, UnifiedTower
    from elpis_unified.config import EXPERT_SITES
    from elpis_unified.swarm.runtime import SwarmRuntime
    torch.set_num_threads(threads)
    configs = {'core': TowerConfig(), 'experts': TowerConfig(experts=ExpertConfig(sites=EXPERT_SITES))}
    tower = UnifiedTower(configs[config]).eval().requires_grad_(False)
    if tower.experts is not None:
        with torch.no_grad():
            tower.experts.bank.down.normal_(0.0, 0.02, generator=torch.Generator().manual_seed(7))
    tower.authority.capture()
    return tower, SwarmRuntime(tower)


def worker_byte(cfg: dict) -> dict:
    """Median direct byte of one drone (a temporal publication every 4th byte exercises the geometry site)."""
    import torch

    from elpis_unified.temporal import TemporalChannel
    tower, rt = build(cfg['config'], cfg.get('threads', 1))
    experts = tower.experts
    if experts is not None:
        experts.instrument = cfg.get('instrument', True)
        if hasattr(experts, 'deferred'):
            experts.deferred = cfg.get('deferred', True)
    channel = TemporalChannel(torch.randn(512, generator=torch.Generator().manual_seed(1)))
    ids = rt.create_many([dict(specs(1)[0], temporal=channel)])
    values = iter(torch.randn(20000, generator=torch.Generator().manual_seed(2)).tolist())
    calls = {}
    samples, flushes = [], []
    for i in range(cfg.get('bytes', 1200) + 100):
        if i % 4 == 0:
            channel.observe(next(values))
        start = time.perf_counter()
        rt.run([rt.act(ids[0])])
        if i >= 100:
            samples.append(time.perf_counter() - start)
        if i % 100 == 99 and experts is not None and hasattr(experts, 'pending'):
            pending = len(experts.pending)
            start = time.perf_counter()
            experts.flush()
            flushes.append((time.perf_counter() - start, pending))
    out = {'p50_us': round(statistics.median(samples) * 1e6, 1),
           'mean_us': round(statistics.fmean(samples) * 1e6, 1)}
    if experts is not None and experts.instrument:
        usage = experts.usage()
        out['calls_per_byte'] = round(sum(u['calls'] for u in usage.values()) / (len(samples) + 100), 2)
        calls = {site: u['calls'] for site, u in usage.items()}
        out['calls_by_site'] = calls
    if flushes:
        records = sum(n for _, n in flushes)
        out['flush_us_per_record'] = round(sum(t for t, _ in flushes) / max(records, 1) * 1e6, 2)
        out['records_per_byte'] = round(records / (len(samples) + 100), 2)
    return out


def worker_swarm(cfg: dict) -> dict:
    tower, rt = build(cfg['config'], 4)
    ids = rt.create_many(specs(cfg['n']))
    for _ in range(3):
        rt.run([rt.act(d) for d in ids])
    start = time.perf_counter()
    rounds = 0
    while time.perf_counter() - start < 4.0:
        rt.run([rt.act(d) for d in ids])
        rounds += 1
    wall = time.perf_counter() - start
    out = {'bytes_per_second': round(rounds * len(ids) / wall, 1)}
    if tower.experts is not None and hasattr(tower.experts, 'flush'):
        begin = time.perf_counter()
        tower.experts.flush()
        out['final_flush_ms'] = round((time.perf_counter() - begin) * 1e3, 2)
    return out


WORKERS = {'byte': worker_byte, 'swarm': worker_swarm}


def run(section: str, cfg: dict, tree: Path) -> dict:
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(str(tree / p) for p in PATHS), PYTHONDONTWRITEBYTECODE='1')
    proc = subprocess.run([sys.executable, '-B', __file__, '--worker', json.dumps({'section': section, **cfg})],
                          capture_output=True, text=True, cwd=str(ROOT), env=env, timeout=1800)
    if proc.returncode:
        return {'config': cfg, 'error': (proc.stdout + proc.stderr)[-3000:]}
    return {'config': cfg, **json.loads(proc.stdout.strip().splitlines()[-1])}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--worker', default=None)
    parser.add_argument('--start', default=None)
    parser.add_argument('--repeats', type=int, default=5)
    parser.add_argument('--out', default=str(ROOT / 'evidence' / 'R11' / 'expert_runtime.json'))
    args = parser.parse_args(argv)
    if args.worker is not None:
        cfg = json.loads(args.worker)
        print(json.dumps(WORKERS[cfg.pop('section')](cfg)))
        return 0
    sys.path[:0] = [str(ROOT / 'qualification')]
    from harness import environment, git_head
    repository = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', '--show-toplevel'], capture_output=True,
                                text=True, check=True).stdout.strip()
    report = {'schema': 'elpis-expert-runtime/1', 'environment': environment(), 'git': git_head(),
              'r10_commit': R10_COMMIT}
    variants = {'core': {'config': 'core'}, 'experts': {'config': 'experts'},
                'experts_unaccounted': {'config': 'experts', 'instrument': False},
                'experts_immediate': {'config': 'experts', 'deferred': False}}
    with tempfile.TemporaryDirectory() as tmp:
        start = Path(args.start) if args.start else Path(tmp) / 'r10' / ROOT.name
        if not args.start:
            subprocess.run(['git', '-C', repository, 'worktree', 'add', '--detach', str(Path(tmp) / 'r10'),
                            R10_COMMIT], check=True, capture_output=True)
        try:
            runs: dict = {}
            names = [('r10', v) for v in variants if v != 'experts_immediate'] + [('r11', v) for v in variants]
            for k in range(args.repeats):
                for tree, name in names[k:] + names[:k]:
                    result = run('byte', variants[name], start if tree == 'r10' else ROOT)
                    runs.setdefault(f'{tree}/{name}', []).append(result)
                print(json.dumps({'repeat': k + 1}), flush=True)
            table = {}
            for key, rows in runs.items():
                table[key] = {'p50_us': round(statistics.median(r['p50_us'] for r in rows), 1), 'runs': rows}
            for tree in ('r10', 'r11'):
                core = table[f'{tree}/core']['p50_us']
                overhead = table[f'{tree}/experts']['p50_us'] - core
                accounting = table[f'{tree}/experts']['p50_us'] - table[f'{tree}/experts_unaccounted']['p50_us']
                report[f'{tree}_overhead_us'] = round(overhead, 1)
                report[f'{tree}_accounting_us'] = round(accounting, 1)
            report['bytes'] = table
            report['overhead_reduction'] = round(1 - report['r11_overhead_us'] / report['r10_overhead_us'], 3)
            report['synchronous_accounting_reduction'] = round(
                1 - report['r11_accounting_us'] / report['r10_accounting_us'], 3)
            report['swarm'] = []
            for n in (16, 64):
                for config in ('core', 'experts'):
                    for tree, path in (('r10', start), ('r11', ROOT)):
                        row = run('swarm', {'n': n, 'config': config}, path)
                        report['swarm'].append({'tree': tree, **row})
                        print(json.dumps({'swarm': tree, 'n': n, 'config': config,
                                          'bps': row.get('bytes_per_second'), 'error': row.get('error', '')[-200:]}),
                              flush=True)
        finally:
            if not args.start:
                subprocess.run(['git', '-C', repository, 'worktree', 'remove', '--force', str(Path(tmp) / 'r10')],
                               capture_output=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=1) + '\n')
    print(json.dumps({k: report[k] for k in ('r10_overhead_us', 'r11_overhead_us', 'r10_accounting_us',
                                              'r11_accounting_us', 'overhead_reduction',
                                              'synchronous_accounting_reduction')}))
    return 0


if __name__ == '__main__':
    sys.exit(main())
