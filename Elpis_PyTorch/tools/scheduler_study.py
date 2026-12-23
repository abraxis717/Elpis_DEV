#!/usr/bin/env python3
"""R11H: scheduling under open-loop, mixed-route and overload load, against the R10 commit.

    python -B tools/scheduler_study.py          # -> evidence/R11/adaptive_scheduler.json

Every cell runs in its own process (the R10 commit from a temporary worktree):

* ``capacity``      closed-loop rate of ``n`` drones requesting one byte per round;
* ``open_loop``     Poisson arrivals at a fraction of that capacity, homogeneous direct bytes; latency
                    split into queue wait and the rest, collector pauses recorded;
* ``mixed``         direct requests while other drones run evidence recurrence continuously (head-of-line
                    blocking), and refined/adaptive mixes;
* ``resident``      many resident drones with only some active each round;
* ``overload``      arrivals above capacity with short queues: refusals and bounded latency.
"""
from __future__ import annotations

import argparse
import collections
import dataclasses
import gc
import json
import os
import random
import resource
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R10_COMMIT = '66e0c0494eff996288e8efd54ef2c8f36092d9c1'
PATHS = ('src', 'Tower/src', 'OODA/src', 'OODA/Hermes/src', 'UCB/src')
SEED = 40001
DEADLINE_US = 5000.0


class GcClock:
    """Durations of the cyclic collections that happen while it is installed."""

    def __init__(self):
        self.pauses: dict = collections.defaultdict(list)
        self._start = 0.0

    def __call__(self, phase, info):
        if phase == 'start':
            self._start = time.perf_counter()
        else:
            self.pauses[info['generation']].append(time.perf_counter() - self._start)

    def __enter__(self):
        gc.callbacks.append(self)
        return self

    def __exit__(self, *exc):
        gc.callbacks.remove(self)

    def note(self) -> dict:
        return {str(g): {'count': len(v), 'total_ms': round(sum(v) * 1e3, 1), 'max_ms': round(max(v) * 1e3, 2)}
                for g, v in sorted(self.pauses.items())}


def stats(seconds: list) -> dict:
    if not seconds:
        return {'n': 0}
    s = sorted(seconds)

    def pct(q):
        return round(s[min(len(s) - 1, int(q * len(s)))] * 1e3, 3)
    return {'n': len(s), 'p50_ms': pct(.5), 'p95_ms': pct(.95), 'p99_ms': pct(.99), 'max_ms': pct(1.0),
            'mean_ms': round(statistics.fmean(s) * 1e3, 3)}


def jain(values: list) -> float:
    return round(sum(values) ** 2 / (len(values) * sum(v * v for v in values)), 4) if values else 1.0


def make_runtime(options: dict, config: str = 'core'):
    """A runtime with the options this tree knows (the R10 commit has fewer)."""
    from elpis_unified import EvidenceRefinerConfig, TowerConfig, UnifiedTower
    from elpis_unified.swarm.runtime import RuntimeConfig, SwarmRuntime
    towers = {'core': TowerConfig(), 'evidence': TowerConfig(evidence=EvidenceRefinerConfig()),
              'full': TowerConfig.full()}
    tower = UnifiedTower(towers[config]).eval().requires_grad_(False)
    tower.authority.capture()
    known = {f.name for f in dataclasses.fields(RuntimeConfig)}
    return SwarmRuntime(tower, RuntimeConfig(**{k: v for k, v in options.items() if k in known}))


def specs(n: int, pages: int = 32) -> list:
    import torch
    g = torch.Generator().manual_seed(SEED)
    base = torch.randint(32, 127, (pages, 32), dtype=torch.uint8, generator=g)
    return [dict(pages=base, prefix=base.reshape(-1)[:64])] * n


def build(cfg: dict):
    import torch
    torch.set_num_threads(cfg.get('threads', 4))
    rt = make_runtime(cfg.get('options', {}), cfg.get('config', 'core'))
    if hasattr(rt, 'warm_up'):
        rt.warm_up()
    ids = rt.create_many(specs(cfg['n'], cfg.get('pages', 32)))
    for _ in range(3):
        rt.run([rt.act(d) for d in ids])
    if cfg.get('settle') and hasattr(rt, 'settle'):
        rt.settle()
    return rt, ids


def worker_capacity(cfg: dict) -> dict:
    rt, ids = build(cfg)
    start = time.perf_counter()
    rounds = 0
    while time.perf_counter() - start < cfg.get('seconds', 3.0):
        rt.run([rt.act(d) for d in ids])
        rounds += 1
    return {'bytes_per_second': round(rounds * len(ids) / (time.perf_counter() - start), 1)}


def arrivals(rate: float, n: int, seconds: float, rng: random.Random) -> list:
    out = []
    for k in range(n):
        t = rng.expovariate(rate / n)
        while t < seconds:
            out.append((t, k))
            t += rng.expovariate(rate / n)
    return sorted(out)


def drive(rt, ids, schedule: list, make) -> tuple:
    """Submit ``schedule`` (time, drone index) open loop and dispatch until done; ``make(rt, id, k)``
    returns a request or None. Returns (rows of (arrival, request), refusals, wall seconds)."""
    from elpis_unified.swarm.runtime import Backpressure
    rows, refused, i = [], 0, 0
    start = time.perf_counter()
    while i < len(schedule) or rt.busy():
        now = time.perf_counter() - start
        while i < len(schedule) and schedule[i][0] <= now:
            at, k = schedule[i]
            i += 1
            try:
                rows.append((start + at, make(rt, ids[k], k)))
            except Backpressure:
                refused += 1
        if not rt.step() and i < len(schedule):
            time.sleep(min(max(schedule[i][0] - (time.perf_counter() - start), 0.0), 5e-5))
    return rows, refused, time.perf_counter() - start


def outcome(rows, refused, wall, rt, deadline_us=DEADLINE_US) -> dict:
    done = [(at, r) for at, r in rows if r.state == 'done']
    latency = [r.finished - at for at, r in done]
    per_drone = collections.defaultdict(list)
    for at, r in done:
        per_drone[r.drone].append(r.finished - at)
    batches = collections.defaultdict(list)
    for kind, size, seconds, wait, apply in rt.batches:
        batches[kind].append((size, seconds))
    return {'offered': len(rows) + refused, 'completed': len(done), 'refused': refused,
            'failed': sum(r.state == 'failed' for _, r in rows),
            'throughput': round(len(done) / wall, 1), 'latency': stats(latency),
            'queue_wait': stats([r.waited for _, r in done]),
            'deadline_missed_5ms': sum(x > deadline_us * 1e-6 for x in latency),
            'fairness_jain': jain([statistics.fmean(v) for v in per_drone.values()]),
            'batches': {k: {'dispatches': len(v), 'mean_size': round(statistics.fmean(s for s, _ in v), 2),
                            'mean_dispatch_us': round(statistics.fmean(s for _, s in v) * 1e6, 1)}
                        for k, v in batches.items()}}


def worker_open_loop(cfg: dict) -> dict:
    rt, ids = build(cfg)
    rng = random.Random(SEED)
    schedule = arrivals(cfg['rate'], len(ids), cfg.get('seconds', 6.0), rng)
    rt.batches.clear()
    with GcClock() as clock:
        rows, refused, wall = drive(rt, ids, schedule, lambda rt, d, k: rt.act(d))
    out = outcome(rows, refused, wall, rt)
    out['collections'] = clock.note()
    out['peak_rss'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    return out


def worker_mixed(cfg: dict) -> dict:
    """``heavy`` drones issue their route continuously; the others issue direct bytes open loop."""
    rt, ids = build(cfg)
    heavy, light = ids[:cfg['heavy']], ids[cfg['heavy']:]
    route = cfg['route']
    rng = random.Random(SEED)
    schedule = arrivals(cfg['rate'], len(light), cfg.get('seconds', 6.0), rng)
    pages = specs(1, cfg.get('pages', 32))[0]['pages']
    from elpis_unified.swarm.runtime import Backpressure
    warm = {} if route == 'recurrent' else {'prefix': pages[0, :24]}
    rt.run([rt.act(d, route, **warm) for d in heavy])          # banks built, first-use work done
    active = {}
    heavy_rows, light_rows, refused, i = [], [], 0, 0

    def submit_heavy(d):
        kwargs = {} if route == 'recurrent' else {'prefix': pages[rng.randrange(len(pages)), :24]}
        active[d] = rt.act(d, route, **kwargs)
        heavy_rows.append((time.perf_counter(), active[d]))
    for d in heavy:
        submit_heavy(d)
    rt.batches.clear()
    with GcClock() as clock:
        start = time.perf_counter()
        while i < len(schedule) or any(not r.done() for _, r in light_rows):
            now = time.perf_counter() - start
            while i < len(schedule) and schedule[i][0] <= now:
                at, k = schedule[i]
                i += 1
                try:
                    light_rows.append((start + at, rt.act(light[k])))
                except Backpressure:
                    refused += 1
            for d in heavy:
                if active[d].done() and i < len(schedule):
                    submit_heavy(d)
            rt.step()
        wall = time.perf_counter() - start
    rt.run()
    out = {'light': outcome(light_rows, refused, wall, rt),
           'heavy': outcome([(at, r) for at, r in heavy_rows if r.done()], 0, wall, rt),
           'collections': clock.note()}
    return out


def worker_resident(cfg: dict) -> dict:
    """``n`` resident drones, a rotating ``active`` subset requesting one byte per round."""
    rt, ids = build(cfg)
    active = cfg['active']
    latency, started = [], time.perf_counter()
    rounds = max(8, 1024 // active)
    at = 0
    for _ in range(rounds):
        chosen = [ids[(at + j) % len(ids)] for j in range(active)]
        at += active
        begin = time.perf_counter()
        requests = [rt.act(d) for d in chosen]
        rt.run(requests)
        latency += [r.finished - begin for r in requests]
    wall = time.perf_counter() - started
    return {'bytes_per_second': round(rounds * active / wall, 1), 'latency': stats(latency),
            'rss': int(open('/proc/self/statm').read().split()[1]) * resource.getpagesize(),
            'peak_rss': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024}


WORKERS = {'capacity': worker_capacity, 'open_loop': worker_open_loop, 'mixed': worker_mixed,
           'resident': worker_resident}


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
    parser.add_argument('--start', default=None, help='a checkout of the R10 commit (default: a temporary worktree)')
    parser.add_argument('--out', default=str(ROOT / 'evidence' / 'R11' / 'adaptive_scheduler.json'))
    args = parser.parse_args(argv)
    if args.worker is not None:
        cfg = json.loads(args.worker)
        print(json.dumps(WORKERS[cfg.pop('section')](cfg)))
        return 0
    sys.path[:0] = [str(ROOT / 'qualification')]
    from harness import environment, git_head
    repository = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', '--show-toplevel'], capture_output=True,
                                text=True, check=True).stdout.strip()
    report = {'schema': 'elpis-scheduler/1', 'environment': environment(), 'git': git_head(),
              'r10_commit': R10_COMMIT}
    with tempfile.TemporaryDirectory() as tmp:
        start = Path(args.start) if args.start else Path(tmp) / 'r10' / ROOT.name
        if not args.start:
            subprocess.run(['git', '-C', repository, 'worktree', 'add', '--detach', str(Path(tmp) / 'r10'),
                            R10_COMMIT], check=True, capture_output=True)
        try:
            trees = {'r10': start, 'r11': ROOT}
            n = 64
            capacity = {name: run('capacity', {'n': n, 'threads': 4}, tree) for name, tree in trees.items()}
            report['capacity'] = capacity
            base = capacity['r10']['bytes_per_second']
            print(json.dumps({'capacity': {k: v.get('bytes_per_second') for k, v in capacity.items()}}), flush=True)
            # open loop at fractions of the R10 capacity, so every variant is offered the same load
            variants = {'r10': ('r10', {}), 'r10_freeze': ('r10', {'options': {'freeze_heap': True}}),
                        'r11': ('r11', {}), 'r11_settle': ('r11', {'settle': True})}
            report['open_loop'] = []
            for load in (0.2, 0.5, 0.8, 1.2):
                for name, (tree, extra) in variants.items():
                    cell = run('open_loop', {'n': n, 'threads': 4, 'rate': round(base * load, 1), **extra},
                               trees[tree])
                    cell.update({'variant': name, 'load_of_r10_capacity': load})
                    report['open_loop'].append(cell)
                    print(json.dumps({'open_loop': load, 'variant': name, 'p99_ms': cell.get('latency', {}).get(
                        'p99_ms'), 'error': cell.get('error', '')[-200:]}), flush=True)
            report['mixed'] = []
            for route, config in (('recurrent', 'evidence'), ('refined', 'evidence'), ('adaptive', 'evidence')):
                for name, (tree, extra) in (('r10', ('r10', {})), ('r11_unsplit', ('r11', {'options': {
                        'split_hops': False}, 'settle': True})), ('r11', ('r11', {'settle': True}))):
                    cfg = {'n': 24, 'heavy': 8, 'route': route, 'config': config, 'threads': 4,
                           'rate': round(base * 0.2, 1), 'pages': 128, **extra}
                    cell = run('mixed', cfg, trees[tree])
                    cell.update({'variant': name})
                    report['mixed'].append(cell)
                    print(json.dumps({'mixed': route, 'variant': name, 'light_p99_ms': cell.get('light', {}).get(
                        'latency', {}).get('p99_ms'), 'error': cell.get('error', '')[-200:]}), flush=True)
            report['resident'] = [run('resident', {'n': resident, 'active': max(1, resident // div), 'threads': 4,
                                                   'settle': True}, ROOT)
                                  for resident in (16, 64, 128, 256) for div in (4, 2, 1)]
            report['overload'] = []
            for name, (tree, extra) in variants.items():
                options = dict(extra.get('options', {}), queue_limit=2, max_pending=128)
                cell = run('open_loop', {'n': n, 'threads': 4, 'rate': round(base * 1.5, 1),
                                         **{**extra, 'options': options}}, trees[tree])
                cell.update({'variant': name})
                report['overload'].append(cell)
            report['budget'] = [run('open_loop', {'n': n, 'threads': 4, 'rate': round(base * load, 1),
                                                  'settle': True, 'options': {'latency_budget_us': budget}}, ROOT)
                                for load in (0.5, 0.8) for budget in (2000.0, 5000.0)]
        finally:
            if not args.start:
                subprocess.run(['git', '-C', repository, 'worktree', 'remove', '--force', str(Path(tmp) / 'r10')],
                               capture_output=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=1) + '\n')
    return 0


if __name__ == '__main__':
    sys.exit(main())
