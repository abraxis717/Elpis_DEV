#!/usr/bin/env python3
"""R11G: allocation, memory growth and tail latency, against the R10 commit where comparable.

    python -B tools/allocation_study.py          # -> evidence/R11/allocation_and_tail_latency.json

* ``footprint``   RSS of 1..256 idle and active drones over one context (marginal cost per drone);
* ``allocations`` container objects and tensor bytes allocated per committed byte;
* ``lifecycle``   >= 10,000 mixed lifecycle operations (create, act, observe, evict, fork, cancel, retire):
                  resident growth, collector objects, pool entries, and reclamation by reference counting;
* ``long``        a long single-drone byte stream: latency distribution and collector pauses.
"""
from __future__ import annotations

import argparse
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
import weakref
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from scheduler_study import (GcClock, PATHS, R10_COMMIT, SEED, make_runtime, specs, stats)  # noqa: E402


def rss() -> int:
    with open('/proc/self/statm') as f:
        return int(f.read().split()[1]) * resource.getpagesize()


def peak() -> int:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024


def worker_footprint(cfg: dict) -> dict:
    import torch
    torch.set_num_threads(4)
    rt = make_runtime(cfg.get('options', {}), 'core')
    warm = rt.create_many(specs(1))
    rt.run([rt.act(d) for d in warm])
    for d in warm:
        rt.retire(d)
    gc.collect()
    out = {'runtime_rss': rss()}
    ids = rt.create_many(specs(cfg['n']))
    gc.collect()
    out['idle_rss'] = rss()
    for _ in range(max(2, 256 // cfg['n'])):
        rt.run([rt.act(d) for d in ids])
    out['active_rss'], out['peak_rss'] = rss(), peak()
    return out


def worker_allocations(cfg: dict) -> dict:
    """Allocations per committed byte of one drone, per route."""
    import torch
    from torch.profiler import ProfilerActivity, profile
    torch.set_num_threads(1)
    rt = make_runtime(cfg.get('options', {}), 'full')
    ids = rt.create_many(specs(1, 128))
    out = {}
    for route in ('direct', 'recurrent'):
        def act(route=route):
            rt.run([rt.act(ids[0], route)])
        for _ in range(10):
            act()
        gc.collect()
        gc.disable()
        before, blocks = gc.get_count()[0], sys.getallocatedblocks()
        for _ in range(100):
            act()
        containers, grown = gc.get_count()[0] - before, sys.getallocatedblocks() - blocks
        gc.enable()
        with profile(activities=[ProfilerActivity.CPU], profile_memory=True) as prof:
            for _ in range(20):
                act()
        events = [e for e in prof.profiler.kineto_results.events() if e.name() == '[memory]']
        allocated = sum(max(e.nbytes(), 0) for e in events)
        count = sum(e.nbytes() > 0 for e in events)
        out[route] = {'container_objects_per_byte': round(containers / 100, 1),
                      'live_block_growth_per_100_bytes': grown,
                      'tensor_allocations_per_byte': round(count / 20, 1),
                      'tensor_bytes_allocated_per_byte': round(allocated / 20)}
    return out


def worker_lifecycle(cfg: dict) -> dict:
    """Mixed lifecycle operations over a small live population; growth and reclamation."""
    import torch
    torch.set_num_threads(4)
    rt = make_runtime(cfg.get('options', {}), 'evidence')
    rng = random.Random(SEED)
    pages = [specs(1, 64)[0]['pages'], specs(1, 160)[0]['pages']]
    live, operations, samples = [], 0, []
    counts = {k: 0 for k in ('create', 'retire', 'direct', 'recurrent', 'observe', 'evict', 'fork', 'cancel')}
    if cfg.get('settle') and hasattr(rt, 'settle'):
        rt.settle()

    def sample():
        samples.append({'operations': operations, 'rss': rss(), 'objects': len(gc.get_objects()),
                        'frozen': gc.get_freeze_count(), 'drones': len(rt.drones), 'pool': rt.pool.note()})
    target = cfg.get('operations', 10000)
    while operations < target:
        roll = rng.random()
        if len(live) < 8 or (roll < 0.12 and len(live) < 32):
            base = pages[rng.randrange(2)]
            live.append(rt.create(base, base.reshape(-1)[:32 + rng.randrange(3)]))
            counts['create'] += 1
        elif roll < 0.24:
            rt.retire(live.pop(rng.randrange(len(live))))
            counts['retire'] += 1
        elif roll < 0.28 and hasattr(rt, 'fork') and rt.config.context == 'segmented':
            idle = [d for d in live if rt.drones[d].request is None and not rt.drones[d].queue
                    and rt.drones[d].session._pending is None]
            if idle and len(live) < 32:
                live.append(rt.fork(rng.choice(idle)))
                counts['fork'] += 1
        elif roll < 0.33:
            d = rng.choice(live)
            request = rt.act(d, 'recurrent' if rng.random() < 0.3 else 'direct')
            rt.step()
            rt.cancel(request)
            counts['cancel'] += 1
        elif roll < 0.45:
            d = rng.choice(live)
            request = rt.observe(d, bytes(rng.randrange(32, 127) for _ in range(rng.choice((16, 64, 160)))))
            rt.run([request])
            counts['observe'] += 1
        elif roll < 0.48:
            d = rng.choice(live)
            session = rt.drones[d].session
            if session.model.resident.pages is not None and len(session.model.resident.pages) > 40:
                session.evict_oldest(8)
                counts['evict'] += 1
        else:
            d = rng.choice(live)
            route = 'recurrent' if rng.random() < 0.05 else 'direct'
            rt.run([rt.act(d, route)])
            counts[route] += 1
        operations += 1
        if operations % 500 == 0:
            sample()
    out = {'operations': operations, 'counts': counts, 'samples': samples}
    # reference counting alone reclaims a retired drone (nothing frozen or cyclic is needed)
    gc.collect()
    gc.disable()
    ids = [rt.create(pages[0], pages[0].reshape(-1)[:32]) for _ in range(8)]
    rt.run([rt.act(d, 'recurrent') for d in ids])
    references = []
    for d in ids:
        session = rt.drones[d].session
        references += [weakref.ref(session), weakref.ref(session.model.resident)]
        if session.resident_evidence is not None:
            references.append(weakref.ref(session.resident_evidence))
        rt.retire(d)
    del session
    out['reclaimed_by_reference_counting'] = sum(r() is None for r in references), len(references)
    gc.enable()
    for d in list(live):
        rt.retire(d)
    gc.collect()
    out['after_all_retired'] = {'rss': rss(), 'pool': rt.pool.note(), 'drones': len(rt.drones)}
    return out


def worker_long(cfg: dict) -> dict:
    import torch
    torch.set_num_threads(cfg.get('threads', 1))
    rt = make_runtime(cfg.get('options', {}), 'core')
    ids = rt.create_many(specs(1))
    for _ in range(20):
        rt.run([rt.act(d) for d in ids])
    if cfg.get('settle') and hasattr(rt, 'settle'):
        rt.settle()
    latency = []
    with GcClock() as clock:
        for _ in range(cfg.get('bytes', 20000)):
            start = time.perf_counter()
            rt.run([rt.act(ids[0])])
            latency.append(time.perf_counter() - start)
    return {'latency': stats(latency), 'over_5ms': sum(x > 5e-3 for x in latency),
            'over_20ms': sum(x > 2e-2 for x in latency), 'collections': clock.note(),
            'mean_us': round(statistics.fmean(latency) * 1e6, 1)}


WORKERS = {'footprint': worker_footprint, 'allocations': worker_allocations, 'lifecycle': worker_lifecycle,
           'long': worker_long}


def run(section: str, cfg: dict, tree: Path) -> dict:
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(str(tree / p) for p in PATHS), PYTHONDONTWRITEBYTECODE='1')
    proc = subprocess.run([sys.executable, '-B', __file__, '--worker', json.dumps({'section': section, **cfg})],
                          capture_output=True, text=True, cwd=str(ROOT), env=env, timeout=3600)
    if proc.returncode:
        return {'config': cfg, 'error': (proc.stdout + proc.stderr)[-3000:]}
    return {'config': cfg, **json.loads(proc.stdout.strip().splitlines()[-1])}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--worker', default=None)
    parser.add_argument('--start', default=None)
    parser.add_argument('--out', default=str(ROOT / 'evidence' / 'R11' / 'allocation_and_tail_latency.json'))
    args = parser.parse_args(argv)
    if args.worker is not None:
        cfg = json.loads(args.worker)
        print(json.dumps(WORKERS[cfg.pop('section')](cfg)))
        return 0
    sys.path[:0] = [str(ROOT / 'qualification')]
    from harness import environment, git_head
    repository = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', '--show-toplevel'], capture_output=True,
                                text=True, check=True).stdout.strip()
    report = {'schema': 'elpis-allocation/1', 'environment': environment(), 'git': git_head(),
              'r10_commit': R10_COMMIT}
    with tempfile.TemporaryDirectory() as tmp:
        start = Path(args.start) if args.start else Path(tmp) / 'r10' / ROOT.name
        if not args.start:
            subprocess.run(['git', '-C', repository, 'worktree', 'add', '--detach', str(Path(tmp) / 'r10'),
                            R10_COMMIT], check=True, capture_output=True)
        try:
            trees = {'r10': start, 'r11': ROOT}
            footprint = {}
            for name, tree in trees.items():
                rows = {n: run('footprint', {'n': n}, tree) for n in (1, 16, 64, 128, 256)}
                first, last = rows[1], rows[256]
                footprint[name] = {'cells': rows, 'marginal_idle_rss_bytes': round(
                    (last['idle_rss'] - first['idle_rss']) / 255), 'marginal_active_peak_bytes': round(
                    (last['peak_rss'] - first['peak_rss']) / 255)}
                print(json.dumps({'footprint': name, 'idle': footprint[name]['marginal_idle_rss_bytes'],
                                  'peak': footprint[name]['marginal_active_peak_bytes']}), flush=True)
            report['footprint'] = footprint
            report['allocations'] = {name: run('allocations', {}, tree) for name, tree in trees.items()}
            print(json.dumps({'allocations': 'done'}), flush=True)
            report['lifecycle'] = {name: run('lifecycle', {'settle': True} if name == 'r11_settle' else {},
                                             trees[name.split('_')[0]])
                                   for name in ('r10', 'r11', 'r11_settle')}
            print(json.dumps({'lifecycle': {k: v.get('error', 'ok')[-200:] for k, v in
                                            report['lifecycle'].items()}}), flush=True)
            report['long'] = {}
            for name, tree, cfg in (('r10', start, {}), ('r11', ROOT, {}), ('r11_settle', ROOT, {'settle': True})):
                report['long'][name] = run('long', cfg, tree)
                print(json.dumps({'long': name, **report['long'][name].get('latency', {})}), flush=True)
        finally:
            if not args.start:
                subprocess.run(['git', '-C', repository, 'worktree', 'remove', '--force', str(Path(tmp) / 'r10')],
                               capture_output=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=1) + '\n')
    return 0


if __name__ == '__main__':
    sys.exit(main())
