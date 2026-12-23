#!/usr/bin/env python3
"""R10I/K: where a round's time goes (batch formation, kernels, bookkeeping) and what it allocates.

    python -B tools/scheduler_profile.py          # -> evidence/R10/scheduler_profile.json

A final section reruns 256-drone rounds with glibc told to keep large buffers
(``GLIBC_TUNABLES``), alternating with the default allocator.

Formation is the choice of the next key (timed around the scheduler's selection);
``apply`` covers per-drone bookkeeping after a kernel, including enqueueing the
next operation. Minor page faults per round show whether temporary batch buffers
are re-faulted (which a reusable scratch arena would avoid); the tracemalloc pass
gives the Python-heap overhead per idle drone, beyond tensor storage.
"""
from __future__ import annotations

import json
import os
import resource
import subprocess
import sys
import time
import tracemalloc
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEED = 40001
TUNABLES = 'glibc.malloc.trim_threshold=536870912:glibc.malloc.mmap_threshold=536870912'


def pct(values, q):
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(round(q * (len(ordered) - 1))))]


def large_rounds() -> dict:
    """256-drone rounds in this process: median time, minor page faults and resident memory."""
    import torch

    from elpis_unified import TowerConfig, UnifiedTower
    from elpis_unified.swarm.runtime import SwarmRuntime
    torch.set_num_threads(4)
    tower = UnifiedTower(TowerConfig()).eval().requires_grad_(False)
    tower.authority.capture()
    ctx = torch.randint(32, 127, (32, 32), dtype=torch.uint8, generator=torch.Generator().manual_seed(SEED))
    runtime = SwarmRuntime(tower)
    ids = runtime.create_many([dict(pages=ctx, prefix=ctx.reshape(-1)[:64])] * 256)
    for _ in range(3):
        runtime.run([runtime.act(i) for i in ids])
    samples = []
    faults = resource.getrusage(resource.RUSAGE_SELF).ru_minflt
    for _ in range(40):
        start = time.perf_counter()
        runtime.run([runtime.act(i) for i in ids])
        samples.append(time.perf_counter() - start)
    faults = (resource.getrusage(resource.RUSAGE_SELF).ru_minflt - faults) / 40
    with open('/proc/self/statm') as f:
        rss = int(f.read().split()[1]) * resource.getpagesize()
    return {'round_p50_ms': round(pct(samples, 0.5) * 1e3, 3), 'minor_faults_per_round': round(faults), 'rss': rss}


def allocator_comparison(repeats: int = 3) -> dict:
    results = {'default': [], 'tuned': []}
    for _ in range(repeats):
        for name in results:
            env = dict(os.environ)
            env.pop('GLIBC_TUNABLES', None)
            if name == 'tuned':
                env['GLIBC_TUNABLES'] = TUNABLES
            proc = subprocess.run([sys.executable, '-B', __file__, '--large-rounds'], env=env, capture_output=True,
                                  text=True, check=True, cwd=str(ROOT))
            results[name].append(json.loads(proc.stdout.strip().splitlines()[-1]))
    return {'environment_variable': f'GLIBC_TUNABLES={TUNABLES}', 'drones': 256, **results}


def main() -> int:
    if '--large-rounds' in sys.argv:
        print(json.dumps(large_rounds()))
        return 0
    sys.path.insert(0, str(ROOT / 'qualification'))
    import torch
    from harness import environment, git_head

    from elpis_unified import TowerConfig, UnifiedTower
    from elpis_unified.swarm.runtime import SwarmRuntime
    torch.set_num_threads(4)
    tower = UnifiedTower(TowerConfig()).eval().requires_grad_(False)
    tower.authority.capture()
    ctx = torch.randint(32, 127, (32, 32), dtype=torch.uint8, generator=torch.Generator().manual_seed(SEED))
    report = {'rounds': {}}
    for n in (1, 16, 64, 256):
        runtime = SwarmRuntime(tower)
        ids = runtime.create_many([dict(pages=ctx, prefix=ctx.reshape(-1)[:64])] * n)
        for _ in range(3):
            runtime.run([runtime.act(i) for i in ids])
        formation = []
        select = runtime._select

        def timed_select():
            start = time.perf_counter()
            chosen = select()
            formation.append(time.perf_counter() - start)
            return chosen
        runtime._select = timed_select
        rounds = max(10, 2560 // n)
        runtime.batches.clear()
        faults = resource.getrusage(resource.RUSAGE_SELF).ru_minflt
        start = time.perf_counter()
        for _ in range(rounds):
            runtime.run([runtime.act(i) for i in ids])
        wall = time.perf_counter() - start
        faults = resource.getrusage(resource.RUSAGE_SELF).ru_minflt - faults
        kernels = sum(b[2] for b in runtime.batches)
        apply_ = sum(b[4] for b in runtime.batches)
        report['rounds'][f'n{n}'] = {
            'rounds': rounds, 'round_ms': round(wall / rounds * 1e3, 3),
            'batches_per_round': len(runtime.batches) / rounds,
            'formation_us_p50': round(pct(formation, 0.5) * 1e6, 2), 'formation_us_p99': round(pct(formation, 0.99) * 1e6, 2),
            'formation_share': round(sum(formation) / wall, 4), 'kernel_share': round(kernels / wall, 3),
            'apply_share': round(apply_ / wall, 3),
            'other_us_per_byte': round((wall - kernels - apply_ - sum(formation)) / (rounds * n) * 1e6, 1),
            'minor_faults_per_round': round(faults / rounds, 1)}
        runtime.close()
    # Python heap per idle drone (tracemalloc sees Python objects, not tensor storage or C++ tensor headers)
    runtime = SwarmRuntime(tower)
    warm = runtime.create_many([dict(pages=ctx, prefix=ctx.reshape(-1)[:64])] * 2)
    runtime.run([runtime.act(i) for i in warm])
    tracemalloc.start()
    before = tracemalloc.take_snapshot()
    ids = runtime.create_many([dict(pages=ctx, prefix=ctx.reshape(-1)[:64])] * 256)
    for _ in range(2):
        runtime.run([runtime.act(i) for i in ids])
    runtime.batches.clear()
    after = tracemalloc.take_snapshot()
    tracemalloc.stop()
    delta = sum(s.size_diff for s in after.compare_to(before, 'filename'))
    report['python_heap_bytes_per_drone'] = round(delta / 256)
    runtime.close()
    report['allocator'] = allocator_comparison()
    report.update(environment=environment(), git=git_head())
    out = ROOT / 'evidence' / 'R10' / 'scheduler_profile.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1) + '\n')
    print(json.dumps(report['rounds'], indent=1))
    print('python heap per idle drone', report['python_heap_bytes_per_drone'], 'B')
    print(json.dumps(report['allocator']))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
