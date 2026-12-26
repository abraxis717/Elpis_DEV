#!/usr/bin/env python3
"""R14K: what resident memory remains after drones retire, and why.

    python -B tools/r14_retirement.py --out evidence/R14/retirement_memory.json

Repeated churn: create drones, act, retire them all, collect. After every cycle: process RSS, live torch tensors
and their storage bytes (every tensor the collector tracks), live drone sessions and context carriers (weak
references), pool blocks, prefix cache entries and Python allocations (tracemalloc). At the end the allocator is
asked to return free memory (``malloc_trim``) to separate fragmentation from live or cached state. One process
per runtime and allocator setting.
"""
from __future__ import annotations

import argparse
import ctypes
import gc
import json
import os
import resource
import subprocess
import sys
import tracemalloc
import weakref
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PATHS = ('src', 'Tower/src', 'OODA/src', 'OODA/Hermes/src', 'UCB/src')


def rss() -> int:
    with open('/proc/self/statm') as f:
        return int(f.read().split()[1]) * resource.getpagesize()


def tensors(torch) -> dict:
    """Live tensors the collector sees, and the bytes of their distinct storages."""
    count, storages = 0, {}
    for obj in gc.get_objects():
        try:
            if isinstance(obj, torch.Tensor):
                count += 1
                storage = obj.untyped_storage()
                storages[storage.data_ptr()] = storage.nbytes()
        except (ReferenceError, RuntimeError):
            continue
    return {'count': count, 'storage_bytes': sum(storages.values())}


def worker(cfg: dict) -> dict:
    import torch
    torch.set_num_threads(1)
    from elpis_unified import TowerConfig, UnifiedTower
    from elpis_unified.relational import RelationalConfig, fixtures
    from elpis_unified.relational.memory import MemoryConfig
    from elpis_unified.relational.memory_swarm import MemorySwarmRuntime
    from elpis_unified.relational.swarm import RelationalSwarmRuntime
    memory = MemoryConfig() if cfg['model'] == 'memory' else None
    tower = UnifiedTower(TowerConfig(relational=RelationalConfig(dense_hidden=64, memory=memory))).eval()
    tower.requires_grad_(False)
    if memory is not None:                                   # operations happen: a controller that varies
        g = torch.Generator().manual_seed(7)
        with torch.no_grad():
            head = tower.relational.memory.head
            head.weight.copy_(torch.randn(head.weight.shape, generator=g) * 0.6)
            head.bias.zero_()
    tower.authority.capture()
    episodes = [fixtures.FAMILIES[('lookup', 'local', 'chain', 'register_lookup')[i % 4]](5000 + i, rows=1, length=32)
                for i in range(cfg['drones'])]
    tracemalloc.start()
    runtime = (MemorySwarmRuntime if memory is not None else RelationalSwarmRuntime)(tower)
    gc.collect()
    baseline = {'rss': rss(), **tensors(torch), 'python_bytes': tracemalloc.get_traced_memory()[0]}
    cycles = []
    references: list = []
    for cycle in range(cfg['cycles']):
        ids = runtime.create_many([dict(pages=e.pages[0], prefix=e.x[0, :1].to(torch.uint8)) for e in episodes])
        references += [weakref.ref(runtime.drones[d].session) for d in ids]
        references += [weakref.ref(runtime.drones[d].session.model.resident) for d in ids]
        for t in range(1, 5):
            requests = [runtime.act(d, 'relational', byte=int(e.x[0, t])) for d, e in zip(ids, episodes)]
            runtime.run(requests)
            for q in requests:
                q.result()
        del requests
        for d in ids:
            runtime.retire(d)
        gc.collect()
        pool = runtime.pool
        cycles.append({'cycle': cycle, 'rss': rss(), **tensors(torch),
                       'python_bytes': tracemalloc.get_traced_memory()[0],
                       'live_sessions_and_carriers': sum(r() is not None for r in references),
                       'pool_blocks': len(getattr(pool, 'blocks_store', ())),
                       'prefix_cache_entries': len(runtime._prefixes), 'drones': len(runtime.drones)})
    before_trim = rss()
    trimmed = None
    try:
        libc = ctypes.CDLL('libc.so.6')
        libc.malloc_trim(0)
        trimmed = rss()
    except OSError:
        pass
    runtime.close()
    del runtime
    gc.collect()
    closed = rss()
    half = cycles[len(cycles) // 2:]
    slope = (half[-1]['rss'] - half[0]['rss']) / max(1, len(half) - 1)
    tensor_slope = (half[-1]['storage_bytes'] - half[0]['storage_bytes']) / max(1, len(half) - 1)
    return {'config': cfg, 'baseline': baseline, 'cycles': cycles, 'rss_before_trim': before_trim,
            'rss_after_trim': trimmed, 'rss_after_close': closed,
            'analysis': {'late_rss_growth_per_cycle_bytes': round(slope),
                         'late_tensor_growth_per_cycle_bytes': round(tensor_slope),
                         'retired_objects_alive': cycles[-1]['live_sessions_and_carriers'],
                         'tensor_bytes_over_baseline': cycles[-1]['storage_bytes'] - baseline['storage_bytes'],
                         'returned_by_trim_bytes': None if trimmed is None else before_trim - trimmed}}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--worker', default=None)
    parser.add_argument('--drones', type=int, default=64)
    parser.add_argument('--cycles', type=int, default=30)
    parser.add_argument('--out', default=str(ROOT / 'evidence' / 'R14' / 'retirement_memory.json'))
    args = parser.parse_args(argv)
    if args.worker is not None:
        sys.path[:0] = [str(ROOT / p) for p in PATHS]
        print(json.dumps(worker(json.loads(args.worker))))
        return 0
    sys.path[:0] = [str(ROOT / 'qualification'), str(ROOT / 'src')]
    from harness import environment, git_head
    report = {'schema': 'elpis-r14-retirement-memory/1', 'environment': environment(), 'git': git_head(), 'runs': []}
    for model, arenas in (('memory', None), ('memory', '2'), ('r13', None)):
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
        env['PYTHONPATH'] = os.pathsep.join(str(ROOT / p) for p in PATHS)
        if arenas:
            env['MALLOC_ARENA_MAX'] = arenas
        cfg = {'model': model, 'drones': args.drones, 'cycles': args.cycles, 'malloc_arena_max': arenas}
        proc = subprocess.run([sys.executable, '-B', __file__, '--worker', json.dumps(cfg)], capture_output=True,
                              text=True, env=env, timeout=3600)
        run = json.loads(proc.stdout.strip().splitlines()[-1]) if not proc.returncode else \
            {'config': cfg, 'error': (proc.stdout + proc.stderr)[-3000:]}
        report['runs'].append(run)
        print(model, arenas, json.dumps(run.get('analysis') or run.get('error', '')[-500:]), flush=True)
    Path(args.out).write_text(json.dumps(report, indent=1) + '\n')
    return 0


if __name__ == '__main__':
    sys.exit(main())
