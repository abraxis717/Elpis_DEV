#!/usr/bin/env python3
"""R12I: resident and active scaling of relational execution in the shared swarm runtime.

    python -B tools/relational_swarm_benchmark.py --weights <relational state> --out evidence/R12/relational_swarm_execution.json

Each cell is one process: ``resident`` drones are admitted (each with its own
16-page context from its own fixture row), then ``active`` of them act for a
number of rounds, each committing the fixture's next byte. ``--weights`` is a
relational substrate trained by ``tools/relational_experiments.py`` (kept local,
never published); without it routing is forced to one hop, which is recorded.
A direct-policy run on the same drones gives the core-only reference.
"""
from __future__ import annotations

import argparse
import collections
import gc
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEED = 40001
RESIDENT = (1, 16, 64, 128, 256, 512, 1024)


def memory() -> dict:
    page = resource.getpagesize()
    with open('/proc/self/statm') as f:
        rss = int(f.read().split()[1]) * page
    return {'rss': rss, 'peak': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024}


def pct(values, q):
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(round(q * (len(ordered) - 1))))]


def stats(seconds) -> dict:
    us = [s * 1e6 for s in seconds]
    return {'n': len(us), 'p50_us': round(pct(us, .5), 1), 'p99_us': round(pct(us, .99), 1),
            'max_us': round(max(us), 1)}


def build(weights: str | None):
    import torch

    from elpis_unified import TowerConfig, UnifiedTower
    from elpis_unified.relational import RelationalConfig
    tower = UnifiedTower(TowerConfig(relational=RelationalConfig())).eval().requires_grad_(False)
    if weights:
        tower.relational.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True))
    else:
        with torch.no_grad():
            tower.relational.faculties['orient'].heads['orient_route'].bias.fill_(1.0)
    tower.authority.capture()
    return tower


def traffic(resident: int, length: int):
    from elpis_unified.relational import fixtures
    families = ('local', 'lookup', 'chain', 'register_lookup')
    episodes = []
    for i in range(resident):
        family = families[i % len(families)]
        episodes.append(fixtures.FAMILIES[family](SEED * 1_000_000 + 900_000 + i, rows=1, length=length))
    return episodes


def rounds(runtime, ids, episodes, cursor: dict, active: int, count: int, policy: str) -> dict:
    completion, per_drone = [], collections.defaultdict(list)
    started = time.perf_counter()
    for _ in range(count):
        at = time.perf_counter()
        requests = []
        for d, ep in zip(ids[:active], episodes[:active]):
            t = cursor[d] % (ep.x.shape[1] - 1)
            requests.append(runtime.act(d, policy, byte=int(ep.x[0, t + 1])))
            cursor[d] += 1
        runtime.run(requests)
        for d, r in zip(ids, requests):
            r.result()
            completion.append(r.finished - at)
            per_drone[d].append(r.finished - at)
    wall = time.perf_counter() - started
    means = [sum(v) / len(v) for v in per_drone.values()]
    return {'active': active, 'rounds': count, 'policy': policy, 'completion': stats(completion),
            'aggregate_actions_per_second': round(active * count / wall, 1),
            'per_drone_actions_per_second': round(count / wall, 2),
            'fairness_jain': round(sum(means) ** 2 / (len(means) * sum(m * m for m in means)), 4)}


def kernel_times(runtime) -> dict:
    by = collections.defaultdict(list)
    for kind, size, execute, wait, apply_ in runtime.batches:
        by[kind].append((size, execute, wait))
    return {k: {'dispatches': len(v), 'mean_batch': round(sum(x[0] for x in v) / len(v), 2),
                'execute_us_p50': round(pct([x[1] for x in v], .5) * 1e6, 1),
                'wait_us_p50': round(pct([x[2] for x in v], .5) * 1e6, 1),
                'wait_us_p99': round(pct([x[2] for x in v], .99) * 1e6, 1)} for k, v in by.items()}


def temporary_bytes(runtime, ids, episodes, cursor) -> dict:
    import torch
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], profile_memory=True) as prof:
        rounds(runtime, ids, episodes, cursor, len(ids), 1, 'relational')
    live = peak = 0
    for e in sorted((e for e in prof.profiler.kineto_results.events() if e.name() == '[memory]'),
                    key=lambda e: e.start_ns()):
        live += e.nbytes()
        peak = max(peak, live)
    return {'peak_live_bytes_one_round': peak}


def worker(cfg: dict) -> dict:
    import torch
    torch.set_num_threads(cfg['threads'])
    from elpis_unified.relational.swarm import RelationalSwarmRuntime
    out = {'config': cfg}
    tower = build(cfg.get('weights'))
    runtime = RelationalSwarmRuntime(tower)
    n = cfg['resident']
    episodes = traffic(n, 64)
    gc.collect()
    out['memory_runtime'] = memory()
    start = time.perf_counter()
    ids = runtime.create_many([dict(pages=e.pages[0], prefix=e.x[0, :1].to(torch.uint8)) for e in episodes])
    out['creation_ms_per_drone'] = round((time.perf_counter() - start) / n * 1e3, 3)
    gc.collect()
    out['memory_idle'] = memory()
    out['marginal_idle_rss_per_drone'] = round((out['memory_idle']['rss'] - out['memory_runtime']['rss']) / n)
    session = runtime.drones[ids[0]].session
    core = sum(t.numel() * t.element_size() for t in (*session._s.cells, *session._s.tails, session._h))
    out['private_state_bytes'] = {'recurrent_and_orientation': core,
                                  'register': session.register.value.numel() * 4}
    out['shared_parameter_bytes'] = sum(p.numel() * p.element_size() for p in tower.parameters())
    cursor = collections.defaultdict(int)
    out['active'] = []
    for active in [a for a in cfg['active'] if a <= n]:
        count = max(8, min(64, 2048 // active))
        rounds(runtime, ids, episodes, cursor, active, 2, 'relational')
        runtime.batches.clear()
        row = rounds(runtime, ids, episodes, cursor, active, count, 'relational')
        row['kernels'] = kernel_times(runtime)
        row['peak_rss'] = memory()['peak']
        row['marginal_active_peak_per_drone'] = round((row['peak_rss'] - out['memory_idle']['rss']) / active)
        out['active'].append(row)
    out['direct_reference'] = rounds(runtime, ids, episodes, cursor, n, 8, 'direct')
    if n <= 64:
        out['temporary'] = temporary_bytes(runtime, ids, episodes, cursor)
    counters = collections.Counter()
    for d in ids:
        counters.update(runtime.drones[d].session.relational_counters)
    out['relational_counters'] = dict(counters)
    for d in ids:
        runtime.retire(d)
    gc.collect()
    out['memory_after_retirement'] = memory()
    out['drones_after_retirement'] = len(runtime.drones)
    runtime.close()
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--worker', default=None)
    parser.add_argument('--weights', default=None)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--resident', default=','.join(map(str, RESIDENT)))
    parser.add_argument('--out', default=str(ROOT / 'evidence' / 'R12' / 'relational_swarm_execution.json'))
    args = parser.parse_args(argv)
    if args.worker is not None:
        print(json.dumps(worker(json.loads(args.worker))))
        return 0
    sys.path[:0] = [str(ROOT / 'qualification'), str(ROOT / 'src')]
    from harness import environment, git_head, sha256_file
    report = {'schema': 'elpis-relational-swarm/1', 'environment': environment(), 'git': git_head(),
              'weights': None if args.weights is None else {'sha256': sha256_file(args.weights),
                                                            'note': 'trained relational substrate, not published'},
              'routing': 'learned' if args.weights else 'forced one hop', 'cells': []}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
    env['PYTHONPATH'] = os.pathsep.join(str(ROOT / p) for p in ('src', 'Tower/src', 'OODA/src', 'OODA/Hermes/src',
                                                                 'UCB/src'))
    for n in map(int, args.resident.split(',')):
        cfg = {'resident': n, 'active': list(RESIDENT), 'threads': args.threads, 'weights': args.weights}
        proc = subprocess.run([sys.executable, '-B', __file__, '--worker', json.dumps(cfg)], capture_output=True,
                              text=True, env=env, timeout=3600)
        cell = json.loads(proc.stdout.strip().splitlines()[-1]) if not proc.returncode else \
            {'config': cfg, 'error': (proc.stdout + proc.stderr)[-3000:]}
        if args.weights is not None:                        # published evidence names the file, not its path
            cell['config']['weights'] = Path(args.weights).name
        report['cells'].append(cell)
        out.write_text(json.dumps(report, indent=1) + '\n')
        print(n, json.dumps({'error': cell.get('error', '')[-300:], 'idle_rss_per_drone':
                             cell.get('marginal_idle_rss_per_drone'),
                             'active': [(r['active'], r['aggregate_actions_per_second'], r['completion']['p50_us'])
                                        for r in cell.get('active', [])]}), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
