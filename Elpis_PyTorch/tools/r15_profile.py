#!/usr/bin/env python3
"""R15J: complete-byte latency (request to commit and feedback) by the work actually done, at one and four
threads with R13 and R14 beside it on the same host, and the exact swarm from 1 to 1024 drones with churn,
forks, divergent pages, cancellation and a stalled temporal publisher. Run on an otherwise idle machine.

  r15_profile.py single --cache DIR --r13-cache DIR --r14-cache DIR --seed 40001 --out FILE
  r15_profile.py swarm --cache DIR --seed 40001 --size 64 --out FILE     (one size per process: its peak RSS)
"""
from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / p) for p in ('src', 'Tower/src', 'OODA/src', 'OODA/Hermes/src', 'UCB/src', 'tools')]

import torch  # noqa: E402

from elpis_unified.recurrent import data  # noqa: E402


def stats(values: list) -> dict:
    if not values:
        return {'n': 0}
    t = torch.tensor(values, dtype=torch.float64) * 1000
    q = lambda p: round(float(torch.quantile(t, p)), 3)          # noqa: E731
    return {'n': len(values), 'p50_ms': q(0.5), 'p95_ms': q(0.95), 'p99_ms': q(0.99),
            'max_ms': round(float(t.max()), 3), 'mean_ms': round(float(t.mean()), 3),
            'over_1s': int((t > 1000).sum())}


def served(tower):
    tower.set_mode(False)
    for p in tower.parameters():
        p.requires_grad_(False)
    tower.authority.capture()
    return tower


def principal(cache: Path, seed: int):
    import r15_experiments as exp
    tower, _ = exp.load_tower(cache, 'r15', seed)
    return served(tower)


def baseline(kind: str, cache: Path, seed: int):
    import relational_experiments as r12
    import r15_experiments as exp
    relational = {'dense_hidden': 64} if kind == 'r13' else {'dense_hidden': 64, 'memory': {},
                                                            'relationships': exp.R14_RELATIONSHIPS}
    path = cache / (f'compact_cost_0.05-{seed}.pt' if kind == 'r13' else f'integ_integrated-random-{seed}.pt')
    tower = r12.build_tower({'arm': 'relational', 'seed': seed, 'condition': 'random', 'relational': relational},
                            cache)
    tower.relational.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    return served(tower)


def make_session(tower):
    if getattr(tower.relational, 'control', None) is not None:
        from elpis_unified.recurrent.session import ControlSession
        return ControlSession(tower)
    if tower.relational.config.memory is not None:
        from elpis_unified.relational.memory_session import MemorySession
        return MemorySession(tower)
    from elpis_unified.relational.session import RelationalSession
    return RelationalSession(tower)


def workload(seed: int) -> dict:
    """class -> episodes (rows of 64 positions); only the question positions are timed, except 'direct'."""
    out = {'direct': [data.make('local', 50_000 + seed, 1, length=64)],
           'memory_recall': [data.make('register_lookup', 50_001 + seed, 1, length=64)],
           'mixed': [data.make(f, 50_002 + seed + i, 1, length=64) for i, f in
                     enumerate(('lookup', 'chain', 'register_lookup', 'redirect', 'relation'))]}
    out['long17'] = [data.make('unresolved', 50_200 + seed, 1, length=64, variant='long')]   # reaches the cap
    for d in (1, 2, 4, 8, 16):
        out[f'depth_{d}'] = [data.make('chase', 50_100 + seed + d, 1, length=64, depths=(d,), ask_rate=1.0,
                                       symbols=False)]
    return out


def timed_run(tower, ep, record: list, cold: list, all_positions: bool) -> None:
    session = make_session(tower)
    session.admit_initial(ep.pages[0], ep.x[0, :1])
    reads = tower.resident.reads
    first = True
    for t in range(ep.x.shape[1] - 1):
        measured = all_positions or bool(ep.mask[0, t]) and int(ep.kind[0, t]) != data.KIND['local']
        start, cpu = time.perf_counter(), time.process_time()
        ticket, logits, report = session.prepare_relational()
        session.commit(ticket, torch.tensor([[int(ep.x[0, t + 1])]]))
        took, used = time.perf_counter() - start, time.process_time() - cpu
        physical, reads = tower.resident.reads - reads, tower.resident.reads
        entry = (took, used, report.get('reads', report.get('hops', 0)), physical)
        if first:
            cold.append(entry)
            first = False
        elif measured:
            record.append(entry)
    session.retire()


def single(args) -> dict:
    towers = {'r15': principal(args.cache, args.seed), 'r14': baseline('r14', args.r14_cache, args.seed),
              'r13': baseline('r13', args.r13_cache, args.seed)}
    loads = workload(args.seed)
    report = {'seed': args.seed, 'threads': {}}
    for threads in (1, 4):
        torch.set_num_threads(threads)
        table = {}
        for name, tower in towers.items():
            table[name] = {}
            for label, episodes in loads.items():
                if name != 'r15' and label not in ('direct', 'mixed', 'depth_1', 'depth_2'):
                    continue
                record, cold = [], []
                for _ in range(args.repeats):
                    for ep in episodes:
                        timed_run(tower, ep, record, cold, label == 'direct')
                by_reads = {str(k): stats([r[0] for r in record if r[2] == k]) for k in sorted({r[2] for r in record})}
                table[name][label] = {'warm': stats([r[0] for r in record]), 'by_logical_reads': by_reads,
                                      'cold_first_byte': stats([c[0] for c in cold]),
                                      'cpu_ms_mean': round(1000 * sum(r[1] for r in record) / max(1, len(record)), 3),
                                      'logical_reads_mean': round(sum(r[2] for r in record) / max(1, len(record)), 3),
                                      'physical_reads_mean': round(sum(r[3] for r in record) / max(1, len(record)),
                                                                   3)}
        report['threads'][str(threads)] = table
    report['peak_rss_mb'] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
    report['flags_over_1s'] = sum(v['warm'].get('over_1s', 0) for t in report['threads'].values()
                                  for a in t.values() for v in a.values())
    return report


def persistent_bytes(runtime) -> dict:
    """Unique tensor storage reachable from the drones' per-drone state (shared storage counted once)."""
    seen: dict = {}

    def walk(value):
        if isinstance(value, torch.Tensor):
            storage = value.untyped_storage()
            seen[storage.data_ptr()] = storage.nbytes()
        elif isinstance(value, (list, tuple)):
            for v in value:
                walk(v)
    for drone in runtime.drones.values():
        s = drone.session
        walk([s._h, s._s.cells, s._s.tails, s.register.value, s.core.backbone.geometry_readout,
              None if s.read_state is None else s.read_state.estimate, s.orientation_window])
    per = sum(seen.values())
    return {'drones': len(runtime.drones), 'state_bytes_total': per,
            'state_bytes_per_drone': round(per / max(1, len(runtime.drones)), 1)}


class Stalled:
    """A temporal worker that never publishes."""

    def latest(self):
        return None


def swarm(args) -> dict:
    from elpis_unified.recurrent.swarm import ControlSwarmRuntime
    from elpis_unified.swarm.runtime import RuntimeConfig
    torch.set_num_threads(args.threads)
    tower = principal(args.cache, args.seed)
    size = args.size
    kinds = ('local', 'chase1', 'chase8', 'register_lookup', 'redirect')
    specs = {'local': ('local', {}), 'chase1': ('chase', {'depths': (1,), 'ask_rate': 1.0, 'symbols': False}),
             'chase8': ('chase', {'depths': (8,), 'ask_rate': 1.0, 'symbols': False}),
             'register_lookup': ('register_lookup', {}), 'redirect': ('redirect', {'ask_rate': 0.6})}
    ticks = args.ticks
    make = lambda i: data.make(specs[kinds[i % 5]][0], 80_000 + i, 1, length=ticks + 2,        # noqa: E731
                               **specs[kinds[i % 5]][1])
    base_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    runtime = ControlSwarmRuntime(tower, RuntimeConfig(capacity=size + max(2, size // 4), exact=True,
                                                       max_pending=8 * size + 64))
    episodes, position = {}, {}
    started = time.perf_counter()
    for i in range(size):
        ep = make(i)
        temporal = Stalled() if i % 4 == 3 else None
        d = runtime.create(ep.pages[0], ep.x[0, :1], temporal=temporal)
        episodes[d], position[d] = ep, 0
    admission = time.perf_counter() - started
    state = persistent_bytes(runtime)
    latencies, waits, by_kind, cancelled, errors = [], [], {}, 0, 0
    warm, tick_max = [], []
    next_seed = size
    cpu0, wall0 = time.process_time(), time.perf_counter()
    for tick in range(ticks):
        requests = {}
        for d, ep in list(episodes.items()):
            t = position[d]
            requests[d] = runtime.act(d, 'relational', byte=int(ep.x[0, t + 1]))
        if tick == ticks // 3 and size >= 4:                                   # churn: retire and admit
            for d in list(episodes)[: max(1, size // 10)]:
                runtime.cancel(requests.pop(d))
                runtime.retire(d)
                episodes.pop(d), position.pop(d)
                ep = make(next_seed)
                new = runtime.create(ep.pages[0], ep.x[0, :1])
                episodes[new], position[new] = ep, 0
                next_seed += 1
        if tick == ticks // 2 and size >= 4:                                   # cancel some queued actions
            for d in list(requests)[: max(1, size // 20)]:
                cancelled += int(runtime.cancel(requests[d]))
        runtime.run([r for r in requests.values()])
        this = []
        for d, request in requests.items():
            if request.state != 'done':
                errors += request.state == 'failed'
                continue
            latencies.append(request.latency)
            this.append(request.latency)
            waits.append(request.waited)
            kind = episodes[d].family
            by_kind.setdefault(kind, []).append(request.latency)
            position[d] += 1
        tick_max.append(round(1000 * max(this, default=0.0), 1))
        if tick >= 2:                       # the first two ticks carry one-time start-up work
            warm.extend(this)
        if tick == 2 * ticks // 3 and size >= 4:                               # forks diverge
            for d in list(episodes)[: max(1, size // 20)]:
                if len(runtime.drones) >= runtime.config.capacity:
                    break
                child = runtime.fork(d)
                episodes[child], position[child] = episodes[d], position[d]
    wall = time.perf_counter() - wall0
    batches: dict = {}
    compute = 0.0
    for kind, n, seconds, wait, apply in runtime.batches:
        batches.setdefault(kind.replace('relational-', ''), []).append(n)
        compute += seconds
    return {'size': size, 'threads': args.threads, 'ticks': ticks, 'exact': True,
            'admission_s': round(admission, 2), 'bytes': len(latencies),
            'bytes_per_s': round(len(latencies) / wall, 1), 'wall_s': round(wall, 2),
            'cpu_s': round(time.process_time() - cpu0, 2), 'batched_compute_s': round(compute, 2),
            'python_overhead_fraction': round(max(0.0, 1 - compute / wall), 3),
            'latency': stats(latencies), 'latency_after_two_ticks': stats(warm), 'tick_max_ms': tick_max,
            'queue_wait_mean_ms': round(1000 * sum(waits) / max(1, len(waits)), 3),
            'latency_by_kind': {k: stats(v) for k, v in by_kind.items()},
            'batches': {k: {'count': len(v), 'mean': round(sum(v) / len(v), 2), 'max': max(v)}
                        for k, v in batches.items()},
            'cancelled': cancelled, 'failed': errors, 'state': state,
            'peak_rss_mb': round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
            'rss_before_drones_mb': round(base_rss / 1024, 1),
            'counters': {k: int(v) for k, v in runtime.counters.items()}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('command', choices=('single', 'swarm'))
    ap.add_argument('--cache', type=Path, required=True)
    ap.add_argument('--r13-cache', type=Path)
    ap.add_argument('--r14-cache', type=Path)
    ap.add_argument('--seed', type=int, default=40001)
    ap.add_argument('--size', type=int, default=16)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--ticks', type=int, default=12)
    ap.add_argument('--repeats', type=int, default=3)
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    report = single(args) if args.command == 'single' else swarm(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1, sort_keys=True) + '\n')
    print(args.command, args.size if args.command == 'swarm' else '', 'done',
          report.get('latency', {}), report.get('peak_rss_mb'))


if __name__ == '__main__':
    main()
