"""R16 runtime: one session byte by byte against the R13 direct path on the same host, the packed swarm, and the
temporary tensor memory of an action.

python -B tools/r16_profile.py single --cache DIR --r13 DIR --arm ARM --out evidence/R16/latency_single.json
python -B tools/r16_profile.py swarm  --cache DIR --r13 DIR --arm ARM --size N --threads 4 --out ...
"""
from __future__ import annotations

import argparse
import json
import resource
import sys
import time
import weakref
from pathlib import Path

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / 'src')]

import r16_experiments as experiments                                           # noqa: E402
from elpis_unified.native import engine, session as native_session, tasks       # noqa: E402
from elpis_unified.relational.session import RelationalSession                  # noqa: E402
from elpis_unified.relational.swarm import RelationalSwarmRuntime               # noqa: E402
from elpis_unified.swarm.runtime import RuntimeConfig                           # noqa: E402


def served(tower):
    tower.set_mode(False)
    for p in tower.parameters():
        p.requires_grad_(False)
    tower.authority.capture()
    return tower


def stats(values: list) -> dict:
    if not values:
        return {'n': 0}
    t = torch.tensor(values, dtype=torch.float64) * 1000
    q = lambda p: round(float(torch.quantile(t, p)), 3)                              # noqa: E731
    return {'n': len(values), 'p50_ms': q(0.5), 'p95_ms': q(0.95), 'p99_ms': q(0.99),
            'max_ms': round(float(t.max()), 3), 'mean_ms': round(float(t.mean()), 3), 'over_1s': int((t > 1000).sum())}


def workloads(seed: int) -> dict:
    """class -> one-row episodes of 64 positions."""
    s = 60_000 + seed
    chain = lambda d, k: tasks.make('tchain', s + k, 1, length=64, depths=(d,), ask_rate=0.2)       # noqa: E731
    return {'direct': [tasks.make('local', s, 1, length=64)],
            'memory_recall': [tasks.make('register_lookup', s + 1, 1, length=64)],
            'one_read': [tasks.make('lookup', s + 2, 1, length=64)],
            'two_read': [tasks.make('chain', s + 3, 1, length=64)],
            'four_read': [chain(4, 4)], 'eight_read': [chain(8, 5)], 'sixteen_read': [chain(16, 6)],
            'mixed': [tasks.make(f, s + 7 + i, 1, length=64) for i, f in
                      enumerate(('lookup', 'chain', 'register_lookup', 'movedq', 'equal', 'counted'))]}


def timed_bytes(make, ep, record: list, cold: list, parts: dict | None) -> None:
    live = make(ep)
    first = True
    for t in range(ep.x.shape[1] - 1):
        start = time.perf_counter()
        if parts is None:
            ticket, _, report = live.prepare_relational()
            prepared = time.perf_counter()
            live.commit(ticket, torch.tensor([[int(ep.x[0, t + 1])]]))
            reads = report.get('hops', 0)
        else:
            ticket, _, _ = live.direct.prepare_relational()
            direct_done = time.perf_counter()
            seen = live.native.perceive()
            perceived = time.perf_counter()
            report, _ = native_session.act_batch(live.tower, [live.native], live.options)[0]
            prepared = time.perf_counter()
            live.commit(ticket, int(ep.x[0, t + 1]))
            reads = report['reads']
            parts['direct'].append(direct_done - start)
            parts['perceive'].append(perceived - direct_done)
            if seen['engaged']:
                parts['action'].append(prepared - perceived)
            parts['commit'].append(time.perf_counter() - prepared)
        entry = (time.perf_counter() - start, reads)
        (cold if first else record).append(entry)
        first = False
    live.retire()


class PeakBytes(TorchDispatchMode):
    """Peak bytes of tensors created while active and still referenced."""

    def __init__(self):
        super().__init__()
        self.live, self.peak = 0, 0
        self._held: dict = {}

    def _release(self, key):
        self.live -= self._held.pop(key, 0)

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        for t in tree_flatten(out)[0]:
            if isinstance(t, torch.Tensor) and t._base is None:
                key = id(t)
                if key not in self._held:
                    size = t.untyped_storage().nbytes()
                    self._held[key] = size
                    self.live += size
                    weakref.finalize(t, self._release, key)
        self.peak = max(self.peak, self.live)
        return out


def temporary_bytes(tower) -> dict:
    """Peak temporary tensor bytes of one labelled action per depth (operations and operands supplied)."""
    out = {}
    for depth in (1, 4, 16):
        ep = tasks.make('tchain', 70_000 + depth, 1, depths=(depth,), questions=1)
        opt = engine.options(oracle=('engage', 'memory', 'ops', 'keys'))
        tables, batch, _, gen = engine.prepare_episode(tower, ep, opt)
        with torch.no_grad(), PeakBytes() as meter:
            engine.act(tower, tables, batch, opt, None, gen)
        out[str(depth)] = meter.peak
    return out


def tensor_share(make, ep) -> dict:
    """Share of one session's wall time spent inside tensor operators (the rest is scheduling in Python)."""
    live = make(ep)
    start = time.perf_counter()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
        for t in range(32):
            ticket, _, _ = live.prepare()
            live.commit(ticket, int(ep.x[0, t + 1]))
    wall = time.perf_counter() - start
    inside = sum(e.self_cpu_time_total for e in prof.key_averages()) / 1e6
    live.retire()
    return {'profiled_wall_s': round(wall, 3), 'operator_s': round(inside, 3),
            'operator_share': round(min(1.0, inside / wall), 3)}


def single(args) -> dict:
    native, _ = experiments.load(args.cache, args.arm, args.seed, args.r13)
    served(native)
    direct_tower, _ = experiments.build(args.seed, native.relational.native.config, args.r13)
    served(direct_tower)
    loads = workloads(args.seed)
    make_native = lambda ep: native_session.NativeSession(native, ep.pages[0], int(ep.x[0, 0]))   # noqa: E731

    def make_direct(ep):
        s = RelationalSession(direct_tower)
        s.admit_initial(ep.pages[0], ep.x[0, :1])
        return s
    report = {'seed': args.seed, 'threads': {}}
    for threads in (1, 4):
        torch.set_num_threads(threads)
        table = {}
        for name, episodes in loads.items():
            row = {}
            for label, make, parts in (('r13_direct_path', make_direct, None),
                                       ('native', make_native, {k: [] for k in ('direct', 'perceive', 'action',
                                                                                'commit')})):
                record, cold = [], []
                for _ in range(args.repeats):
                    for ep in episodes:
                        timed_bytes(make, ep, record, cold, parts)
                by_reads = {str(k): stats([r[0] for r in record if r[1] == k]) for k in
                            sorted({r[1] for r in record})}
                row[label] = {'byte': stats([r[0] for r in record]), 'by_reads': by_reads,
                              'cold_first_byte': stats([c[0] for c in cold])}
                if parts is not None:
                    row[label]['components'] = {k: stats(v) for k, v in parts.items()}
            table[name] = row
        report['threads'][str(threads)] = table
    torch.set_num_threads(1)
    report['temporary_tensor_peak_bytes_by_depth'] = temporary_bytes(native)
    report['tensor_share'] = tensor_share(make_native, loads['mixed'][0])
    report['peak_rss_mb'] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
    return report


def private_bytes(swarm, drone) -> dict:
    s = swarm.states[drone]
    size = lambda t: t.numel() * t.element_size()                                    # noqa: E731
    return {'bank': size(s.bank.state), 'directory': size(s.bank.tags) + size(s.bank.age),
            'orientation': sum(size(t) for t in s.state.cells) + sum(size(t) for t in s.state.tails if t is not None),
            'table_copy': size(s.table.keys) + size(s.table.mask) + size(s.table.pages) + size(s.pages)}


def swarm(args) -> dict:
    torch.set_num_threads(args.threads)
    tower, _ = experiments.load(args.cache, args.arm, args.seed, args.r13)
    served(tower)
    size, ticks = args.size, args.ticks
    kinds = (('local', {}), ('lookup', {}), ('tchain', {'depths': (4,), 'ask_rate': 0.2}), ('register_lookup', {}),
             ('movedq', {'ask_rate': 0.2}), ('equal', {'ask_rate': 0.2}))
    episodes = [tasks.make(kinds[i % len(kinds)][0], 80_000 + i, 1, length=ticks + 2, **kinds[i % len(kinds)][1])
                for i in range(size)]
    base_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    runtime = native_session.NativeSwarm(tower, capacity=size + 4)
    drones = [runtime.create(ep.pages[0], int(ep.x[0, 0])) for ep in episodes]
    private = private_bytes(runtime, drones[0])
    latencies, engaged, reads, wall0 = [], 0, 0, time.perf_counter()
    for tick in range(ticks):
        start = time.perf_counter()
        step = runtime.prepare(drones)
        runtime.commit({d: step[d][0] for d in drones},
                       {d: int(ep.x[0, tick + 1]) for d, ep in zip(drones, episodes)})
        took = time.perf_counter() - start
        if tick >= 2:
            latencies += [took] * size
        engaged += sum(step[d][2]['engaged'] for d in drones)
        reads += sum(step[d][2]['reads'] for d in drones)
    wall = time.perf_counter() - wall0
    for d in drones:
        runtime.retire(d)
    return {'size': size, 'threads': args.threads, 'ticks': ticks, 'bytes': size * ticks,
            'bytes_per_s': round(size * ticks / wall, 1), 'warm_tick_latency': stats(latencies),
            'engaged_fraction': round(engaged / (size * ticks), 4), 'reads_per_byte': round(reads / (size * ticks), 3),
            'private_bytes_per_drone': private, 'peak_rss_mb': round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                                                                      / 1024, 1),
            'rss_before_drones_mb': round(base_rss / 1024, 1)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('command', choices=('single', 'swarm'))
    ap.add_argument('--cache', type=Path, required=True)
    ap.add_argument('--r13', type=Path, required=True)
    ap.add_argument('--arm', default='native')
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
    print(args.command, args.size if args.command == 'swarm' else '', 'done', flush=True)


if __name__ == '__main__':
    main()
