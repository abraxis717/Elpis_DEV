#!/usr/bin/env python3
"""R11H: scheduling under open-loop, mixed-route and overload load, against the R10 commit.

    python -B tools/scheduler_study.py          # -> evidence/R11/adaptive_scheduler.json

Every cell runs in its own process (the R10 commit from a temporary worktree):

* ``capacity``      closed-loop rate of ``n`` drones requesting one byte per round;
* ``open_loop``     Poisson arrivals at a fraction of that capacity, homogeneous direct bytes; latency
                    split into queue wait and the rest, collector pauses recorded. Closed-loop rounds batch
                    better than spread arrivals, so the sustainable open-loop capacity is lower: the highest
                    throughput measured under overload, at 50% and 80% of which further cells run;
* ``mixed``         direct requests while other drones run evidence recurrence continuously (head-of-line
                    blocking), and refined/adaptive mixes;
* ``resident``      many resident drones with only some active each round (1 to 1024 resident);
* ``workload``      at half the R10 capacity: bursty arrivals, intermittent observations, unequal context
                    lengths and drones created and retired during execution;
* ``overload``      arrivals above capacity with short queues: refusals and bounded latency.

Each open-loop cell splits the time spent inside ``step`` into kernel execution, publication (resuming the
drones' programs) and the rest (selection and bookkeeping): the scheduling overhead per completed byte.
Every cell but the capacity runs ``--repeats`` times in rotating variant order and reports the run with
the median latency or throughput (every run's figures are kept). The harness releases each request as it completes, so it
adds no live objects for the cyclic collector to traverse.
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


class Ledger:
    """Open requests per drone slot, replaced by compact records as they complete."""

    def __init__(self):
        self.open: dict = collections.defaultdict(collections.deque)
        self.records: list = []                    # (arrival, finished, waited, drone, state, tag)

    def add(self, slot, at: float, request, tag: str = '') -> None:
        self.open[slot].append((at, request, tag))

    def sweep(self) -> None:
        for queue in self.open.values():           # one drone's requests complete in order
            while queue and queue[0][1].done():
                at, r, tag = queue.popleft()
                self.records.append((at, r.finished, r.waited, r.drone, r.state, tag))

    def outstanding(self) -> bool:
        return any(self.open.values())


def drive(rt, ids, schedule: list, make, meter: dict | None = None) -> tuple:
    """Submit ``schedule`` (time, drone index) open loop and dispatch until done; ``make(rt, id, k)``
    returns ``(request, tag)``. Returns (completion records, refusals, wall seconds)."""
    from elpis_unified.swarm.runtime import Backpressure
    ledger, refused, i = Ledger(), 0, 0
    start = time.perf_counter()
    while i < len(schedule) or rt.busy():
        now = time.perf_counter() - start
        while i < len(schedule) and schedule[i][0] <= now:
            at, k = schedule[i]
            i += 1
            try:
                ledger.add(k, start + at, *make(rt, ids[k], k))
            except Backpressure:
                refused += 1
        begin = time.perf_counter()
        executed = rt.step()
        if meter is not None:
            meter['step'] = meter.get('step', 0.0) + time.perf_counter() - begin
        if executed:
            ledger.sweep()
        elif i < len(schedule):
            time.sleep(min(max(schedule[i][0] - (time.perf_counter() - start), 0.0), 5e-5))
    ledger.sweep()
    return ledger.records, refused, time.perf_counter() - start


def outcome(records, refused, wall, rt, deadline_us=DEADLINE_US) -> dict:
    done = [x for x in records if x[4] == 'done']
    latency = [finished - at for at, finished, *_ in done]
    per_drone = collections.defaultdict(list)
    for at, finished, _, drone, _, _ in done:
        per_drone[drone].append(finished - at)
    batches = collections.defaultdict(list)
    for kind, size, seconds, wait, apply in rt.batches:
        batches[kind].append((size, seconds))
    return {'offered': len(records) + refused, 'completed': len(done), 'refused': refused,
            'failed': sum(x[4] == 'failed' for x in records),
            'throughput': round(len(done) / wall, 1), 'latency': stats(latency),
            'queue_wait': stats([x[2] for x in done]),
            'deadline_missed_5ms': sum(x > deadline_us * 1e-6 for x in latency),
            'fairness_jain': jain([statistics.fmean(v) for v in per_drone.values()]),
            'batches': {k: {'dispatches': len(v), 'mean_size': round(statistics.fmean(s for s, _ in v), 2),
                            'mean_dispatch_us': round(statistics.fmean(s for _, s in v) * 1e6, 1)}
                        for k, v in batches.items()}}


def overheads(rt, meter: dict, completed: int) -> dict:
    """Per completed byte: kernel execution, publication and the remaining time inside ``step`` (µs)."""
    if not completed or len(rt.batches) == rt.batches.maxlen:        # the log wrapped: not attributable
        return {}
    execute = sum(row[2] for row in rt.batches)
    publish = sum(row[4] for row in rt.batches)
    return {'execute_us_per_byte': round(execute / completed * 1e6, 1),
            'publish_us_per_byte': round(publish / completed * 1e6, 1),
            'scheduling_us_per_byte': round((meter.get('step', 0.0) - execute - publish) / completed * 1e6, 1)}


def worker_open_loop(cfg: dict) -> dict:
    rt, ids = build(cfg)
    rng = random.Random(SEED)
    schedule = arrivals(cfg['rate'], len(ids), cfg.get('seconds', 6.0), rng)
    rt.batches.clear()
    meter: dict = {}
    with GcClock() as clock:
        rows, refused, wall = drive(rt, ids, schedule, lambda rt, d, k: (rt.act(d), ''), meter)
    out = outcome(rows, refused, wall, rt)
    out['collections'] = clock.note()
    out['per_drone_bytes_per_second'] = round(out['throughput'] / len(ids), 2)
    out['overhead'] = overheads(rt, meter, out['completed'])
    out['peak_rss'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    return out


def bursts(rate: float, n: int, seconds: float, rng: random.Random, on: float = 0.05, off: float = 0.1) -> list:
    """Poisson arrivals only during ``on`` seconds of every ``on + off``, at the same mean rate."""
    period = on + off
    squeezed = arrivals(rate * period / on, n, seconds * on / period, rng)
    return [(int(t / on) * period + t % on, k) for t, k in squeezed]


def worker_workload(cfg: dict) -> dict:
    """One open-loop workload at a fixed rate (see the module documentation)."""
    import torch
    kind = cfg['kind']
    torch.set_num_threads(cfg.get('threads', 4))
    rt = make_runtime(cfg.get('options', {}), cfg.get('config', 'core'))
    if hasattr(rt, 'warm_up'):
        rt.warm_up()
    n = cfg['n']
    groups = (32, 128, 512) if kind == 'unequal' else (32,)
    wanted = [specs(1, groups[i % len(groups)])[0] for i in range(n)]
    ids = rt.create_many(wanted)
    for _ in range(3):
        rt.run([rt.act(d) for d in ids])
    if kind == 'observations':
        rt.run([rt.observe(d, bytes(range(32, 48))) for d in ids])
    if cfg.get('settle') and hasattr(rt, 'settle'):
        rt.settle()
    rng, data = random.Random(SEED), random.Random(SEED + 1)
    seconds = cfg.get('seconds', 6.0)
    schedule = (bursts if kind == 'bursty' else arrivals)(cfg['rate'], n, seconds, rng)
    churn = {'created': 0, 'retired': 0, 'create_ms': []}
    last: dict = {}
    state = {'next': time.perf_counter() + 0.05, 'slot': 0}

    def make(rt, d, k):
        if kind == 'observations' and data.random() < 0.01:   # a 16-byte ingest costs about 16 bytes, unbatched
            return rt.observe(d, bytes(data.randrange(32, 127) for _ in range(16))), 'observe'
        if kind == 'churn' and time.perf_counter() >= state['next']:
            state['next'] += 0.05
            slot = state['slot'] = (state['slot'] + 7) % n
            old = ids[slot]
            if old in last and last[old].done():               # retire an idle drone, admit a new one
                rt.retire(old)
                begin = time.perf_counter()
                ids[slot] = rt.create(**wanted[slot])
                churn['create_ms'].append((time.perf_counter() - begin) * 1e3)
                churn['retired'] += 1
                churn['created'] += 1
                if slot == k:
                    d = ids[slot]
        request = rt.act(d)
        last[d] = request
        return request, ''
    rt.batches.clear()
    meter: dict = {}
    with GcClock() as clock:
        rows, refused, wall = drive(rt, ids, schedule, make, meter)
    out = outcome([x for x in rows if not x[5]], refused, wall, rt)
    if kind == 'observations':
        out['observations'] = outcome([x for x in rows if x[5]], 0, wall, rt)
        for key in ('batches', 'fairness_jain'):
            out['observations'].pop(key)
    if kind == 'churn':
        times = sorted(churn.pop('create_ms'))
        churn['create_p50_ms'] = round(times[len(times) // 2], 3) if times else None
        out['churn'] = {**churn, 'resident_at_end': len(rt.drones)}
    out['context_pages'] = list(groups)
    out['collections'] = clock.note()
    out['per_drone_bytes_per_second'] = round(out['throughput'] / n, 2)
    out['overhead'] = overheads(rt, meter, out['completed'])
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
    heavy_ledger, light_ledger, refused, i = Ledger(), Ledger(), 0, 0

    def submit_heavy(d):
        kwargs = {} if route == 'recurrent' else {'prefix': pages[rng.randrange(len(pages)), :24]}
        active[d] = rt.act(d, route, **kwargs)
        heavy_ledger.add(d, time.perf_counter(), active[d])
    for d in heavy:
        submit_heavy(d)
    rt.batches.clear()
    with GcClock() as clock:
        start = time.perf_counter()
        while i < len(schedule) or light_ledger.outstanding():
            now = time.perf_counter() - start
            while i < len(schedule) and schedule[i][0] <= now:
                at, k = schedule[i]
                i += 1
                try:
                    light_ledger.add(k, start + at, rt.act(light[k]))
                except Backpressure:
                    refused += 1
            for d in heavy:
                if active[d].done() and i < len(schedule):
                    submit_heavy(d)
            if rt.step():
                light_ledger.sweep()
                heavy_ledger.sweep()
        wall = time.perf_counter() - start
    rt.run()
    heavy_ledger.sweep()
    out = {'light': outcome(light_ledger.records, refused, wall, rt),
           'heavy': outcome(heavy_ledger.records, 0, wall, rt),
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
           'resident': worker_resident, 'workload': worker_workload}


def run(section: str, cfg: dict, tree: Path) -> dict:
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(str(tree / p) for p in PATHS), PYTHONDONTWRITEBYTECODE='1')
    proc = subprocess.run([sys.executable, '-B', __file__, '--worker', json.dumps({'section': section, **cfg})],
                          capture_output=True, text=True, cwd=str(ROOT), env=env, timeout=1800)
    if proc.returncode:
        return {'config': cfg, 'error': (proc.stdout + proc.stderr)[-3000:]}
    return {'config': cfg, **json.loads(proc.stdout.strip().splitlines()[-1])}


def brief(row: dict) -> dict:
    """The headline figures of one run, kept for every repeat."""
    if 'error' in row:
        return {'error': row['error'][-300:]}
    if 'light' in row:
        return {'light_p50_ms': row['light']['latency'].get('p50_ms'),
                'light_p99_ms': row['light']['latency'].get('p99_ms'),
                'heavy_per_second': row['heavy'].get('throughput'),
                'heavy_max_ms': row['heavy']['latency'].get('max_ms')}
    if 'bytes_per_second' in row:
        return {'bytes_per_second': row['bytes_per_second'], 'p99_ms': row.get('latency', {}).get('p99_ms')}
    return {'throughput': row.get('throughput'), 'p50_ms': row.get('latency', {}).get('p50_ms'),
            'p99_ms': row.get('latency', {}).get('p99_ms'), 'completed': row.get('completed'),
            'refused': row.get('refused')}


def repeated(section: str, variants: list, repeats: int, metric) -> list:
    """Run every ``(name, tree, config)`` variant ``repeats`` times in rotating order and report, per variant,
    the run with the median ``metric``."""
    runs: dict = {name: [] for name, _, _ in variants}
    for k in range(repeats):
        shift = k % len(variants)
        for name, tree, cfg in variants[shift:] + variants[:shift]:
            runs[name].append(run(section, cfg, tree))
    out = []
    for name, _, _ in variants:
        rows = sorted((r for r in runs[name] if 'error' not in r), key=metric) or runs[name]
        out.append({**rows[len(rows) // 2], 'variant': name, 'runs': [brief(r) for r in runs[name]]})
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--worker', default=None)
    parser.add_argument('--start', default=None, help='a checkout of the R10 commit (default: a temporary worktree)')
    parser.add_argument('--repeats', type=int, default=3)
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
                rate = round(base * load, 1)
                cells = repeated('open_loop', [(name, trees[tree], {'n': n, 'threads': 4, 'rate': rate, **extra})
                                               for name, (tree, extra) in variants.items()], args.repeats,
                                 lambda r: r['latency']['p99_ms'])
                for cell in cells:
                    cell['load_of_r10_capacity'] = load
                    report['open_loop'].append(cell)
                    print(json.dumps({'open_loop': load, 'variant': cell['variant'], 'runs': cell['runs']}),
                          flush=True)
            sustainable = max(c['throughput'] for c in report['open_loop'] if c['load_of_r10_capacity'] == 1.2)
            report['sustainable_capacity'] = sustainable
            report['open_loop_sustainable'] = []
            for load in (0.5, 0.8):
                rate = round(sustainable * load, 1)
                cells = repeated('open_loop', [(name, trees[tree], {'n': n, 'threads': 4, 'rate': rate, **extra})
                                               for name, (tree, extra) in variants.items()], args.repeats,
                                 lambda r: r['latency']['p99_ms'])
                for cell in cells:
                    cell['load_of_sustainable'] = load
                    report['open_loop_sustainable'].append(cell)
                    print(json.dumps({'open_loop_sustainable': load, 'variant': cell['variant'],
                                      'runs': cell['runs']}), flush=True)
            report['mixed'] = []
            for route, config in (('recurrent', 'evidence'), ('refined', 'evidence'), ('adaptive', 'evidence')):
                variants_mixed = [('r10', ('r10', {})), ('r11_unsplit', ('r11', {'options': {
                        'split_hops': False}, 'settle': True})), ('r11', ('r11', {'settle': True}))]
                if route == 'recurrent':                # the interactive share is a latency/throughput choice
                    variants_mixed += [(f'r11_share{k}', ('r11', {'options': {'interactive_per_bulk': k},
                                                                  'settle': True})) for k in (1, 4)]
                cells = repeated('mixed', [(name, trees[tree], {'n': 24, 'heavy': 8, 'route': route,
                                                                'config': config, 'threads': 4,
                                                                'rate': round(base * 0.2, 1), 'pages': 128,
                                                                **extra})
                                           for name, (tree, extra) in variants_mixed], args.repeats,
                                 lambda r: r['light']['latency']['p99_ms'])
                for cell in cells:
                    report['mixed'].append(cell)
                    print(json.dumps({'mixed': route, 'variant': cell['variant'], 'runs': cell['runs']}), flush=True)
            report['resident'] = [repeated('resident', [('r11', ROOT, {'n': resident, 'active': active, 'threads': 4,
                                                                      'settle': True})], args.repeats,
                                           lambda r: r['bytes_per_second'])[0]
                                  for resident in (1, 16, 64, 128, 256, 512, 1024)
                                  for active in sorted({max(1, resident // 4), max(1, resident // 2), resident})]
            report['workload'] = []
            for kind in ('bursty', 'observations', 'unequal', 'churn'):
                for cell in repeated('workload', [(name, trees[tree], {'kind': kind, 'n': n, 'threads': 4,
                                                                       'rate': round(sustainable * 0.5, 1), **extra})
                                                  for name, (tree, extra) in (('r10', ('r10', {})),
                                                                              ('r11', ('r11', {'settle': True})))],
                                     args.repeats, lambda r: r['latency']['p99_ms']):
                    cell['kind'] = kind
                    report['workload'].append(cell)
                    print(json.dumps({'workload': kind, 'variant': cell['variant'], 'runs': cell['runs']}),
                          flush=True)
            report['overload'] = repeated(
                'open_loop', [(name, trees[tree], {'n': n, 'threads': 4, 'rate': round(base * 1.5, 1),
                                                   **{**extra, 'options': dict(extra.get('options', {}),
                                                                               queue_limit=2, max_pending=128)}})
                              for name, (tree, extra) in variants.items()], args.repeats,
                lambda r: r['completed'])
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
