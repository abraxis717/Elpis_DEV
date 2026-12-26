#!/usr/bin/env python3
"""R10F/G/H/I: scaling, context memory, workloads, dispatch policies and single-drone latency of the
swarm runtime.

    python -B tools/swarm_benchmark.py                       # -> evidence/R10/swarm_benchmark.json
    python -B tools/swarm_benchmark.py --sections scaling    # a subset
    python -B tools/swarm_benchmark.py --worker '{...}'      # one fresh-process measurement

Latency in a synchronous round is completion minus the round start (every
active drone requests at once, as in the baseline). Open-loop latency is
completion minus the scheduled Poisson arrival. CPU wall clock on this host.
"""
from __future__ import annotations

import argparse
import collections
import gc
import json
import random
import resource
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEED = 40001
COUNTS = (1, 2, 4, 8, 16, 32, 64, 128, 256)


def memory() -> dict:
    page = resource.getpagesize()
    with open('/proc/self/statm') as f:
        rss = int(f.read().split()[1]) * page
    pss = None
    try:
        with open('/proc/self/smaps_rollup') as f:
            pss = next(int(line.split()[1]) * 1024 for line in f if line.startswith('Pss:'))
    except (OSError, StopIteration):
        pass
    return {'rss': rss, 'pss': pss, 'peak': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024}


def pct(values, q):
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(round(q * (len(ordered) - 1))))]


def stats(seconds) -> dict:
    if not seconds:
        return {'n': 0}
    us = [s * 1e6 for s in seconds]
    return {'n': len(us), 'p50_us': round(pct(us, .5), 1), 'p95_us': round(pct(us, .95), 1),
            'p99_us': round(pct(us, .99), 1), 'max_us': round(max(us), 1), 'mean_us': round(sum(us) / len(us), 1)}


def jain(values) -> float:
    return round(sum(values) ** 2 / (len(values) * sum(v * v for v in values)), 4) if values else 1.0


def context(pages: int, seed: int):
    import torch
    g = torch.Generator().manual_seed(seed)
    return torch.randint(32, 127, (pages, 32), dtype=torch.uint8, generator=g)


def tower_config(name: str):
    from elpis_unified import EvidenceRefinerConfig, ExpertConfig, TowerConfig
    from elpis_unified.config import EXPERT_SITES
    return {'core': lambda: TowerConfig(), 'evidence': lambda: TowerConfig(evidence=EvidenceRefinerConfig()),
            'full': lambda: TowerConfig.full(),
            'experts': lambda: TowerConfig(experts=ExpertConfig(sites=EXPERT_SITES))}[name]()


def sealed(config, plan=False):
    from elpis_unified import UnifiedTower
    tower = UnifiedTower(config).eval().requires_grad_(False)
    tower.authority.capture()
    if plan:
        tower.install_inference_plan()
    return tower


def runtime_for(cfg: dict):
    from elpis_unified.swarm.runtime import RuntimeConfig, SwarmRuntime
    mode = cfg.get('mode', 'exact')
    options = {'exact': mode == 'exact', 'graph': 'compiled' if mode == 'compiled' else 'auto',
               'policy': cfg.get('policy', 'opportunistic'), 'max_delay_us': cfg.get('max_delay_us', 500.0),
               'queue_limit': cfg.get('queue_limit', 64), 'freeze_heap': cfg.get('freeze', False)}
    tower = sealed(tower_config(cfg.get('config', 'core')))
    rt = SwarmRuntime(tower, RuntimeConfig(**options))
    start = time.perf_counter()
    rt.kernels.warm_up()
    return rt, time.perf_counter() - start


def specs_for(n: int, pages: int, identical: bool, seed: int = SEED) -> list:
    out = []
    for i in range(n):
        ctx = context(pages, seed if identical else seed + i)
        out.append(dict(pages=ctx, prefix=ctx.reshape(-1)[:64]))
    return out


def batch_stats(rt, rounds: int) -> dict:
    if not rt.batches:
        return {}
    by = collections.defaultdict(list)
    for kind, size, execute, wait, apply_ in rt.batches:
        by[kind].append((size, execute, wait, apply_))
    out = {kind: {'batches': len(v), 'mean_size': round(sum(x[0] for x in v) / len(v), 2),
                  'execute_us_p50': round(pct([x[1] for x in v], .5) * 1e6, 1),
                  'wait_us_p50': round(pct([x[2] for x in v], .5) * 1e6, 1),
                  'wait_us_p99': round(pct([x[2] for x in v], .99) * 1e6, 1),
                  'apply_us_p50': round(pct([x[3] for x in v], .5) * 1e6, 1)} for kind, v in by.items()}
    out['padding_overhead'] = 0.0                     # ragged work is never padded: groups share one shape
    out['kernel_seconds_per_round'] = round(sum(x[1] for v in by.values() for x in v) / max(rounds, 1), 6)
    return out


def rounds(rt, ids, active: int, count: int, *, policy='direct') -> dict:
    """``count`` synchronous rounds in which the first ``active`` drones request one byte each."""
    rt.batches.clear()
    completion, per_drone = [], collections.defaultdict(list)
    started = time.perf_counter()
    for _ in range(count):
        at = time.perf_counter()
        requests = [rt.act(d, policy) for d in ids[:active]]
        rt.run(requests)
        for d, r in zip(ids, requests):
            r.result()
            completion.append(r.finished - at)
            per_drone[d].append(r.finished - at)
    wall = time.perf_counter() - started
    rate = active * count / wall
    return {'active': active, 'rounds': count, 'completion': stats(completion), 'bytes_per_second': round(rate, 1),
            'per_drone_bytes_per_second': round(rate / active, 2), 'round_ms_mean': round(wall / count * 1e3, 3),
            'fairness_jain': jain([statistics.fmean(v) for v in per_drone.values()]),
            'scheduler_overhead_us_per_byte': round((wall - sum(b[2] for b in rt.batches)) / (active * count) * 1e6, 1),
            'batches': batch_stats(rt, count), 'memory_after': memory()}


def temporary_bytes(rt, ids) -> dict:
    """Peak live and total allocator bytes of one full round (torch profiler)."""
    import torch
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], profile_memory=True) as prof:
        rt.run([rt.act(d) for d in ids])
    live = peak = allocated = 0
    for e in sorted((e for e in prof.profiler.kineto_results.events() if e.name() == '[memory]'),
                    key=lambda e: e.start_ns()):
        live += e.nbytes()
        allocated += max(e.nbytes(), 0)
        peak = max(peak, live)
    return {'peak_live_bytes': peak, 'allocated_bytes': allocated}


def worker_scaling(cfg: dict) -> dict:
    import torch
    torch.set_num_threads(cfg.get('threads', 4))
    out = {'config': cfg, 'memory_before_runtime': memory()}
    rt, warm = runtime_for(cfg)
    out['warm_up_seconds'] = round(warm, 3)
    out['memory_runtime'] = memory()
    n = cfg['n']
    specs = specs_for(n, cfg.get('pages', 32), cfg.get('identical', True))
    start = time.perf_counter()
    ids = rt.create_many(specs)
    out['creation_seconds'] = round(time.perf_counter() - start, 4)
    out['creation_ms_per_drone'] = round((time.perf_counter() - start) / n * 1e3, 3)
    single = time.perf_counter()
    extra = rt.create(specs[0]['pages'], specs[0]['prefix'])
    out['single_creation_ms'] = round((time.perf_counter() - single) * 1e3, 3)
    rt.retire(extra)
    gc.collect()
    out['memory_idle'] = memory()
    count = max(32, min(512, 8192 // n))
    rounds(rt, ids, n, 2)
    out['partial'] = rounds(rt, ids, max(1, n // 4), count)
    out['full'] = rounds(rt, ids, n, count)
    if n <= 64 and cfg.get('mode', 'exact') == 'exact':
        out['temporary'] = temporary_bytes(rt, ids)
    retire = []
    for d in ids:
        start = time.perf_counter()
        rt.retire(d)
        retire.append(time.perf_counter() - start)
    out['retirement'] = stats(retire)
    gc.collect()
    out['memory_after_retirement'] = memory()
    return out


def worker_policies(cfg: dict) -> dict:
    """Open-loop Poisson arrivals at ``rate`` requests per second in total."""
    import torch
    torch.set_num_threads(4)
    from elpis_unified.swarm.runtime import Backpressure
    rt, _ = runtime_for(cfg)
    n, duration = cfg['n'], cfg.get('duration', 4.0)
    ids = rt.create_many(specs_for(n, 32, True))
    for _ in range(3):
        rt.run([rt.act(d) for d in ids])
    rng = random.Random(SEED)
    per = cfg['rate'] / n
    arrivals = []
    for d in ids:
        t = rng.expovariate(per)
        while t < duration:
            arrivals.append((t, d))
            t += rng.expovariate(per)
    arrivals.sort()
    rt.batches.clear()
    submitted, dropped, i = [], 0, 0
    start = time.perf_counter()
    while i < len(arrivals) or rt.busy() or any(not r.done() for _, r in submitted[-n:]):
        now = time.perf_counter() - start
        while i < len(arrivals) and arrivals[i][0] <= now:
            at, d = arrivals[i]
            i += 1
            try:
                submitted.append((at, rt.act(d)))
            except Backpressure:
                dropped += 1
        if not rt.step() and i < len(arrivals):
            time.sleep(min(max(arrivals[i][0] - (time.perf_counter() - start), 0.0), 5e-5))
    wall = time.perf_counter() - start
    latency = [r.finished - (start + at) for at, r in submitted if r.state == 'done']
    per_drone = collections.defaultdict(list)
    for at, r in submitted:
        if r.state == 'done':
            per_drone[r.drone].append(r.finished - (start + at))
    return {'config': cfg, 'offered': len(arrivals), 'completed': len(latency), 'dropped': dropped,
            'throughput': round(len(latency) / wall, 1), 'latency': stats(latency),
            'queue_wait': stats([r.waited for _, r in submitted if r.state == 'done']),
            'fairness_jain': jain([statistics.fmean(v) for v in per_drone.values()]), 'batches': batch_stats(rt, 1)}


def worker_workload(cfg: dict) -> dict:
    """Heterogeneous routes and depths, intermittent observations, unequal contexts, churn or temporal load."""
    import torch
    torch.set_num_threads(4)
    from elpis_unified.swarm.temporal import TemporalExecutor
    from elpis_unified.temporal import TemporalChannel
    kind, n, count = cfg['kind'], cfg['n'], cfg.get('rounds', 40)
    rt, _ = runtime_for(cfg)
    rng = random.Random(SEED)
    pages = [context((16, 64, 256)[i % 3] if kind == 'unequal' else 32, SEED + (i if kind == 'unequal' else 0))
             for i in range(n)]
    channels = [TemporalChannel(torch.randn(512, generator=torch.Generator().manual_seed(i))) for i in range(n)]
    executor = TemporalExecutor() if kind == 'temporal' else None
    ids = rt.create_many([dict(pages=p, prefix=p.reshape(-1)[:64], temporal=c if kind == 'temporal' else None)
                          for p, c in zip(pages, channels)])
    for _ in range(3):
        rt.run([rt.act(d) for d in ids])
    rt.batches.clear()
    latency, by_route, committed, created, rss = [], collections.defaultdict(list), 0, 0, []
    started = time.perf_counter()
    for step in range(count):
        at = time.perf_counter()
        requests = []
        for k, d in enumerate(ids):
            if kind in ('idle', ) and k % 4:
                continue
            if kind in ('observe', 'unequal') and rng.random() < 0.1:
                requests.append(('observe', rt.observe(d, bytes(rng.randrange(32, 127)
                                                                for _ in range(rng.randrange(16, 65))))))
                continue
            policy, kwargs = 'direct', {}
            if kind == 'routes':
                policy = rng.choices(('direct', 'refined', 'adaptive', 'recurrent'), (50, 20, 15, 15))[0]
                if policy == 'recurrent':
                    kwargs['hops'] = rng.randrange(1, 5)
                elif policy != 'direct':
                    kwargs['prefix'] = pages[k][rng.randrange(len(pages[k])), :24]
            requests.append((policy, rt.act(d, policy, **kwargs)))
        if executor is not None:
            for channel in channels:
                executor.submit(channel, rng.gauss(0, 1))
        rt.run([r for _, r in requests])
        for route, r in requests:
            r.result()
            latency.append(r.finished - at)
            by_route[route].append(r.finished - at)
            committed += route != 'observe'
        if kind == 'churn':
            for k in rng.sample(range(len(ids)), 4):
                rt.retire(ids[k])
                ids[k] = rt.create(pages[k], pages[k].reshape(-1)[:64])
                created += 1
            if step % 10 == 0:
                gc.collect()
                rss.append(memory()['rss'])
    wall = time.perf_counter() - started
    out = {'config': cfg, 'bytes_per_second': round(committed / wall, 1), 'latency': stats(latency),
           'latency_by_route': {k: stats(v) for k, v in by_route.items()}, 'batches': batch_stats(rt, count),
           'context_pool': rt.pool.note(), 'memory': memory()}
    if kind == 'churn':
        out['drones_created'] = created
        out['rss_every_10_rounds'] = rss
    if executor is not None:
        executor.drain()
        executor.close()
        out['temporal'] = executor.note()
    return out


def worker_context(cfg: dict) -> dict:
    """Memory of ``n`` drones holding ``pages``-page contexts, identical or distinct, before and after
    each drone appends its own 64 bytes (and, for evidence, builds its address bank)."""
    import torch
    torch.set_num_threads(4)
    from elpis_unified.swarm.ownership import analyse
    rt, _ = runtime_for(cfg)
    n, pages = cfg['n'], cfg['pages']
    warm = rt.create(context(pages, SEED - 1), context(pages, SEED - 1).reshape(-1)[:64])
    if rt.tower.evidence is not None:
        rt.run([rt.act(warm, 'recurrent')])
    rt.retire(warm)
    gc.collect()

    def measure(before: dict) -> dict:
        gc.collect()
        now = memory()
        roots = {f'drone{i}': [rt.drones[i].session, rt.drones[i].session.model.resident] for i in ids}
        report = analyse([rt.tower], roots)
        private = list(report['private_bytes_per_drone'].values())
        return {'rss_delta_bytes': now['rss'] - before['rss'],
                'rss_per_drone': round((now['rss'] - before['rss']) / n),
                'private_bytes_per_drone_mean': round(sum(private) / n),
                'private_bytes_per_drone_max': max(private),
                'shared_between_drones_bytes': report['shared_between_drones_bytes'],
                'bytes_by_path': dict(list(report['private_and_shared_bytes_by_path'].items())[:10]),
                'context_pool': rt.pool.note()}

    specs = specs_for(n, pages, cfg['identical'])
    before = memory()
    start = time.perf_counter()
    ids = rt.create_many(specs)
    out = {'config': cfg, 'creation_ms_per_drone': round((time.perf_counter() - start) / n * 1e3, 3)}
    del specs
    for d in ids:                                              # a few actions so every drone is live
        rt.act(d)
    rt.run()
    out['created'] = measure(before)
    if rt.tower.evidence is not None:
        for d in ids:
            rt.drones[d].session.materialize_evidence()
        out['with_address_banks'] = measure(before)
    for k, d in enumerate(ids):                                # every drone diverges
        rt.observe(d, bytes(33 + (k * 7 + j) % 94 for j in range(64)))
    rt.run()
    out['after_divergent_append'] = measure(before)
    out['raw_context_bytes_per_drone'] = pages * 32
    return out


def worker_latency(cfg: dict) -> dict:
    """Single-drone complete byte and Observe publication, per execution variant.

    All variants are built first and then measured in alternating blocks, so drift of the host
    affects them alike."""
    import torch
    torch.set_num_threads(cfg.get('threads', 4))
    from elpis_unified.session import TowerSession
    ctx = context(128, SEED)
    stream = ctx.reshape(-1).tolist() * 8
    variants, weight, notes = {}, {}, {}

    def add(name, fn, blocks=1.0):
        variants[name], weight[name] = fn, blocks

    for label, plan in (('reference_canonical', False), ('reference_traced_plan', True)):
        session = TowerSession(sealed(tower_config('core'), plan), specialized=plan)
        session.admit_initial(ctx, ctx.reshape(-1)[:64])
        feed = iter(stream)

        def act(session=session, feed=feed):
            ticket, _, _ = session.hypothesize('direct')
            session.commit(ticket, torch.tensor([[next(feed)]]))
        add(label, act)
    runtimes = {}
    for mode in cfg.get('modes', ('exact', 'fast', 'compiled')):
        rt, warm = runtime_for({'mode': mode, 'config': 'core'})
        d = rt.create(ctx, ctx.reshape(-1)[:64])
        feed = iter(stream)
        add(f'swarm_{mode}', lambda rt=rt, d=d, feed=feed: rt.run([rt.act(d, byte=next(feed))]))
        add(f'swarm_{mode}_observe_64_bytes', lambda rt=rt, d=d: rt.run([rt.observe(d, bytes(stream[:64]))]), 0.1)
        runtimes[mode] = (rt, d)
        notes[f'swarm_{mode}_warm_up_seconds'] = round(warm, 3)
    if 'exact' in runtimes:
        for label, config, accounting in (('evidence', 'evidence', True), ('full', 'full', True),
                                          ('experts', 'experts', True), ('experts_unaccounted', 'experts', False)):
            rt, _ = runtime_for({'mode': 'exact', 'config': config})
            if not accounting:
                rt.tower.experts.instrument = False            # usage statistics off; outputs unchanged
            d = rt.create(ctx, ctx.reshape(-1)[:64])
            add(f'swarm_{label}_direct', lambda rt=rt, d=d: rt.run([rt.act(d)]), 0.5)
            if label == 'evidence':
                add('swarm_evidence_recurrent', lambda rt=rt, d=d: rt.run([rt.act(d, 'recurrent')]), 0.1)
                add('swarm_evidence_refined', lambda rt=rt, d=d: rt.run([rt.act(d, 'refined', prefix=ctx[9, :24])]),
                    0.3)
    samples = collections.defaultdict(list)
    blocks, size = cfg.get('blocks', 12), cfg.get('block_size', 50)
    for _ in range(blocks):
        for name, fn in variants.items():
            for _ in range(3):
                fn()
            for _ in range(max(1, int(size * weight[name]))):
                start = time.perf_counter()
                fn()
                samples[name].append(time.perf_counter() - start)
    out = {'config': cfg, **notes}
    out.update({name: stats(v) for name, v in samples.items()})
    for mode, (rt, d) in runtimes.items():
        rt.batches.clear()
        for _ in range(200):
            rt.run([rt.act(d)])
        out[f'swarm_{mode}_kernels'] = batch_stats(rt, 200)
    out['memory'] = memory()
    return out

WORKERS = {'scaling': worker_scaling, 'policies': worker_policies, 'workload': worker_workload,
           'latency': worker_latency, 'context': worker_context}


def run(section: str, cfg: dict) -> dict:
    proc = subprocess.run([sys.executable, '-B', __file__, '--worker', json.dumps({'section': section, **cfg})],
                          capture_output=True, text=True, cwd=str(ROOT), timeout=3600)
    if proc.returncode:
        return {'config': cfg, 'error': (proc.stdout + proc.stderr)[-3000:]}
    return json.loads(proc.stdout.strip().splitlines()[-1])


def matrix(section: str, result: dict) -> list:
    if section == 'scaling':
        cells = [{'n': n, 'identical': True} for n in COUNTS] + [{'n': n, 'identical': False} for n in COUNTS]
        cells += [{'n': n, 'identical': True, 'mode': m} for m in ('fast', 'compiled') for n in COUNTS]
        cells += [{'n': n, 'identical': True, 'freeze': True} for n in (16, 64, 256)]
        cells += [{'n': n, 'config': 'full'} for n in (1, 16, 64, 256)]
        cells += [{'n': n, 'config': 'experts'} for n in (1, 16, 64, 256)]
        cells += [{'n': n, 'config': 'evidence'} for n in (1, 16, 64, 256)]
        cells += [{'n': 64, 'pages': p, 'identical': i, 'config': 'evidence'} for p in (128, 512) for i in (True, False)]
        return cells
    if section == 'policies':
        capacity = result['capacity']
        cells = [{'n': 32, 'policy': policy, 'max_delay_us': delay, 'load': load, 'rate': round(capacity * load, 1)}
                 for load in (0.2, 0.5, 0.8, 1.2)
                 for policy, delay in (('immediate', 0), ('opportunistic', 0), ('bounded', 500), ('bounded', 3000))]
        return cells + [{'n': 32, 'policy': 'opportunistic', 'max_delay_us': 0, 'load': load, 'freeze': True,
                         'rate': round(capacity * load, 1)} for load in (0.2, 0.5, 0.8)]
    if section == 'context':
        cells = [{'n': n, 'pages': pages, 'identical': identical, 'config': config}
                 for config in ('core', 'evidence') for pages in (16, 128, 1024) for n in (16, 64)
                 for identical in (True, False)]
        return cells + [{'n': n, 'pages': 8192, 'identical': identical, 'config': 'evidence'}
                        for n in (1, 16) for identical in (True, False)]
    if section == 'workload':
        cells = [{'kind': kind, 'n': n, 'config': 'evidence' if kind == 'routes' else 'core'}
                 for kind in ('routes', 'observe', 'unequal', 'idle', 'temporal', 'churn') for n in (8, 64)]
        return cells + [{'kind': 'routes', 'n': 64, 'config': 'evidence', 'policy': 'immediate'},
                        {'kind': 'churn', 'n': 64, 'config': 'core', 'rounds': 400}]
    return [{'blocks': 12, 'block_size': 50}, {'blocks': 12, 'block_size': 50, 'threads': 1, 'modes': ['exact']}]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--worker', default=None)
    parser.add_argument('--sections', default='latency,scaling,context,policies,workload')
    parser.add_argument('--out', default=str(ROOT / 'evidence' / 'R10' / 'swarm_benchmark.json'))
    args = parser.parse_args(argv)
    if args.worker is not None:
        cfg = json.loads(args.worker)
        print(json.dumps(WORKERS[cfg.pop('section')](cfg)))
        return 0
    sys.path.insert(0, str(ROOT / 'qualification'))
    from harness import environment, git_head
    out = Path(args.out)
    previous = json.loads(out.read_text()) if out.is_file() else {}
    report = {'schema': 'elpis-swarm-benchmark/1', 'environment': environment(), 'git': git_head(),
              'sections': previous.get('sections', {})}
    for section in args.sections.split(','):
        result = report['sections'].setdefault(section, {})
        if section == 'policies':                       # offered load relative to the closed-loop capacity
            probe = run('scaling', {'n': 32})
            result['capacity'] = probe.get('full', {}).get('bytes_per_second', 1000.0)
        result.update(environment=environment(), git=git_head(), cells=[])
        for cfg in matrix(section, result):
            cell = run(section, cfg)
            result['cells'].append(cell)
            summary = cell.get('error', '')[-300:] or json.dumps(
                {k: cell.get(k) for k in ('bytes_per_second', 'throughput') if k in cell}
                or {k: cell[k].get('p50_us') for k in cell if isinstance(cell.get(k), dict) and 'p50_us' in cell[k]}
                or {'bps': cell.get('full', {}).get('bytes_per_second'),
                    'p50': cell.get('full', {}).get('completion', {}).get('p50_us'),
                    'rss_mib': cell.get('memory_idle', {}).get('rss', 0) >> 20})
            print(section, json.dumps(cfg), summary, flush=True)
            out.parent.mkdir(parents=True, exist_ok=True)             # a partial run keeps its cells
            out.write_text(json.dumps(report, indent=1) + '\n')
    print(f'wrote {out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
