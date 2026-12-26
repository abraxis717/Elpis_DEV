#!/usr/bin/env python3
"""R11I: divergent swarms over long shared contexts: memory scaling, integrity and latency.

    python -B tools/divergent_scaling.py          # -> evidence/R11/divergent_swarm_scaling.json

Each cell runs in its own process: ``n`` drones are admitted over one shared
``pages``-page context (address banks built), every drone appends its own bytes
(64 B; a sample appends up to 16 KiB more, repeatedly), a sample retrieves its own
pages through the carrier, recurs, forks, evicts and seals, then everything is
retired. Private bytes are measured structurally (an object held by one drone is
private) and cross-checked by ``swarm.ownership`` on small cells; RSS is the
process's. Distinct-context control cells bound what sharing saves.
"""
from __future__ import annotations

import argparse
import gc
import json
import random
import resource
import statistics
import subprocess
import sys
import time
import tracemalloc
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / p) for p in ('src', 'Tower/src', 'OODA/src', 'OODA/Hermes/src', 'UCB/src')]
SEED = 40001
APPENDS = (64, 256, 1024, 4096, 16384)
TEN_MIB_PAGES = 327680 - 2048            # capacity minus room for the appends


def rss() -> int:
    with open('/proc/self/statm') as f:
        return int(f.read().split()[1]) * resource.getpagesize()


def pages_of(count: int, seed: int):
    import torch
    g = torch.Generator().manual_seed(seed)
    return torch.randint(32, 127, (count, 32), dtype=torch.uint8, generator=g)


def own_bytes(drone: int, step: int, size: int) -> bytes:
    rng = random.Random(SEED + 100003 * drone + step)
    return bytes(rng.randrange(128, 256) for _ in range(size))      # bytes no admitted page contains


def stats(seconds: list) -> dict:
    s = sorted(seconds)
    if not s:
        return {'n': 0}
    return {'n': len(s), 'p50_ms': round(statistics.median(s) * 1e3, 3), 'max_ms': round(s[-1] * 1e3, 3)}


def held(rt, drone_id):
    """``{id: (bytes, kind)}`` of the storage one drone references."""
    session = rt.drones[drone_id].session
    carrier = session.model.resident
    out = {}

    def add(obj, size, kind):
        out[id(obj)] = (size, kind)

    def tensor_bytes(t):
        return t.numel() * t.element_size()
    for block in carrier.blocks:
        add(block, sum(tensor_bytes(t) for t in block.tensors()), 'pages_and_keys')
    for directory, _, _ in carrier.directories:
        add(directory, directory.cues.nbytes + directory.ids.nbytes, 'cue_directory')
    evidence = session.resident_evidence
    if evidence is not None:
        for segment in evidence.segments:
            add(segment, tensor_bytes(segment.bank), 'address_bank')
            for posts in segment.posts:
                add(posts, posts.nbytes, 'lexical_index')
        for group in evidence.groups:
            add(group, group.posts.nbytes, 'lexical_index')
    state = session._s
    for t in (*state.cells, *state.tails, session._h, getattr(state, 'history', None)):
        if t is not None:
            add(t, tensor_bytes(t), 'recurrent_state')
    add(session.recent, len(session.recent), 'recent_bytes')
    return out


def ownership(rt, ids) -> dict:
    holders: dict = {}
    for d in ids:
        for key, (size, kind) in held(rt, d).items():
            entry = holders.setdefault(key, [size, kind, set()])
            entry[2].add(d)
    private = {d: 0 for d in ids}
    split: dict = {}
    shared = 0
    for size, kind, who in holders.values():
        row = split.setdefault(kind, {'private': 0, 'shared': 0})
        if len(who) == 1:
            private[next(iter(who))] += size
            row['private'] += size
        else:
            shared += size
            row['shared'] += size
    values = list(private.values())
    return {'private_mean': round(sum(values) / len(values)), 'private_max': max(values), 'shared_bytes': shared,
            'by_kind': split, 'per_drone': private}


def summarize(report: dict) -> dict:
    return {k: v for k, v in report.items() if k != 'per_drone'}


def retrieves_own(rt, d, payload: bytes) -> bool:
    """The drone's carrier finds the page it appended, by its cue, and reads that page's byte."""
    import torch
    session = rt.drones[d].session
    carrier = session.model.resident
    page = torch.tensor(list(payload[:32]), dtype=torch.uint8)
    selected, code = carrier.read(rt.tower.harp, page[:24], session._h, generation=carrier.generation,
                                  requested=True, authority=rt.tower.authority)
    found = carrier.pages[selected:selected + 1][0]
    return bool(torch.equal(found, page)) and bool(torch.equal(code, carrier.codes[int(page[24])][None]))


def cannot_see(rt, d, payload: bytes) -> bool:
    import torch
    session = rt.drones[d].session
    carrier = session.model.resident
    page = torch.tensor(list(payload[:32]), dtype=torch.uint8)
    try:
        carrier.read(rt.tower.harp, page[:24], session._h, generation=carrier.generation, requested=True,
                     authority=rt.tower.authority)
    except LookupError:
        return True
    return False


def worker(cfg: dict) -> dict:
    import torch

    from elpis_unified import EvidenceRefinerConfig, TowerConfig, UnifiedTower
    from elpis_unified.swarm.runtime import RuntimeConfig, SwarmRuntime
    torch.set_num_threads(4)
    tower = UnifiedTower(TowerConfig(evidence=EvidenceRefinerConfig())).eval().requires_grad_(False)
    tower.authority.capture()
    rt = SwarmRuntime(tower, RuntimeConfig(capacity=4096))
    rt.warm_up()
    n, pages = cfg['n'], cfg['pages']
    distinct = cfg.get('distinct', False)
    base = None if distinct else pages_of(pages, SEED)
    gc.collect()
    start_rss = rss()
    out: dict = {'config': cfg}

    def specs():
        for k in range(n):
            context = pages_of(pages, SEED + 1 + k) if distinct else base
            yield dict(pages=context, prefix=context.reshape(-1)[:64])
    begin = time.perf_counter()
    ids = rt.create_many(list(specs()))
    out['admission_ms_per_drone'] = round((time.perf_counter() - begin) / n * 1e3, 3)
    begin = time.perf_counter()
    for d in ids:
        rt.drones[d].session.materialize_evidence()
    out['evidence_ms_per_drone'] = round((time.perf_counter() - begin) / n * 1e3, 3)
    for d in ids:
        rt.act(d)
    rt.run()
    gc.collect()
    admitted = ownership(rt, ids)
    out['admitted'] = {'rss_delta': rss() - start_rss, **summarize(admitted)}

    # every drone appends its own 64 bytes
    tracemalloc.start()
    traced = tracemalloc.get_traced_memory()[0]
    appends, payloads = [], {}
    for k, d in enumerate(ids):
        payloads[d] = own_bytes(k, 0, 64)
        begin = time.perf_counter()
        request = rt.observe(d, payloads[d])
        rt.run([request])
        appends.append(time.perf_counter() - begin)
        request.result()
    gc.collect()
    python_delta = tracemalloc.get_traced_memory()[0] - traced
    tracemalloc.stop()
    after = ownership(rt, ids)
    out['appended_64'] = {'rss_delta': rss() - start_rss, **summarize(after),
                          'python_bytes_per_drone': round(python_delta / n),
                          'incremental_private_per_drone': after['private_mean'] - out['admitted']['private_mean'],
                          'latency': stats(appends)}

    sample = ids[:min(n, 16)]
    integrity = {'own': all(retrieves_own(rt, d, payloads[d]) for d in sample),
                 'others_invisible': all(cannot_see(rt, d, payloads[e]) for d, e in zip(sample, sample[1:]))
                 if len(sample) > 1 else None}

    # repeated and larger appends on the sample: private growth per appended byte
    growth, total = [], 64
    base_private = sum(after['per_drone'][d] for d in sample) / len(sample)
    previous = base_private
    for step, size in enumerate(APPENDS, 1):
        for k, d in enumerate(sample):
            rt.run([rt.observe(d, own_bytes(k, step, size))])
        total += size
        now = ownership(rt, ids)
        mean = sum(now['per_drone'][d] for d in sample) / len(sample)
        growth.append({'size': size, 'appended_total': total, 'sample_private_mean': round(mean),
                       'increment': round(mean - previous), 'increment_per_byte': round((mean - previous) / size, 2)})
        previous = mean
    out['larger_appends'] = growth
    out['appended_bytes_per_sampled_drone'] = sum(APPENDS) + 64
    integrity['own_after_growth'] = all(retrieves_own(rt, d, payloads[d]) for d in sample)

    recurrent = []
    for d in sample[:8]:
        begin = time.perf_counter()
        rt.run([rt.act(d, 'recurrent')])
        recurrent.append(time.perf_counter() - begin)
    out['recurrent_latency'] = stats(recurrent)

    # fork, evict and seal
    forks, forked = [], []
    for d in sample[:4]:
        begin = time.perf_counter()
        forked.append(rt.fork(d))
        forks.append(time.perf_counter() - begin)
    out['fork_latency'] = stats(forks)
    for child in forked:
        rt.run([rt.observe(child, own_bytes(10_000 + child, 0, 64))])
    integrity['fork_sees_parent'] = all(retrieves_own(rt, c, payloads[d]) for c, d in zip(forked, sample))
    evictions = []
    for d in sample[:4]:
        session = rt.drones[d].session
        begin = time.perf_counter()
        session.evict_oldest(pages // 4)
        evictions.append(time.perf_counter() - begin)
    out['evict_latency'] = stats(evictions)
    integrity['own_after_eviction'] = all(retrieves_own(rt, d, payloads[d]) for d in sample[:4])
    integrity['fork_unaffected_by_eviction'] = all(len(rt.drones[c].session.model.resident.pages)
                                                   > len(rt.drones[d].session.model.resident.pages)
                                                   for c, d in zip(forked, sample))
    for d in sample:
        rt.drones[d].session.seal()
    out['integrity'] = integrity
    out['after_operations'] = {'rss_delta': rss() - start_rss, **summarize(ownership(rt, ids + forked))}
    out['peak_rss'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024

    retires = []
    for d in ids + forked:
        begin = time.perf_counter()
        rt.retire(d)
        retires.append(time.perf_counter() - begin)
    out['retire_latency'] = stats(retires)
    gc.collect()
    out['after_retirement'] = {'pool': rt.pool.note(), 'rss_delta': rss() - start_rss,
                               'materializations': rt.pool.product.materializations}
    return out


def run(cfg: dict) -> dict:
    proc = subprocess.run([sys.executable, '-B', __file__, '--worker', json.dumps(cfg)], capture_output=True,
                          text=True, cwd=str(ROOT), timeout=3600)
    if proc.returncode:
        return {'config': cfg, 'error': (proc.stdout + proc.stderr)[-3000:]}
    return json.loads(proc.stdout.strip().splitlines()[-1])


def cells() -> list:
    out = [{'pages': p, 'n': n} for p in (128, 1024, 8192, 32768) for n in (1, 16, 64, 128, 256)]
    out += [{'pages': p, 'n': n} for p in (128, 8192, 32768) for n in (512, 1024)]
    out += [{'pages': TEN_MIB_PAGES, 'n': 16}]
    out += [{'pages': p, 'n': 16, 'distinct': True} for p in (128, 1024, 8192)]
    return out


def fit(rows: list) -> dict:
    """Least-squares slope of the 64-byte increment against context pages (bytes per page)."""
    points = [(r['config']['pages'], r['appended_64']['incremental_private_per_drone']) for r in rows
              if 'error' not in r and not r['config'].get('distinct') and r['config']['n'] == 16]
    if len(points) < 2:
        return {}
    xs, ys = zip(*points)
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    slope = sum((x - mx) * (y - my) for x, y in points) / sum((x - mx) ** 2 for x in xs)
    return {'bytes_per_prefix_page': round(slope, 6), 'intercept_bytes': round(my - slope * mx, 1),
            'points': points}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--worker', default=None)
    parser.add_argument('--out', default=str(ROOT / 'evidence' / 'R11' / 'divergent_swarm_scaling.json'))
    args = parser.parse_args(argv)
    if args.worker is not None:
        print(json.dumps(worker(json.loads(args.worker))))
        return 0
    sys.path[:0] = [str(ROOT / 'qualification')]
    from harness import environment, git_head
    report = {'schema': 'elpis-divergent-scaling/1', 'environment': environment(), 'git': git_head(), 'cells': []}
    for cfg in cells():
        row = run(cfg)
        report['cells'].append(row)
        print(json.dumps({'cell': cfg, 'increment': row.get('appended_64', {}).get('incremental_private_per_drone'),
                          'integrity': row.get('integrity'), 'error': row.get('error', '')[-300:]}), flush=True)
    report['increment_vs_prefix'] = fit(report['cells'])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=1) + '\n')
    return 0


if __name__ == '__main__':
    sys.exit(main())
