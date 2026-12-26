#!/usr/bin/env python3
"""R11B/C: memory and latency of segmented resident context against the contiguous reference.

Every cell runs in its own process. ``contiguous`` is the R10 storage (with the
corrected seal), ``segmented`` the R11 storage. Writes
``evidence/R11/segmented_context.json`` and ``evidence/R11/persistent_addressing.json``.
"""
from __future__ import annotations

import argparse
import gc
import json
import random
import statistics
import subprocess
import sys
import time
import tracemalloc
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / p) for p in ('src', 'Tower/src', 'OODA/src', 'OODA/Hermes/src', 'UCB/src',
                                        'qualification', 'qualification/suites')]
SEED = 40001
THREADS = 4


def make_runtime(mode: str, config: str = 'evidence'):
    import torch
    import q10_swarm as q
    from elpis_unified.swarm.runtime import RuntimeConfig, SwarmRuntime
    torch.set_num_threads(THREADS)
    return SwarmRuntime(q.frozen(q.configs()[config]), RuntimeConfig(context=mode))


def context(pages: int, seed: int = SEED):
    import q10_swarm as q
    return q.context(seed, pages)


def own_bytes(drone: int, size: int, step: int = 0) -> bytes:
    rng = random.Random(7919 * drone + step)
    return bytes(rng.randrange(33, 127) for _ in range(size))


# ----------------------------------------------------------------- accounting
def category(path: str) -> str:
    leaf = path.replace("'", '')
    if 'posts' in leaf or 'index' in leaf:
        return 'lexical_index'
    if 'bank' in leaf:
        return 'address_bank'
    if 'keys' in leaf or 'key_rows' in leaf:
        return 'harp_keys'
    if 'cues' in leaf or 'order' in leaf or 'directories' in leaf or '.ids' in leaf or 'cue_rows' in leaf:
        return 'cue_directory'
    if 'pages' in leaf or 'page_rows' in leaf:
        return 'raw_pages'
    if any(x in leaf for x in ('_h', 'cells', 'tails', 'history')):
        return 'recurrent_state'
    return 'other'


def ownership(rt, ids) -> dict:
    """Bytes private to one drone and shared by several, by category (beyond the tower)."""
    from elpis_unified.swarm.ownership import walk
    gc.collect()
    tower = walk(rt.tower, name='tower')
    holders, entries = {}, {}
    for d in ids:
        session = rt.drones[d].session
        for key, entry in walk([session, session.model.resident], name='drone').items():
            if key not in tower:
                holders.setdefault(key, set()).add(d)
                entries.setdefault(key, entry)
    private = {d: 0 for d in ids}
    split: dict = {}
    shared = 0
    for key, who in holders.items():
        nbytes, path, _ = entries[key]
        kind = category(path)
        row = split.setdefault(kind, {'private': 0, 'shared': 0})
        if len(who) == 1:
            private[next(iter(who))] += nbytes
            row['private'] += nbytes
        else:
            shared += nbytes
            row['shared'] += nbytes
    values = list(private.values())
    return {'private_mean': round(sum(values) / len(values)), 'private_max': max(values), 'shared_bytes': shared,
            'by_category': split, 'private': private}


def stats(seconds: list) -> dict:
    s = sorted(seconds)
    return {'n': len(s), 'p50_us': round(statistics.median(s) * 1e6, 1),
            'p99_us': round(s[min(len(s) - 1, int(0.99 * len(s)))] * 1e6, 1), 'max_us': round(s[-1] * 1e6, 1)}


def run_one(rt, request):
    start = time.perf_counter()
    rt.run([request])
    elapsed = time.perf_counter() - start
    request.result()
    return elapsed


# ----------------------------------------------------------------- cells
def worker_divergence(cfg: dict) -> dict:
    """``n`` drones over one ``pages``-page context with address banks; each appends its own bytes."""
    rt = make_runtime(cfg['mode'])
    n, pages, appended = cfg['n'], cfg['pages'], cfg['appended']
    base = context(pages)
    ids = rt.create_many([dict(pages=base, prefix=base.reshape(-1)[:64]) for _ in range(n)])
    for d in ids:
        run_one(rt, rt.act(d))
        rt.drones[d].session.materialize_evidence()
    before = ownership(rt, ids)
    before.pop('private')
    gc.collect()
    tracemalloc.start()
    traced = tracemalloc.get_traced_memory()[0]
    latencies = [run_one(rt, rt.observe(d, own_bytes(d, appended))) for d in ids]
    gc.collect()
    python_delta = tracemalloc.get_traced_memory()[0] - traced
    tracemalloc.stop()
    after = ownership(rt, ids)
    after.pop('private')
    recurrent = [run_one(rt, rt.act(d, 'recurrent')) for d in ids]
    out = {'config': cfg, 'before': before, 'after': after,
           'incremental_private_bytes_per_drone': after['private_mean'] - before['private_mean'],
           'incremental_per_appended_byte': round((after['private_mean'] - before['private_mean']) / appended, 2),
           'python_metadata_delta_per_drone': round(python_delta / n),
           'observe_latency': stats(latencies), 'recurrent_latency': stats(recurrent),
           'full_bank_materializations': getattr(rt.pool, 'product', None) and rt.pool.product.materializations}
    for d in ids:
        rt.retire(d)
    gc.collect()
    out['pool_after_retire'] = rt.pool.note()
    return out


def worker_fork(cfg: dict) -> dict:
    """Fork a resident drone ``n`` times, then give every branch its own appends, over generations."""
    rt = make_runtime('segmented')
    pages = cfg['pages']
    base = context(pages)
    root = rt.create(base, base.reshape(-1)[:64])
    run_one(rt, rt.act(root, 'recurrent'))
    drones = [root]
    rows = []
    for generation in range(cfg['generations']):
        start = time.perf_counter()
        children = [rt.fork(d) for d in drones[-cfg['n']:]]
        fork_us = (time.perf_counter() - start) / len(children) * 1e6
        before = ownership(rt, drones + children)
        for k, d in enumerate(children):
            run_one(rt, rt.observe(d, own_bytes(100 * generation + k, cfg['appended'])))
        drones += children
        after = ownership(rt, drones)

        def mean(report):
            return round(sum(report['private'][d] for d in children) / len(children))
        rows.append({'generation': generation + 1, 'drones': len(drones), 'fork_us': round(fork_us, 1),
                     'private_per_child_after_fork': mean(before), 'private_per_child_after_append': mean(after),
                     'private_mean_all': after['private_mean'], 'shared_bytes': after['shared_bytes']})
        for d in children:
            run_one(rt, rt.act(d, 'recurrent'))
    blocks = [len(rt.drones[d].session.model.resident.blocks) for d in drones]
    for d in drones:
        rt.retire(d)
    gc.collect()
    return {'config': cfg, 'generations': rows, 'max_chain_blocks': max(blocks), 'pool_after_retire': rt.pool.note()}


def worker_latency(cfg: dict) -> dict:
    """Admission, evidence build, append, retrieval, carrier read, eviction and retirement latency."""
    import torch
    rt = make_runtime(cfg['mode'])
    pages = cfg['pages']
    out: dict = {'config': cfg}
    timings: dict = {}

    def timed(name, fn, times=1):
        for _ in range(times):
            start = time.perf_counter()
            value = fn()
            timings.setdefault(name, []).append(time.perf_counter() - start)
        return value

    ids = []
    for k in range(3):
        base = context(pages, SEED + k)
        ids.append(timed('create', lambda base=base: rt.create(base, base.reshape(-1)[:64])))
    for d in ids:
        session = rt.drones[d].session
        timed('evidence_build', session.materialize_evidence)
        session.model.resident
    d = ids[0]
    session = rt.drones[d].session
    for step in range(20):
        timed('observe_64B', lambda: run_one(rt, rt.observe(d, own_bytes(d, 64, step))))
    carrier = session.model.resident
    prefix = context(pages, SEED).reshape(-1)[:24].clone()
    pooled = session._h
    timed('carrier_read', lambda: carrier.read(rt.tower.harp, prefix, pooled, generation=carrier.generation,
                                               requested=True, authority=rt.tower.authority), 50)
    bank = session._evidence_bank()
    v = torch.nn.functional.normalize(torch.randn(64, generator=torch.Generator().manual_seed(1)), dim=-1)
    timed('bank_scores', lambda: bank.provider.bank @ v, 30)
    seed = torch.tensor(list(context(pages, SEED).reshape(-1)[100:180].tolist()))[None]
    timed('lexical_select', lambda: bank._lexical(seed, ()), 30)
    for _ in range(10):
        timed('recurrent_act', lambda: run_one(rt, rt.act(d, 'recurrent')))
    timed('evict_quarter', lambda: session.evict_oldest(pages // 4))
    timed('recurrent_after_eviction', lambda: run_one(rt, rt.act(d, 'recurrent')), 3)
    for k in ids:
        timed('retire', lambda k=k: rt.retire(k))
    gc.collect()
    out.update({name: stats(values) for name, values in timings.items()})
    out['pool_after_retire'] = rt.pool.note()
    return out


WORKERS = {'divergence': worker_divergence, 'fork': worker_fork, 'latency': worker_latency}


def run(section: str, cfg: dict) -> dict:
    proc = subprocess.run([sys.executable, '-B', __file__, '--worker', json.dumps({'section': section, **cfg})],
                          capture_output=True, text=True, cwd=str(ROOT), timeout=3600)
    if proc.returncode:
        return {'config': cfg, 'error': (proc.stdout + proc.stderr)[-3000:]}
    return json.loads(proc.stdout.strip().splitlines()[-1])


def divergence_cells() -> list:
    cells = []
    for mode in ('contiguous', 'segmented'):
        for pages, n in ((128, 16), (1024, 16), (8192, 16), (32768, 4)):
            appends = (64, 1024, 4096, 16384) if pages >= 1024 else (64, 1024)
            cells += [{'mode': mode, 'pages': pages, 'n': n, 'appended': a} for a in appends]
    return cells


def reduction(cells: list) -> list:
    table = {(c['config']['mode'], c['config']['pages'], c['config']['appended']): c for c in cells if 'error' not in c}
    out = []
    for (mode, pages, appended), cell in sorted(table.items()):
        if mode != 'segmented' or ('contiguous', pages, appended) not in table:
            continue
        ref = table['contiguous', pages, appended]
        a, b = ref['incremental_private_bytes_per_drone'], cell['incremental_private_bytes_per_drone']
        out.append({'pages': pages, 'appended_bytes': appended, 'contiguous_private_after': ref['after']['private_mean'],
                    'segmented_private_after': cell['after']['private_mean'], 'contiguous_incremental': a,
                    'segmented_incremental': b, 'reduction': round(1 - b / a, 4) if a else None})
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--worker', default=None)
    parser.add_argument('--sections', default='divergence,fork,latency')
    parser.add_argument('--out', default=str(ROOT / 'evidence' / 'R11'))
    args = parser.parse_args(argv)
    if args.worker is not None:
        cfg = json.loads(args.worker)
        print(json.dumps(WORKERS[cfg.pop('section')](cfg)))
        return 0
    from harness import environment, git_head
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    head = {'environment': environment(), 'git': git_head(), 'threads': THREADS}
    sections = args.sections.split(',')
    context_path, address_path = out / 'segmented_context.json', out / 'persistent_addressing.json'
    context_report = json.loads(context_path.read_text()) if context_path.is_file() else {}
    address_report = json.loads(address_path.read_text()) if address_path.is_file() else {}
    context_report.update({'schema': 'elpis-segmented-context/1', **head})
    address_report.update({'schema': 'elpis-persistent-addressing/1', **head})
    if 'divergence' in sections:
        cells = []
        for cfg in divergence_cells():
            cells.append(run('divergence', cfg))
            print(json.dumps({'cell': cfg, 'increment': cells[-1].get('incremental_private_bytes_per_drone'),
                              'error': cells[-1].get('error', '')[-300:]}), flush=True)
        context_report['divergence'] = cells
        context_report['divergence_reduction'] = reduction(cells)
        address_report['bank_and_index_by_cell'] = [
            {'config': c['config'], 'after': {k: v for k, v in c['after']['by_category'].items()
                                              if k in ('address_bank', 'lexical_index')},
             'full_bank_materializations': c['full_bank_materializations'],
             'recurrent_latency': c['recurrent_latency']} for c in cells if 'error' not in c]
    if 'fork' in sections:
        forks = [run('fork', {'pages': pages, 'n': 4, 'generations': 3, 'appended': 64}) for pages in (1024, 8192)]
        context_report['fork_generations'] = forks
        print(json.dumps({'fork': [f.get('error', 'ok')[-300:] for f in forks]}), flush=True)
    if 'latency' in sections:
        rows = [run('latency', {'mode': mode, 'pages': pages}) for mode in ('contiguous', 'segmented')
                for pages in (128, 1024, 8192, 32768)]
        address_report['latency'] = rows
        print(json.dumps({'latency': [r.get('error', 'ok')[-300:] for r in rows]}), flush=True)
    context_path.write_text(json.dumps(context_report, indent=1) + '\n')
    address_path.write_text(json.dumps(address_report, indent=1) + '\n')
    return 0


if __name__ == '__main__':
    sys.exit(main())
