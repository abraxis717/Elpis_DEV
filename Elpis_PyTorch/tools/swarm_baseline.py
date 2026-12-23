#!/usr/bin/env python3
"""R10B: memory, latency and throughput of the existing runtime for N drones.

    python -B tools/swarm_baseline.py                       # full matrix -> evidence/R10/baseline.json
    python -B tools/swarm_baseline.py --worker '{"n": 4}'   # one fresh-process measurement

The starting runtime allows one live session per tower (the resident context is
a model submodule), so N drones are N independent towers with identical weights,
executed one after another. Each configuration runs in a fresh subprocess.
Imports only the reference runtime (``elpis_unified`` core modules).
"""
from __future__ import annotations

import argparse
import gc
import json
import resource
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEED = 40001
PREFIX = 64


def memory() -> dict:
    page = resource.getpagesize()
    with open('/proc/self/statm') as f:
        rss = int(f.read().split()[1]) * page
    pss = None
    try:
        with open('/proc/self/smaps_rollup') as f:
            for line in f:
                if line.startswith('Pss:'):
                    pss = int(line.split()[1]) * 1024
    except OSError:
        pass
    return {'rss': rss, 'pss': pss, 'peak': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024}


def percentile(values, q):
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(round(q * (len(ordered) - 1))))]


def stats(seconds) -> dict:
    us = [s * 1e6 for s in seconds]
    return {'n': len(us), 'p50_us': round(percentile(us, .5), 1), 'p95_us': round(percentile(us, .95), 1),
            'p99_us': round(percentile(us, .99), 1), 'max_us': round(max(us), 1)}


def context(pages: int, seed: int):
    import torch
    g = torch.Generator().manual_seed(seed)
    return torch.randint(32, 127, (pages, 32), dtype=torch.uint8, generator=g)


def tower_config(name: str):
    from elpis_unified import EvidenceRefinerConfig, ExpertConfig, TowerConfig
    from elpis_unified.config import EXPERT_SITES
    return {'core': lambda: TowerConfig(),
            'evidence': lambda: TowerConfig(evidence=EvidenceRefinerConfig()),
            'experts': lambda: TowerConfig(experts=ExpertConfig(sites=EXPERT_SITES))}[name]()


def temporary_bytes(session, stream) -> dict:
    """Allocator events of one complete byte action (torch profiler): allocated and peak live."""
    import torch
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], profile_memory=True,
                                record_shapes=False) as prof:
        ticket, _, _ = session.hypothesize('direct')
        session.commit(ticket, torch.tensor([[next(stream)]]))
    events = [e for e in prof.profiler.kineto_results.events() if e.name() == '[memory]']
    live = peak = allocated = 0
    for e in sorted(events, key=lambda e: e.start_ns()):
        n = e.nbytes()
        live += n
        allocated += max(n, 0)
        peak = max(peak, live)
    return {'allocated_bytes_per_byte': allocated, 'peak_live_bytes': peak, 'events': len(events)}


def storage(towers, sessions) -> dict:
    """Bytes held by parameters, recurrent state, resident context and address structures over all drones."""
    params = sum(p.numel() * p.element_size() for t in towers for p in t.parameters())
    buffers = sum(b.numel() * b.element_size() for t in towers for n, b in t.named_buffers()
                  if not n.startswith('harp.resident.'))
    state = sum(s.state_bytes() for s in sessions)
    carrier = sum(t.resident.note()['buffer_bytes'] for t in towers)
    codes = sum(t.resident.codes.numel() * t.resident.codes.element_size() for t in towers)
    bank = table = index = 0
    for s in sessions:
        ev = s.resident_evidence
        if ev is not None:
            bank += ev.provider.bank.numel() * ev.provider.bank.element_size() + ev.provider.ids.numel() * 8
            table += ev.provider.table.numel() * ev.provider.table.element_size()
            index += ev.index.nbytes
    return {'parameter_bytes': params, 'operator_buffer_bytes': buffers, 'state_bytes': state,
            'resident_carrier_bytes': carrier, 'of_which_byte_code_tables': codes,
            'address_bank_bytes': bank, 'address_table_bytes': table, 'trigram_index_bytes': index}


def worker(cfg: dict) -> dict:
    import torch
    torch.set_num_threads(cfg.get('threads', 4))
    before_import = memory()
    from elpis_unified import UnifiedTower
    from elpis_unified.session import TowerSession
    after_import = memory()
    n, pages = cfg['n'], cfg.get('pages', 32)
    identical = cfg.get('identical', True)
    traced, batched = cfg.get('traced', False), cfg.get('batched_admission', False)
    config = tower_config(cfg.get('config', 'core'))
    towers, sessions, streams, create = [], [], [], []
    for i in range(n):
        resident = context(pages, SEED if identical else SEED + i)
        start = time.perf_counter()
        tower = UnifiedTower(config).eval().requires_grad_(False)
        tower.authority.capture()
        if traced:
            tower.install_inference_plan()
        session = TowerSession(tower, specialized=traced, batched_admission=batched)
        session.admit_initial(resident, resident.reshape(-1)[:PREFIX])
        create.append(time.perf_counter() - start)
        towers.append(tower)
        sessions.append(session)
        stream = resident.reshape(-1).tolist()[PREFIX:]
        streams.append(iter(stream * (1 + 4096 // max(len(stream), 1))))
    gc.collect()
    idle = memory()
    out = {'config': cfg, 'memory_before_import': before_import, 'memory_after_import': after_import,
           'memory_idle': idle, 'creation': stats(create), 'storage': storage(towers, sessions)}

    def rounds(active: int, count: int):
        """``count`` synchronous rounds in which ``active`` drones each request one byte."""
        execution, completion, committed = [], [], 0
        started = time.perf_counter()
        for _ in range(count):
            at_round = time.perf_counter()
            for i in range(active):
                t0 = time.perf_counter()
                ticket, _, _ = sessions[i].hypothesize('direct')
                sessions[i].commit(ticket, torch.tensor([[next(streams[i])]]))
                t1 = time.perf_counter()
                execution.append(t1 - t0)
                completion.append(t1 - at_round)
                committed += 1
        wall = time.perf_counter() - started
        return {'active': active, 'rounds': count, 'execution': stats(execution), 'completion': stats(completion),
                'bytes_per_second': round(committed / wall, 1), 'memory_after': memory()}

    count = max(4, min(32, 512 // n))
    rounds(n, 1)                                                      # warm-up
    out['partial'] = rounds(max(1, n // 4), count)
    out['full'] = rounds(n, count)
    if n == 1:
        out['temporary'] = temporary_bytes(sessions[0], streams[0])
    retire = []
    for s in sessions:
        start = time.perf_counter()
        s.retire()
        retire.append(time.perf_counter() - start)
    out['retirement'] = stats(retire)
    del sessions, towers, streams
    gc.collect()
    out['memory_after_retirement'] = memory()
    return out


def second_session_on_one_tower() -> dict:
    """'One tower and multiple existing sessions': what the starting runtime does."""
    from elpis_unified import TowerConfig, UnifiedTower
    from elpis_unified.session import TowerSession
    tower = UnifiedTower(TowerConfig()).eval().requires_grad_(False)
    tower.authority.capture()
    resident = context(16, SEED)
    first = TowerSession(tower)
    first.admit_initial(resident, resident.reshape(-1)[:PREFIX])
    second = TowerSession(tower)
    try:
        second.admit_initial(resident, resident.reshape(-1)[:PREFIX])
    except RuntimeError as exc:
        return {'supported': False, 'error': f'{type(exc).__name__}: {exc}'}
    return {'supported': True}


def run(cfg: dict) -> dict:
    proc = subprocess.run([sys.executable, '-B', __file__, '--worker', json.dumps(cfg)], capture_output=True,
                          text=True, cwd=str(ROOT), timeout=3600)
    if proc.returncode:
        return {'config': cfg, 'error': (proc.stdout + proc.stderr)[-2000:]}
    return json.loads(proc.stdout.strip().splitlines()[-1])


def matrix(counts) -> list:
    cells = []
    for n in counts:
        cells.append({'n': n, 'config': 'core', 'identical': True})
        cells.append({'n': n, 'config': 'core', 'identical': False})
    for n in [c for c in counts if c in (1, 16, 64, 256)]:
        cells.append({'n': n, 'config': 'core', 'identical': True, 'traced': True})
        cells.append({'n': n, 'config': 'core', 'identical': True, 'batched_admission': True})
        cells.append({'n': n, 'config': 'evidence', 'identical': True})
        cells.append({'n': n, 'config': 'experts', 'identical': True})
    for pages in (128, 512):
        cells.append({'n': 16, 'config': 'evidence', 'identical': True, 'pages': pages})
    return cells


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--worker', default=None)
    parser.add_argument('--counts', default='1,2,4,8,16,32,64,128,256')
    parser.add_argument('--out', default=str(ROOT / 'evidence' / 'R10' / 'baseline.json'))
    args = parser.parse_args(argv)
    if args.worker is not None:
        print(json.dumps(worker(json.loads(args.worker))))
        return 0
    sys.path.insert(0, str(ROOT / 'qualification'))
    from harness import environment, git_head
    results = []
    for cfg in matrix([int(x) for x in args.counts.split(',')]):
        result = run(cfg)
        results.append(result)
        full = result.get('full', {})
        print(json.dumps(cfg), 'error' if 'error' in result else
              f"rss_idle={result['memory_idle']['rss'] >> 20}MiB bps={full.get('bytes_per_second')} "
              f"p50={full.get('completion', {}).get('p50_us')}", flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {'environment': environment(), 'git': git_head(), 'multiple_sessions_on_one_tower':
               second_session_on_one_tower(), 'cells': results}
    out.write_text(json.dumps(payload, indent=1) + '\n')
    print(f'wrote {out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
