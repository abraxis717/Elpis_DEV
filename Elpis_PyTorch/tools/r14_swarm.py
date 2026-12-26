#!/usr/bin/env python3
"""R14K: explicit-memory drones against R13 relational drones in the shared swarm runtime.

    python -B tools/r14_swarm.py --memory-weights <principal state> --weights <R13 compact state> --out FILE

One process per (model, workload): ``--resident`` drones are admitted, then each population level (1 to 1,024)
acts for a number of rounds. ``direct`` forces zero hops through the route bias (recorded); ``adaptive`` uses the
trained routes and operations. Latencies are complete actions; RSS, peak, throughput, fairness, queue depth,
backpressure, private and shared bytes and retirement are recorded. Weights are local and never published.
"""
from __future__ import annotations

import argparse
import collections
import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))

import r13_swarm as r13  # noqa: E402

PATHS = r13.PATHS
LEVELS = r13.LEVELS


def build(torch, model: str, workload: str, weights: str | None):
    from elpis_unified import TowerConfig, UnifiedTower
    from elpis_unified.relational import RelationalConfig
    from elpis_unified.relational.memory import MemoryConfig
    relationships = list(RelationalConfig().relationships)
    memory = None
    if model == 'memory':
        memory = MemoryConfig()
        relationships = [r for r in relationships if r not in ('orient.publish', 'observe.publish', 'state.recall')]
    tower = UnifiedTower(TowerConfig(relational=RelationalConfig(dense_hidden=64, relationships=tuple(relationships),
                                                                 memory=memory))).eval()
    tower.requires_grad_(False)
    if weights:
        tower.relational.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True))
    if workload == 'direct':
        with torch.no_grad():
            head = tower.relational.faculties['orient'].heads['orient_route']
            head.weight.zero_()
            head.bias.fill_(-20.0)
    tower.authority.capture()
    return tower


def private_bytes(session, model: str) -> dict:
    core = sum(t.numel() * t.element_size() for t in (*session._s.cells, *session._s.tails, session._h))
    out = {'recurrent_and_orientation': core,
           'relational_register': session.register.value.numel() * 4 + 16,
           'recent_bytes': len(session.recent)}
    if model == 'memory':
        read = session.read_state
        out.update(memory_read=0 if read is None else read.estimate.numel() * 4 + 16,
                   memory_history=sum(t.numel() * 4 for t in session.orientation_window)
                   + sum(t.numel() * 4 for trace in session.trace_window for t in trace),
                   memory_revisions=16, explicit_state_inside_recurrent=4 * 32 * session.model.relational.config.memory.width() * 4)
    return out


def pending_operation_bytes(session) -> dict:
    """Payloads one drone has queued at a memory commit: the controller request and one operator call (the
    state slice of an operator call is a view of the drone's own state)."""
    config = session.model.relational.config.memory
    key = 4 * config.width() * 4
    return {'controller_request': 3 * 128 * 4, 'apply_call': key + 4 * 32 * 4 + 3 * 4 * 4, 'read_call': key}


def sweep(torch, runtime, eps: list, resident: int) -> list:
    """Resident and active populations equal at each level, the population grown in one process."""
    ids, rows = [], []
    gc.collect()
    base = r13.memory()['rss']
    for n in [a for a in LEVELS if a <= resident]:
        ids += runtime.create_many([dict(pages=e.pages[0], prefix=e.x[0, :1].to(torch.uint8))
                                    for e in eps[len(ids):n]])
        gc.collect()
        idle = r13.memory()['rss']
        traffic = r13.Traffic(torch, runtime, ids, eps, 'adaptive')
        r13.level(torch, runtime, traffic, n, 2)           # warm-up
        row = r13.level(torch, runtime, traffic, n, max(4, min(32, 1024 // n)))
        after = r13.memory()
        row.update(resident=n, idle_rss=idle, rss=after['rss'], peak_rss=after['peak'],
                   marginal_idle_rss_per_drone=round((idle - base) / n),
                   marginal_active_peak_per_drone=round((after['peak'] - idle) / n))
        rows.append(row)
    for row in rows:
        row['useful_concurrency'] = round(row['aggregate_actions_per_second']
                                          / rows[0]['aggregate_actions_per_second'], 2)
    for d in list(runtime.drones):
        runtime.retire(d)
    return rows


def worker(cfg: dict) -> dict:
    import torch
    torch.set_num_threads(cfg['threads'])
    from elpis_unified.relational.memory_swarm import MemorySwarmRuntime
    from elpis_unified.relational.swarm import RelationalSwarmRuntime
    model, workload, resident = cfg['model'], cfg['workload'], cfg['resident']
    out = {'config': cfg}
    tower = build(torch, model, workload, cfg.get('weights'))
    runtime = (MemorySwarmRuntime if model == 'memory' else RelationalSwarmRuntime)(tower)
    eps = r13.episodes(workload, resident)
    if cfg.get('sweep'):
        out['resident_levels'] = sweep(torch, runtime, eps, resident)
        runtime.close()
        return out
    gc.collect()
    out['memory_runtime'] = r13.memory()
    start = time.perf_counter()
    ids = runtime.create_many([dict(pages=e.pages[0], prefix=e.x[0, :1].to(torch.uint8)) for e in eps])
    out['creation_ms_per_drone'] = round((time.perf_counter() - start) / resident * 1e3, 3)
    gc.collect()
    out['memory_idle'] = r13.memory()
    out['marginal_idle_rss_per_drone'] = round((out['memory_idle']['rss'] - out['memory_runtime']['rss']) / resident)
    out['private_state_bytes'] = private_bytes(runtime.drones[ids[0]].session, model)
    out['pending_operation_bytes'] = pending_operation_bytes(runtime.drones[ids[0]].session) \
        if model == 'memory' else None
    out['shared_parameter_bytes'] = sum(p.numel() * p.element_size() for p in tower.parameters())
    out['duplicated_parameter_bytes'] = 0
    traffic = r13.Traffic(torch, runtime, ids, eps, 'adaptive')
    out['levels'] = []
    for active in [a for a in LEVELS if a <= resident]:
        rounds = max(4, min(32, 1024 // active))
        r13.level(torch, runtime, traffic, active, 2)
        row = r13.level(torch, runtime, traffic, active, rounds)
        row['resident'] = resident
        row['rss'] = r13.memory()['rss']
        row['peak_rss'] = r13.memory()['peak']
        row['marginal_active_peak_per_drone'] = round((row['peak_rss'] - out['memory_idle']['rss']) / active)
        row['useful_concurrency'] = None
        out['levels'].append(row)
    one = out['levels'][0]['aggregate_actions_per_second']
    for row in out['levels']:
        row['useful_concurrency'] = round(row['aggregate_actions_per_second'] / one, 2)
    counters = collections.Counter()
    for d in ids:
        session = runtime.drones[d].session
        counters.update(session.relational_counters)
        counters.update({f'memory_{k}': v for k, v in getattr(session, 'memory_counters', {}).items()})
    out['counters'] = dict(counters)
    out['bank_materializations'] = runtime.pool.product.materializations
    out['lifecycle'] = r13.lifecycle(torch, runtime, ids, traffic)
    for d in list(runtime.drones):
        runtime.retire(d)
    gc.collect()
    out['memory_after_retirement'] = r13.memory()
    out['drones_after_retirement'] = len(runtime.drones)
    runtime.close()
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--worker', default=None)
    parser.add_argument('--weights', default=None, help='R13 compact relational state')
    parser.add_argument('--memory-weights', default=None)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--resident', type=int, default=1024)
    parser.add_argument('--cells', default='memory:direct,memory:adaptive,r13:direct,r13:adaptive')
    parser.add_argument('--out', default=str(ROOT / 'evidence' / 'R14' / 'runs' / 'swarm.json'))
    args = parser.parse_args(argv)
    if args.worker is not None:
        sys.path[:0] = [str(ROOT / p) for p in PATHS]
        print(json.dumps(worker(json.loads(args.worker))))
        return 0
    sys.path[:0] = [str(ROOT / 'qualification'), str(ROOT / 'src')]
    from harness import environment, git_head, sha256_file
    report = {'schema': 'elpis-r14-swarm/1', 'environment': environment(), 'git': git_head(), 'weights': {
        k: None if v is None else {'sha256': sha256_file(v), 'name': Path(v).name}
        for k, v in (('r13', args.weights), ('memory', args.memory_weights))}, 'cells': []}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
    env['PYTHONPATH'] = os.pathsep.join(str(ROOT / p) for p in PATHS)
    for cell_name in args.cells.split(','):
        model, workload = cell_name.split(':')
        cfg = {'model': model, 'workload': workload, 'resident': args.resident, 'threads': args.threads,
               'weights': args.memory_weights if model == 'memory' else args.weights}
        proc = subprocess.run([sys.executable, '-B', __file__, '--worker', json.dumps(cfg)], capture_output=True,
                              text=True, env=env, timeout=7200)
        cell = json.loads(proc.stdout.strip().splitlines()[-1]) if not proc.returncode else \
            {'config': cfg, 'error': (proc.stdout + proc.stderr)[-3000:]}
        if 'error' not in cell:
            swept = subprocess.run([sys.executable, '-B', __file__, '--worker', json.dumps({**cfg, 'sweep': True})],
                                   capture_output=True, text=True, env=env, timeout=7200)
            if swept.returncode:
                cell['resident_error'] = (swept.stdout + swept.stderr)[-3000:]
            else:
                cell['resident_levels'] = json.loads(swept.stdout.strip().splitlines()[-1])['resident_levels']
        if cell.get('config', {}).get('weights'):
            cell['config']['weights'] = Path(cell['config']['weights']).name
        report['cells'].append(cell)
        out.write_text(json.dumps(report, indent=1) + '\n')
        print(cell_name, json.dumps({'error': cell.get('error', '')[-300:], 'idle_rss_per_drone':
                                     cell.get('marginal_idle_rss_per_drone'),
                                     'levels': [(r['active'], r['aggregate_actions_per_second'],
                                                 r['completion']['p50_us']) for r in cell.get('levels', [])]}),
              flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
