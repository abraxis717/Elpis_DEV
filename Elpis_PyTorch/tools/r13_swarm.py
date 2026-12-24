#!/usr/bin/env python3
"""R13J: the relational successor in the shared swarm runtime: resident and active scaling per workload.

    python -B tools/r13_swarm.py --weights <compact relational state> [--out evidence/R13/runs/swarm.json]

One process per workload. ``--resident`` drones are admitted (each with its own context), then each active
level acts for a number of rounds. ``adaptive`` uses the trained policy (never oracle routing); the forced
workloads fix the number of hops with the route biases, which is recorded. Weights are local and never
published.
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
PATHS = ('src', 'Tower/src', 'OODA/src', 'OODA/Hermes/src', 'UCB/src')
SEED = 40001
LEVELS = (1, 16, 64, 128, 256, 512, 1024)
WORKLOADS = ('core', 'relational_direct', 'one_hop', 'two_hop', 'adaptive', 'mixed', 'internal_evolution',
             'observation_during_evolution', 'long_context')
FORCED = {'relational_direct': 0, 'one_hop': 1, 'two_hop': 2}
LONG_PAGES = 512


def memory() -> dict:
    page = resource.getpagesize()
    with open('/proc/self/statm') as f:
        rss = int(f.read().split()[1]) * page
    return {'rss': rss, 'peak': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024}


def pct(values, q):
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(round(q * (len(ordered) - 1))))]


def stats(seconds) -> dict | None:
    if not seconds:
        return None
    us = [s * 1e6 for s in seconds]
    return {'n': len(us), 'p50_us': round(pct(us, .5), 1), 'p99_us': round(pct(us, .99), 1),
            'max_us': round(max(us), 1)}


def build(torch, workload: str, weights: str | None):
    from elpis_unified import TowerConfig, UnifiedTower
    from elpis_unified.relational import RelationalConfig
    from elpis_unified.relational.extension import ExtensionConfig
    extension = None
    if workload in ('internal_evolution', 'observation_during_evolution'):
        extension = ExtensionConfig(relationships=('orient.stimulate', 'orient.evolve'))
    tower = UnifiedTower(TowerConfig(relational=RelationalConfig(dense_hidden=64, extension=extension))).eval()
    tower.requires_grad_(False)
    if weights:
        state = torch.load(weights, map_location='cpu', weights_only=True)
        missing, unexpected = tower.relational.load_state_dict(state, strict=False)
        assert not unexpected and all(n.startswith('extension.') for n in missing), (missing, unexpected)
    with torch.no_grad():
        f = tower.relational.faculties
        if workload in FORCED:
            for head, forced in ((f['orient'].heads['orient_route'], FORCED[workload] >= 1),
                                 (f['decide'].heads['decide_continue'], FORCED[workload] >= 2)):
                head.weight.zero_()
                head.bias.fill_(20.0 if forced else -20.0)
        if extension is not None:                           # every position proposes a transition
            gate = tower.relational.extension.heads['orient_stimulate_gate']
            gate.weight.zero_()
            gate.bias.fill_(20.0)
    tower.authority.capture()
    return tower


def episodes(workload: str, resident: int):
    from elpis_unified.relational import fixtures
    families = ('local', 'lookup', 'chain', 'register_lookup')
    out = []
    for i in range(resident):
        family = families[i % len(families)]
        options = {}
        if workload == 'long_context' and family in ('lookup', 'chain'):
            options = {'distractors': 40}                   # below the 64 same-cue bound of the context
        out.append(fixtures.FAMILIES[family](SEED * 1_000_000 + 900_000 + i, rows=1, length=64, **options))
    return out


class Traffic:
    """The requests of one round for the first ``active`` drones of a workload."""

    def __init__(self, torch, runtime, ids, eps, workload: str):
        self.torch, self.runtime, self.ids, self.eps, self.workload = torch, runtime, ids, eps, workload
        self.cursor = collections.defaultdict(int)
        self.kinds = collections.Counter()

    def byte(self, i: int) -> int:
        x = self.eps[i].x
        t = self.cursor[i] % (x.shape[1] - 1)
        self.cursor[i] += 1
        return int(x[0, t + 1])

    def round(self, active: int) -> tuple:
        """``(action requests, internal event requests)`` submitted."""
        rt, w = self.runtime, self.workload
        actions, internal = [], []
        for i, d in enumerate(self.ids[:active]):
            byte = self.byte(i)
            if w == 'core':
                actions.append(rt.act(d, 'direct', byte=byte))
            elif w == 'mixed' and i % 4 == 1:
                actions.append(rt.act(d, 'direct', byte=byte))
            elif w == 'mixed' and i % 4 == 2:
                internal.append(rt.deliberate(d))
                actions.append(rt.act(d, 'relational', byte=byte))
            elif w == 'mixed' and i % 4 == 3:
                internal.append(rt.observe_relational(d, b'qr'))
                actions.append(rt.act(d, 'relational', byte=byte))
            elif w == 'internal_evolution' or (w == 'observation_during_evolution' and i % 2 == 0):
                actions.append(rt.act(d, 'relational', byte=byte))
                internal.append(rt.evolve(d, reflect=True))
            elif w == 'observation_during_evolution':
                internal.append(rt.observe(d, b'uvw', resident=False))
                actions.append(rt.act(d, 'relational', byte=byte))
            else:
                actions.append(rt.act(d, 'relational', byte=byte))
            self.kinds[w] += 1
        return actions, internal


def level(torch, runtime, traffic: Traffic, active: int, rounds: int) -> dict:
    completion, internal_latency, per_drone = [], [], collections.defaultdict(list)
    queued, outside, batches = [], [], []
    started = time.perf_counter()
    for _ in range(rounds):
        runtime.batches.clear()                    # a ring of recent dispatches: collected round by round
        at = time.perf_counter()
        actions, internal = traffic.round(active)
        queued.append(runtime.pending)
        runtime.run(actions + internal)
        dispatched = list(runtime.batches)
        batches.extend(dispatched)
        outside.append((time.perf_counter() - at - sum(x[2] for x in dispatched)) / len(actions))
        for i, r in enumerate(actions):
            r.result()
            completion.append(r.finished - at)
            per_drone[i].append(r.finished - at)
        for r in internal:
            r.result()
            internal_latency.append(r.finished - at)
    wall = time.perf_counter() - started
    means = [sum(v) / len(v) for v in per_drone.values()]
    kernels = collections.defaultdict(list)
    for kind, size, execute, wait, _ in batches:
        kernels[kind].append((size, execute, wait))
    return {'active': active, 'rounds': rounds, 'completion': stats(completion),
            'internal_event': stats(internal_latency),
            'scheduler_us_per_action': stats(outside),     # round wall time outside kernel execution
            'aggregate_actions_per_second': round(active * rounds / wall, 1),
            'per_drone_actions_per_second': round(rounds / wall, 2),
            'fairness_jain': round(sum(means) ** 2 / (len(means) * sum(m * m for m in means)), 4),
            'max_pending_requests': max(queued),
            'kernels': {k: {'dispatches': len(v), 'mean_batch': round(sum(x[0] for x in v) / len(v), 2),
                            'execute_us_p50': round(pct([x[1] for x in v], .5) * 1e6, 1),
                            'wait_us_p50': round(pct([x[2] for x in v], .5) * 1e6, 1),
                            'wait_us_p99': round(pct([x[2] for x in v], .99) * 1e6, 1)} for k, v in kernels.items()}}


def lifecycle(torch, runtime, ids, traffic) -> dict:
    """Cancellation, backpressure and retirement."""
    from elpis_unified.swarm.runtime import Backpressure
    d = ids[0]
    cancel = runtime.act(d, 'relational' if traffic.workload != 'core' else 'direct', byte=65)
    cancelled = runtime.cancel(cancel)
    refused = 0
    requests = []
    try:
        while True:
            requests.append(runtime.act(d, 'direct', byte=65))
    except Backpressure:
        refused = 1
    accepted = len(requests)
    for r in requests:
        runtime.cancel(r)
    runtime.run()
    victim = ids[-1]
    pending = runtime.act(victim, 'direct', byte=65)
    before = len(runtime.drones)
    runtime.retire(victim)
    return {'cancelled_before_running': cancelled, 'backpressure_refused': refused,
            'accepted_before_backpressure': accepted, 'retired_with_pending_request': pending.done(),
            'drones_after_one_retirement': (before, len(runtime.drones))}


def worker(cfg: dict) -> dict:
    import torch
    torch.set_num_threads(cfg['threads'])
    from elpis_unified.relational.swarm import RelationalSwarmRuntime
    workload, resident = cfg['workload'], cfg['resident']
    out = {'config': cfg}
    tower = build(torch, workload, cfg.get('weights'))
    runtime = RelationalSwarmRuntime(tower)
    eps = episodes(workload, resident)
    gc.collect()
    out['memory_runtime'] = memory()
    start = time.perf_counter()
    ids = runtime.create_many([dict(pages=e.pages[0], prefix=e.x[0, :1].to(torch.uint8)) for e in eps])
    if workload == 'long_context':                          # divergent appended resident pages per drone
        for i, d in enumerate(ids):
            data = bytes((48 + (i + k) % 10) for k in range(LONG_PAGES * 32))
            runtime.run([runtime.observe(d, data, resident=True)])
    out['creation_ms_per_drone'] = round((time.perf_counter() - start) / resident * 1e3, 3)
    gc.collect()
    out['memory_idle'] = memory()
    out['marginal_idle_rss_per_drone'] = round((out['memory_idle']['rss'] - out['memory_runtime']['rss']) / resident)
    session = runtime.drones[ids[0]].session
    core = sum(t.numel() * t.element_size() for t in (*session._s.cells, *session._s.tails, session._h))
    register = session.register.value.numel() * 4 + 16
    out['private_state_bytes'] = {'recurrent_and_orientation': core, 'relational_register_and_operand': register,
                                  'pending_transition': 128 * 4}
    out['shared_parameter_bytes'] = sum(p.numel() * p.element_size() for p in tower.parameters())
    out['duplicated_parameter_bytes'] = 0
    traffic = Traffic(torch, runtime, ids, eps, workload)
    out['levels'] = []
    for active in [a for a in LEVELS if a <= resident]:
        rounds = max(4, min(32, 1024 // active))
        level(torch, runtime, traffic, active, 2)           # warm-up
        row = level(torch, runtime, traffic, active, rounds)
        row['peak_rss'] = memory()['peak']
        row['marginal_active_peak_per_drone'] = round((row['peak_rss'] - out['memory_idle']['rss']) / active)
        out['levels'].append(row)
    counters = collections.Counter()
    for d in ids:
        counters.update(runtime.drones[d].session.relational_counters)
    out['relational_counters'] = dict(counters)
    out['lifecycle'] = lifecycle(torch, runtime, ids, traffic)
    for d in list(runtime.drones):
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
    parser.add_argument('--resident', type=int, default=1024)
    parser.add_argument('--workloads', default=','.join(WORKLOADS))
    parser.add_argument('--out', default=str(ROOT / 'evidence' / 'R13' / 'runs' / 'swarm.json'))
    args = parser.parse_args(argv)
    if args.worker is not None:
        print(json.dumps(worker(json.loads(args.worker))))
        return 0
    sys.path[:0] = [str(ROOT / 'qualification'), str(ROOT / 'src')]
    from harness import environment, git_head, sha256_file
    report = {'schema': 'elpis-r13-swarm/1', 'environment': environment(), 'git': git_head(),
              'weights': None if args.weights is None else {'sha256': sha256_file(args.weights),
                                                            'name': Path(args.weights).name,
                                                            'note': 'trained relational substrate, not published'},
              'cells': []}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1')
    env['PYTHONPATH'] = os.pathsep.join(str(ROOT / p) for p in PATHS)
    for workload in args.workloads.split(','):
        cfg = {'workload': workload, 'resident': args.resident, 'threads': args.threads,
               'weights': None if workload == 'core' else args.weights}
        proc = subprocess.run([sys.executable, '-B', __file__, '--worker', json.dumps(cfg)], capture_output=True,
                              text=True, env=env, timeout=7200)
        cell = json.loads(proc.stdout.strip().splitlines()[-1]) if not proc.returncode else \
            {'config': cfg, 'error': (proc.stdout + proc.stderr)[-3000:]}
        if cell.get('config', {}).get('weights'):           # published evidence names the file, not its path
            cell['config']['weights'] = Path(cell['config']['weights']).name
        report['cells'].append(cell)
        out.write_text(json.dumps(report, indent=1) + '\n')
        print(workload, json.dumps({'error': cell.get('error', '')[-300:], 'idle_rss_per_drone':
                                    cell.get('marginal_idle_rss_per_drone'),
                                    'levels': [(r['active'], r['aggregate_actions_per_second'],
                                                r['completion']['p50_us']) for r in cell.get('levels', [])]}),
              flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
