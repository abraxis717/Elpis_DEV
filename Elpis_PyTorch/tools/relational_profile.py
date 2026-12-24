#!/usr/bin/env python3
"""R12J / J6: where a relational action spends its time, and what that justifies.

    python -B tools/relational_profile.py [--weights <relational state>]

Measures, for one drone at 1 and 4 threads: the complete relational action
(prepare and commit) by plan, each kernel, the resident read, the direct action on
the same session and the core-only commit. A torch profile splits one pass into
operator time and the rest (Python and dispatch). Writes
``evidence/R12/runtime_performance.json`` and ``native_execution.json``.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / p) for p in ('src', 'Tower/src', 'OODA/src', 'OODA/Hermes/src', 'UCB/src')]
sys.path.insert(0, str(ROOT / 'qualification'))


def pct(values, q):
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(round(q * (len(ordered) - 1))))]


def stats(seconds) -> dict:
    us = [s * 1e6 for s in seconds]
    return {'n': len(us), 'p50_us': round(pct(us, .5), 1), 'p99_us': round(pct(us, .99), 1),
            'mean_us': round(statistics.fmean(us), 1)}


def timed(fn, samples):
    start = time.perf_counter()
    out = fn()
    samples.append(time.perf_counter() - start)
    return out


def build(torch, weights, force_hops):
    from elpis_unified import TowerConfig, UnifiedTower
    from elpis_unified.relational import RelationalConfig
    tower = UnifiedTower(TowerConfig(relational=RelationalConfig())).eval().requires_grad_(False)
    if weights:
        tower.relational.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True))
    if force_hops is not None:
        with torch.no_grad():                  # trained route weights are zeroed so the bias alone decides
            f = tower.relational.faculties
            for head, forced in ((f['orient'].heads['orient_route'], force_hops >= 1),
                                 (f['decide'].heads['decide_continue'], force_hops >= 2)):
                head.weight.zero_()
                head.bias.fill_(20.0 if forced else -20.0)
    tower.authority.capture()
    return tower


def measure(torch, threads, weights, count):
    from elpis_unified.relational import fixtures
    from elpis_unified.relational.session import RelationalSession
    torch.set_num_threads(threads)
    ep = fixtures.chain(12345, rows=1, length=64)
    out = {'threads': threads}
    for plan in (0, 1, 2):
        tower = build(torch, weights, plan)
        s = RelationalSession(tower)
        s.admit_initial(ep.pages[0], ep.x[0, :1].to(torch.uint8))
        prepare, commit, direct = [], [], []
        kernels = {'orient': [], 'hop': [], 'act': [], 'read': []}
        real = s.kernels
        for name in ('orient', 'hop', 'act'):
            def wrapped(items, name=name):
                return timed(lambda: getattr(type(real), name)(real, items), kernels[name])
            setattr(real, name, wrapped)
        carrier = s.model.resident
        read = carrier.read
        carrier.read = lambda *a, **k: timed(lambda: read(*a, **k), kernels['read'])
        for t in range(count + 8):
            x = int(ep.x[0, (t + 1) % ep.x.shape[1]])
            start = time.perf_counter()
            ticket, _, report = s.prepare_relational()
            middle = time.perf_counter()
            s.commit(ticket, torch.tensor([[x]]))
            end = time.perf_counter()
            assert report['hops'] == plan
            if t >= 8:
                prepare.append(middle - start), commit.append(end - middle)
            if t % 4 == 0:
                ticket, _ = timed(s.prepare, direct)
                s.discard(ticket)
        carrier.read = read
        out[f'plan{plan}'] = {'prepare': stats(prepare), 'commit': stats(commit),
                              'complete': stats([a + b for a, b in zip(prepare, commit)]),
                              'kernels': {k: stats(v) for k, v in kernels.items() if v},
                              'direct_prepare_same_session': stats(direct)}
        s.retire()
    tower = build(torch, weights, 0)
    from elpis_unified.session import TowerSession
    s = TowerSession(tower)
    s.admit_initial(ep.pages[0], ep.x[0, :1].to(torch.uint8))
    core = []
    for t in range(count + 8):
        x = int(ep.x[0, (t + 1) % ep.x.shape[1]])

        def step():
            ticket, _, _ = s.hypothesize('direct')
            s.commit(ticket, torch.tensor([[x]]))
        if t >= 8:
            timed(step, core)
        else:
            step()
    out['core_direct_complete'] = stats(core)
    s.retire()
    return out


def substrate_latency(torch, count) -> dict:
    """One action (prepare and commit) per substrate, plans forced to one hop; arm B and the frozen base act
    directly. Variants alternate block by block so drift of the host affects them alike."""
    from elpis_unified import ExpertConfig, TowerConfig, UnifiedTower
    from elpis_unified.config import EXPERT_SITES
    from elpis_unified.relational import RelationalConfig, fixtures
    from elpis_unified.relational.session import RelationalSession
    from elpis_unified.session import TowerSession
    torch.set_num_threads(1)
    ep = fixtures.chain(99, rows=1, length=64)
    variants = {}
    for name, relational in (('dense', RelationalConfig()), ('dense_small', RelationalConfig(dense_hidden=64)),
                             ('sparse', RelationalConfig(substrate='sparse')),
                             ('hybrid', RelationalConfig(substrate='hybrid', sparse=('decide',)))):
        tower = UnifiedTower(TowerConfig(relational=relational)).eval().requires_grad_(False)
        with torch.no_grad():
            tower.relational.faculties['orient'].heads['orient_route'].bias.fill_(20.0)
        tower.authority.capture()
        session = RelationalSession(tower)
        session.admit_initial(ep.pages[0], ep.x[0, :1].to(torch.uint8))
        variants[name] = (session, 'relational')
    for name, config in (('frozen_direct', TowerConfig()),
                         ('shared_moe_direct', TowerConfig(experts=ExpertConfig(sites=EXPERT_SITES)))):
        tower = UnifiedTower(config).eval().requires_grad_(False)
        session = TowerSession(tower)
        session.admit_initial(ep.pages[0], ep.x[0, :1].to(torch.uint8))
        variants[name] = (session, 'direct')
    samples = {name: [] for name in variants}
    position = {name: 0 for name in variants}
    for block in range(10):
        for name, (session, policy) in variants.items():
            for k in range(count // 10 + 2):
                byte = torch.tensor([[int(ep.x[0, (position[name] + 1) % 64])]])
                position[name] += 1

                def act():
                    if policy == 'relational':
                        ticket, _, _ = session.prepare_relational()
                    else:
                        ticket, _, _ = session.hypothesize('direct')
                    session.commit(ticket, byte)
                if k < 2:
                    act()
                else:
                    timed(act, samples[name])
    return {name: stats(v) for name, v in samples.items()}


def profile_split(torch, weights):
    from elpis_unified.relational import fixtures
    from elpis_unified.relational.session import RelationalSession
    torch.set_num_threads(1)
    tower = build(torch, weights, 2)
    ep = fixtures.chain(7, rows=1, length=64)
    s = RelationalSession(tower)
    s.admit_initial(ep.pages[0], ep.x[0, :1].to(torch.uint8))
    for t in range(8):
        ticket, _, _ = s.prepare_relational()
        s.commit(ticket, ep.x[0, t + 1:t + 2].reshape(1, 1))
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
        for t in range(8, 40):
            ticket, _, _ = s.prepare_relational()
            s.commit(ticket, ep.x[0, t + 1:t + 2].reshape(1, 1))
    events = prof.key_averages()
    operators = sum(e.self_cpu_time_total for e in events)
    wall = []
    for t in range(40, 60):
        start = time.perf_counter()
        ticket, _, _ = s.prepare_relational()
        s.commit(ticket, ep.x[0, t + 1:t + 2].reshape(1, 1))
        wall.append(time.perf_counter() - start)
    top = sorted(events, key=lambda e: -e.self_cpu_time_total)[:10]
    s.retire()
    return {'actions_profiled': 32, 'operator_self_us_per_action': round(operators / 32, 1),
            'wall_us_per_action_unprofiled': round(statistics.median(wall) * 1e6, 1),
            'top_operators': [{'op': e.key, 'self_us_per_action': round(e.self_cpu_time_total / 32, 1),
                               'calls_per_action': round(e.count / 32, 1)} for e in top]}


def recurrence_by_context(torch, pages_list=(128, 1024, 8192, 32768), count: int = 12) -> list:
    """R11's evidence recurrence on one drone, wide against compact postings, at growing contexts."""
    from elpis_unified import EvidenceRefinerConfig, TowerConfig, UnifiedTower
    from elpis_unified.swarm.runtime import RuntimeConfig, SwarmRuntime
    torch.set_num_threads(1)
    tower = UnifiedTower(TowerConfig(evidence=EvidenceRefinerConfig())).eval().requires_grad_(False)
    tower.authority.capture()
    rows = []
    for pages in pages_list:
        g = torch.Generator().manual_seed(pages)
        context = torch.randint(32, 127, (pages, 32), dtype=torch.uint8, generator=g)
        row = {'pages': pages}
        for layout in ('wide', 'compact'):
            rt = SwarmRuntime(tower, RuntimeConfig(postings=layout))
            d = rt.create(context, context.reshape(-1)[:64])
            rt.run([rt.act(d, 'recurrent')])
            samples, logits = [], []
            for _ in range(count):
                start = time.perf_counter()
                request = rt.act(d, 'recurrent')
                rt.run([request])
                samples.append(time.perf_counter() - start)
                logits.append(request.result()[1])
            row[layout] = {'recurrent_act': stats(samples), 'materializations': rt.pool.product.materializations}
            row.setdefault('logits', []).append(torch.cat(logits))
            rt.close()
        a, b = row.pop('logits')
        row['logits_identical'] = bool(torch.equal(a, b))
        rows.append(row)
    return rows


def scheduler_overhead(torch, weights, drones: int = 16, count: int = 40) -> dict:
    """Wall time of a batched relational round not spent in kernels or resident reads, per action."""
    from elpis_unified.relational import fixtures
    from elpis_unified.relational.swarm import RelationalSwarmRuntime
    torch.set_num_threads(1)
    tower = build(torch, weights, 1)
    episodes = [fixtures.lookup(500 + i, rows=1, length=64) for i in range(drones)]
    runtime = RelationalSwarmRuntime(tower)
    ids = runtime.create_many([dict(pages=e.pages[0], prefix=e.x[0, :1].to(torch.uint8)) for e in episodes])
    rounds, kernels = [], []
    for t in range(count):
        runtime.batches.clear()
        start = time.perf_counter()
        requests = [runtime.act(d, 'relational', byte=int(e.x[0, t + 1])) for d, e in zip(ids, episodes)]
        runtime.run(requests)
        rounds.append(time.perf_counter() - start)
        kernels.append(sum(b[2] for b in runtime.batches))
    runtime.close()
    per_action = [(r - k) / drones for r, k in zip(rounds[4:], kernels[4:])]
    return {'drones': drones, 'scheduler_and_session_us_per_action': stats(per_action),
            'round': stats(rounds[4:])}


def recurrent_single(torch, count: int = 40) -> dict:
    """The R11 recurrent policy on one session (16 resident pages), for comparison with a relational hop."""
    from elpis_unified import EvidenceRefinerConfig, TowerConfig, UnifiedTower
    from elpis_unified.relational import fixtures
    from elpis_unified.session import TowerSession
    torch.set_num_threads(1)
    tower = UnifiedTower(TowerConfig(evidence=EvidenceRefinerConfig())).eval().requires_grad_(False)
    ep = fixtures.chain(5, rows=1, length=64)
    s = TowerSession(tower)
    s.admit_initial(ep.pages[0], ep.x[0, :24].to(torch.uint8))
    samples = []
    for t in range(24, count + 24):
        ticket, _ = timed(s.prepare_recurrent, samples)
        s.commit(ticket, ep.x[0, t:t + 1].reshape(1, 1))
    s.retire()
    return stats(samples)


def main(argv=None) -> int:
    import torch
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--weights', default=None)
    parser.add_argument('--count', type=int, default=200)
    parser.add_argument('--out', default=str(ROOT / 'evidence' / 'R12'))
    args = parser.parse_args(argv)
    from harness import environment, git_head, sha256_file
    base = {'environment': environment(), 'git': git_head(), 'device': 'cpu', 'dtype': 'float32',
            'weights': None if not args.weights else sha256_file(args.weights),
            'note': 'shared virtual machine; plans are forced through the route heads (weights zeroed, bias '
                    'set) so each path is measured'}
    performance = {'schema': 'elpis-relational-performance/1', **base,
                   'measurements': [measure(torch, t, args.weights, args.count) for t in (1, 4)],
                   'substrate_latency_1_thread': substrate_latency(torch, args.count),
                   'apra_recurrent_single_session': recurrent_single(torch),
                   'recurrence_by_context_1_thread': recurrence_by_context(torch),
                   'scheduler_overhead': scheduler_overhead(torch, args.weights)}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'runtime_performance.json').write_text(json.dumps(performance, indent=1) + '\n')
    split = profile_split(torch, args.weights)
    native = {'schema': 'elpis-native-execution/1', **base, 'two_hop_action_profile': split,
              'native_operators': [],
              'decision': 'no new native operator: the relational path is a handful of dense matrix products and '
                          'one resident read per hop; no measured hot loop is left in Python that a native '
                          'operator would remove, and the frozen kernels already run as the qualified PyTorch code',
              'retained_python_reference': True,
              'autograd': 'training uses the PyTorch reference path only'}
    (out / 'native_execution.json').write_text(json.dumps(native, indent=1) + '\n')
    for m in performance['measurements']:
        print(m['threads'], {k: (v['complete']['p50_us'], v['complete']['p99_us']) for k, v in m.items()
                             if k.startswith('plan')}, 'core', m['core_direct_complete']['p50_us'])
    print(json.dumps(split)[:600])
    return 0


if __name__ == '__main__':
    sys.exit(main())
