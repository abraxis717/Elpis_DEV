#!/usr/bin/env python3
"""R12I: relational execution in the shared swarm equals each drone's own execution exactly.

Routing is exercised with non-zero interfaces (random head weights), so drones take
different plans, depths and publications; nothing here measures learned quality.
Scaling and resource measurements are in tools/relational_swarm_benchmark.py.
"""
from __future__ import annotations

import collections
import sys
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from harness import Suite, add_repo_paths, run_main  # noqa: E402

add_repo_paths()
STEPS = 16


class Channel:
    """The publication surface sessions read."""

    def __init__(self, signal):
        self.publication = types.SimpleNamespace(sequence=1, signal=signal)

    def publish(self, signal):
        self.publication = types.SimpleNamespace(sequence=self.publication.sequence + 1, signal=signal)

    def latest(self):
        return self.publication


def channel_of(ep):
    return None if ep.signal is None else Channel(float(ep.signal[0]))


def tower_for(torch, substrate, extra=()):
    from elpis_unified import TowerConfig, UnifiedTower
    from elpis_unified.relational import RelationalConfig
    base = RelationalConfig(substrate=substrate)
    tower = UnifiedTower(TowerConfig(relational=RelationalConfig(
        substrate=substrate, relationships=base.relationships + tuple(extra)))).eval().requires_grad_(False)
    g = torch.Generator().manual_seed(3)
    with torch.no_grad():
        for name, p in tower.relational.named_parameters():
            if 'heads' in name:
                p.add_(torch.randn(p.shape, generator=g) * (0.05 if p.dim() == 2 else 0.02))
        for faculty in ('orient', 'decide', 'observe'):
            for head, module in tower.relational.faculties[faculty].heads.items():
                if head.endswith(('route', 'continue', 'gate')):
                    module.bias.fill_(0.1)
    tower.authority.capture()
    return tower


def events(i, t):
    """What happens to drone ``i`` before its action ``t`` (beyond the action itself)."""
    return {(1, 5): 'observe', (2, 7): 'deliberate', (4, 9): 'publish', (0, 6): 'fork'}.get((i, t))


def reference_run(torch, tower, episodes):
    """Each drone alone, on its own session (a fork is replayed as a session fed the same history)."""
    from elpis_unified.relational.session import RelationalSession
    logs, finals = [], []
    for i, ep in enumerate(episodes):
        channel = channel_of(ep)
        s = RelationalSession(tower, temporal=channel)
        s.admit_initial(ep.pages[0], ep.x[0, :1].to(torch.uint8))
        out = []
        for t in range(STEPS):
            event = events(i, t)
            if event == 'observe':
                s.observe_relational(b'qrs')
            elif event == 'deliberate':
                out.append(('deliberate', s.deliberate()['hops']))
            elif event == 'publish':
                channel.publish(-0.5)
            ticket, logits, report = s.prepare_relational()
            out.append(('logits', logits.clone(), report['hops'], tuple(report['pages'])))
            s.commit(ticket, ep.x[0, t + 1:t + 2].reshape(1, 1))
            out.append(('state', s._h.clone()))
        logs.append(out)
        finals.append((s._s.cells[0].clone(), s.register.value.clone(), dict(s.relational_counters)))
        s.retire()
    return logs, finals


def swarm_run(torch, tower, episodes):
    from elpis_unified.relational.swarm import RelationalSwarmRuntime
    runtime = RelationalSwarmRuntime(tower)
    channels = [channel_of(ep) for ep in episodes]
    ids = runtime.create_many([dict(pages=ep.pages[0], prefix=ep.x[0, :1].to(torch.uint8), temporal=ch)
                               for ep, ch in zip(episodes, channels)])
    logs = [[] for _ in episodes]
    steps = [0] * len(episodes)
    pending: dict = {}
    forks = []
    while any(t < STEPS for t in steps) or pending:
        for i, ident in enumerate(ids):
            if i in pending or steps[i] >= STEPS:
                continue
            event, requests = events(i, steps[i]), []
            if event == 'observe':
                requests.append(('observe', runtime.observe_relational(ident, b'qrs')))
            elif event == 'deliberate':
                requests.append(('deliberate', runtime.deliberate(ident)))
            elif event == 'publish':
                channels[i].publish(-0.5)
            elif event == 'fork':
                child = runtime.fork(ident)
                forks.append((i, steps[i], child))
            requests.append(('propose', runtime.propose(ident, 'relational')))
            pending[i] = requests
        runtime.step()
        for i in list(pending):
            requests = pending[i]
            if not all(r.done() for _, r in requests):
                continue
            if requests[0][0] == 'commit':
                requests[0][1].result()
                logs[i].append(('state', runtime.drones[ids[i]].session._h.clone()))
                steps[i] += 1
                del pending[i]
                continue
            for kind, request in requests:
                if kind == 'deliberate':
                    logs[i].append(('deliberate', request.result()['hops']))
                elif kind == 'propose':
                    ticket, logits, _ = request.result()
                    path = runtime.drones[ids[i]].session
                    logs[i].append(('logits', logits.clone(), None, None))
                    pending[i] = [('commit', runtime.commit(ids[i], ticket, int(episodes[i].x[0, steps[i] + 1])))]
    return runtime, ids, logs, forks


def compare(torch, a, b):
    worst = 0.0
    same = len(a) == len(b)
    for x, y in zip(a, b):
        same &= x[0] == y[0]
        if x[0] == 'deliberate':
            same &= x[1] == y[1]
        else:
            same &= torch.equal(x[1], y[1])
            worst = max(worst, float((x[1] - y[1]).abs().max()))
    return same, worst


def parity(suite, torch, substrate, extra=()):
    from elpis_unified.relational import fixtures
    label = substrate + (f'+{",".join(extra)}' if extra else '')
    tower = tower_for(torch, substrate, extra)
    episodes = [fixtures.FAMILIES[f](seed, rows=1) for f, seed in
                (('lookup', 5), ('chain', 6), ('register_lookup', 7), ('delayed', 8), ('temporal', 9),
                 ('lookup', 10), ('geometric', 11), ('register', 12))]
    logs, finals = reference_run(torch, tower, episodes)
    runtime, ids, got, forks = swarm_run(torch, tower, episodes)
    worst, exact = 0.0, True
    for i in range(len(episodes)):
        same, error = compare(torch, logs[i], got[i])
        exact &= same
        worst = max(worst, error)
        cells, register, counters = finals[i]
        session = runtime.drones[ids[i]].session
        exact &= torch.equal(cells, session._s.cells[0]) and torch.equal(register, session.register.value) \
            and counters == dict(session.relational_counters)
    plans = collections.Counter(x[2] for out in logs for x in out if x[0] == 'logits')
    suite.check(exact and worst == 0.0, f'{label}: batched relational execution equals every drone alone bit for bit '
                '(actions, states, registers, counters)', max_logit_error=worst, plans=dict(plans))
    suite.check(len(plans) == 3, f'{label}: direct, one-hop and two-hop trajectories run together', plans=dict(plans))
    batches: dict = collections.defaultdict(list)
    for kind, size, *_ in runtime.batches:
        batches[kind].append(size)
    suite.metric(f'{label}/batches', {k: {'dispatches': len(v), 'largest': max(v)} for k, v in batches.items()})
    for parent, at, child in forks:
        session = runtime.drones[child].session
        suite.check(session.register is not runtime.drones[ids[parent]].session.register,
                    f'{label}: a fork owns its register')
        runtime.retire(child)
    runtime.close()


def lifecycle(suite, torch):
    from elpis_unified.relational import fixtures
    from elpis_unified.relational.swarm import RelationalSwarmRuntime
    tower = tower_for(torch, 'dense')
    with torch.no_grad():
        tower.relational.faculties['orient'].heads['orient_route'].bias.fill_(5.0)
        tower.relational.faculties['decide'].heads['decide_continue'].bias.fill_(5.0)
    tower.authority.capture()
    runtime = RelationalSwarmRuntime(tower)
    eps = [fixtures.lookup(30 + i, rows=1) for i in range(6)]
    ids = runtime.create_many([dict(pages=e.pages[0], prefix=e.x[0, :1].to(torch.uint8)) for e in eps])
    alone = RelationalSwarmRuntime(tower)
    expected = []
    for e in eps:
        [i] = alone.create_many([dict(pages=e.pages[0], prefix=e.x[0, :1].to(torch.uint8))])
        r = alone.propose(i, 'relational')
        alone.run([r])
        expected.append(r.result()[1].clone())
        alone.retire(i)
    alone.close()
    requests = [runtime.propose(i, 'relational') for i in ids]
    runtime.step()                                            # orientation computed, retrievals pending
    runtime.retire(ids[1])
    runtime.suspend(ids[2])
    runtime.run([requests[0], requests[3], requests[4], requests[5]])
    suite.check(requests[1].state == 'cancelled', 'retiring a drone cancels its pending relational computation')
    suite.check(not requests[2].done(), 'a suspended drone holds its pending proposal')
    runtime.resume(ids[2])
    runtime.run([requests[2]])
    suite.check(all(torch.equal(requests[k].result()[1], expected[k]) for k in (0, 2, 3, 4, 5)),
                'retirement and suspension leave the other drones exact')
    parameters = sum(p.numel() * p.element_size() for p in tower.parameters())
    session = runtime.drones[ids[0]].session
    private = sum(t.numel() * t.element_size() for t in (*session._s.cells, *session._s.tails, session._h,
                                                         session.register.value))
    suite.check(all(runtime.drones[i].session.model.tower is tower for i in runtime.drones),
                'every drone reads one tower parameter hierarchy')
    suite.metric('shared_parameter_bytes', parameters)
    suite.metric('private_core_state_bytes', private)
    suite.metric('register_bytes', session.register.value.numel() * session.register.value.element_size())
    pending = sum(t.numel() * t.element_size() for t in
                  (torch.zeros(1, 128), torch.zeros(1, 64), torch.zeros(1, 64), torch.zeros(1, 128),
                   torch.zeros(1, 2), torch.zeros(1, 64)))
    suite.metric('pending_proposal_tensor_bytes', pending)
    for i in list(runtime.drones):
        runtime.retire(i)
    suite.check(not runtime.drones and not runtime.busy(), 'all drones retired, nothing left pending')
    runtime.close()


def main() -> int:
    import torch
    torch.set_num_threads(1)
    suite = Suite('q12_swarm', 'R12', seed=40001)
    parity(suite, torch, 'dense')
    parity(suite, torch, 'sparse')
    parity(suite, torch, 'dense', extra=('observe.stimulate',))
    lifecycle(suite, torch)
    return suite.finish()


if __name__ == '__main__':
    sys.exit(run_main(main))
