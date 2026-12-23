#!/usr/bin/env python3
"""R11G/H: split recurrence hops, deadlines, adaptive batch limits, reclamation and cancellation.

Exactness here is against the runtime with the new behaviour disabled, which
q10 and q11_context compare with reference sessions.
"""
from __future__ import annotations

import gc
import sys
import weakref
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from harness import Suite, run_main  # noqa: E402

import torch  # noqa: E402

SEED = 40001


def setup(config: str, n: int, **options):
    import q10_swarm as q

    from elpis_unified.swarm.runtime import RuntimeConfig, SwarmRuntime
    runtime = SwarmRuntime(q.frozen(q.configs()[config]), RuntimeConfig(**options))
    base = q.context(100, 64)
    ids = runtime.create_many([dict(pages=base, prefix=base.reshape(-1)[:40 + 3 * k]) for k in range(n)])
    return runtime, ids, base


def mixed_round(runtime, ids, base, step: int) -> list:
    routes = ('direct', 'recurrent', 'refined', 'adaptive', 'recurrent')
    requests = []
    for k, d in enumerate(ids):
        route = routes[(k + step) % len(routes)]
        kwargs = {'prefix': base[(k + step) % len(base), :24]} if route in ('refined', 'adaptive') else {}
        if step % 3 == 1 and k == 0:
            requests.append(runtime.observe(d, bytes(range(40, 110))))
        else:
            requests.append(runtime.act(d, route, **kwargs))
    runtime.run(requests)
    return [(r.result()[0], r.result()[1], r.result()[2]) if r.kind == 'act' else r.result() for r in requests]


def same(a: list, b: list) -> bool:
    for x, y in zip(a, b):
        if isinstance(x, tuple):
            if not (x[0] == y[0] and torch.equal(x[1], y[1]) and x[2] == y[2]):
                return False
        elif x != y:
            return False
    return len(a) == len(b)


def variants(suite):
    """Split hops, deadline order, a latency budget: same outputs, only the dispatch order differs."""
    logs = {}
    for name, options in (('baseline', dict(split_hops=False)), ('split', {}), ('deadline', dict(order='deadline')),
                          ('budget', dict(latency_budget_us=500.0)), ('immediate', dict(policy='immediate'))):
        runtime, ids, base = setup('full', 8, **options)
        logs[name] = [mixed_round(runtime, ids, base, step) for step in range(9)]
        if name == 'budget':
            limits = dict(runtime._limits)
        runtime.close()
    for name in ('split', 'deadline', 'budget', 'immediate'):
        suite.check(all(same(a, b) for a, b in zip(logs['baseline'], logs[name])),
                    f'{name}: every output equals the unsplit default runtime bit for bit')
    suite.check(any(v < 256 for v in limits.values()), 'a tight latency budget lowers batch limits',
                limits={str(k): v for k, v in limits.items()})


def interleaving(suite):
    """Direct requests submitted behind running recurrences complete before them; hops alternate."""
    runtime, ids, base = setup('evidence', 8)
    heavy = [runtime.act(d, 'recurrent') for d in ids[:4]]
    for _ in range(3):
        runtime.step()
    light = [runtime.act(d) for d in ids[4:]]
    previous_bulk, violations, dispatches = False, 0, 0
    bulk = ('hop', 'ingest')
    while not all(r.done() for r in heavy + light):
        runtime._start()                                       # as step() does before choosing
        waiting = any(key[0] not in bulk and queue for key, queue in runtime._ready.items())
        runtime.step()
        current_bulk = runtime.batches[-1][0] in bulk
        violations += previous_bulk and current_bulk and waiting
        previous_bulk, dispatches = current_bulk, dispatches + 1
    suite.check(max(r.finished for r in light) < min(r.finished for r in heavy),
                'direct requests overtake running recurrences')
    suite.check(violations == 0, 'no two bulk operations run back to back while interactive work waits',
                violations=violations, dispatches=dispatches)

    # interactive work that never stops arriving must not starve any recurrence or reorder them
    heavy = [runtime.act(d, 'recurrent') for d in ids[:4]]
    light = {d: runtime.act(d) for d in ids[4:]}
    dispatches = 0
    while not all(r.done() for r in heavy) and dispatches < 2000:
        for d in ids[4:]:
            if light[d].done():
                light[d] = runtime.act(d)
        runtime.step()
        dispatches += 1
    order = sorted(range(4), key=lambda i: heavy[i].finished if heavy[i].done() else float('inf'))
    suite.check(all(r.done() for r in heavy) and order == [0, 1, 2, 3],
                'under unending interactive load recurrences finish in the order they arrived',
                order=order, done=[r.done() for r in heavy], dispatches=dispatches)
    runtime.run(list(light.values()))
    runtime.close()


def deadlines(suite):
    runtime, ids, _ = setup('core', 4, order='deadline')
    loose = [runtime.commit(ids[0], None, 0, deadline_us=1e9)]      # a failing commit, deadline far away
    tight = runtime.act(ids[1], deadline_us=0.0)
    runtime.run(loose + [tight])
    suite.check(runtime.counters['deadline_missed'] == 1, 'a zero deadline is counted as missed',
                counters=dict(runtime.counters))
    first = runtime.act(ids[2], deadline_us=5e8)
    urgent = runtime.propose(ids[3], deadline_us=1e6)
    observe = runtime.observe(ids[0], bytes(range(32, 64)), deadline_us=1e9)
    runtime.run([first, urgent, observe])
    suite.check(urgent.finished <= first.finished <= observe.finished, 'earliest deadlines are served first')
    runtime.close()


def cancellation(suite):
    """Cancelling a recurrence between its retrieval and interpretation leaves a usable drone."""
    runtime, ids, base = setup('evidence', 3)
    reference, ref_ids, _ = setup('evidence', 3)
    for rt, d in ((runtime, ids), (reference, ref_ids)):
        rt.run([rt.act(x) for x in d])
    request = runtime.act(ids[0], 'recurrent')
    runtime.step()                                                    # retrieval of the first hop
    cancelled = runtime.cancel(request)
    session = runtime.drones[ids[0]].session
    suite.check(cancelled and request.state == 'cancelled' and session._pending is None,
                'a recurrence cancelled mid-hop commits nothing and holds no ticket')
    a = runtime.act(ids[0], 'recurrent')
    b = reference.act(ref_ids[0], 'recurrent')
    runtime.run([a])
    reference.run([b])
    suite.check(a.result()[0] == b.result()[0] and torch.equal(a.result()[1], b.result()[1]),
                'the drone continues exactly as if the cancelled request had not been made')
    runtime.close()
    reference.close()


def reclamation(suite):
    """With the heap settled and the cyclic collector off, retiring reclaims every drone object."""
    runtime, ids, base = setup('evidence', 6)
    runtime.run([runtime.act(d, 'recurrent') for d in ids])
    runtime.run([runtime.observe(ids[0], bytes(range(32, 96)))])
    child = runtime.fork(ids[0])
    runtime.settle()
    gc.disable()
    try:
        references = []
        for d in [*ids, child]:
            session = runtime.drones[d].session
            references += [weakref.ref(session), weakref.ref(session.model.resident)]
            if session.resident_evidence is not None:
                references.append(weakref.ref(session.resident_evidence))
            runtime.retire(d)
        del session
        alive = sum(r() is not None for r in references)
        note = runtime.pool.note()
    finally:
        gc.enable()
        gc.unfreeze()
    suite.check(alive == 0, 'reference counting reclaims every retired session, context and evidence',
                alive=alive, tracked=len(references))
    suite.check((note['blocks'], note['directories'], note['evidence_segments'], note['posting_groups'])
                == (0, 0, 0, 0), 'and every shared block, directory, segment and posting group', pool=note)


def main() -> int:
    suite = Suite('q11_runtime', 'R11', seed=SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    for check in (variants, interleaving, deadlines, cancellation, reclamation):
        check(suite)
    return suite.finish()


if __name__ == '__main__':
    sys.exit(run_main(main))
