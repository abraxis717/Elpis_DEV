#!/usr/bin/env python3
"""R11E: the single-row kernel paths against the batched ones and reference sessions.

The ERSA arithmetic is unchanged (the traced graph of R10); what changed is the
bookkeeping around one row: the finite and protected-column predicates and
handing over freshly computed tensors without copies.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from harness import Suite, run_main  # noqa: E402

import torch  # noqa: E402

SEED = 40001


def predicates(suite):
    from elpis_unified.swarm.ops import all_finite, compact, rows_finite
    g = torch.Generator().manual_seed(SEED)
    cases = []
    for bad in (None, float('nan'), float('inf'), float('-inf'), 3.3e38, -3.3e38, 1e-45, -0.0):
        x = torch.randn(1, 4, 32, 32, generator=g)
        if bad is not None:
            x[0, 2, 5, 7] = bad
        cases.append(x)
    suite.check(all(rows_finite(x) == all_finite(x).tolist() for x in cases),
                'the single-row finite predicate equals the per-row one (NaN, infinities, extremes)')
    old = torch.randn(1, 4, 32, 32, generator=g)
    pairs = [(old, old.clone())]
    for at, value in (((0, 1, 2, 0), 9.0), ((0, 1, 2, 1), float('nan'))):
        new = old.clone()
        new[at] = value
        pairs.append((old, new))
    nan = old.clone()
    nan[0, 0, 0, 0] = float('nan')
    pairs.append((nan, nan.clone()))
    suite.check(all(torch.equal(n[..., :3], o[..., :3]) == bool((n[..., :3] == o[..., :3]).all())
                    for o, n in pairs), 'the protected-column predicate equals the elementwise one')
    big = torch.zeros(1, 67, 128)
    view = big[:, -3:]
    suite.check(compact(view).untyped_storage().nbytes() == view.numel() * 4 and compact(big) is big
                and torch.equal(compact(view), view), 'views are copied to their own storage, owners handed over')


def script(steps: int, seed: int) -> list:
    import random
    rng = random.Random(seed)
    out = []
    for i in range(steps):
        if i % 9 == 4:
            out.append(('observe', bytes(rng.randrange(32, 127) for _ in range(rng.choice((1, 2, 33, 70, 200))))))
        out.append(('act', ('direct', 'direct', 'refined', 'adaptive', 'recurrent')[rng.randrange(5)], rng.randrange(32)))
    return out


def single_and_batched(suite):
    """One drone (single-row paths), two identical drones (batched paths) and a reference session."""
    import q10_swarm as q

    from elpis_unified.session import TowerSession
    from elpis_unified.swarm.runtime import RuntimeConfig, SwarmRuntime
    for name in ('core', 'full', 'experts'):
        config = q.configs()[name]
        pages = q.context(100, 32)
        prefix = pages.reshape(-1)[:40]
        reference = TowerSession(q.frozen(config))
        reference.admit_initial(pages, prefix)
        one = SwarmRuntime(q.frozen(config), RuntimeConfig())
        two = SwarmRuntime(q.frozen(config), RuntimeConfig())
        a = one.create(pages, prefix)
        b, c = two.create_many([dict(pages=pages, prefix=prefix)] * 2)
        problems = []
        for k, op in enumerate(script(60, SEED + len(name))):
            if op[0] == 'observe':
                reference.observe_external(op[1])
                one.run([one.observe(a, op[1])])
                two.run([two.observe(b, op[1]), two.observe(c, op[1])])
                continue
            _, policy, page = op
            if policy == 'recurrent' and reference.model.evidence is None:
                policy = 'direct'
            kwargs = {'prefix': pages[page, :24]} if policy in ('refined', 'adaptive') else {}
            ticket, logits, _ = reference.hypothesize(policy, **kwargs)
            byte = int(logits[0].argmax())
            reference.commit(ticket, torch.tensor([[byte]]))
            x = one.act(a, policy, **kwargs)
            y, z = two.act(b, policy, **kwargs), two.act(c, policy, **kwargs)
            one.run([x])
            two.run([y, z])
            for r in (x, y, z):
                if not (r.result()[0] == byte and torch.equal(r.result()[1], logits)):
                    problems.append(f'step {k} {policy}')
        states = [one.drones[a].session, two.drones[b].session, two.drones[c].session]
        same = all(torch.equal(s._h, reference._h) and torch.equal(s._s.cells[0], reference._s.cells[0])
                   and torch.equal(s._s.tails[0], reference._s.tails[0]) and s.revisions() == reference.revisions()
                   for s in states)
        compacted = all(t.untyped_storage().nbytes() == t.numel() * t.element_size()
                        for s in states[:1] for t in (s._h, s._s.cells[0], s._s.tails[0]))
        suite.check(not problems and same,
                    f'{name}: single-row, batched and reference execution agree bit for bit over 60 steps',
                    problems=problems[:4])
        suite.check(compacted, f'{name}: a drone holds no buffer beyond its own state')
        one.close()
        two.close()


def failures(suite):
    """A non-finite state fails only the request and leaves the drone's state as it was."""
    import q10_swarm as q

    from elpis_unified.swarm.runtime import SwarmRuntime
    runtime = SwarmRuntime(q.frozen(q.configs()['core']))
    pages = q.context(100, 32)
    d = runtime.create(pages, pages.reshape(-1)[:40])
    runtime.run([runtime.act(d)])
    session = runtime.drones[d].session
    good_cells = session._s.cells[0]
    bad = good_cells.clone()
    bad[0, 0, 4, 4] = float('nan')
    session._s.cells = [bad]
    request = runtime.act(d)
    runtime.run([request])
    failed = request.state == 'failed' and session._s.cells[0] is bad and session._pending is None
    session._s.cells = [good_cells]
    again = runtime.act(d)
    runtime.run([again])
    suite.check(failed and again.state == 'done', 'a non-finite commit fails, changes nothing and the drone goes on',
                error=str(request.error))
    runtime.close()


def main() -> int:
    suite = Suite('q11_kernels', 'R11', seed=SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    for check in (predicates, single_and_batched, failures):
        check(suite)
    return suite.finish()


if __name__ == '__main__':
    sys.exit(run_main(main))
