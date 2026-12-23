#!/usr/bin/env python3
"""R12A: orientation-centered OODA topology on the executable session and runtime.

Routing is forced through head biases on an otherwise neutral substrate, so each
path is exercised on purpose; nothing here measures learned behavior.
"""
from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from harness import Suite, add_repo_paths, run_main  # noqa: E402

add_repo_paths()


def tower_with(torch, *, route=0.0, cont=0.0, gates=0.0, substrate='dense'):
    from elpis_unified import TowerConfig, UnifiedTower
    from elpis_unified.relational import RelationalConfig
    tower = UnifiedTower(TowerConfig(relational=RelationalConfig(substrate=substrate))).eval().requires_grad_(False)
    heads = tower.relational.faculties
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for faculty in heads.values():                       # nontrivial published values and messages
            for head in faculty.heads.values():
                head.weight.copy_(torch.randn(head.weight.shape, generator=g) * 0.02)
        heads['orient'].heads['orient_route'].bias.fill_(route)
        heads['decide'].heads['decide_continue'].bias.fill_(cont)
        heads['orient'].heads['orient_publish_gate'].bias.fill_(gates)
        heads['observe'].heads['observe_publish_gate'].bias.fill_(gates)
    tower.authority.capture()
    return tower


def session_on(torch, tower, seed=5, temporal=None, family='lookup'):
    from elpis_unified.relational import fixtures
    from elpis_unified.relational.session import RelationalSession
    ep = fixtures.FAMILIES[family](seed, rows=1)
    s = RelationalSession(tower, temporal=temporal)
    s.admit_initial(ep.pages[0], ep.x[0, :24].to(torch.uint8))
    return s, ep


def carrier_pages(s):
    return s.model.resident.pages.clone()


def topology(suite, torch):
    tower = tower_with(torch, route=-5.0)
    s, ep = session_on(torch, tower)
    reads, pages = s.model.resident.reads, carrier_pages(s)
    ticket, _ = s.prepare()
    s.commit(ticket, torch.tensor([[65]]))
    ticket, _, report = s.prepare_relational()
    s.discard(ticket)
    suite.check(s.model.resident.reads == reads and report['hops'] == 0,
                'direct action: implicit guidance from orientation to action needs no retrieval')

    ev = s.observe(torch.tensor(list(b'CTXT:ns0') + [0] * 16, dtype=torch.uint8))
    suite.check(s.model.resident.reads == reads + 1 and s._pending is None and s.commits == 1
                and ev is not None, 'retrieval without action: a resident read issues no ticket and commits nothing')
    s.retire()

    tower = tower_with(torch, route=5.0, gates=5.0)
    s, _ = session_on(torch, tower)
    pages, commits, cells = carrier_pages(s), s.commits, s._s.cells[0].clone()
    report = s.deliberate()
    suite.check(report['hops'] == 1 and report['published'] == 2 and s._pending is None and s.commits == commits,
                'deliberate: retrieve, refine and publish without a next-byte request', report=report)
    suite.check(torch.equal(s._s.cells[0], cells),
                'internal deliberation evolves published state only; the ERSA state advances by bytes alone')
    first = s.register.value.clone()
    s.deliberate()
    suite.check(float(first.abs().sum()) > 0 and torch.equal(s.register.value, first),
                'repeated deliberation on an unchanged orientation and context is idempotent (bounded)')
    before = s.register.publications
    s.observe_relational(b'qr')
    suite.check(s.register.publications == before + 4 and s.commits == commits and s._pending is None
                and s.incremental_observations == 2,
                'independent observation publication: each admitted byte publishes, no action is prepared')
    suite.check(torch.equal(carrier_pages(s), pages) and s.full_context_admissions == 1,
                'deliberation and observation leave resident context bytes unchanged')
    s.retire()

    tower = tower_with(torch, route=5.0, cont=5.0)
    s, _ = session_on(torch, tower)
    kinds = []
    drive_kernels = s.kernels

    class Recording:
        def __getattr__(self, name):
            fn = getattr(drive_kernels, name)

            def wrapped(items):
                kinds.append(name)
                return fn(items)
            return wrapped
    s.kernels = Recording()
    calls = []
    encode = tower.harp.encode_page
    tower.harp.encode_page = lambda *a, **k: (calls.append(1), encode(*a, **k))[1]
    try:
        commits = s.commits
        ticket, _, report = s.prepare_relational()
    finally:
        tower.harp.encode_page = encode
    suite.check(report['hops'] == 2 and len(report['pages']) == 2 and s.commits == commits,
                'hypothesis revision: a second retrieval and refinement revise the hypothesis before commitment')
    suite.check(kinds == ['orient', 'hop', 'hop', 'act'],
                'true dependency joins: orientation, then each retrieval-bound refinement, then integration',
                kinds=kinds)
    suite.check(not calls, 'relational reasoning re-encodes no resident page (no hidden full-context admission)')
    s.commit(ticket, torch.tensor([[66]]))
    suite.expect_raise(lambda: s.commit(ticket, torch.tensor([[66]])), RuntimeError, 'a committed ticket is single-use')
    ticket, _, _ = s.prepare_relational()
    s.discard(ticket)
    suite.expect_raise(lambda: s.commit(ticket, torch.tensor([[66]])), RuntimeError, 'a discarded ticket cannot commit')
    ticket, _, _ = s.prepare_relational()
    s.ingest_resident(b'x' * 64)
    suite.expect_raise(lambda: s.commit(ticket, torch.tensor([[66]])), RuntimeError,
                       'an evidence-bound ticket is stale after a resident append')
    s.discard(ticket)
    s.retire()

    tower = tower_with(torch, route=5.0, gates=5.0)
    s, _ = session_on(torch, tower)
    s.deliberate()
    held = s.register.value.clone()
    s.ingest_resident(b'y' * 64)
    read = s.register.read(s._register_tags())
    suite.check(float(held.abs().sum()) > 0 and float(read.abs().sum()) == 0.0 and s.register.invalidations == 1,
                'published results are invalidated when the context they were built from changes',
                invalidations=s.register.invalidations)
    s.retire()


def joins_and_validation(suite, torch):
    from elpis_unified.relational.contracts import Proposal, Revisions, validate
    now = Revisions(7, 2, 1, 3)
    u = torch.zeros(1, 128)
    good = Proposal('orient.query', 'orient', 'observe', u, now, cue=b'CTXT:ns0')
    suite.check(validate(good, now, max_hops=2) is None, 'a current, well-formed proposal is accepted')
    for label, change in (('stale position', Revisions(6, 2, 1, 3)), ('stale context', Revisions(7, 1, 1, 3)),
                          ('stale address epoch', Revisions(7, 2, 0, 3)), ('stale weights', Revisions(7, 2, 1, 2))):
        reason = validate(Proposal('orient.query', 'orient', 'observe', u, change, cue=b'CTXT:ns0'), now, max_hops=2)
        suite.check(reason is not None, f'{label} is rejected', reason=reason)


def scheduler_side(suite, torch):
    from elpis_unified import TowerConfig, UnifiedTower
    from elpis_unified.relational import RelationalConfig, fixtures
    from elpis_unified.session import TowerSession
    tower = UnifiedTower(TowerConfig(relational=RelationalConfig())).eval().requires_grad_(False)
    ep = fixtures.lookup(3, rows=1)
    s = TowerSession(tower)
    s.admit_initial(ep.pages[0], ep.x[0, :24].to(torch.uint8))
    _, _, report = s.hypothesize('refined', prefix=torch.tensor(list(b'CTXT:ns0') + [0] * 16, dtype=torch.uint8))
    suite.check(report['jobs'] == ['orientation', 'resident', 'decide'],
                'the dependency executor joins the refined decision on the resident read', jobs=report['jobs'])
    s.discard(s._pending)
    s.retire()


def concurrency(suite, torch):
    from elpis_unified.relational import fixtures
    from elpis_unified.relational.swarm import RelationalSwarmRuntime
    tower = tower_with(torch, route=5.0, cont=5.0)
    runtime = RelationalSwarmRuntime(tower)
    ep = fixtures.lookup(9, rows=1)
    ids = runtime.create_many([dict(pages=ep.pages[0], prefix=ep.x[0, :24].to(torch.uint8))] * 5)
    slow = [runtime.propose(i, 'relational') for i in ids[:4]]
    quick = runtime.propose(ids[4], 'direct')
    order = []
    while not (quick.done() and all(r.done() for r in slow)):
        runtime.step()
        order.append((quick.done(), sum(r.done() for r in slow)))
    first_quick = next(i for i, (q, _) in enumerate(order) if q)
    first_slow = next((i for i, (_, n) in enumerate(order) if n), len(order))
    suite.check(first_quick < first_slow,
                'a direct action completes while other drones are mid-reasoning (no phase barrier)',
                quick=first_quick, slow=first_slow)
    for r in slow:
        ticket, _, _ = r.result()
        runtime.discard(ids[slow.index(r)], ticket)
    runtime.discard(ids[4], quick.result()[0])
    runtime.run()
    runtime.close()


def temporal(suite, torch):
    from elpis_unified.temporal import HISTORY, TemporalChannel
    history = torch.sin(torch.arange(HISTORY) / 9.0)
    release = threading.Event()

    def forecaster(window):
        release.wait(5.0)
        return None
    channel = TemporalChannel(history, forecaster=forecaster)
    tower = tower_with(torch, route=5.0)
    s, _ = session_on(torch, tower, temporal=channel)
    worker = threading.Thread(target=channel.observe, args=(0.5,))
    worker.start()
    time.sleep(0.05)                            # the forecaster now holds the policy lock
    started = time.perf_counter()
    ticket, _, _ = s.prepare_relational()
    waited = time.perf_counter() - started
    s.discard(ticket)
    release.set()
    worker.join(10)
    suite.check(waited < 1.0 and s.conditionings == 0,
                'a relational action never waits for a forecast in progress', seconds=round(waited, 4))
    ticket, _, _ = s.prepare_relational()
    before = s.conditionings
    s.commit(ticket, torch.tensor([[70]]))
    suite.check(before == 0 and s.conditionings == 1,
                'a publication conditions the state only at the next boundary')
    s.retire()


def main() -> int:
    import torch
    torch.set_num_threads(1)
    suite = Suite('q12_topology', 'R12', seed=40001)
    topology(suite, torch)
    joins_and_validation(suite, torch)
    scheduler_side(suite, torch)
    concurrency(suite, torch)
    temporal(suite, torch)
    return suite.finish()


if __name__ == '__main__':
    sys.exit(run_main(main))
