#!/usr/bin/env python3
"""R15 control mechanics: opt-in parity, parameter ownership, the typed ledger and the counted read service,
equality of batched, single-session and exact-swarm execution, budgets and the sixteen-read witness, discard,
snapshot, fork, deliberation, deterministic resume and frozen conservation. Learned quality is measured by
tools/r15_experiments.py, not here.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from harness import Suite, add_repo_paths, run_main  # noqa: E402

add_repo_paths()


def make_tower(torch, seed=40001, control=True):
    from elpis_unified import TowerConfig, UnifiedTower
    from elpis_unified.recurrent import adapters, config
    from elpis_unified.relational import RelationalConfig
    tower = UnifiedTower(TowerConfig(seed=seed, relational=RelationalConfig(dense_hidden=64, memory={})))
    if control:
        adapters.attach(tower, config.ControlConfig())
    return tower


def busy(torch, tower, seed=3, scale=1.0):
    """Randomized decision heads and memory controller, to exercise every operation path (no training)."""
    g = torch.Generator().manual_seed(seed)
    sub = tower.relational
    with torch.no_grad():
        for head in sub.control.head.values():
            head.weight.copy_(torch.randn(head.weight.shape, generator=g) * scale)
            head.bias.copy_(torch.randn(head.bias.shape, generator=g) * scale)
        for p in (sub.control.inject['orient'].weight, sub.control.inject['decide'].weight):
            p.copy_(torch.randn(p.shape, generator=g) * 0.5)
        sub.memory.head.weight.copy_(torch.randn(sub.memory.head.weight.shape, generator=g) * 0.6)
        sub.memory.head.bias.zero_()
        for name in ('orient', 'observe'):
            f = sub.faculties[name]
            for h in f.heads:
                if h.endswith('publish') or h.endswith('publish_gate') or h == 'orient_query':
                    f.heads[h].weight.copy_(torch.randn(f.heads[h].weight.shape, generator=g) * 0.3)
                    f.heads[h].bias.zero_()
    return served(tower)


def served(tower):
    tower.set_mode(False)
    for p in tower.parameters():
        p.requires_grad_(False)
    tower.authority.capture()
    return tower


def script(torch, tower, orient: str, decide: dict, act: str = 'integrated'):
    """Heads that choose by bias alone (a scripted policy): the witness of mechanics, not of learning."""
    from elpis_unified.recurrent.adapters import INTEGRATE, NEXT, SOURCES
    ctl = tower.relational.control
    with torch.no_grad():
        for head in ctl.head.values():
            head.weight.zero_()
            head.bias.fill_(-100.0)
        ctl.head['orient'].bias[SOURCES.index(orient)] = 0.0
        for op, value in decide.items():
            ctl.head['decide'].bias[NEXT.index(op)] = value
        ctl.head['act'].bias[INTEGRATE.index(act)] = 0.0
    return served(tower)


_OPEN: dict = {}


def admit(tower, ep, row):
    """A new single session (a tower's one resident carrier serves one at a time)."""
    from elpis_unified.recurrent.session import ControlSession
    previous = _OPEN.pop(id(tower), None)
    if previous is not None:
        if previous._pending is not None:
            previous.discard(previous._pending)
        previous.retire()
    session = _OPEN[id(tower)] = ControlSession(tower)
    session.admit_initial(ep.pages[row], ep.x[row, :1])
    return session


def switch_context(session, ep, row, t):
    if ep.switch is not None and int(ep.switch[row]) == t:
        session.evict_oldest(1)
        session.ingest_resident(bytes(ep.pages2[row, -1].tolist()))


def run_single(torch, tower, ep, row, length):
    s = admit(tower, ep, row)
    out = []
    for t in range(length):
        switch_context(s, ep, row, t)
        ticket, logits, report = s.prepare_relational()
        out.append((logits.clone(), report))
        s.commit(ticket, torch.tensor([[int(ep.x[row, t + 1])]]))
    return out, s._s.cells[0].clone(), s


def run_swarm(torch, tower, ep, rows, length):
    from elpis_unified.swarm.runtime import RuntimeConfig
    from elpis_unified.recurrent.swarm import ControlSwarmRuntime
    runtime = ControlSwarmRuntime(tower, RuntimeConfig(capacity=len(rows) + 1, exact=True))
    ids = [runtime.create(ep.pages[r], ep.x[r, :1]) for r in rows]
    outputs = {i: [] for i in ids}
    for t in range(length):
        for i, r in zip(ids, rows):
            switch_context(runtime.drones[i].session, ep, r, t)
        proposals = [runtime.propose(i, 'relational') for i in ids]
        runtime.run(proposals)
        commits = []
        for i, r, request in zip(ids, rows, proposals):
            ticket, logits, _ = request.result()
            outputs[i].append((logits.clone(), runtime.drones[i].session.last_report))
            commits.append(runtime.commit(i, ticket, int(ep.x[r, t + 1])))
        runtime.run(commits)
        for c in commits:
            c.result()
    cells = [runtime.drones[i].session._s.cells[0].clone() for i in ids]
    return [outputs[i] for i in ids], cells, runtime


def decide_ops(report):
    return [op for op in report['ops'] if not op.startswith('orient:')]


def parity(suite, torch):
    from elpis_unified.recurrent import data, evaluate
    from elpis_unified.recurrent.adapters import NEXT, SOURCES
    tower = busy(torch, make_tower(torch))
    seen = {'ops': set(), 'sources': set(), 'reads': 0, 'revisions': 0, 'switched': 0, 'memory_reads': 0}
    mismatches, worst, exact_fail = [], 0.0, []
    length = 12
    for fam, options in (('chase', {}), ('walk', {}), ('redirect', {}), ('held', {'edit': 'relevant'}),
                         ('register_lookup', {}), ('relation', {})):
        ep = data.make(fam, 71, 2, length=length + 1, **options)
        out = evaluate.run(tower, ep)
        singles, single_cells = [], []
        for row in range(2):
            got, cells, _ = run_single(torch, tower, ep, row, length)
            singles.append(got)
            single_cells.append(cells)
        swarm, swarm_cells, _ = run_swarm(torch, tower, ep, [0, 1], length)
        for row in range(2):
            if not torch.equal(single_cells[row], swarm_cells[row]):
                exact_fail.append((fam, row, 'state'))
            for t in range(length):
                logits, report = singles[row][t]
                seen['ops'].update(decide_ops(report))
                seen['sources'].add(report['source'])
                seen['reads'] += report['reads']
                seen['revisions'] += report['revisions']
                seen['switched'] += int(ep.switch is not None and int(ep.switch[row]) == t)
                got = (SOURCES[int(out['source'][row, t])], int(out['reads'][row, t]),
                       [NEXT[i] for i in out['ops'][row, t].tolist() if i >= 0],
                       [p for p in out['path'][row, t].tolist() if p >= 0], int(out['byte'][row, t]))
                want = (report['source'], report['reads'], decide_ops(report),
                        [p for p in report['pages'][:data.MAX_PATH] if p >= 0], int(logits[0].argmax()))
                if got != want:
                    mismatches.append((fam, row, t, got, want))
                worst = max(worst, float((out['logits'][row, t] - logits[0]).abs().max()))
                s_logits, s_report = swarm[row][t]
                if not torch.equal(s_logits, logits) or s_report != report:
                    exact_fail.append((fam, row, t))
        seen['memory_reads'] += int((out['memory_reads'] > 0).sum())
    suite.metric('parity_coverage', {k: sorted(v) if isinstance(v, set) else v for k, v in seen.items()})
    suite.check(len(seen['ops']) >= 4 and len(seen['sources']) >= 3 and seen['revisions'] > 0 and seen['switched'] > 0,
                'parity episodes exercise queries, revisions, refinements, context edits and memory', **{
                    'ops': sorted(seen['ops']), 'sources': sorted(seen['sources']), 'revisions': seen['revisions']})
    suite.check(not mismatches, 'batched hard replay equals the live session: sources, ops, pages, reads, bytes',
                first=str(mismatches[:3]))
    suite.check(worst <= 1e-5, 'batched and live logits agree within 1e-5', worst=worst)
    suite.check(not exact_fail, 'exact swarm equals single sessions bit for bit (logits, reports, state)',
                first=str(exact_fail[:3]))


def ledger_and_service(suite, torch):
    from elpis_unified.recurrent import data
    from elpis_unified.recurrent.events import Budget, Ledger, Proposal, Revisions
    ledger = Ledger(5)
    now = Revisions(3, 1, 0, 1, 2, 2, 2)
    full = Budget(16, 15, 2, 2, 64)
    p = ledger.propose('decide', 'next', now, full, torch.ones(1, 16))
    suite.check(ledger.submit(p, now) is None, 'a current proposal is accepted once')
    cases = {'repeated proposal': p, 'foreign session': Proposal('decide', 'next', now, 6, 9, full),
             'stale revisions': Proposal('decide', 'next', Revisions(2, 1, 0, 1, 2, 2, 2), 5, 10, full),
             'nonfinite payload': Proposal('decide', 'next', now, 5, 11, full, torch.full((1, 16), float('nan'))),
             'exhausted budget': Proposal('decide', 'next', now, 5, 12, Budget(0, 3, 0, 0, 9)),
             'unknown operation': Proposal('orient', 'next', now, 5, 13, full)}
    got = {why: ledger.submit(case, now) for why, case in cases.items()}
    suite.check(all(got[why] == why for why in cases) and ledger.sequence == p.sequence
                and sum(ledger.accepted.values()) == 1, 'stale, foreign, repeated, nonfinite, exhausted and unknown '
                'proposals are rejected without effect', got=got)

    tower = busy(torch, make_tower(torch))
    ep = data.make('chase', 5, 1, length=8)
    s = admit(tower, ep, 0)
    u = torch.randn(1, 128, generator=torch.Generator().manual_seed(4))
    before = dict(s.reads.counters)
    first = s.reads.request('memory', u, s.reads.revisions())
    second = s.reads.request('query', u.clone(), s.reads.revisions())
    c = s.reads.counters
    suite.check(first.read_id == second.read_id and c['logical'] == 2 and c['physical'] == 1 and c['cache_hits'] == 1,
                'a fanned-out result has one origin; the cache hit is a charged logical request', counters=dict(c))
    stale = s.reads.request('query', u, (s.reads.revisions()[0] - 1,) + s.reads.revisions()[1:])
    zero = s.reads.request('query', torch.zeros(1, 128), s.reads.revisions())
    nonfinite = s.reads.request('query', torch.full((1, 128), float('inf')), s.reads.revisions())
    suite.check(stale is None and zero is None and nonfinite is None and c['logical'] == 2 and c['physical'] == 1,
                'stale, zero and nonfinite addresses are rejected without a read', counters=dict(c))
    s.evict_oldest(1)
    third = s.reads.request('query', u, s.reads.revisions())
    suite.check(third.read_id != first.read_id and c['physical'] == 2,
                'a context change invalidates the cache', counters=dict(c))


def budgets_and_witness(suite, torch):
    from elpis_unified.recurrent import data
    tower = served(make_tower(torch))
    ep = data.make('walk', 11, 1, length=8, counts=(16,), cycle=8)
    script(torch, tower, 'local_query', {'next': 2.0, 'finish': 1.0})
    s = admit(tower, ep, 0)
    ticket, logits, report = s.prepare_relational()
    c = s.reads.counters
    suite.check(report['reads'] == 16 and report['transitions'] == 15 and report['status'] == 'resolved'
                and c['logical_query'] == 16 and c['physical'] + c['cache_hits'] == 16
                and len(set(report['pages'])) < 16,
                'sixteen addressed reads and fifteen address advances in one action, revisits included (scripted)',
                reads=report['reads'], pages=report['pages'], physical=c['physical'], cache_hits=c['cache_hits'])
    position = s.position
    s.commit(ticket, torch.tensor([[int(logits[0].argmax())]]))
    suite.check(s.position == position + 1 and s.control_counters['decodes'] == 1,
                'one committed byte and one position increment for sixteen internal reads')
    script(torch, tower, 'local_query', {'next': 4.0, 'refine_local': 3.0, 'revise': 2.0, 'unresolved': 1.0})
    s = admit(tower, ep, 0)
    _, _, report = s.prepare_relational()
    suite.check(report['reads'] == 16 and report['local_refinements'] == 2 and report['revisions'] >= 1
                and report['status'] == 'exhausted' and report['events'] <= 64,
                'reads stop at sixteen; a query past the cap is exhausted, never success',
                report={k: report[k] for k in ('reads', 'local_refinements', 'revisions', 'events', 'status')})
    script(torch, tower, 'local_query', {'revise': 5.0, 'next': 4.0, 'refine_local': 3.0, 'unresolved': 2.0})
    s = admit(tower, ep, 0)
    _, _, report = s.prepare_relational()
    suite.check(report['reads'] == 16 and report['local_refinements'] == 2 and report['revisions'] == 2
                and report['status'] == 'unresolved',
                'revision and refinement caps bind; an explicit unresolved outcome',
                report={k: report[k] for k in ('reads', 'local_refinements', 'revisions', 'events', 'status')})
    script(torch, tower, 'direct', {'finish': 0.0})
    s = admit(tower, ep, 0)
    _, _, report = s.prepare_relational()
    suite.check(report['reads'] == 0 and s.reads.counters['logical'] == 0,
                'a direct action performs no resident request')


def persistence(suite, torch):
    from elpis_unified.recurrent import data
    tower = busy(torch, make_tower(torch))
    ep = data.make('redirect', 13, 1, length=20)
    s = admit(tower, ep, 0)
    step = lambda session, t: session.commit(session.prepare_relational()[0],                # noqa: E731
                                             torch.tensor([[int(ep.x[0, t + 1])]]))
    for t in range(4):
        step(s, t)
    register, h = s.register.value.clone(), s._h.clone()
    ticket, logits, report = s.prepare_relational()
    s.discard(ticket)
    suite.check(torch.equal(s._h, h) and torch.equal(s.register.value, register),
                'discard restores the orientation and publishes nothing', revisions=report['revisions'])
    ticket, again, report2 = s.prepare_relational()
    suite.check(torch.equal(logits, again) and report['ops'] == report2['ops'] and report['pages'] == report2['pages'],
                'a retried action repeats no earlier effect')
    s.discard(ticket)
    snap = s.control_snapshot()
    run = lambda: [(s.prepare_relational(), s.commit(s._pending, torch.tensor([[int(ep.x[0, t + 1])]])))[0][1]  # noqa
                   for t in range(4, 9)]
    first = run()
    cells = s._s.cells[0].clone()
    s.control_restore(snap)
    second = run()
    suite.check(all(torch.equal(a, b) for a, b in zip(first, second)) and torch.equal(cells, s._s.cells[0]),
                'snapshot and restore reproduce the continuation bit for bit')
    with_ticket = s.prepare_relational()[0]
    try:
        s.commit(with_ticket, torch.tensor([[3]]))
        s.commit(with_ticket, torch.tensor([[3]]))
        repeated = False
    except RuntimeError:
        repeated = True
    suite.check(repeated, 'a ticket commits once')

    # deliberation: internal progress without a byte, revision persisting until the next byte
    tower = busy(torch, make_tower(torch))
    script(torch, tower, 'local_query', {'revise': 2.0, 'finish': 1.0})
    with torch.no_grad():
        tower.relational.control.head['orient'].bias[1] = 0.0
    served(tower)
    s = admit(tower, ep, 0)
    position, cells = s.position, s._s.cells[0].clone()
    from elpis_unified.recurrent import core
    a0 = core.local_address(tower, s._h).clone()
    report = s.deliberate()
    a1 = core.local_address(tower, s._h)
    suite.check(report['revisions'] >= 1 and s.position == position and torch.equal(cells, s._s.cells[0])
                and s.control_counters['decodes'] == 0 and not torch.equal(a0, a1),
                'an internal cycle revises the orientation and changes the next query without a byte',
                revisions=report['revisions'], shift=float((a0 - a1).abs().max()))
    s2 = admit(tower, ep, 0)
    s2.revision_hook = torch.zeros_like
    b0 = core.local_address(tower, s2._h).clone()
    s2.deliberate()
    suite.check(torch.equal(b0, core.local_address(tower, s2._h)),
                'replacing the proposed delta with zero leaves the query unchanged (intervention)')


def forks(suite, torch):
    from elpis_unified.recurrent import data
    from elpis_unified.swarm.runtime import RuntimeConfig
    from elpis_unified.recurrent.swarm import ControlSwarmRuntime
    tower = busy(torch, make_tower(torch))
    ep = data.make('chase', 9, 1, length=12)
    runtime = ControlSwarmRuntime(tower, RuntimeConfig(capacity=8, exact=True))
    a = runtime.create(ep.pages[0], ep.x[0, :1])
    s = runtime.drones[a].session
    b = runtime.fork(a) if hasattr(runtime, 'fork') else None
    if b is None:
        suite.block('swarm fork', 'runtime has no fork')
        return
    results = []
    for drone, byte in ((a, 65), (b, 90), (a, 66)):
        r = runtime.propose(drone, 'relational')
        runtime.run([r])
        ticket, logits, _ = r.result()
        c = runtime.commit(drone, ticket, byte)
        runtime.run([c])
        results.append(logits)
    child = runtime.drones[b].session
    suite.check(child.control_ledger.session != s.control_ledger.session and child.reads is not s.reads
                and child.position != s.position and child.control_counters['actions'] == 1
                and s.control_counters['actions'] == 2,
                'forked drones keep separate ledgers, read services, counters and state')


def ownership_and_training(suite, torch):
    from elpis_unified.recurrent import train
    from elpis_unified.relational.training import ownership
    tower = make_tower(torch)
    plain = make_tower(torch, control=False)
    a, b = dict(tower.state_dict()), dict(plain.state_dict())
    extra = sorted(set(a) - set(b))
    suite.check(all(torch.equal(a[k], b[k]) for k in b) and all(k.startswith('relational.control.') for k in extra),
                'attaching control adds only its adapters; every predecessor tensor is unchanged', extra=len(extra))
    groups = ownership(tower)
    named = dict(tower.named_parameters())
    trainable = sum(named[n].numel() for n in groups['trainable'])
    frozen = sum(named[n].numel() for n in groups['frozen'])
    adapter = tower.relational.control.parameter_count()
    suite.check(frozen == 652972 and trainable == 273896 and adapter == 8846 and trainable <= 275203,
                'parameter ownership and ceiling', frozen=frozen, trainable=trainable, adapter=adapter)
    spec = train.Spec(seed=1, steps=8, rows=4, warmup=0.25)
    digest = None
    ran = make_tower(torch, seed=1)
    trainer = train.Trainer(ran, spec)
    for _ in range(3):
        trainer.step()
    state = trainer.state_dict()
    for _ in range(3):
        trainer.step()
    final = {n: p.detach().clone() for n, p in trainer.named}
    digest = trainer.frozen_conservation()
    resumed_tower = make_tower(torch, seed=1)
    resumed = train.Trainer(resumed_tower, spec)
    resumed.load_state_dict(state)
    for _ in range(3):
        resumed.step()
    suite.check(all(torch.equal(final[n], p) for n, p in resumed.named),
                'training resumed from a mid-run checkpoint reproduces the uninterrupted run exactly')
    suite.check(digest['unchanged'], 'frozen faculties are unchanged by training', digest=digest)


def oracle_diagnostics(suite, torch):
    """The labelled memory oracle must copy under the rule that supervises training (it once copied every read,
    which answered a recall-then-query question with the recalled key)."""
    from elpis_unified.recurrent import data, evaluate
    seen = {}
    for role in ('live', 'snapshot'):
        ep = data.make('held', 5, 8, length=24, role=role)
        props = evaluate._gold_props(ep, torch.zeros(1))
        seen[role] = (props.read[ep.mask].tolist(), props.copy[ep.mask].tolist())
    ok = all(reads and all(r == 1 for r in reads) for reads, _ in seen.values()) \
        and all(c == 0 for c in seen['live'][1]) and all(c == 1 for c in seen['snapshot'][1])
    suite.check(ok, 'the memory oracle copies a recalled value only where it may be the answer')


def main() -> int:
    import torch
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    suite = Suite('q15_control', 'R15', seed=40001)
    for part in (ownership_and_training, ledger_and_service, budgets_and_witness, persistence, forks, parity,
                 oracle_diagnostics):
        part(suite, torch)
    return suite.finish()


if __name__ == '__main__':
    run_main(main)
