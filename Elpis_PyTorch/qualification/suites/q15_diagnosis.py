#!/usr/bin/env python3
"""R15B: the diagnosis of the R13/R14 paths as executable facts (random heads; nothing learned is judged).

Caps and reads in training, single and swarm execution; which second-hop variants serving executes as
trained; which APRA operator the control path calls; whether an explicit memory read can change a query;
whether memory lookups are conditional; equal causal prefixes with conflicting write demands; and what a
memory oracle covers.
"""
from __future__ import annotations

import collections
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from harness import Suite, add_repo_paths, run_main  # noqa: E402

add_repo_paths()


def tower_of(torch, seed=40001, *, control=False, **relational):
    from elpis_unified import TowerConfig, UnifiedTower
    from elpis_unified.relational import RelationalConfig
    tower = UnifiedTower(TowerConfig(seed=seed, relational=RelationalConfig(dense_hidden=64, **relational)))
    if control:
        from elpis_unified.recurrent import adapters, config
        adapters.attach(tower, config.ControlConfig())
    return tower


def served(tower):
    tower.set_mode(False)
    for p in tower.parameters():
        p.requires_grad_(False)
    tower.authority.capture()
    return tower


def randomize(torch, tower, seed=5, scale=0.3, open_gates=False):
    """Random faculty heads (and the second-hop module), optionally forcing route and continue open."""
    g = torch.Generator().manual_seed(seed)
    sub = tower.relational
    with torch.no_grad():
        for faculty in sub.faculties.values():
            for name, head in faculty.heads.items():
                head.weight.copy_(torch.randn(head.weight.shape, generator=g) * scale)
                head.bias.zero_()
                if open_gates and name in ('orient_route', 'decide_continue'):
                    head.weight.zero_()
                    head.bias.fill_(10.0)
        second = getattr(sub, 'second_hop', None)
        if second is not None:
            for p in second.parameters():
                p.copy_(torch.randn(p.shape, generator=g) * scale)
        if sub.memory is not None:
            sub.memory.head.weight.copy_(torch.randn(sub.memory.head.weight.shape, generator=g) * 0.6)
            sub.memory.head.bias.zero_()
    return served(tower)


def reads_of(torch, tower, ep, length=6):
    """Per action: resident reads of the single session and of the swarm, and the training plan."""
    from elpis_unified.relational import forward
    from elpis_unified.relational.memory_forward import run as memory_run
    from elpis_unified.relational.memory_session import MemorySession
    from elpis_unified.relational.memory_swarm import MemorySwarmRuntime
    from elpis_unified.relational.session import RelationalSession
    from elpis_unified.relational.swarm import RelationalSwarmRuntime
    from elpis_unified.swarm.runtime import RuntimeConfig
    memory = tower.relational.config.memory is not None
    extension = tower.relational.config.extension is not None
    with torch.no_grad():
        if memory:
            trace, _ = memory_run(tower, ep, decisions='hard', mode='hard')
        elif extension:
            from elpis_unified.relational import evolution
            trace = evolution.run(tower, ep, decisions='hard')
        else:
            trace = forward.run(tower, ep, decisions='hard')
    training = sorted(set(trace.plan()[0, :length].tolist()))
    session = (MemorySession if memory else RelationalSession)(tower)
    session.admit_initial(ep.pages[0], ep.x[0, :1])
    single = []
    for t in range(length):
        before = tower.resident.reads
        ticket, logits, report = session.prepare_relational()
        single.append(tower.resident.reads - before)
        session.commit(ticket, torch.tensor([[int(ep.x[0, t + 1])]]))
    values = session.memory_counters['value_retrievals'] if memory else 0
    session.retire()
    runtime = (MemorySwarmRuntime if memory else RelationalSwarmRuntime)(tower, RuntimeConfig(capacity=2,
                                                                                             exact=True))
    drone = runtime.create(ep.pages[0], ep.x[0, :1])
    swarm = []
    for t in range(length):
        carrier = runtime.drones[drone].session.model.resident
        before = carrier.reads
        request = runtime.propose(drone, 'relational')
        runtime.run([request])
        ticket = request.result()[0]
        swarm.append(runtime.drones[drone].session.model.resident.reads - before)
        done = runtime.commit(drone, ticket, int(ep.x[0, t + 1]))
        runtime.run([done])
    return {'training_plans': training, 'single': single, 'swarm': swarm, 'memory_value_reads': values}


def caps(suite, torch):
    from elpis_unified.relational import fixtures
    from elpis_unified.relational.extension import ExtensionConfig
    ep = fixtures.chain(31, rows=1, length=8)
    table = {}
    for name, extra in (('compact', {}), ('extension', {'extension': ExtensionConfig()}),
                        ('memory', {'memory': {}})):
        for cap in (1, 2, 3, 4):
            tower = randomize(torch, tower_of(torch, max_hops=cap, **extra), open_gates=True)
            table[f'{name}_cap{cap}'] = reads_of(torch, tower, ep)
    suite.metric('forced_open_reads', table)
    compact = [max(table[f'compact_cap{c}']['single']) for c in (1, 2, 3, 4)]
    swarm = [max(table[f'compact_cap{c}']['swarm']) for c in (1, 2, 3, 4)]
    plans = [max(table[f'compact_cap{c}']['training_plans']) for c in (1, 2, 3, 4)]
    suite.check(compact == swarm == plans == [1, 2, 2, 2],
                'compact serving, swarm and training execute 1,2,2,2 reads at caps 1..4', single=compact,
                swarm=swarm, training=plans)
    suite.check(all(max(table[f'extension_cap{c}']['single']) <= 2 for c in (1, 2, 3, 4)),
                'the extension path also stops at two reads per action',
                extension={c: table[f'extension_cap{c}']['single'] for c in (1, 2, 3, 4)})


def second_hop_parity(suite, torch):
    """Serving (session) against training (forward) logits for each second-hop variant, random heads."""
    from elpis_unified.relational import fixtures, forward
    from elpis_unified.relational.session import RelationalSession
    ep = fixtures.chain(32, rows=1, length=12)
    worst = {}
    for variant in (None, 'from_neutral', 'message', 'content'):
        tower = randomize(torch, tower_of(torch, second_hop=variant), open_gates=True)
        with torch.no_grad():
            trace = forward.run(tower, ep, decisions='hard')
            logits = forward.plan_logits(tower, trace)
            plan = trace.plan()
            want = torch.gather(logits, 0, plan[None, :, :, None].expand(1, *logits.shape[1:]))[0, 0]
        session = RelationalSession(tower)
        session.admit_initial(ep.pages[0], ep.x[0, :1])
        gap = 0.0
        for t in range(10):
            ticket, got, report = session.prepare_relational()
            gap = max(gap, float((got[0] - want[t]).abs().max()))
            session.commit(ticket, torch.tensor([[int(ep.x[0, t + 1])]]))
        session.retire()
        worst[str(variant)] = gap
    suite.metric('second_hop_serving_gap', worst)
    suite.check(worst['None'] <= 1e-5 and worst['content'] <= 1e-5,
                'the default and auxiliary content paths are served as trained', gaps=worst)
    suite.check(worst['from_neutral'] > 1e-3 and worst['message'] > 1e-3,
                'from_neutral and message are trained but not executed by serving (recorded mismatch)', gaps=worst)


def apra_operator(suite, torch):
    from elpis_unified.recurrent import data, train
    from elpis_unified.recurrent.session import ControlSession
    from elpis_unified.relational import faculties
    from elpis_unified.relational.training import ownership
    tower = tower_of(torch, memory={}, control=True)
    interpreters = sorted({f'{type(m).__module__}.{type(m).__name__}' for m in tower.modules()
                           if 'components.apra' in type(m).__module__ or type(m).__name__ == 'EvidenceRefiner'})
    apra = tower.core.backbone.apra
    ids = {id(p) for p in apra.parameters()}
    frozen = {id(p) for n, p in tower.named_parameters() if n in set(ownership(tower)['frozen'])}
    suite.check(tower.evidence is None and not interpreters and ids <= frozen,
                'no evidence refiner or interpreter is instantiated; the APRA operator is the frozen core operator',
                apra_class=f'{type(apra).__module__}.{type(apra).__name__}', interpreters=interpreters)
    with torch.no_grad():                               # scripted: query once, then finish
        for head in tower.relational.control.head.values():
            head.weight.zero_()
            head.bias.fill_(-10.0)
        tower.relational.control.head['orient'].bias[1] = 0.0
        tower.relational.control.head['decide'].bias[0] = 0.0
        tower.relational.control.head['act'].bias[0] = 0.0
    served(tower)
    calls, hooked = [], []
    original = faculties.refine_state
    faculties.refine_state = lambda core, base, evidence: (calls.append(1), original(core, base, evidence))[1]
    handle = apra.register_forward_hook(lambda *a: hooked.append(1))
    try:
        ep = data.make('chase', 3, 1, length=4)
        s = ControlSession(tower)
        s.admit_initial(ep.pages[0], ep.x[0, :1])
        calls.clear(), hooked.clear()
        _, _, report = s.prepare_relational()
    finally:
        faculties.refine_state = original
        handle.remove()
    suite.check(len(calls) == s.control_counters['apra_applications'] == report['reads'] == 1 and hooked,
                'each counted application calls ooda_dev.apra.refine_state through the core APRA module',
                refine_calls=len(calls), module_calls=len(hooked))
    for p in tower.parameters():
        p.requires_grad_(False)
    fresh = tower_of(torch, memory={}, control=True)
    with torch.no_grad():                               # nonzero heads so gradient reaches upstream
        for name in ('act', 'observe'):
            for p in fresh.relational.faculties[name].heads.parameters():
                p.add_(0.01)
    trainer = train.Trainer(fresh, train.Spec(seed=1, steps=4, rows=2, mix=('lookup',)))
    loss, _ = trainer.forward(train.training_episode(trainer.spec, 0), 0)
    loss.backward()
    observe = [p.grad for n, p in fresh.named_parameters() if 'faculties.observe.block' in n and p.grad is not None]
    suite.check(all(p.grad is None for p in fresh.core.backbone.apra.parameters())
                and any(float(g.abs().sum()) > 0 for g in observe),
                'gradient passes through frozen APRA to the trainable evidence interface, not into APRA')


def memory_read_route(suite, torch):
    """With h, window and pages fixed, change only the explicit read estimate."""
    from elpis_unified.recurrent import data
    from elpis_unified.recurrent.session import ControlSession
    from elpis_unified.relational import fixtures14
    from elpis_unified.relational.memory_session import MemorySession
    relationships = ['orient.route', 'orient.query', 'orient.guide', 'observe.evidence', 'decide.correct',
                     'decide.continue', 'decide.query', 'geometry.condition', 'temporal.condition']
    ep = fixtures14.memory_mixed(3, rows=1) if hasattr(fixtures14, 'memory_mixed') else \
        fixtures14.FAMILIES['memory_mixed'](3, rows=1)

    def once(session, t, perturb):
        queries, original = [], session._retrieve
        session._retrieve = lambda relation, u, hop: (queries.append(u.clone()), original(relation, u, hop))[1]
        if perturb and session.read_state is not None:
            session.read_state.estimate = session.read_state.estimate + 3.0
        ticket, logits, report = session.prepare_relational()
        session.commit(ticket, torch.tensor([[int(ep.x[0, t + 1])]]))
        session._retrieve = original
        return queries, report, logits

    tower = randomize(torch, tower_of(torch, memory={}, relationships=relationships), open_gates=True)
    session = MemorySession(tower)
    session.admit_initial(ep.pages[0], ep.x[0, :1])
    changed = collections.Counter()
    for t in range(12):
        snapshot = session.memory_snapshot()
        read = session.read_state is not None and session.read_state.read > 0
        q0, r0, l0 = once(session, t, False)
        cells0 = session._s.cells[0].clone()
        session.memory_restore(snapshot)
        q1, r1, l1 = once(session, t, True)
        if read:
            changed['positions_with_read'] += 1
            changed['first_query'] += int(len(q0) > 0 and not torch.equal(q0[0], q1[0]))
            changed['second_query'] += int(len(q0) > 1 and not torch.equal(q0[1], q1[1]))
            changed['pages'] += int(r0['pages'] != r1['pages'])
            changed['action_logits'] += int(not torch.equal(l0, l1))
            changed['next_state'] += int(not torch.equal(cells0, session._s.cells[0]))
    session.retire()
    suite.metric('r14_explicit_read_intervention', dict(changed))
    suite.check(changed['positions_with_read'] > 0 and changed['action_logits'] > 0 and changed['first_query'] == 0
                and changed['second_query'] == 0 and changed['pages'] == 0 and changed['next_state'] == 0,
                'in the R14 path an explicit read changes only the action, never a query, page or state',
                changed=dict(changed))

    control = tower_of(torch, memory={}, control=True)
    randomize(torch, control)
    with torch.no_grad():                               # scripted: query the recalled operand
        ctl = control.relational.control
        ctl.head['orient'].weight.zero_()
        ctl.head['orient'].bias.copy_(torch.tensor([-10., -10., -10., 0., -10.]))
        ctl.head['decide'].weight.zero_()
        ctl.head['decide'].bias.copy_(torch.tensor([0., -10., -10., -10., -10.]))
    served(control)
    session = ControlSession(control)
    ep = data.make('held', 4, 1, length=10, role='live', edit=None)
    session.admit_initial(ep.pages[0], ep.x[0, :1])
    moved = collections.Counter()
    for t in range(9):
        state = session.read_state
        if state is not None and state.read > 0 and bool(state.estimate.abs().sum() > 0):
            snapshot = session.control_snapshot()
            ticket, _, r0 = session.prepare_relational()
            session.discard(ticket)
            session.read_state.estimate = torch.roll(session.read_state.estimate, 7, -1) * -1
            ticket, _, r1 = session.prepare_relational()
            session.discard(ticket)
            session.control_restore(snapshot)
            moved['reads'] += 1
            moved['pages'] += int(r0['pages'] != r1['pages'])
            moved['recalled'] += int(r0['source'] == 'recalled_query')
        ticket, _, _ = session.prepare_relational()
        session.commit(ticket, torch.tensor([[int(ep.x[0, t + 1])]]))
    session.retire()
    suite.check(moved['recalled'] > 0 and moved['pages'] > 0,
                'in the control path a recalled operand forms the query, so the read changes the page choice',
                moved=dict(moved))


def lookups(suite, torch):
    """Serving looks up a retrieved value only when a write of it is proposed; training computes it everywhere."""
    from elpis_unified.relational import fixtures14, memory_forward
    from elpis_unified.relational.memory_session import MemorySession
    tower = tower_of(torch, memory={})
    with torch.no_grad():
        tower.relational.memory.head.bias[0] = -100.0          # the write gate never opens
    served(tower)
    ep = fixtures14.FAMILIES['memory_mixed'](5, rows=1)
    session = MemorySession(tower)
    session.admit_initial(ep.pages[0], ep.x[0, :12])
    served_lookups = session.memory_counters['value_retrievals']
    session.retire()
    emb = tower.core.backbone.embed(ep.x[:, :12])
    h = tower.orient(ep.x[:, :12], tower.new_state(1))
    with torch.no_grad():
        table = memory_forward.page_table(tower, ep, frozenset())
        values, has = memory_forward.retrieved_value(tower, h, table, frozenset(), None)
    suite.check(served_lookups == 0 and bool((has > 0).all()),
                'serving makes no value lookup without a proposed write; training computes one at every position',
                served=served_lookups, training_positions=int((has > 0).sum()))


def causal_prefixes(suite, torch):
    from elpis_unified.relational import fixtures14
    held = fixtures14.register_lookup(9, rows=1)
    now = fixtures14.lookup(9, rows=1, rate=1.0, keys=[int(held.x[0, 0])])
    same = torch.equal(held.pages, now.pages) and int(held.x[0, 0]) == int(now.x[0, 0])
    labels = (bool(held.ops['write'][0, 0]), bool(now.ops['write'][0, 0]) if hasattr(now, 'ops') else False)
    suite.check(same and labels[0] != labels[1],
                'identical pages and first byte with different first-position write demands (constructed)',
                register_lookup_write=labels[0], lookup_write=labels[1])
    natural = None
    for seed in range(2000):
        a, b = fixtures14.register_lookup(seed, rows=1), fixtures14.lookup(seed, rows=1)
        if torch.equal(a.pages, b.pages) and int(a.x[0, 0]) == int(b.x[0, 0]):
            natural = (seed, int(a.x[0, 0]), bool(a.ops['write'][0, 0]),
                       bool(getattr(b, 'ops', {}).get('write', torch.zeros(1, 1, dtype=bool))[0, 0]))
            break
    demands: dict = collections.defaultdict(set)
    for step in range(1600):
        family = fixtures14.INTEGRATED_MIX[step % len(fixtures14.INTEGRATED_MIX)]
        ep = fixtures14.FAMILIES[family](1_000_000 + step, rows=4)
        ops = getattr(ep, 'ops', None)
        for r in range(ep.rows()):
            write = bool(ops['write'][r, 0]) if ops is not None else False
            demands[int(ep.x[r, 0])].add((write, int(ops['value'][r, 0]) if write else -1))
    conflicts = sorted(b for b, d in demands.items() if len(d) > 1)
    suite.metric('causal_prefix', {'constructed': labels, 'natural_pair': natural,
                                   'first_bytes_with_conflicting_demands': len(conflicts),
                                   'first_bytes_seen': len(demands), 'example_bytes': conflicts[:8]})
    suite.check(len(conflicts) > 0, 'the training mix gives one observable prefix conflicting write labels',
                conflicting=len(conflicts))


def oracle_scope(suite, torch):
    from elpis_unified.relational import fixtures14
    table = {}
    for name in sorted(set(fixtures14.INTEGRATED_MIX) | {'register_chain'}):
        ep = fixtures14.FAMILIES[name](7, rows=64)
        ops = getattr(ep, 'ops', None)
        asked = ep.mask
        table[name] = {'positions': int(asked.sum()),
                       'write': int(ops['write'].sum()) if ops is not None else 0,
                       'erase': int(ops['erase'].sum()) if ops is not None else 0,
                       'read': int(ops['read'].sum()) if ops is not None else 0,
                       'need_one_page': int((asked & (ep.hops == 1)).sum()),
                       'need_two_pages': int((asked & (ep.hops == 2)).sum()),
                       'unscored_position0_two_pages': int((~asked[:, 0] & (ep.hops[:, 0] == 2)).sum())}
    suite.metric('oracle_scope', table)
    chain = table['register_chain']
    suite.check(chain['write'] == 0 and chain['read'] == 0 and chain['need_two_pages'] == 0
                and chain['unscored_position0_two_pages'] > 0,
                'the memory oracle covers no register_chain operation and no scored position names its chain: '
                'the two-page route is annotated only at the unscored presentation', chain=chain)


def main() -> int:
    import torch
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    suite = Suite('q15_diagnosis', 'R15', seed=40001)
    for part in (caps, second_hop_parity, apra_operator, memory_read_route, lookups, causal_prefixes, oracle_scope):
        part(suite, torch)
    return suite.finish()


if __name__ == '__main__':
    run_main(main)
