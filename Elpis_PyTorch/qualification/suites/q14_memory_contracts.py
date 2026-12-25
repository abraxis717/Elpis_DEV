#!/usr/bin/env python3
"""R14B explicit-memory mechanics: the operator against an independent NumPy oracle and the kernel's exact
cells, typed-operation validation, atomicity, protected and byte-column conservation, isolation, restore,
gradients, batched/single and serving parity, and the predeclared exact-address oracle gates. Learned quality
is measured by the studies, not here.
"""
from __future__ import annotations

import dataclasses
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from harness import Suite, add_repo_paths, run_main  # noqa: E402

add_repo_paths()


# ------------------------------------------------------------------ an independently written operator
def oracle_step(np, S, k, v, r, e, w):
    """``S' = r S - r e (S k) k^T + w v k^T``, element by element in float64; ``S`` is ``[V, K]``."""
    V, K = S.shape
    out = np.zeros_like(S)
    for i in range(V):
        stored = sum(S[i, m] * k[m] for m in range(K))
        for j in range(K):
            out[i, j] = r * S[i, j] - r * e * stored * k[j] + w * v[i] * k[j]
    return out


def make_tower(torch, seed=40001, **memory):
    from elpis_unified import TowerConfig, UnifiedTower
    from elpis_unified.relational import RelationalConfig
    from elpis_unified.relational.memory import MemoryConfig
    return UnifiedTower(TowerConfig(seed=seed, relational=RelationalConfig(dense_hidden=64,
                                                                           memory=MemoryConfig(**memory))))


def busy(torch, tower, seed=7):
    """A controller whose hard decisions vary with its inputs, to exercise every operation path."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        head = tower.relational.memory.head
        head.weight.copy_(torch.randn(head.weight.shape, generator=g) * 0.6)
        head.bias.zero_()
    return tower


def revisions(torch, memory=0, position=5):
    from elpis_unified.relational.memory import MemoryRevisions
    return MemoryRevisions(position, 1, 0, 1, memory)


def operator(suite, torch, np):
    from elpis_tower.components.ersa.kernel import ERSACells
    from elpis_unified.relational.memory import MemoryConfig, MemoryOp, execute, narrow_key, validate
    config = MemoryConfig(addressing='dense')
    E = config.width()
    g = torch.Generator().manual_seed(1)
    cells = torch.randn(1, 4, 32, 32, generator=g) * 0.5
    key = torch.randn(4, E, generator=g)
    key = key / key.norm(dim=-1, keepdim=True)
    value = torch.randn(4, 32, generator=g)
    part = config.explicit()
    errors = {}
    for kind, r, e, w in (('overwrite', 1.0, 1.0, 1.0), ('erase', 1.0, 1.0, 0.0), ('accumulate', 1.0, 0.0, 1.0),
                          ('retain', 0.5, 0.0, 0.0)):
        coefficient = torch.full((4,), r if kind == 'retain' else 1.0)
        op = MemoryOp(kind, revisions(torch), 1, None if kind == 'retain' else key,
                      value if kind in ('overwrite', 'accumulate') else None, coefficient)
        assert validate(op, config, revisions(torch), 0, 1) is None
        out, _ = execute(cells, op, config)
        for h in range(4):
            want = oracle_step(np, cells[0, h, :, part].double().numpy(), key[h].double().numpy(),
                               value[h].double().numpy(), r, e, w)
            errors[kind] = max(errors.get(kind, 0.0), float(np.abs(out[0, h, :, part].double().numpy() - want).max()))
    suite.check(max(errors.values()) < 1e-5, 'overwrite, erase, accumulate and retention equal an independently '
                'written element-wise oracle (dense keys, random state, float32 rounding)', errors=errors)
    suite.metric('dense_operator_error', errors)
    query_op = MemoryOp('read', revisions(torch), 1, key)
    out, read = execute(cells, query_op, config)
    want = np.stack([cells[0, h, :, part].double().numpy() @ key[h].double().numpy() for h in range(4)])
    suite.check(out is cells and float(np.abs(read.double().numpy() - want).max()) < 1e-5,
                'a read returns S q and hands back the very same state tensor (no mutation)')
    noop, nothing = execute(cells, MemoryOp('noop', revisions(torch), 1), config)
    suite.check(noop is cells and nothing is None, 'a no-op preserves the state exactly')

    # exact mode: one-hot keys, narrow cells, against the kernel's exact cells
    exact = MemoryConfig()
    state = torch.zeros(1, 4, 32, 32)
    bank = [ERSACells(exact.width(), 32, dtype=torch.float32) for _ in range(4)]
    g = torch.Generator().manual_seed(3)
    sequence, mismatches = 0, []
    for step in range(200):
        column = int(torch.randint(0, exact.width(), (), generator=g))
        value = torch.randn(4, 32, generator=g)
        key = torch.zeros(4, exact.width())
        key[:, column] = 1.0
        kind = ('overwrite', 'erase', 'accumulate', 'retain')[int(torch.randint(0, 4, (), generator=g))]
        sequence += 1
        if kind == 'retain':
            r = (1.0, 1.0, 0.5, 0.0)[int(torch.randint(0, 4, (), generator=g))]
            state, _ = execute(state, MemoryOp('retain', revisions(torch), sequence, None, None, torch.full((4,), r)),
                               exact)
            for h in range(4):
                if r == 0.5:
                    bank[h].halve()
                elif r == 0.0:
                    bank[h].clear()
        else:
            state, _ = execute(state, MemoryOp(kind, revisions(torch), sequence, key,
                                               value if kind != 'erase' else None, torch.ones(4)), exact)
            for h in range(4):
                if kind == 'overwrite':
                    bank[h].write(column, value[h])
                elif kind == 'erase':
                    bank[h].write(column, torch.zeros(32))
                else:
                    bank[h].add(column, value[h])
        for h in range(4):
            if not torch.equal(state[0, h, :, exact.explicit()], bank[h].state):
                mismatches.append((step, kind, h))
    suite.check(not mismatches, '200 random exact-address operations equal the ERSA exact cells bit for bit '
                                '(overwrite, erase, accumulate, retention 1, 1/2 and 0)', first=mismatches[:3])
    masked = MemoryOp('overwrite', revisions(torch), 1, narrow_key(exact, 0, 1) + narrow_key(exact, 2, 1),
                      torch.ones(4, 32), torch.ones(4), (True, False, True, False))
    out, _ = execute(cells, masked, exact)
    suite.check(torch.equal(out[0, 1], cells[0, 1]) and torch.equal(out[0, 3], cells[0, 3])
                and not torch.equal(out[0, 0], cells[0, 0]) and not torch.equal(out[0, 2], cells[0, 2]),
                'the head mask controls which heads change')
    for policy in ('partition', 'augment'):
        c = MemoryConfig(policy=policy)
        s = torch.randn(1, 4, 32, 32)
        full = torch.zeros(4, c.width())
        full[:, 2] = 1
        out, _ = execute(s, MemoryOp('overwrite', revisions(torch), 1, full, torch.ones(4, 32), torch.ones(4)), c)
        outside = torch.ones(32, dtype=torch.bool)
        outside[c.explicit()] = False
        suite.check(torch.equal(out[..., outside], s[..., outside]),
                    f'{policy}: protected (and byte-driven) columns are bit-identical after an operation')


def validation(suite, torch):
    from elpis_unified.relational.memory import MemoryConfig, MemoryOp, execute, validate
    config = MemoryConfig()
    E = config.width()
    key = torch.zeros(4, E)
    key[:, 3] = 1
    value = torch.ones(4, 32)
    ok = MemoryOp('overwrite', revisions(torch), 1, key, value, torch.ones(4))
    suite.check(validate(ok, config, revisions(torch), 0, 1) is None, 'a well-formed operation validates')
    r = revisions(torch)
    bad = {
        'unknown kind': dataclasses.replace(ok, kind='swap'),
        'stale position': dataclasses.replace(ok, revisions=dataclasses.replace(r, position=4)),
        'stale context': dataclasses.replace(ok, revisions=dataclasses.replace(r, context=2)),
        'stale epoch': dataclasses.replace(ok, revisions=dataclasses.replace(r, epoch=1)),
        'stale weights': dataclasses.replace(ok, revisions=dataclasses.replace(r, generation=2)),
        'stale memory revision': dataclasses.replace(ok, revisions=dataclasses.replace(r, memory=1)),
        'non-finite key': dataclasses.replace(ok, key=key * float('nan')),
        'key shape': dataclasses.replace(ok, key=key[:, :-1]),
        'key dtype': dataclasses.replace(ok, key=key.double()),
        'non one-hot exact key': dataclasses.replace(ok, key=key * 0.5),
        'non-finite value': dataclasses.replace(ok, value=value * float('inf')),
        'value norm': dataclasses.replace(ok, value=value * 1e4),
        'coefficient range': dataclasses.replace(ok, coefficient=torch.full((4,), 1.5)),
        'non-finite coefficient': dataclasses.replace(ok, coefficient=torch.full((4,), float('nan'))),
        'empty head mask': dataclasses.replace(ok, heads=(False,) * 4),
        'head mask type': dataclasses.replace(ok, heads=(1, 1, 1, 1)),
    }
    accepted = [name for name, op in bad.items() if validate(op, config, r, 0, 1) is None]
    suite.check(not accepted, f'all {len(bad)} malformed, stale or unbounded operations are refused',
                accepted=accepted)
    suite.check(validate(ok, config, r, 1, 1) is not None, 'a duplicate sequence number is refused')
    suite.check(validate(ok, config, r, 0, 0) is not None, 'an exhausted budget is refused')
    dense = MemoryConfig(addressing='dense')
    suite.check(validate(dataclasses.replace(ok, key=key * 2), dense, r, 0, 1) is not None
                and validate(ok, dense, r, 0, 1) is None, 'dense keys must be normalized')
    huge = torch.zeros(1, 4, 32, 32)
    huge[..., dense.explicit()] = 3e38                     # a finite state whose key projection overflows
    before = huge.clone()
    failed = False
    try:
        execute(huge, dataclasses.replace(ok, key=torch.full((4, dense.width()), dense.width() ** -0.5)), dense)
    except FloatingPointError:
        failed = True
    suite.check(failed and torch.equal(huge, before),
                'a transition that would leave the state non-finite raises and changes nothing')


def gradients(suite, torch):
    from elpis_unified.relational.memory import MemoryConfig, apply, read
    from elpis_unified.relational import memory_forward as mf
    config = MemoryConfig(addressing='dense')
    g = torch.Generator().manual_seed(5)
    state = torch.randn(4, 32, config.width(), generator=g)
    key = torch.randn(4, config.width(), generator=g).requires_grad_(True)
    value = torch.randn(4, 32, generator=g).requires_grad_(True)
    gate = torch.full((4,), 0.5, requires_grad=True)
    out = read(apply(state, key, value, erase=gate, write=gate), key)
    out.square().sum().backward()
    norms = [float(t.grad.abs().sum()) for t in (key, value, gate)]
    suite.check(all(torch.isfinite(torch.tensor(norms))) and min(norms) > 0,
                'gradients reach key, value and coefficient through the dense operation', grads=norms)
    logits = torch.zeros(2, 12, requires_grad=True)
    gate = mf.gate(logits, 'st')
    chosen = {'write_key': torch.nn.functional.one_hot(torch.full((2, 12), 3), config.width()).float(),
              'read_key': torch.nn.functional.one_hot(torch.full((2, 12), 3), config.width()).float(),
              'value': torch.ones(2, 12, 128), 'write': gate, 'erase': gate, 'retain': None}
    reads, _ = mf.recurrence(chosen, exact=False)
    (reads - 1).square().sum().backward()
    suite.check(float(logits.grad.abs().sum()) > 0 and bool(torch.isfinite(logits.grad).all()),
                'closed straight-through write gates receive a gradient through the recurrence')


def recurrence_parity(suite, torch):
    from elpis_unified.relational import memory_forward as mf
    g = torch.Generator().manual_seed(11)
    B, T, E = 8, 40, 18
    chosen = {'write_key': torch.nn.functional.one_hot(torch.randint(0, E, (B, T), generator=g), E).float(),
              'read_key': torch.nn.functional.one_hot(torch.randint(0, E, (B, T), generator=g), E).float(),
              'value': torch.randn(B, T, 128, generator=g), 'retain': None,
              'write': (torch.rand(B, T, generator=g) < 0.4).float(),
              'erase': (torch.rand(B, T, generator=g) < 0.4).float()}
    chosen['erase'] = 1 - (1 - chosen['erase']) * (1 - chosen['write'])
    batched, final = mf.recurrence(chosen, exact=True)
    same = True
    for b in range(B):
        one, last = mf.recurrence({k: None if v is None else v[b:b + 1] for k, v in chosen.items()}, exact=True)
        same &= torch.equal(one[0], batched[b]) and torch.equal(last[0], final[b])
    suite.check(same, 'exact mode: the batched recurrence equals each row alone bit for bit (reads and final state)')
    chunked, _ = mf.recurrence(chosen, exact=False)
    suite.check(float((chunked - batched).abs().max()) < 1e-5,
                'the chunked training form equals the serial reference to rounding',
                max_difference=float((chunked - batched).abs().max()))
    serving_keys(suite, torch)


def serving_keys(suite, torch):
    """Serving writes exact-address keys directly; they must be the differentiable key table's."""
    from elpis_unified.relational import memory_forward as mf
    from elpis_unified.relational.memory import MemoryConfig
    from elpis_unified.relational.memory_session import exact_keys
    g = torch.Generator().manual_seed(5)
    mismatched = 0
    for policy in ('augment', 'override', 'partition'):
        config = MemoryConfig(policy=policy)
        for length in (1, 2, 3, 4, 6):
            for _ in range(40):
                window = torch.randint(0, 256, (length,), generator=g).tolist()
                table = mf.key_table(config, None, torch.tensor([window]), torch.zeros(1, length, 128), None)[0, -1]
                mismatched += int(not torch.equal(table, exact_keys(config, window)))
    suite.check(mismatched == 0, 'serving exact-address keys equal the differentiable key table bit for bit',
                windows=600, mismatched=mismatched)


def neutrality(suite, torch):
    from elpis_unified import TowerConfig, UnifiedTower
    from elpis_unified.relational import RelationalConfig, fixtures14 as f14, forward, memory_forward as mf
    base = UnifiedTower(TowerConfig(seed=40001, relational=RelationalConfig(dense_hidden=64)))
    suite.check('memory' not in base.config.to_dict()['relational'],
                'a configuration without memory serializes as R13 did')
    ep = f14.heldout('memory_mixed', 40001)[0]
    with torch.no_grad():
        ref = forward.plan_logits(base, forward.run(base, ep, decisions='hard'))
    for policy in ('partition', 'augment', 'override'):
        t = make_tower(torch, policy=policy)
        config = t.config.to_dict()
        suite.check(TowerConfig.from_dict(config).to_dict() == config, f'{policy}: the configuration round-trips')
        moved = [n for n, p in base.named_parameters() if not torch.equal(p, dict(t.named_parameters())[n])]
        suite.check(not moved, f'{policy}: every R12/R13 parameter is initialized identically', moved=moved[:3])
        with torch.no_grad():
            trace, record = mf.run(t, ep, decisions='hard', mode='hard')
            logits = mf.plan_logits(t, trace)
        silent = float(record.props.write.sum() + record.props.erase.sum() + record.props.read.sum()) == 0
        suite.check(silent, f'{policy}: an untrained controller performs no operation')
        if policy != 'partition':
            suite.check(float((logits - ref).abs().max()) < 1e-5,
                        f'{policy}: untrained, the logits equal the tower without memory to float32 rounding',
                        difference=float((logits - ref).abs().max()))
        else:
            explicit = record.cells
            suite.check(float(explicit.abs().sum()) == 0, 'partition: with closed gates the explicit columns stay zero')
        parameters = t.relational.parameter_report()
        suite.metric(f'parameters_{policy}', {'memory': parameters['memory']['total'],
                                              'relational': sum(v['total'] for v in parameters.values())})


def oracle_gates(suite, torch):
    from elpis_unified.relational import fixtures14 as f14, memory_forward as mf
    tower = make_tower(torch, controller='oracle')
    emb = tower.core.backbone.embed.weight.detach()
    results = {}
    for name in ('assoc1', 'assoc4', 'assoc16', 'overwrite', 'erase', 'register', 'retain64', 'retain512',
                 'register_lookup', 'delayed', 'memory_mixed', 'assoc_unseen'):
        right = total = 0
        for ep in f14.heldout(name, 40001)[:2]:
            with torch.no_grad():
                _, record = mf.run(tower, ep, decisions='hard', mode='hard')
            at = ep.ops['read'] & ep.mask
            want = emb[ep.y[at]] * (ep.y[at] != f14.NULL)[:, None]
            exact = (record.estimate[at] - want).abs().amax(-1) < 1e-6
            right, total = right + int(exact.sum()), total + int(at.sum())
        results[name] = (right, total)
    suite.check(all(a == b and b > 0 for a, b in results.values()),
                'exact-address oracle gates: every read of a stored, overwritten, erased, registered or retrieved '
                'value is exact (retention up to 512 bytes, unseen keys)', results=results)
    suite.metric('oracle_exact_reads', results)


def serving(suite, torch):
    from elpis_unified.relational import fixtures14 as f14, memory_forward as mf
    from elpis_unified.relational.memory_session import MemorySession
    ep = f14.heldout('memory_mixed', 40001)[0]
    row, length = 3, 40
    for policy, extra in (('partition', {}), ('augment', {}), ('override', {}),
                          ('partition', {'addressing': 'dense', 'temporal': 'displaced'}),
                          ('partition', {'addressing': 'dense', 'temporal': 'subspaces'})):
        tower = busy(torch, make_tower(torch, policy=policy, **extra))
        tower.seal_inference()
        sliced = {n.name: getattr(ep, n.name) for n in dataclasses.fields(ep)}
        for name in ('x', 'y', 'mask', 'kind', 'hops', 'write_o', 'write_e', 'gold', 'horizon'):
            sliced[name] = sliced[name][row:row + 1, :length]
        sliced['pages'] = ep.pages[row:row + 1]
        sliced['ops'] = {k: v[row:row + 1, :length] for k, v in ep.ops.items()}
        one = type(ep)(**sliced)
        with torch.no_grad():
            trace, record = mf.run(tower, one, decisions='hard', mode='hard')
            logits = mf.plan_logits(tower, trace)
            plan = trace.plan()
            batched = torch.gather(logits, 0, plan[None, :, :, None].expand(1, *logits.shape[1:]))[0][0]
        session = MemorySession(tower)
        session.admit_initial(ep.pages[row], one.x[0, :8])
        worst, agree = 0.0, 0
        for t in range(8, length):
            session.observe_external(bytes([int(one.x[0, t])]), resident=False)
            ticket, served, _ = session.prepare_relational()
            worst = max(worst, float((served[0] - batched[t]).abs().max()))
            agree += int(served[0].argmax() == batched[t].argmax())
            session.discard(ticket)
        label = f'{policy}/{extra.get("temporal", "exact")}'
        suite.check(agree == length - 8 and worst < 1e-4,
                    f'{label}: serving decides exactly as batched hard execution (logits to rounding)',
                    agree=agree, positions=length - 8, worst=worst)
        counters = session.memory_counters
        suite.check(counters['overwrite'] + counters['erase'] + counters['read'] > 10 and not counters['rejected'],
                    f'{label}: operations were executed through the typed contract, none refused',
                    counters=dict(counters))


def isolation_and_restore(suite, torch):
    from elpis_unified.relational import fixtures14 as f14
    from elpis_unified.relational.memory import MemoryOp
    from elpis_unified.relational.memory_session import MemorySession
    ep = f14.heldout('memory_mixed', 40001)[0]

    def fresh():
        tower = busy(torch, make_tower(torch))
        tower.seal_inference()
        return tower

    tower = fresh()
    stream = bytes(int(b) for b in ep.x[0, 8:30])

    def run(session, data):
        outputs = []
        for b in data:
            session.observe_external(bytes([b]), resident=False)
            ticket, logits, _ = session.prepare_relational()
            outputs.append(logits.clone())
            session.discard(ticket)
        return torch.cat(outputs)

    reference_session = MemorySession(fresh())
    reference_session.admit_initial(ep.pages[0], ep.x[0, :8])
    reference = run(reference_session, stream)
    state = reference_session._s.cells[0].clone()
    first = MemorySession(tower)
    first.admit_initial(ep.pages[0], ep.x[0, :8])
    run(first, stream[:10])
    snapshot = first.memory_snapshot()
    tail_a = run(first, stream[10:])
    first.memory_restore(snapshot)
    tail_b = run(first, stream[10:])
    suite.check(torch.equal(tail_a, tail_b) and torch.equal(first._s.cells[0], state),
                'snapshot and restore replay the continuation bit for bit (state and logits)')
    suite.check(torch.equal(torch.cat((reference[:10], tail_a)), reference), 'the replay equals an uninterrupted run')

    # proposals from outside the controller: revision bound, exactly once, no byte, no block, no position
    config = tower.relational.config.memory
    key = torch.zeros(4, config.width())
    key[:, 5] = 1
    value = torch.full((4, 32), 0.25)
    position, tails = first.position, [t.clone() for t in first._s.tails]
    calls = []
    hook = tower.core.backbone.blocks[0].register_forward_hook(lambda *_: calls.append(1))
    op = MemoryOp('overwrite', first.memory_revisions(), first.memory_sequence + 1, key, value, torch.ones(4))
    accepted, _ = first.apply_memory(op)
    again, reason = first.apply_memory(op)
    stale, stale_reason = first.apply_memory(dataclasses.replace(op, sequence=first.memory_sequence + 1))
    ok, read = first.apply_memory(MemoryOp('read', first.memory_revisions(), first.memory_sequence + 1, key))
    hook.remove()
    suite.check(accepted and ok and torch.equal(read, value), 'an accepted external write is read back exactly')
    suite.check(not again and not stale and 'duplicate' in reason and 'stale' in stale_reason,
                'a repeated or stale external operation is refused', reasons=(reason, stale_reason))
    suite.check(first.position == position and not calls and all(torch.equal(a, b) for a, b in
                                                               zip(tails, first._s.tails)),
                'internal operations advance no external position, run no frozen block and leave the convolution '
                'history unchanged')
    rejected_before = first._s.cells[0].clone()
    bad, _ = first.apply_memory(MemoryOp('overwrite', first.memory_revisions(), first.memory_sequence + 1,
                                         key * float('nan'), value, torch.ones(4)))
    suite.check(not bad and torch.equal(first._s.cells[0], rejected_before),
                'a refused operation leaves the state bitwise unchanged')
    ticket, _, _ = first.prepare_relational()
    blocked = False
    try:
        first.apply_memory(MemoryOp('noop', first.memory_revisions(), first.memory_sequence + 1))
    except RuntimeError:
        blocked = True
    first.discard(ticket)
    suite.check(blocked, 'no memory operation while an action is pending')
    other = make_tower(torch, seed=7)
    other.seal_inference()
    foreign = MemorySession(other)
    foreign.admit_initial(ep.pages[0], ep.x[0, :8])
    refused = False
    try:
        foreign.memory_restore(snapshot)
    except RuntimeError:
        refused = True
    suite.check(refused, 'a snapshot from other weights is refused')


def swarm(suite, torch):
    from elpis_unified.relational import fixtures14 as f14
    from elpis_unified.relational.memory_session import MemorySession
    from elpis_unified.relational.memory_swarm import MemorySwarmRuntime
    ep = f14.heldout('memory_mixed', 40001)[0]
    steps = 14
    for policy in ('partition', 'augment'):
        tower = busy(torch, make_tower(torch, policy=policy))
        tower.seal_inference()

        def drive(order):
            runtime = MemorySwarmRuntime(tower)
            ids = runtime.create_many([dict(pages=ep.pages[r], prefix=ep.x[r, :4]) for r in order])
            out = {r: [] for r in order}
            for i in range(4, 4 + steps):
                requests = [runtime.act(d, 'relational', byte=int(ep.x[r, i])) for r, d in zip(order, ids)]
                runtime.run(requests)
                for r, q in zip(order, requests):
                    out[r].append(q.result()[1])
            states = {r: runtime.drones[d].session._s.cells[0].clone() for r, d in zip(order, ids)}
            counts = dict(collections.Counter(k for d in ids for k, v in
                                              runtime.drones[d].session.memory_counters.items() for _ in range(v)))
            materialized.append(runtime.pool.product.materializations)
            runtime.close()
            return out, states, counts

        import collections
        materialized: list = []
        base, base_states, counts = drive(list(range(8)))
        single_out, single_state = {}, {}
        for r in (0, 3, 6):
            tower_r = busy(torch, make_tower(torch, policy=policy))
            tower_r.seal_inference()
            session = MemorySession(tower_r)
            session.admit_initial(ep.pages[r], ep.x[r, :4])
            single_out[r] = []
            for i in range(4, 4 + steps):
                _, logits, _ = session.prepare_relational()
                single_out[r].append(logits.clone())
                session.commit(session._pending, torch.tensor([[int(ep.x[r, i])]]))
            single_state[r] = session._s.cells[0].clone()
        same = all(torch.equal(torch.cat(base[r]), torch.cat(single_out[r]))
                   and torch.equal(base_states[r], single_state[r]) for r in single_out)
        suite.check(same, f'{policy}: swarm drones equal their single sessions bit for bit (logits and memory state)')
        permuted, permuted_states, _ = drive([5, 2, 7, 0, 3, 6, 1, 4])
        suite.check(all(torch.equal(torch.cat(permuted[r]), torch.cat(base[r]))
                        and torch.equal(permuted_states[r], base_states[r]) for r in base),
                    f'{policy}: a permutation of the drones leaves every trajectory bit-identical (isolation)')
        suite.check(set(materialized) == {0}, f'{policy}: the memory swarm materializes no resident bank',
                    materializations=materialized)
        suite.metric(f'swarm_operations_{policy}', counts)


def frozen(suite, torch):
    from elpis_unified.relational import fixtures14 as f14, memory_training as mt
    tower = make_tower(torch)
    spec = mt.MemorySpec(steps=10, seed=3, families=f14.MEMORY_MIX, cost=0.05, curriculum_families=('lookup',))
    trainer = mt.MemoryTrainer(tower, spec)
    before = {n: p.detach().clone() for n, p in tower.named_parameters()}
    for _ in range(10):
        trainer.step()
    conservation = trainer.frozen_conservation()
    changed = [n for n, p in tower.named_parameters() if not torch.equal(p, before[n])]
    suite.check(conservation['unchanged'], 'zero frozen hash changes under memory training')
    suite.check(changed and all(n.startswith('relational.') for n in changed),
                'only relational parameters change', outside=[n for n in changed if not n.startswith('relational.')])
    suite.check(not trainer.gradient_report()['frozen_parameters_with_gradient'],
                'no frozen parameter carries a gradient')
    with tempfile.TemporaryDirectory() as directory:
        interrupted = mt.MemoryTrainer(make_tower(torch), spec)
        for _ in range(5):
            interrupted.step()
        interrupted.save(Path(directory) / 'checkpoint.pt')
        resumed_tower = make_tower(torch)
        resumed = mt.MemoryTrainer.load(Path(directory) / 'checkpoint.pt', resumed_tower)
        for _ in range(5):
            resumed.step()
    straight = dict(tower.named_parameters())
    suite.check(all(torch.equal(p, straight[n]) for n, p in resumed_tower.named_parameters()),
                'memory training resumed from a checkpoint equals the uninterrupted run bit for bit')


def leakage(suite, torch):
    """No future or oracle information reaches a hard decision: changing the bytes after a position, the targets,
    the operation annotations or the gold pages leaves the earlier decisions unchanged."""
    from elpis_unified.relational import fixtures14 as f14, memory_forward as mf
    ep = f14.heldout('memory_mixed', 40001)[0]
    T = ep.x.shape[1]
    cut = T // 2
    g = torch.Generator().manual_seed(17)
    changed = {f.name: getattr(ep, f.name) for f in dataclasses.fields(ep)}
    changed['x'] = torch.cat((ep.x[:, :cut], torch.randint(48, 123, ep.x[:, cut:].shape, generator=g,
                                                            dtype=ep.x.dtype)), 1)
    changed['y'] = torch.randint(48, 123, ep.y.shape, generator=g, dtype=ep.y.dtype)
    changed['gold'] = torch.full_like(ep.gold, -1)
    changed['ops'] = {k: torch.zeros_like(v) for k, v in ep.ops.items()}
    other = type(ep)(**changed)

    def decisions(tower, episode):
        with torch.no_grad():
            trace, record = mf.run(tower, episode, decisions='hard', mode='hard')
            logits = mf.plan_logits(tower, trace)
            plan = trace.plan()
            return torch.gather(logits, 0, plan[None, :, :, None].expand(1, *logits.shape[1:]))[0]
    for label, memory in (('partition', {}), ('augment', {'policy': 'augment'}),
                          ('dense', {'addressing': 'dense', 'temporal': 'multiscale'})):
        tower = busy(torch, make_tower(torch, **memory)).eval()
        base, moved = decisions(tower, ep), decisions(tower, other)
        worst = float((base[:, :cut] - moved[:, :cut]).abs().max())
        suite.check(worst == 0.0 and bool((base[:, cut:] != moved[:, cut:]).any()),
                    f'{label}: no future bytes, targets, operation annotations or gold pages reach an earlier '
                    'hard decision', positions=cut, difference=worst)


def main() -> int:
    import numpy as np
    import torch
    torch.set_num_threads(1)
    suite = Suite('q14_memory_contracts', 'R14', seed=40001)
    operator(suite, torch, np)
    validation(suite, torch)
    gradients(suite, torch)
    recurrence_parity(suite, torch)
    neutrality(suite, torch)
    oracle_gates(suite, torch)
    serving(suite, torch)
    isolation_and_restore(suite, torch)
    swarm(suite, torch)
    frozen(suite, torch)
    leakage(suite, torch)
    return suite.finish()


if __name__ == '__main__':
    sys.exit(run_main(main))
