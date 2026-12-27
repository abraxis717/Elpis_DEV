"""R17 mechanics: opt-out parity, ownership and budgets, the event-reader properties (empty and mixed batches,
invalid padding, single source, permutation, duplicates, extreme logits, masked gradients, loop/vectorized
parity), validity and versioning, no stale hypothesis on the first read, batched against packed execution, taught
against served tensors with the options on, and exact resume of the preservation regime. Learned quality is
measured by tools/r17_*; nothing here needs a trained checkpoint or any external file."""
from __future__ import annotations

import threading
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))
from harness import Suite, add_repo_paths, run_main  # noqa: E402


def make_tower(torch, seed=40001, r17=None, native=True):
    from elpis_unified import TowerConfig, UnifiedTower
    from elpis_unified.native.interfaces import NativeConfig, attach
    from elpis_unified.relational import RelationalConfig
    tower = UnifiedTower(TowerConfig(seed=seed, relational=RelationalConfig(dense_hidden=64)))
    if native:
        attach(tower, NativeConfig(), r17=r17)
    tower.set_mode(False)
    for p in tower.parameters():
        p.requires_grad_(False)
    tower.authority.capture()
    return tower


def every_option():
    from elpis_unified.native.r17 import R17Config
    return R17Config(composer_z='z', segment='full', stop='factored', recall_valid=True, anchor='blend',
                     expert='pair', reader='both', mix='conditional', typed_keys=True, count_view='window')


def ownership(suite, torch):
    from elpis_unified.native import train
    from elpis_unified.native.r17 import R17Config
    parent = dict(make_tower(torch).state_dict())
    for name, cfg in (('every option', every_option()), ('attention block', R17Config(reader='both', attention='block'))):
        tower = make_tower(torch, r17=cfg)
        state = dict(tower.state_dict())
        suite.check(all(torch.equal(state[k], v) for k, v in parent.items()) and
                    all(k.startswith('relational.native.') for k in set(state) - set(parent)),
                    f'{name}: every R16 tensor is unchanged; additions live under the native interfaces')
        owners = {train.owner_of(n) for n, _ in tower.relational.native.named_parameters()}
        ids = [id(p) for p in tower.parameters()]
        suite.check(owners <= set(train.ALL_OWNERS) | {'reader'} and len(ids) == len(set(ids)),
                    f'{name}: each parameter has one owner and none is duplicated', owners=sorted(owners))
    for mix, budget in (('conditional', 2240), ('static', 1216)):
        nat = make_tower(torch, r17=R17Config(reader='both', mix=mix)).relational.native
        per = {k: sum(p.numel() for p in nat.reader[k].parameters()) for k in ('composer', 'decide')}
        suite.check(all(v == budget for v in per.values()), f'{mix} reader adds {budget} per destination', per=per)
        suite.metric(f'source_encoders_{mix}', sum(p.numel() for p in nat.reader['encode'].parameters()))


def loop_read(torch, q, keys, X, valid):
    """The reader mixture written row by row."""
    out = torch.zeros(len(q), X.shape[-1])
    for i in range(len(q)):
        rows = [k for k in range(X.shape[1]) if valid[i, k]]
        if not rows:
            continue
        scores = torch.stack([(q[i] * keys[i, k]).sum() for k in rows])
        weights = torch.softmax(scores, 0)
        out[i] = sum(w * X[i, k] for w, k in zip(weights, rows))
    return out


def reader_properties(suite, torch):
    from elpis_unified.native import r17
    torch.manual_seed(0)
    cfg = r17.R17Config(reader='composer', mix='conditional', typed_keys=True)
    reader = r17.Reader(64, 64, cfg)
    with torch.no_grad():
        reader.types.normal_(std=0.3)
        reader.gain.normal_(1.0, 0.2)
        reader.q0.normal_()
    n, K = 6, r17.K
    u, X = torch.randn(n, 64), torch.randn(n, K, 64)
    valid = torch.rand(n, K) < 0.6
    valid[0], valid[1] = False, False
    valid[1, 3] = True                                                  # one source only
    recency = torch.arange(K).expand(n, K)
    out = reader(u, X, valid, u, recency)
    suite.check(torch.equal(out[0], u[0]), 'an empty row bypasses the reader exactly, inside a mixed batch')
    poisoned = X.clone()
    poisoned[~valid] = float('nan')
    poisoned[0, 0] = float('inf')
    suite.check(torch.equal(reader(u, poisoned, valid, u, recency), out) and bool(torch.isfinite(out).all()),
                'invalid or nonfinite padding never reaches normalization or the sum')
    safe = r17.sanitize(X, valid)
    keys = r17.rms(safe) * reader.gain + reader.types[None]
    q = reader.q0 + reader.Bq(reader.Aq(u))
    weights = r17.masked_softmax(torch.einsum('nd,nkd->nk', q, keys), valid)
    value = torch.einsum('nk,nkd->nd', weights, safe)
    suite.check(torch.equal(value[1], X[1, 3]), 'a single valid source yields its raw value at the reader')
    looped = loop_read(torch, q, keys, safe, valid)
    suite.check(torch.allclose(value, looped, atol=1e-6, rtol=0), 'vectorized mixture equals the row-by-row loop',
                max_error=float((value - looped).abs().max()))
    order = torch.randperm(K)
    moved = r17.Reader(64, 64, cfg)
    moved.load_state_dict(reader.state_dict())
    with torch.no_grad():
        moved.types.copy_(reader.types[order])
    permuted = moved(u, X[:, order], valid[:, order], u, recency[:, order])
    suite.check(torch.allclose(permuted, out, atol=1e-5, rtol=0), 'permuting rows with their roles changes nothing')
    twice = X.clone()
    twice[2, 1] = twice[2, 0]
    v2 = valid.clone()
    v2[2] = False
    v2[2, 0] = v2[2, 1] = True
    plain = r17.Reader(64, 64, r17.R17Config(reader='composer'))
    w2 = r17.masked_softmax(torch.einsum('nd,nkd->nk', plain.q0.expand(n, -1), r17.rms(r17.sanitize(twice, v2))), v2)
    suite.check(torch.equal(w2[2, 0], w2[2, 1]) and abs(float(w2[2, :2].sum()) - 1) < 1e-6,
                'duplicate rows share the weight equally')
    big = reader(u, X * 1e6, valid, u * 1e6, recency)
    suite.check(bool(torch.isfinite(big).all()), 'extreme inputs stay finite')
    leaf = X.clone().requires_grad_(True)
    reader(u, leaf, valid, u, recency).pow(2).sum().backward()
    suite.check(float(leaf.grad[~valid].abs().max()) == 0.0 and float(leaf.grad[valid].abs().max()) > 0,
                'masked rows receive exactly zero gradient; valid rows receive gradient')
    suite.check(all(p.grad is None or torch.isfinite(p.grad).all() for p in reader.parameters()), 'finite gradients')
    static = r17.Reader(64, 64, r17.R17Config(reader='composer'))
    keys = r17.rms(r17.sanitize(X, valid)) * static.gain
    uniform = r17.masked_softmax(torch.einsum('nd,nkd->nk', static.q0.expand(n, -1), keys), valid)
    counts = valid.float().sum(-1, keepdim=True).clamp_min(1)
    suite.check(torch.equal(uniform, valid.float() / counts), 'a zero static query and unit gain mix uniformly')


def validity_and_history(suite, torch):
    from elpis_unified.native import engine, r17, tasks
    tower = make_tower(torch, r17=r17.R17Config(composer_z='z', reader='both', mix='conditional'))
    nat = tower.relational.native
    with torch.no_grad():                                     # make the z path visible before it is trained
        nat.composer['z17'].weight.normal_(std=0.5)
    emb = tower.core.backbone.embed.weight
    n = 4
    base = (emb, torch.randn(n, 64), torch.randn(n, 128), torch.randn(n, 64), torch.zeros(n, 7),
            torch.zeros(n, 5), torch.zeros(n, 17), torch.randint(65, 89, (n, 24, 8)), torch.ones(n, 24, dtype=torch.bool))
    cfg = nat.r17
    a = r17.compose(nat, cfg, *base, z=torch.randn(n, 128), z_valid=torch.zeros(n, dtype=torch.bool),
                    present=torch.zeros(n))
    b = r17.compose(nat, cfg, *base, z=torch.randn(n, 128) * 100, z_valid=torch.zeros(n, dtype=torch.bool),
                    present=torch.zeros(n))
    suite.check(torch.equal(a, b), 'without a valid hypothesis the composer ignores any stale value')
    rows = r17.Rows(nat, cfg, emb, n)
    every = torch.arange(n)
    rows.put(r17.CURRENT, every, torch.randn(n, 64), torch.ones(n, dtype=torch.bool), 0)
    before = rows.version[:, r17.CURRENT].clone()
    rows.put(r17.CURRENT, every[:2], torch.randn(2, 64), torch.ones(2, dtype=torch.bool), 1)
    rows.drop(r17.PREVIOUS, every)
    suite.check(rows.version[:2, r17.CURRENT].eq(before[:2] + 1).all() and rows.version[2:, r17.CURRENT].eq(before[2:]).all()
                and not rows.valid[:, r17.PREVIOUS].any(), 'rows are versioned per accepted change and invalidated')
    ep = tasks.make('tchain', 4242, 4, depths=(3,), questions=1)
    first = engine.run_episode(tower, ep, engine.options())['action']
    again = engine.run_episode(tower, ep, engine.options())['action']
    suite.check(torch.equal(first['logits'], again['logits']) and torch.equal(first['ops'], again['ops']),
                'event rows are transaction scratch: nothing leaks into the next action')


def paths(suite, torch):
    from elpis_unified.native import engine, session, tasks
    tower = make_tower(torch, r17=every_option())
    ep = tasks.make('tchain', 777, 3, depths=(2, 3), questions=1)
    trace = []
    forced = engine.run_episode(tower, ep, engine.options(teacher=1.0, trace=trace, oracle=('engage',)))['action']
    free = engine.run_episode(tower, ep, engine.options(oracle=('engage',), ablate=()))['action']
    suite.check(forced['logits'].shape == free['logits'].shape, 'forced and free execution run with the options on')
    replay = engine.run_episode(tower, ep, engine.options(teacher=0.0, oracle=('engage',)))['action']
    suite.check(torch.equal(replay['logits'], free['logits']) and torch.equal(replay['ops'], free['ops']),
                'served execution with the options on is deterministic')
    single, packed = [], []
    for row in range(3):
        native = session.NativeSession(tower, ep.pages[row], int(ep.x[row, 0]), engine.options())
        out = []
        for t in range(1, ep.x.shape[1]):
            ticket, logits, report = native.prepare()
            out.append((report['engaged'], report['status'], report['ops'], int(logits.argmax())))
            native.commit(ticket, int(ep.x[row, t]))
        single.append(out)
        native.retire()
    swarm = session.NativeSwarm(tower, 3, engine.options())
    drones = [swarm.create(ep.pages[row], int(ep.x[row, 0])) for row in range(3)]
    packed = [[] for _ in drones]
    for t in range(1, ep.x.shape[1]):
        got = swarm.prepare(drones)
        tickets = {}
        for i, d in enumerate(drones):
            ticket, logits, report = got[d]
            packed[i].append((report['engaged'], report['status'], report['ops'], int(logits.argmax())))
            tickets[d] = ticket
        swarm.commit(tickets, {d: int(ep.x[i, t]) for i, d in enumerate(drones)})
    suite.check(single == packed, 'packed drones make the single sessions decisions and bytes with the options on')


def parity(suite, torch):
    from elpis_unified.native import engine, session, tasks
    tower = make_tower(torch, r17=every_option())
    ep = tasks.make('tchain', 909, 6, depths=(2, 3), questions=1)
    served = engine.run_episode(tower, ep, engine.options(oracle=('engage',)))
    taught = engine.run_episode(tower, ep, engine.Options(oracle=frozenset(('engage',)), supervise=True), engine.Losses())
    a, b = served['action'], taught['action']
    suite.check(torch.equal(a['logits'], b['logits']) and torch.equal(a['ops'], b['ops']) and
                torch.equal(a['keys'], b['keys']), 'training forward and served forward are identical tensors on the '
                                                   'same choices with every option on')
    tables, batch, _, gen = engine.prepare_episode(tower, ep, engine.options(oracle=('engage',)))
    order = torch.randperm(len(batch['h0']), generator=torch.Generator().manual_seed(1))
    whole = engine.act(tower, tables, batch, engine.options(), None, gen)
    shuffled = engine.act(tower, tables, {k: v[order] for k, v in batch.items()}, engine.options(), None, gen)
    suite.check(torch.equal(whole['ops'][order], shuffled['ops']) and
                torch.equal(whole['logits'].argmax(-1)[order], shuffled['logits'].argmax(-1)),
                'permuting the batch permutes the decisions and bytes')
    before = torch.random.get_rng_state()
    engine.run_episode(tower, ep, engine.options())
    suite.check(torch.equal(before, torch.random.get_rng_state()), 'serving consumes no global randomness')
    long = tasks.make('tchain', 911, 4, depths=(3,), variant=None, questions=1)
    bounded = engine.run_episode(tower, long, engine.options(oracle=('engage', 'ops', 'keys'), teacher=1.0,
                                                             max_reads=2))['action']
    suite.check(int(bounded['reads'].max()) <= 2 and bool((bounded['status'] != engine.RESOLVED).all()
                or int(bounded['reads'].max()) <= 2), 'the read budget bounds every action',
                reads=bounded['reads'].tolist(), status=bounded['status'].tolist())
    native = session.NativeSession(tower, ep.pages[0], int(ep.x[0, 0]), engine.options())
    first, _, _ = native.prepare()
    native.commit(first, int(ep.x[0, 1]))
    suite.expect_raise(lambda: native.commit(first, 65), Exception, 'a stale ticket is rejected')
    native.retire()


def packed_executor(suite, torch):
    from elpis_unified.native import engine, packed, session, tasks
    from elpis_unified.native.r17 import R17Config
    for label, cfg in (('parent', None), ('options on', R17Config(composer_z='z', reader='both', mix='conditional'))):
        tower = make_tower(torch, r17=cfg)
        eps = [tasks.make(f, 50 + i, 1, length=40) for i, f in
               enumerate(('tchain', 'register_lookup', 'movedq', 'delayed', 'equal', 'lookup'))]

        def drive(cls):
            swarm = cls(tower, len(eps), engine.options(oracle=('engage', 'memory')))
            drones = {i: swarm.create(eps[i].pages[0], int(eps[i].x[0, 0])) for i in range(4)}
            log = []
            for t in range(1, eps[0].x.shape[1]):
                if t == 12:                                              # churn: one leaves, two arrive
                    swarm.retire(drones.pop(1))
                    drones.update({i: swarm.create(eps[i].pages[0], int(eps[i].x[0, 0])) for i in (4, 5)})
                got = swarm.prepare(list(drones.values()))
                tickets = {}
                for i, d in drones.items():
                    ticket, logits, report = got[d]
                    log.append((i, t, report['engaged'], report['status'], report['ops'], report['keys'], logits))
                    tickets[d] = ticket
                swarm.commit(tickets, {d: int(eps[i].x[0, t]) for i, d in drones.items()})
            return log

        reference, fast = drive(session.NativeSwarm), drive(packed.PackedNativeSwarm)
        suite.check(len(reference) == len(fast) and all(a[:6] == b[:6] and torch.equal(a[6], b[6])
                                                        for a, b in zip(reference, fast)),
                    f'{label}: the packed executor equals the reference swarm bit for bit, with churn',
                    drone_steps=len(reference), engaged=sum(x[2] for x in reference))


def temporal_conditioning(suite, torch):
    """Optional versioned conditioning of the native orientation by temporal publications (stand-in channel)."""
    from elpis_unified.native import engine, packed, session, tasks
    from elpis_unified.temporal import Publication, TemporalChannel, TemporalLane
    tower = make_tower(torch)
    opt = engine.options(oracle=('engage', 'memory'))
    ep = tasks.make('register_lookup', 50, 1, length=24)
    pages, xs = ep.pages[0], ep.x[0].tolist()
    pub = lambda sequence, signal: Publication(sequence, sequence, sequence, 0, 0.0, 0.0, signal, -1, 8)   # noqa: E731

    def drive(plan):
        one, log, applied = session.NativeSession(tower, pages, xs[0], opt), [], []
        for t in range(1, len(xs)):
            if t in plan:
                applied.append(one.condition(plan[t]))
            ticket, logits, _ = one.prepare()
            log.append((logits, one.native.perceive()['r'].clone()))
            one.commit(ticket, xs[t])
        one.retire()
        return log, applied

    same = lambda a, b: all(torch.equal(x, y) and torch.equal(u, v) for (x, u), (y, v) in zip(a, b))    # noqa: E731
    plain, _ = drive({})
    zero, applied = drive({3: pub(1, 0.0), 4: None})
    suite.check(applied == [True, False] and same(plain, zero),
                'no publication and a zero signal leave the native path bit-identical')
    fresh, _ = drive({5: pub(3, 1.0)})
    late, applied = drive({5: pub(3, 1.0), 9: pub(3, -1.0), 12: pub(2, -1.0)})
    suite.check(applied == [True, False, False] and same(fresh, late),
                'a publication applies once: duplicated and older deliveries change nothing')
    moved = sum(not torch.equal(a[1], b[1]) for a, b in zip(plain[4:], fresh[4:]))
    suite.check(moved > 0 and same(plain[:4], fresh[:4]), 'a fresh publication acts from the next perception on')
    change = [float((b[1] - a[1]).norm() / a[1].norm().clamp_min(1e-9)) for a, b in zip(plain[4:], fresh[4:])]
    suite.metric('conditioning_influence', {'bytes_after': len(change), 'orientation_changed': moved,
                                            'relative_r_change_max': round(max(change), 6),
                                            'relative_r_change_last': round(change[-1], 6)})
    one = session.NativeSession(tower, pages, xs[0], opt)
    for t in range(1, 5):                                   # fresh cells are zero: condition a used state
        ticket, _, _ = one.prepare()
        one.commit(ticket, xs[t])
    before = one.native.state.cells[0].clone()
    one.condition(pub(1, -1.0))
    after = one.native.state.cells[0]
    reserved = tower.geometry.reserved                     # key-axis columns 0..2 of the ERSA cells
    suite.check(torch.equal(after[..., :reserved], before[..., :reserved]) and not torch.equal(after, before),
                'conditioning changes the addressed cells and leaves the reserved columns untouched')

    one.retire()
    one = session.NativeSession(tower, pages, xs[0], opt)
    channel = TemporalChannel(torch.linspace(0, 1, 512), ttl=2)
    channel.observe(2.0)
    first = one.condition(channel.latest())
    for _ in range(3):                                      # samples arrive and are not processed: stale
        channel.admit()
    stale = one.condition(channel.latest())
    channel.observe(1.0)
    channel.revise()                                        # the source changed: the publication is void
    revised = one.condition(channel.latest())
    suite.check(first and not stale and not revised and one.native.counters['conditioned'] == 1,
                'stale and revised-source publications are never applied')

    entered, release = threading.Event(), threading.Event()

    def stalled(window):
        entered.set()
        release.wait(30)
        return None

    lane = TemporalLane(TemporalChannel(torch.linspace(0, 1, 512), forecaster=stalled, ttl=8))
    lane.submit(1.0)
    called = entered.wait(10)
    for t in range(1, 6):
        one.condition(lane.channel.latest())
        ticket, _, _ = one.prepare()
        one.commit(ticket, xs[t])
    blocked_bytes = 5 if not release.is_set() else 0
    release.set()
    lane.drain()
    lane.close()
    one.retire()
    suite.check(called and blocked_bytes == 5, 'bytes commit while the temporal worker is stalled (no byte barrier)')

    def swarmed(cls):
        swarm = cls(tower, 2, opt)
        drones = [swarm.create(pages, xs[0]) for _ in range(2)]
        log = []
        for t in range(1, len(xs)):
            if t == 5:
                swarm.condition(drones[0], pub(1, 1.0))
            if t == 9:
                swarm.condition(drones[1], pub(1, -1.0))
            got = swarm.prepare(drones)
            log.extend(got[d][1] for d in drones)
            swarm.commit({d: got[d][0] for d in drones}, {d: xs[t] for d in drones})
        return log

    reference, fast = swarmed(session.NativeSwarm), swarmed(packed.PackedNativeSwarm)
    suite.check(all(torch.equal(a, b) for a, b in zip(reference, fast)),
                'the packed executor conditions exactly like the reference swarm')


def regime_resume(suite, torch):
    import r17_training as regimes
    from elpis_unified.native import train
    from elpis_unified.native.r17 import R17Config
    stages = (train.Stage('a', 2, train.ALL_OWNERS, train.ALL_LOSSES, ('tchain', 'equal'), depth=3),
              train.Stage('b', 6, train.ALL_OWNERS, train.ALL_LOSSES, ('movedq',), depth=3))
    regime = {'replay': True, 'preserve': 'decisions'}
    build = lambda: regimes.Trainer(make_tower(torch, seed=1, r17=R17Config(composer_z='z')), stages, 1,     # noqa: E731
                                    regime=regime, rows=2, pool_rows=2)
    a = build()
    for _ in range(4):
        a.step()
    state = a.state_dict()
    for _ in range(4):
        a.step()
    b = build()
    b.load_state_dict(state)
    for _ in range(4):
        b.step()
    suite.check(a.preserved > 0 and all(torch.equal(p, dict(b.named)[n]) for n, p in a.named),
                'replay and preservation resume exactly, preserved targets included', preserved=a.preserved)
    suite.check(a.frozen_conservation()['unchanged'], 'frozen faculties are unchanged under the regimes')
    opt = regimes.Trainer(make_tower(torch, seed=1), stages, 1, regime={'optimizer': 'normuon'}, rows=2)
    opt.step()
    suite.check(opt.muon_parameters > 0 and opt.frozen_conservation()['unchanged'],
                'the optimizer arm updates only native weights', muon_parameters=opt.muon_parameters)


def random_identities(suite, torch):
    import r17_experiments as experiments
    import r17_training as regimes
    from elpis_unified.native import tasks, train
    held_out = set(tasks.UNSEEN) | set(experiments.FRESH)
    markers = {v for n, v in vars(tasks).items() if n.isupper() and isinstance(v, int)} | set(tasks.COUNTS)
    drawn = [regimes.identities(1, step) for step in range(64)]
    suite.check(not set(regimes.IDENTITY_POOL) & (held_out | markers),
                'the identity pool holds no held-out byte and no marker byte', pool=len(regimes.IDENTITY_POOL))
    suite.check(all(len(set(names)) == len(tasks.NAMES) for names in drawn) and len(set(drawn)) == len(drawn)
                and drawn[3] == regimes.identities(1, 3), 'each step draws its own distinct identities, repeatably')
    same = lambda a, b: torch.equal(a.x, b.x) and torch.equal(a.y, b.y) and torch.equal(a.pages, b.pages)    # noqa: E731
    suite.check(same(train.episode('tchain', 1, 4, 3, 5), train.episode('tchain', 1, 4, 3, 5, names=None))
                and not same(train.episode('tchain', 1, 4, 3, 5), train.episode('tchain', 1, 4, 3, 5, names=drawn[0]))
                and same(train.episode('relation', 1, 4, 3, 5), train.episode('relation', 1, 4, 3, 5, names=drawn[0])),
                'identities change only the families that take them and nothing by default')


def main() -> int:
    add_repo_paths()
    import torch
    torch.set_num_threads(1)
    suite = Suite('q17_relational_control', 'R17', seed=40001)
    ownership(suite, torch)
    reader_properties(suite, torch)
    validity_and_history(suite, torch)
    paths(suite, torch)
    parity(suite, torch)
    packed_executor(suite, torch)
    temporal_conditioning(suite, torch)
    regime_resume(suite, torch)
    random_identities(suite, torch)
    return suite.finish()


if __name__ == '__main__':
    run_main(main)
