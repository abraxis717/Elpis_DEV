"""R16 mechanics: ownership and conservation, identical training and serving for every operation, exact identity
routes, the memory bank, deterministic resume, and single-session against packed execution. Learned quality is
measured by tools/r16_*; nothing here needs a trained checkpoint or any external file."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from harness import Suite, add_repo_paths, run_main  # noqa: E402


def make_tower(torch, seed=40001, config=None, native=True):
    from elpis_unified import TowerConfig, UnifiedTower
    from elpis_unified.native.interfaces import NativeConfig, attach
    from elpis_unified.relational import RelationalConfig
    tower = UnifiedTower(TowerConfig(seed=seed, relational=RelationalConfig(dense_hidden=64)))
    if native:
        attach(tower, config or NativeConfig())
    tower.set_mode(False)
    for p in tower.parameters():
        p.requires_grad_(False)
    tower.authority.capture()
    return tower


def ownership_and_training(suite, torch):
    from elpis_unified.native import train
    from elpis_unified.native.interfaces import BUDGETS, NativeConfig, NativeInterfaces
    tower, plain = make_tower(torch), make_tower(torch, native=False)
    a, b = dict(tower.state_dict()), dict(plain.state_dict())
    extra = sorted(set(a) - set(b))
    suite.check(all(torch.equal(a[k], b[k]) for k in b) and all(k.startswith('relational.native.') for k in extra),
                'attaching native control adds only its interfaces; the tower and R13 substrate are unchanged')
    module = tower.relational.native
    owners = {train.owner_of(n) for n, _ in module.named_parameters()}
    ids = [id(p) for p in tower.parameters()]
    suite.check(owners <= set(train.ALL_OWNERS) and len(ids) == len(set(ids)),
                'every native parameter has one owning faculty and none is duplicated', owners=sorted(owners))
    r13 = sum(p.numel() for n, p in plain.named_parameters() if n.startswith('relational.'))
    sizes = {name: NativeInterfaces(NativeConfig(**kw)).parameter_count() + r13 for name, kw in BUDGETS.items()}
    suite.metric('trainable_by_size_with_r13', sizes)
    suite.check(sizes['compact'] <= 275203 and 500_000 <= sizes['distributed'] <= 750_000
                and sizes['expanded'] <= 1_500_000 and sizes['xl'] <= 50_000_000,
                'parameter budgets of the size arms', sizes=sizes)
    stages = (train.Stage('a', 3, train.ALL_OWNERS, train.ALL_LOSSES, ('tchain', 'equal', 'movedq'),
                          teacher=(1.0, 0.0), depth=3),)
    trainer = train.Trainer(make_tower(torch, seed=1), stages, 1, rows=2)
    trainer.step()
    state = trainer.state_dict()
    for _ in range(2):
        trainer.step()
    final = {n: p.detach().clone() for n, p in trainer.named}
    other = train.Trainer(make_tower(torch, seed=1), stages, 1, rows=2)
    other.load_state_dict(state)
    for _ in range(2):
        other.step()
    suite.check(all(torch.equal(final[n], p) for n, p in other.named),
                'training resumed from a mid-run checkpoint reproduces the uninterrupted run exactly')
    suite.check(trainer.frozen_conservation()['unchanged'],
                'frozen faculties and the direct path are unchanged by training')
    cf = (train.Stage('cf', 2, train.ALL_OWNERS, train.ALL_LOSSES, ('local', 'tchain'), depth=2,
                      credit='counterfactual'),)
    trainer_cf = train.Trainer(make_tower(torch, seed=1), cf, 1, rows=2)
    trainer_cf.step(), trainer_cf.step()                        # 'local' has no position that needs control
    suite.check(trainer_cf.step_count == 2, 'counterfactual credit handles batches with nothing to branch')
    # PROTOCOL_AMENDMENT_5: representation interfaces are fixed once learned
    plan, base = train.corrective_plan(1.0, train.ROUND4), train.corrective_plan(1.0, train.ROUND2)
    late = ('s3_apra_decode', 's4_compose', 's5_auto', 's6_joint')
    harp = next(s for s in plan if s.name == 's2_harp')
    suite.check([s.name for s in plan] == [s.name for s in base] and {'negq', 'conflict'} <= set(harp.mix)
                and all(not set(s.owners) & set(train.REPRESENTATION) for s in plan if s.name in late)
                and all(s == b for s, b in zip(plan, base) if s.name not in late + ('s2_harp',)),
                'the preservation plan differs from the selected plan only in what the amendment states')
    fixed = tuple(o for o in train.ALL_OWNERS if o not in train.REPRESENTATION)
    two = (train.Stage('open', 2, train.ALL_OWNERS, train.ALL_LOSSES, ('tchain', 'held'), depth=3),
           train.Stage('fixed', 2, fixed, train.ALL_LOSSES, ('tchain', 'held'), depth=3))
    keeper = train.Trainer(make_tower(torch, seed=1), two, 1, rows=2)
    keeper.step(), keeper.step()                       # the optimizer now holds momentum for every interface
    learned = {n: p.detach().clone() for n, p in keeper.named}
    keeper.step(), keeper.step()
    moved = {train.owner_of(n) for n, p in keeper.named if not torch.equal(learned[n], p)}
    suite.check(moved and not moved & set(train.REPRESENTATION),
                'a fixed interface does not move, momentum included', moved=sorted(moved))
    # PROTOCOL_AMENDMENT_1: isolation stages, replay and loss-proportional sampling
    iso = (train.Stage('m', 2, ('memory',), ('memory_gate', 'memory_operand'), ('held', 'register_lookup'), depth=3,
                       pool=2),
           train.Stage('c', 3, ('compute',), ('compute',), ('sum', 'equal'), depth=3, pool=2),
           train.Stage('o', 2, ('output',), ('output',), ('tchain', 'equal'), depth=3, pool=2),
           train.Stage('s', 4, train.ALL_OWNERS, train.ALL_LOSSES + ('compute',), ('tchain', 'sum', 'held'),
                       teacher=(1.0, 0.0), depth=3, adaptive=True, replay=3))
    counting = lambda: make_tower(torch, seed=1, config=NativeConfig(counter=True))                # noqa: E731
    trainer = train.Trainer(counting(), iso, 1, rows=2)
    before = {n: p.detach().clone() for n, p in trainer.named}
    changed = lambda since: {train.owner_of(n) for n, p in trainer.named if not torch.equal(since[n], p)}   # noqa
    trainer.step(), trainer.step()
    memory_only = changed(before)
    mid = {n: p.detach().clone() for n, p in trainer.named}
    trainer.step()
    compute_only = changed(mid)
    state = trainer.state_dict()
    trainer.step()                                                        # finish the compute stage
    later = {n: p.detach().clone() for n, p in trainer.named}
    trainer.step(), trainer.step()
    suite.check(changed(later) - {'compute'} == {'output'}, 'the output isolation stage updates only the router',
                changed=sorted(changed(later)))
    while trainer.step_count < trainer.total:
        trainer.step()
    other = train.Trainer(counting(), iso, 1, rows=2)
    other.load_state_dict(state)
    while other.step_count < other.total:
        other.step()
    suite.check(memory_only == {'memory'} and compute_only == {'compute'},
                'an isolation stage updates only its interface', memory=sorted(memory_only),
                compute=sorted(compute_only))
    suite.check(all(torch.equal(dict(trainer.named)[n], p) for n, p in other.named)
                and trainer.priority == other.priority and len(trainer.priority) > 0,
                'resuming inside an isolation stage reproduces pools, sampling and weights exactly',
                priorities=len(trainer.priority))


def program_with_every_operation(torch):
    """One labelled action per row using query, store, refine, revise, finish (copy and computed), unresolved."""
    from elpis_unified.native import tasks
    ep = tasks.make('equal', 3, 4, questions=1)
    goal_op, goal_key = ep.goal_op.clone(), ep.goal_key.clone()
    for r, t in ep.mask.nonzero().tolist():
        keys = [goal_key[r, t, i].clone() for i in range(tasks.GOALS) if goal_op[r, t, i] == tasks.QUERY]
        ops = [tasks.QUERY, tasks.STORE, tasks.REFINE, tasks.REVISE, tasks.QUERY, tasks.STORE]
        ops += [tasks.UNRESOLVED] if r == 3 else [tasks.FINISH]
        goal_op[r, t] = -1
        goal_key[r, t] = 0
        goal_op[r, t, :len(ops)] = torch.tensor(ops)
        goal_key[r, t, 0], goal_key[r, t, 4] = keys[0], keys[1]
        if r in (1, 2):                       # copy a stored value instead of computing
            ep.compute[r, t] = False
            ep.y[r, t] = int(ep.pages[r][int(ep.path[r, t, 0]), 24 + 1])
    ep.goal_op, ep.goal_key = goal_op, goal_key
    return ep


def branches(suite, torch):
    from elpis_unified.native import engine, tasks
    tower = make_tower(torch)
    ep = program_with_every_operation(torch)
    losses = engine.Losses()
    taught = engine.run_episode(tower, ep, engine.options(teacher=1.0, supervise=True), losses)
    served = engine.run_episode(tower, ep, engine.options(oracle=('engage', 'memory', 'ops', 'keys', 'output')))
    a, b = taught['action'], served['action']
    used = sorted(set(a['ops'][a['ops'] >= 0].tolist()))
    C = tower.relational.native.config.candidates
    modes = sorted({'computed' if s == C else 'copied' for s in a['source'][a['source'] >= 0].tolist()})
    suite.check(used == list(range(6)) and modes == ['computed', 'copied'],
                'the forced program executes every operation and both answer sources', operations=used, modes=modes)
    same = {k: bool(torch.equal(a[k], b[k])) for k in ('logits', 'ops', 'keys', 'status', 'reads', 'slots', 'h0', 'z')}
    suite.check(all(same.values()) and torch.equal(taught['rows'], served['rows']),
                'taught and served execution compute identical tensors for every operation', identical=same)
    suite.check(int(a['revised'].sum()) == int((a['ops'] == tasks.REVISE).sum()) > 0,
                'revisions are counted and applied by the one transition')
    lost = tasks.make('tchain', 5, 4, depths=(3,), questions=1)
    lost.goal_key[..., 1, :] = 0x7B                                    # an operand nothing visible holds
    out = engine.run_episode(tower, lost, engine.options(teacher=1.0, supervise=True), engine.Losses())['action']
    suite.check(bool((out['status'] == engine.UNRESOLVED_OUT).all()) and bool((out['reads'] == 1).all()),
                'the labelled expert declares unresolved when the operand it needs is no longer visible')


def identity_routes(suite, torch):
    from elpis_unified.native import engine, evaluate, harp, tasks
    from elpis_unified.native.train import CHAINS, COMPUTE, OTHER
    tower = make_tower(torch, seed=1)
    emb = tower.core.backbone.embed.weight
    unit = emb / emb.pow(2).mean(-1, keepdim=True).sqrt()
    suite.check(bool((tower.act(unit).argmax(-1) == torch.arange(256)).all()),
                'the frozen Decode reads every byte from its own embedding (the copy route)')
    wrong = {}
    for i, family in enumerate(sorted(set(CHAINS + COMPUTE + OTHER) - {'lookup', 'chain'})):
        ep = tasks.make(family, 40 + i, 4, **({'symbols': False} if family in ('chase', 'walk') else {}))
        out = engine.run_episode(tower, ep, engine.options(oracle=('engage', 'memory', 'ops', 'keys', 'output')))
        a = out['action']
        read = a['status_gold'] >= 0
        missing = (a['status_gold'] == tasks.MISSING) & read
        # only the deliberately absent operand of an unresolved question may miss
        allowed = ((ep.status.reshape(-1)[out['rows']] != 0)[:, None] & missing)
        if bool((missing & ~allowed).any()):
            wrong[family] = int((missing & ~allowed).sum())
    suite.check(not wrong, 'exact operand keys retrieve the intended record on every family', misses=wrong)
    ns = tower.relational.config.namespace.encode()
    pages = torch.stack([torch.tensor(list(ns) + list(tasks._key(n)) + list(tasks._value(tasks.T_END, v)),
                                      dtype=torch.uint8) for n, v in (((65, 66), 70), ((66, 65), 71))])
    tables = harp.tables_of(tower, pages[None])
    key = torch.tensor([tasks._key((66, 65))])
    q = harp.query_keys(tower, ns, key)
    plain = int(harp.rank(tables, q, torch.zeros(1, dtype=torch.long))[0])
    verified = int(harp.rank(tables, q, torch.zeros(1, dtype=torch.long), key)[0])
    similarity = float(tables.keys[0, 0] @ tables.keys[0, 1])
    suite.check(similarity > 0.999999 and plain == 0 and verified == 1,
                'permuted two-byte keys tie exactly in the frozen encoder; the declared tie check resolves them',
                similarity=similarity)
    ep = tasks.make('tchain', 9, 2, depths=(2,), questions=1)
    rec = evaluate.records(tower, ep, engine.options(oracle=('engage', 'ops', 'keys', 'output', 'status')))
    suite.check(bool(rec['operands_right'].all()), 'scoring counts every required operand')


def supervision(suite, torch):
    from elpis_unified.native import tasks, train
    live = train.episode('held', 7, 8, 3, 0)
    lookup = train.episode('register_lookup', 7, 8, 3, 0)
    bang = lambda ep: ep.ops['read_key'][ep.ops['read'] & (ep.x == ord('!'))].unique().tolist()      # noqa: E731
    kept = lambda ep: ep.ops['key'][:, 1][ep.ops['write'][:, 1]].unique().tolist()                    # noqa: E731
    suite.check(bang(live) == bang(lookup) and kept(live) == kept(lookup) and bool(lookup.ops['write'][:, 1].all()),
                'the same observation is taught the same memory operation in every family', read=bang(lookup),
                key=kept(lookup))


def feedback(suite, torch):
    from elpis_unified.native import tasks
    from elpis_unified.relational import faculties as ops
    tower = make_tower(torch, seed=4)
    module = tower.relational.native
    emb = tower.core.backbone.embed.weight
    ns = tower.relational.config.namespace.encode()
    key = tasks._key((70,))
    records = torch.tensor([list(ns) + list(key) + list(tasks._value(kind, 71))
                            for kind in (tasks.T_REF, tasks.T_MOVED)], dtype=torch.long)
    keys = torch.tensor([key, key])
    one = torch.ones(2)
    status, attr, _ = module.interpret(emb, records, keys, one, one * 0, one.bool())
    h0 = torch.randn(1, 128).expand(2, -1)
    z = ops.neutral(tower, h0)
    delta = module.revise(h0, z, z - z, attr, torch.zeros(2, module.config.width), status.softmax(-1))
    suite.check(not torch.allclose(delta[0], delta[1]),
                'two observations at the same address can propose different revisions',
                difference=float((delta[0] - delta[1]).abs().max()))


def memory_bank(suite, torch):
    from elpis_unified.native import memory
    emb = make_tower(torch, seed=2, native=False).core.backbone.embed.weight
    out = {}
    for addressing in ('slots', 'modulo'):
        bank = memory.Bank(1, addressing)
        ids = [65 + 16 * i for i in range(4)] + [66 + i for i in range(12)]          # four aliases of 65
        none = torch.tensor([-1])
        for i, b in enumerate(ids):
            bank.step(torch.tensor([b]), none, torch.tensor([True]), torch.tensor([False]), emb[[100 + i]],
                      torch.tensor([-1]), none)
        right = 0
        for i, b in enumerate(ids):
            read = bank.step(none, none, torch.tensor([False]), torch.tensor([False]), emb[[0]], torch.tensor([b]), none)
            right += int(memory.recalled_byte(read, emb)[0]) == 100 + i
        out[addressing] = right
    suite.check(out['slots'] == 16 and out['modulo'] < 16,
                'identity slots hold sixteen bindings exactly; the modulo reference aliases', recalled=out)


def sessions(suite, torch):
    from elpis_unified.native import engine, session, tasks
    tower = make_tower(torch, seed=3)
    eps = [tasks.make('register_lookup', 11, 1), tasks.make('tchain', 12, 1, depths=(2,), ask_rate=0.3)]
    with torch.no_grad():                                      # decisions far from zero, so paths are exercised
        g = torch.Generator().manual_seed(5)
        for p in tower.relational.native.parameters():
            p.add_(torch.randn(p.shape, generator=g) * 0.05)
        tower.relational.native.orient[-1].bias[0] = 2.0
    tower.authority.capture()
    length = 20
    singles = []
    for ep in eps:
        s = session.NativeSession(tower, ep.pages[0], int(ep.x[0, 0]))
        out, retried = [], True
        for t in range(length):
            ticket, logits, report = s.prepare()
            s.direct.discard(ticket)                                   # an uncommitted retry
            ticket, again, second = s.prepare()
            retried &= torch.equal(logits, again) and second.get('keys') == report.get('keys')
            out.append((int(again.argmax()), second['engaged'], second['keys'], second['ops']))
            s.commit(ticket, int(ep.x[0, t + 1]))
        suite.check(retried and s.native.bank.clock == length,
                    f'each position is perceived once, retries included ({ep.family})', clock=s.native.bank.clock)
        s.retire()
        singles.append(out)
    swarm = session.NativeSwarm(tower, capacity=4)
    drones = [swarm.create(ep.pages[0], int(ep.x[0, 0])) for ep in eps]
    packed = [[] for _ in eps]
    for t in range(length):
        step = swarm.prepare(drones)
        for i, d in enumerate(drones):
            ticket, logits, report = step[d]
            packed[i].append((int(logits.argmax()), report['engaged'], report['keys'], report['ops']))
        swarm.commit({d: step[d][0] for d in drones}, {d: int(ep.x[0, t + 1]) for d, ep in zip(drones, eps)})
    suite.check(packed == singles, 'packed drones make the single sessions\' decisions, operands and bytes')
    ep = eps[1]
    rows = engine.run_episode(tower, ep, engine.options())
    batched = {int(p): [int(o) for o in rows['action']['ops'][i] if o >= 0]
               for i, p in enumerate(rows['rows'].tolist()) if p < length}
    suite.check(bool(batched) and all(singles[1][t][3] == ops for t, ops in batched.items()),
                'the batched engine and the live session take the same operations', positions=len(batched))


def main() -> int:
    import torch
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    suite = Suite('q16_native', 'R16', seed=40001)
    for part in (ownership_and_training, branches, identity_routes, supervision, feedback, memory_bank, sessions):
        part(suite, torch)
    return suite.finish()


if __name__ == '__main__':
    add_repo_paths()
    run_main(main)
