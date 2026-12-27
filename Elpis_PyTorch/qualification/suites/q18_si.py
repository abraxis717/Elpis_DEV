"""R18 mechanics: opt-in parity (no module, untrained modules), the SI substrate's attention and depth semantics,
parallel dispatch, identity features, additive sufficiency, selective isolation of values and optimizer state,
grouped against per-item credit, exact resume, persisted state lifetimes and packed against session execution.
Learned quality is measured by tools/r18_*; nothing here needs a trained checkpoint or any external file."""
from __future__ import annotations

import copy
import dataclasses
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from harness import Suite, add_repo_paths, run_main  # noqa: E402

EVERY = dict(depth='conditioned', recurrence=2, adaptive=True, history=2, pair=True, persist=True, blocks=2)


def make_tower(torch, seed=40001, **r18):
    from elpis_unified import TowerConfig, UnifiedTower
    from elpis_unified.native.interfaces import NativeConfig, attach
    from elpis_unified.relational import RelationalConfig
    tower = UnifiedTower(TowerConfig(seed=seed, relational=RelationalConfig(dense_hidden=64)))
    attach(tower, NativeConfig())
    if r18:
        from elpis_unified.si.attach import attach as attach18
        attach18(tower, **r18)
    tower.set_mode(False)
    for p in tower.parameters():
        p.requires_grad_(False)
    tower.authority.capture()
    return tower


def si_config(**kw):
    from elpis_unified.si.config import SIConfig
    return SIConfig(**kw)


def episodes(torch, families=('tchain', 'join', 'movedq', 'relation'), rows=6):
    from elpis_unified.native import train
    return [train.episode(f, 40001, rows, 6, 17 + i) for i, f in enumerate(families)]


def outputs(torch, tower, ep, teacher=1.0, **kw):
    from elpis_unified.native import engine
    losses = engine.Losses()
    opt = engine.Options(teacher=teacher, supervise=True, seed=3, **kw)
    with torch.no_grad():
        action = engine.run_episode(tower, ep, opt, losses)['action']
    return action, {k: float(losses.mean(k)) for k in losses.items}


def opt_in(suite, torch):
    from elpis_unified.si.ownership import parameter_table, registry
    parent = make_tower(torch)
    base = dict(parent.state_dict())
    for name, kw in (('every option', dict(si=si_config(**EVERY), identity='role', sufficiency='both')),
                     ('dense control', dict(si=si_config(attention='dense'))),
                     ('pointer identity', dict(identity='pointer'))):
        tower = make_tower(torch, **kw)
        state = dict(tower.state_dict())
        suite.check(all(torch.equal(state[k], v) for k, v in base.items()) and
                    all(k.startswith(('relational.native.si.', 'relational.native.identity.',
                                      'relational.native.sufficiency.')) for k in set(state) - set(base)),
                    f'{name}: every predecessor tensor unchanged; additions are R18 modules under the interfaces')
        reg, table = registry(tower), parameter_table(tower)
        suite.check(not reg['shared_tensors'] and table['frozen_and_direct'] == 903157,
                    f'{name}: one owner per tensor, none shared; frozen core and R13 counts unchanged',
                    by_owner=table['by_owner'])
    full = make_tower(torch, si=si_config(**{**EVERY, 'persist': False}), identity='role', sufficiency='both')
    carried = make_tower(torch, si=si_config(persist=True, history=2))
    same = close = True
    for ep in episodes(torch):
        for teacher in (1.0, 0.0):
            ref, ref_losses = outputs(torch, parent, ep, teacher)
            got, got_losses = outputs(torch, full, ep, teacher if teacher == 0.0 else 0.0)
            if teacher == 0.0:
                same &= torch.equal(ref['logits'], got['logits']) and torch.equal(ref['ops'], got['ops']) \
                    and torch.equal(ref['keys'], got['keys']) and all(got_losses[k] == v for k, v in ref_losses.items())
                kept, _ = outputs(torch, carried, ep, 0.0)
                close &= torch.equal(ref['ops'], kept['ops']) and bool((ref['logits'] - kept['logits']).abs().max() < 1e-4)
            off, _ = outputs(torch, full, ep, teacher, ablate=frozenset({'si', 'identity', 'sufficiency'}))
            same &= torch.equal(ref['logits'], off['logits']) and torch.equal(ref['ops'], off['ops'])
    suite.check(same, 'untrained SI, identity and sufficiency (and each ablated) leave every output identical')
    suite.check(close, 'untrained persisting SI makes the same decisions; logits differ only by batch-shape rounding')


def substrate(suite, torch):
    from elpis_unified.si.attention import BlockAttnRes, masked_softmax
    scores = torch.randn(3, 5)
    valid = torch.zeros(3, 5, dtype=torch.bool)
    valid[0, 2] = valid[1, :3] = True
    w = masked_softmax(scores, valid)
    suite.check(bool((w[~valid] == 0).all()) and abs(float(w[1].sum()) - 1) < 1e-6 and float(w[2].sum()) == 0,
                'masked softmax: invalid entries get zero weight; an empty row is all zero, never fabricated')
    mix = BlockAttnRes(16, conditioned=False)
    blocks = [torch.randn(2, 3, 16), torch.randn(2, 3, 16)]
    partial = torch.randn(2, 3, 16)
    suite.check(torch.allclose(mix(blocks, partial), (blocks[0] + blocks[1] + partial) / 3, atol=1e-6),
                'depth attention at a zero query is the mean of completed and partial transformations')
    torch.manual_seed(1)
    tower = make_tower(torch, si=si_config(history=2))
    nat = tower.relational.native
    with torch.no_grad():
        for p in nat.si.adapters.parameters():
            p.normal_(std=0.3)
    emb = tower.core.backbone.embed.weight
    ctx = nat.si.context(emb, 4)
    rows = torch.arange(4)
    ctx.publish_objective(rows, torch.randn(4, 64), torch.randn(4, 128))
    ctx.publish_apra(rows, torch.randn(4, 128), torch.randn(4, 128), torch.randn(4, 128),
                     torch.tensor([True, True, False, False]))
    with torch.no_grad():
        clean = {k: v for k, v in ctx.control(rows, False).items() if v is not None}
    scribbled = nat.si.context(emb, 4)
    scribbled.X, scribbled.valid = [x.clone() for x in ctx.X], ctx.valid.clone()
    for slot, column in enumerate(scribbled.X[1:], 1):
        column[~scribbled.valid[:, slot]] = 1e3
    with torch.no_grad():
        dirty = {k: v for k, v in scribbled.control(rows, False).items() if v is not None}
    suite.check(all(torch.equal(clean[k], dirty[k]) for k in clean),
                'an unpublished or invalid publication never reaches any destination residual')
    removed = nat.si.context(emb, 4, ablate=frozenset({'si_query:composer'}))
    removed.X, removed.valid = [x.clone() for x in ctx.X], ctx.valid.clone()
    with torch.no_grad():
        out = removed.control(rows, False)
    suite.check(out['composer'] is None and torch.equal(out['decide'], clean['decide']),
                'removing one destination query removes only that destination')
    adaptive = make_tower(torch, si=si_config(recurrence=3, adaptive=True)).relational.native.si
    with torch.no_grad():
        adaptive.halt.bias.fill_(0.3)
    a, b = adaptive.context(emb, 4), adaptive.context(emb, 4)
    for c in (a, b):
        c.publish_objective(rows, torch.ones(4, 64), torch.ones(4, 128))
    with torch.enable_grad():
        soft = a.control(rows, True)
    with torch.no_grad():
        hard = b.control(rows, False)
    suite.check(torch.allclose(soft['decide'], hard['decide'], atol=1e-6) and int(b.transforms.sum()) == 4
                and soft['ponder'] is not None, 'adaptive halting: training forward equals serving; bounded steps counted')


def bounded_state(suite, torch):
    worst = {}
    for attention in ('faculty', 'dense', 'gru'):
        tower = make_tower(torch, si=si_config(history=2, attention=attention))
        nat = tower.relational.native
        ctx = nat.si.context(tower.core.backbone.embed.weight, 4)
        rows = torch.arange(4)
        limit = nat.si.cfg.width ** 0.5 + float(nat.si.types[0].detach().norm())
        for i in range(40):
            ctx.publish_objective(rows, 5 * torch.randn(4, 64), 5 * torch.randn(4, 128))
            with torch.no_grad():
                ctx.control(rows, False)
            worst[attention] = max(worst.get(attention, 0.0), float(ctx.s.norm(dim=-1).max()) / limit)
    suite.check(max(worst.values()) <= 1.001, 'the carried SI state stays bounded over many evaluations in every '
                f'controller (norm over its limit {max(worst.values()):.3f})')


def dispatch_and_identity(suite, torch):
    from elpis_unified.native import engine, train
    from elpis_unified.si.identity import features
    plain = make_tower(torch, si=si_config())
    paired = make_tower(torch, si=si_config(pair=True))
    ep = train.episode('join', 40001, 8, 6, 5)
    one, _ = outputs(torch, plain, ep)
    two, _ = outputs(torch, paired, ep)
    made = int(two['pairs'].sum())
    events = lambda a: int((a['ops'] >= 0).sum())                                            # noqa: E731
    suite.check(made > 0 and torch.equal(one['keys'], two['keys']) and torch.equal(one['reads'], two['reads'])
                and events(two) < events(one) and torch.equal(one['status'], two['status']),
                'a paired dispatch issues both independent observations in one event, with the same keys and reads',
                pairs=made, events=(events(one), events(two)))
    suite.check(torch.equal(one['slots'], two['slots']), 'the paired observations are bound to the same operand slots')
    n, C, S = 5, 24, 4
    g = torch.Generator().manual_seed(2)
    names = torch.arange(65, 89)
    pick = lambda shape: names[torch.randint(len(names), shape, generator=g)]                 # noqa: E731
    content = pick((n, C, 1)).expand(-1, -1, 8).clone()
    content[:, 3, 1:] = 0
    window, recall, record = pick((n, 4)), pick((n,)), pick((n, 32))
    slots, history = pick((n, S, 8)), pick((n, 16, 16))
    args = [content, window, recall, torch.ones(n, dtype=torch.bool), record, torch.ones(n, dtype=torch.bool), slots,
            torch.full((n,), 2), history, torch.full((n,), 3)]
    table = torch.arange(256)
    table[names] = names[torch.randperm(len(names), generator=g)]                            # relabel identities
    moved = [table[a] if a.dtype == torch.long and a.dim() > 1 and a.max() < 256 and a.min() >= 0 else a for a in args]
    moved[2] = table[recall]
    moved[0] = torch.where(content > 0, table[content], content)
    suite.check(torch.equal(features(*args), features(*moved)),
                'equality features are unchanged when every identity byte is relabelled consistently')


def sufficiency(suite, torch):
    from elpis_unified.si.convergence import Sufficiency
    module = Sufficiency(64, 4, 'both')
    x = [torch.randn(3, 64)] * 4 + [torch.randn(3, 7), torch.randn(3, 5), torch.ones(3), torch.zeros(3),
                                     torch.randn(3, 3), torch.ones(3), torch.randn(3, 17)]
    zero = module(*x)
    with torch.no_grad():
        module.net[-1].bias.fill_(1.0)
    moved = module(*x)
    suite.check(bool((zero == 0).all()) and bool((moved[:, :4] == 0).all()) and bool((moved[:, 4:] != 0).all()),
                'sufficiency starts at zero and only ever corrects the finish and unresolved scores')


def shallow(stages):
    return tuple(dataclasses.replace(s, depth=4) for s in stages)


def selective(suite, torch):
    from elpis_unified.native import engine, train
    from elpis_unified.si import credit, ownership, training
    tower = make_tower(torch, si=si_config(history=1), identity='role', sufficiency='both')
    trainer = training.Trainer(tower, shallow(training.continuation(0.02)), 40001, selective=True, weight_decay=0.1)
    for _ in range(6):
        trainer.step()
    base = trainer.stages
    cases = {'operation': {'decide', 'si'}, 'status': {'observe'}, 'operand': {'composer', 'si'}, 'engage': {'orient'},
             'memory_gate': {'memory'}, 'answer': {'output', 'compute', 'si', 'apra', 'revision', 'observe'}}
    for loss, allowed in cases.items():
        trainer.stages = (train.Stage('probe', 10 ** 6, training.OWNERS, (loss,), ('movedq',), depth=6),)
        before = ownership.snapshot(trainer.named, trainer.optimizer)
        frozen = trainer.frozen_conservation()['after']
        trainer.step()
        delta = ownership.changed(before, ownership.snapshot(trainer.named, trainer.optimizer))
        moved = {o for o, (v, s) in delta.items() if v or s}
        suite.check(moved <= allowed and moved and trainer.frozen_conservation()['after'] == frozen,
                    f'{loss}: only permitted owners change, values and optimizer state alike (weight decay on)',
                    moved=sorted(moved))
    ep = trainer.draw('movedq', 8, 6, 91)
    grads = {}
    for mode in ('grouped', 'per_item'):
        for _, p in trainer.named:
            p.requires_grad_(True)
        tower.zero_grad(set_to_none=True)
        losses = engine.Losses()
        engine.run_episode(tower, ep, engine.Options(teacher=1.0, supervise=True, seed=4), losses)
        names = [k for k in training.LOSSES if k in losses.items]
        allowed = frozenset(training.OWNERS)
        if mode == 'grouped':
            credit.backward(credit.signatures(losses, names, allowed), trainer.named, ownership.owner_of)
        else:
            credit.backward_per_item(losses, names, allowed, trainer.named, ownership.owner_of)
        grads[mode] = {n: p.grad.clone() for n, p in trainer.named if p.grad is not None}
    a, b = grads['grouped'], grads['per_item']
    worst = max(float((a[k] - b[k]).abs().max() / (b[k].abs().max() + 1e-12)) for k in a) if a.keys() == b.keys() else 1
    suite.check(a.keys() == b.keys() and worst < 1e-3, 'grouped routing equals one backward per loss item',
                worst_relative=worst)
    losses = engine.Losses()
    engine.run_episode(tower, ep, engine.Options(teacher=1.0, supervise=True, seed=4), losses)
    tower.zero_grad(set_to_none=True)
    credit.backward(credit.signatures(losses, ['answer'], frozenset(training.OWNERS), delayed=False),
                    trainer.named, ownership.owner_of)
    reached = {ownership.owner_of(n) for n, p in trainer.named if p.grad is not None}
    suite.check(reached and reached <= {'output', 'compute', 'si'},
                'without delayed credit the answer never reaches the upstream faculties', reached=sorted(reached))
    # inactivity: an owner excluded for some steps takes exactly one optimizer step when it returns
    trainer.stages = (train.Stage('probe', 10 ** 6, training.OWNERS, ('operation',), ('movedq',), depth=6),)
    observe = [p for n, p in trainer.named if ownership.owner_of(n) == 'observe']
    for _ in range(2):
        trainer.step()
    steps = [float(trainer.optimizer.state[p]['step']) for p in observe]
    trainer.stages = (train.Stage('probe', 10 ** 6, training.OWNERS, ('status',), ('movedq',), depth=6),)
    trainer.step()
    advanced = [float(trainer.optimizer.state[p]['step']) - s for p, s in zip(observe, steps)]
    suite.check(set(advanced) <= {0.0, 1.0} and sum(advanced) >= 2 and
                all(a == 1.0 for p, a in zip(observe, advanced) if p.grad is not None),
                'after inactivity each signalled tensor takes exactly one step from its own optimizer state; '
                'tensors without a signal take none', advanced=advanced)
    trainer.stages = base


def resume(suite, torch):
    from elpis_unified.si import training

    def make():
        tower = make_tower(torch, si=si_config(history=1, persist=True))
        return training.Trainer(tower, shallow(training.continuation(0.002)), 40001, selective=True, preserve=True)

    straight = make()
    for _ in range(9):
        straight.step()
    half = make()
    for _ in range(4):
        half.step()
    state = copy.deepcopy(half.state_dict())
    later = make()
    later.load_state_dict(state)
    for _ in range(5):
        later.step()
    suite.check(all(torch.equal(p, q) for (_, p), (_, q) in zip(straight.named, later.named))
                and straight.preserved == later.preserved,
                'selective training with preservation and persisting SI resumes bit for bit', preserved=later.preserved)


def runtime(suite, torch):
    from elpis_unified.native import packed, session, tasks
    tower = make_tower(torch, si=si_config(**{**EVERY, 'adaptive': False}), identity='role', sufficiency='both')
    nat = tower.relational.native
    with torch.no_grad():
        for p in nat.si.adapters.parameters():
            p.normal_(std=0.2)
        nat.orient[-1].bias[0] += 20.0                         # every position engages, so the action runs
    tower.authority.capture()
    eps = [tasks.make('tchain', 4_000_000 + i, 1, depths=(2,)) for i in range(3)]
    ref = session.NativeSwarm(tower, 4)
    fast = packed.PackedNativeSwarm(tower, 4)
    a = [ref.create(e.pages[0], int(e.x[0, 0])) for e in eps]
    b = [fast.create(e.pages[0], int(e.x[0, 0])) for e in eps]
    equal, carried_matters, retry = True, False, True
    for t in range(1, 8):
        first = ref.prepare(a)
        again = session.act_batch(tower, [ref.states[d] for d in a], ref.options)   # the native action retried
        second = fast.prepare(b)
        for k, (x, y) in enumerate(zip(a, b)):
            equal &= torch.equal(first[x][1], second[y][1]) and first[x][2] == second[y][2]
            report, logits = again[k]
            retry &= report == first[x][2] and (logits is None or torch.equal(logits, first[x][1]))
        ref.commit({d: first[d][0] for d in a}, {d: int(e.x[0, t]) for d, e in zip(a, eps)})
        fast.commit({d: second[d][0] for d in b}, {d: int(e.x[0, t]) for d, e in zip(b, eps)})
    state = ref.states[a[0]].si_state
    carried_matters = state is not None and bool((state['s'] - nat.si.state0).abs().max() > 1e-3)
    suite.check(equal, 'packed and session execution agree bit for bit with persisting SI and every option')
    suite.check(retry, 'a retried prepare recomputes the same action from the same carried state')
    suite.check(carried_matters, 'SI state is carried across commits')
    drone = ref.states[a[0]]
    drone.set_table(eps[1].pages[0])
    suite.check(drone.si_state is None, 'replacing the context drops the carried state built from the old one')
    fast.retire(b[0])
    new = fast.create(eps[2].pages[0], int(eps[2].x[0, 0]))
    slot = fast.slot_of[new]
    suite.check(torch.equal(fast.si_state['s'][slot], nat.si.state0.to(fast.si_state['s'].dtype))
                and not bool(fast.si_has_pending[slot]), 'a retired drone leaves no state to the next one')


def shared_orientation(suite, torch):
    from types import SimpleNamespace
    from elpis_unified.native import session, tasks
    tower = make_tower(torch)
    with torch.no_grad():
        tower.relational.native.orient[-1].bias[0] += 20.0
    tower.authority.capture()
    ep = tasks.make('tchain', 4_100_000, 1, depths=(2,))
    runs = {}
    for share in (False, True):
        one = session.NativeSession(tower, ep.pages[0][:16], int(ep.x[0, 0]), share_orientation=share)
        out = []
        for t in range(1, 10):
            ticket, logits, report = one.prepare()
            out.append((logits.clone(), report))
            one.commit(ticket, int(ep.x[0, t]))
            if t == 5:                                          # a temporal publication ends the sharing
                one.condition(SimpleNamespace(sequence=1, signal=0.7))
        runs[share] = (out, one.native.source)
        one.retire()
    (a, _), (b, source) = runs[False], runs[True]
    same = [torch.equal(x[0], y[0]) and x[1] == y[1] for x, y in zip(a, b)]
    suite.check(all(same[:5]), 'native perception reusing the direct ERSA step matches separate steps bit for bit')
    suite.check(all(same[5:]) and source is None,
                'after a temporal publication native keeps its own copy and still matches bit for bit')


def independence(suite, torch):
    """Cross-session isolation in the sequential path: changing one session never changes another's outputs."""
    from elpis_unified.native import engine
    from elpis_unified.si import tasks as tasks18
    tower = make_tower(torch, si=si_config(persist=True, history=2))
    nat = tower.relational.native
    with torch.no_grad():
        for p in nat.si.adapters.parameters():
            p.normal_(std=0.3)
    tower.authority.capture()
    ep = tasks18.make('again', 77, 4, length=48)
    other = copy.deepcopy(ep)
    swap = tasks18.make('again', 78, 4, length=48)
    for field in ('x', 'y', 'mask', 'pages', 'goal_op', 'goal_key', 'engage', 'status', 'compute', 'depth'):
        getattr(other, field)[0] = getattr(swap, field)[0]
    with torch.no_grad():
        first = engine.run_episode(tower, ep, engine.Options(oracle=frozenset({'engage', 'ops', 'keys'})), None)
        second = engine.run_episode(tower, other, engine.Options(oracle=frozenset({'engage', 'ops', 'keys'})), None)
    T = ep.x.shape[1]
    keep = lambda r: torch.tensor([int(p) // T != 0 for p in r['rows']])                     # noqa: E731
    suite.check(torch.equal(first['action']['logits'][keep(first)], second['action']['logits'][keep(second)]),
                'one session never reaches another session\'s outputs through SI')


def main() -> int:
    add_repo_paths()
    import torch
    torch.set_num_threads(1)
    suite = Suite('q18_si', 'R18', seed=40001)
    group = lambda *parts: (lambda s: [part(s, torch) for part in parts])                    # noqa: E731
    suite.run_groups([('mechanics', group(opt_in, substrate, bounded_state, dispatch_and_identity, sufficiency, independence)),
                      ('learning', group(selective, resume)), ('runtime', group(runtime, shared_orientation))])
    return suite.finish()


if __name__ == '__main__':
    run_main(main)
