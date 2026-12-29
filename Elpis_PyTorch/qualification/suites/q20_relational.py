"""R20 mechanics: opt-in ownership, warm start from R19, exact operands and transformations with supplied decisions,
autonomous execution with every legacy decision raising and no label reachable, operation authority, serial and
batched equivalence including the persistent objective, the objective lifecycle, session independence and exact packed
serving; learning: optimizer isolation and small overfits of the transformation and the objective. Measured quality is
tools/r20_*; nothing needs a trained checkpoint or an external file."""
from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from harness import Suite, add_repo_paths, run_main  # noqa: E402

SUPPLIED = ('tchain', 'equal', 'three', 'accum', 'sum', 'order', 'pickby', 'cond', 'recx', 'comp2', 'altrel',
            'fallback', 'spell', 'again', 'compare_prev', 'register_lookup', 'relation', 'absent')


def make_tower(torch, seed=7, native=False, **config):
    from elpis_unified import TowerConfig, UnifiedTower
    from elpis_unified.dispatch.r20 import attach
    from elpis_unified.dispatch.r20.config import R20Config
    from elpis_unified.relational import RelationalConfig
    tower = UnifiedTower(TowerConfig(seed=seed, relational=RelationalConfig(dense_hidden=64)))
    if native:
        from elpis_unified.native.interfaces import NativeConfig, attach as attach_native
        attach_native(tower, NativeConfig())
    attach(tower, R20Config(**config))
    tower.set_mode(False)
    return tower


def episode(torch, family, rows=4, step=0, seed=7):
    from elpis_unified.dispatch.r20 import train
    return train.episode_of(family, seed, rows, 3, step, torch.Generator().manual_seed(step))


def ownership(suite, torch):
    from elpis_unified import TowerConfig, UnifiedTower
    from elpis_unified.dispatch import banks as banks19
    from elpis_unified.dispatch.r20 import banks as banks20
    from elpis_unified.relational import RelationalConfig
    plain = UnifiedTower(TowerConfig(seed=7, relational=RelationalConfig(dense_hidden=64)))
    before = dict(plain.state_dict())
    tower = make_tower(torch)
    state = dict(tower.state_dict())
    suite.check(all(torch.equal(state[k], v) for k, v in before.items())
                and all(k.startswith('relational.r20.') for k in set(state) - set(before)),
                'attaching R20 changes no predecessor tensor; every addition is under relational.r20')
    counts = banks20.ownership(tower.relational.r20)
    suite.check(set(counts) == set(banks20.OWNERS) and all(counts.values()),
                'every R20 parameter has exactly one owner among si, observe, orient, decide, act; none shared',
                by_owner=counts, relational=banks20.relational_parameters(tower.relational.r20))
    r19_tower = UnifiedTower(TowerConfig(seed=7, relational=RelationalConfig(dense_hidden=64)))
    banks19.attach(r19_tower)
    report = banks20.warm_start(tower.relational.r20, r19_tower.relational.r19.state_dict())
    r19_state = r19_tower.relational.r19.state_dict()
    r20_state = tower.relational.r20.state_dict()
    copied = all(torch.equal(r20_state[k], v) for k, v in r19_state.items()
                 if k in r20_state and r20_state[k].shape == v.shape)
    heads = r20_state['si.controller.op_head.bias'][9] < -5 and r20_state['orient.read.bias'][6] < -5
    suite.check(copied and bool(heads), 'R19 weights load into R20 by name; the new operation and read source start '
                'disfavoured', expanded=len(report['expanded']), new=len(report['new']))


def supplied(suite, torch):
    """With the labelled operations, operands and transformations every answer is exact: the mechanics, not
    learning. The transformation result is supplied, so computed answers are copied from it."""
    from elpis_unified.dispatch.r20 import evaluate
    tower = make_tower(torch)
    for family in SUPPLIED:
        ep = episode(torch, family, rows=6, step=3)
        env = evaluate.run(tower, ep, mode='supplied_both')
        mask, status = ep.mask.reshape(-1), ep.status.reshape(-1).long()
        right = torch.where(status == 0, (env.answer == ep.y.reshape(-1).long()) & (env.outcome == 0),
                            env.outcome == 1)
        suite.check(bool(right[mask].all()) and int(mask.sum()) > 0,
                    f'{family}: supplied decisions give every answer and report every missing one',
                    scored=int(mask.sum()), correct=int(right[mask].sum()))


def recipe(suite, torch):
    """§12, no contradictory labels on identical prefixes: a new request marker never occurs in a predecessor family's
    input, and no new family asks a memory operation on the first byte, which it shares with the predecessor's lookups."""
    from elpis_unified.dispatch.r20 import tasks, train
    markers = {tasks.RECX, tasks.SPELL, tasks.MORE, tasks.ALT, tasks.FALLBACK, tasks.ORDER, tasks.DIFF, tasks.PICKBY,
               tasks.COND, tasks.COMP2, tasks.COMP3}
    clash = {f: sorted(markers & set(episode(torch, f, rows=16, step=5).x.unique().tolist())) for f in train.R19_ALL}
    suite.check(not any(clash.values()), 'no R20 request marker occurs in a predecessor family',
                clash={f: v for f, v in clash.items() if v})
    early = []
    for family in tasks.NEW20:
        ops = episode(torch, family, rows=16, step=5).ops
        if bool((ops['write'][:, 0] | ops['erase'][:, 0] | ops['read'][:, 0]).any()):
            early.append(family)
    suite.check(not early, 'no R20 family asks a memory operation on the first byte', families=early)


def legacy_raising(suite, torch):
    from elpis_unified.dispatch.r20 import evaluate
    from elpis_unified.native import engine, r17
    from elpis_unified.relational import memory_training
    from elpis_unified.si import core as si_core
    tower = make_tower(torch, native=True)
    nat = tower.relational.native
    eps = [episode(torch, f, step=5) for f in ('tchain', 'register_lookup', 'equal', 'spell')]
    reference = [evaluate.run(tower, ep).answer.clone() for ep in eps]

    class Legacy(RuntimeError):
        pass

    def refuse(*a, **kw):
        raise Legacy('legacy decision called')
    saved = []
    targets = [(nat, n) for n in ('request', 'memory_ops', 'next_operation', 'compose', 'point', 'relation', 'revise',
                                  'interpret', 'apra_inputs')] \
        + [(engine, n) for n in ('perceive', 'act', 'run_episode', 'prepare_episode')] \
        + [(r17, 'decide'), (r17, 'compose'), (r17, 'point'), (si_core.SIContext, 'control')]
    without = [evaluate.run(tower, ep, ablate=frozenset({'direct'})).answer.clone() for ep in eps]
    try:
        for owner, name in targets:
            if not callable(getattr(owner, name, None)):
                raise AssertionError(f'no legacy function {name} to replace')
            saved.append((owner, name, owner.__dict__.get(name)))
            setattr(owner, name, refuse)
        again = [evaluate.run(tower, ep).answer for ep in eps]
        saved.append((memory_training, '_execute', memory_training.__dict__.get('_execute')))
        memory_training._execute = refuse
        alone = [evaluate.run(tower, ep, ablate=frozenset({'direct'})).answer for ep in eps]
        raised = False
    except Legacy:
        raised, again, alone = True, [], []
    finally:
        for owner, name, value in saved:
            if value is None:
                delattr(owner, name)
            else:
                setattr(owner, name, value)
    suite.check(not raised and all(torch.equal(a, b) for a, b in zip(reference, again)),
                f'autonomous R20 runs identically with {len(targets)} legacy decision functions raising')
    suite.check(not raised and all(torch.equal(a, b) for a, b in zip(without, alone)),
                'with the R13 direct byte removed, R20 runs with the R13 direct path raising as well')


def no_labels(suite, torch):
    from elpis_unified.dispatch import program
    from elpis_unified.dispatch.r20 import evaluate, program as program20, tasks as tasks20
    tower = make_tower(torch)
    ep = episode(torch, 'register_lookup', step=2)
    reference = evaluate.run(tower, ep)
    g = torch.Generator().manual_seed(3)
    shuffle = lambda t: t.reshape(-1)[torch.randperm(t.numel(), generator=g)].reshape(t.shape)   # noqa: E731
    scrambled = dataclasses.replace(ep, y=shuffle(ep.y), goal_op=shuffle(ep.goal_op), goal_key=shuffle(ep.goal_key),
                                    ops={k: shuffle(v) for k, v in ep.ops.items()}, engage=shuffle(ep.engage),
                                    compute=shuffle(ep.compute), status=shuffle(ep.status), mask=shuffle(ep.mask))
    saved = (program.Teacher.__init__, program20.R20Teacher.__init__, tasks20.annotate)

    def refuse(*a, **kw):
        raise RuntimeError('supervision was constructed in autonomous execution')
    try:
        program.Teacher.__init__ = program20.R20Teacher.__init__ = refuse
        tasks20.annotate = refuse
        got = evaluate.run(tower, scrambled)
    finally:
        program.Teacher.__init__, program20.R20Teacher.__init__, tasks20.annotate = saved
    suite.check(torch.equal(reference.ops_log, got.ops_log) and torch.equal(reference.answer, got.answer),
                'autonomous execution constructs no teacher or annotation and ignores every label')


class Random:
    """A forced random legal operation per (row, position, event): every path, identical in both executions."""

    def __init__(self, torch, row=None, t=None):
        self.torch, self.row, self.t = torch, row, t

    def next_op(self, rows, env):
        from elpis_unified.dispatch.r20.banks import OPS20
        torch, out = self.torch, []
        legal = env.legal(rows)
        for k, i in enumerate(rows.tolist()):
            row, t = (self.row, self.t) if env.n == 1 else divmod(i, env.T)
            g = torch.Generator().manual_seed(100003 * row + 101 * t + int(env.events[i]))
            options = legal[k].nonzero()[:, 0]
            weight = torch.tensor([0.25 if OPS20[o] in ('act', 'miss') else 1.0 for o in options.tolist()])
            out.append(int(options[torch.multinomial(weight, 1, generator=g)]))
        return torch.tensor(out)

    def category(self, rows, gold):
        return gold

    def arguments(self, *a):
        return None

    def advance(self, *a):
        pass


def authority(suite, torch):
    from elpis_unified.dispatch import executor
    from elpis_unified.dispatch.banks import ERASE, RECALL, WRITE
    from elpis_unified.dispatch.r20 import evaluate, train
    from elpis_unified.dispatch.r20.banks import COMBINE, OPS20
    from elpis_unified.dispatch.r20.env import MAX_COMBINES
    tower = make_tower(torch)
    controller = tower.relational.r20.controller
    decisions = []
    original = controller.forward

    def counted(state, *a, **kw):
        decisions.append(len(state))
        return original(state, *a, **kw)
    ep = episode(torch, 'register_lookup', rows=6, step=9)
    controller.forward = counted
    try:
        env = evaluate.run(tower, ep, trace=[])
    finally:
        del controller.forward
    events = int(env.events.sum())
    suite.check(sum(decisions) == events and events >= env.n,
                'every executed operation is one controller decision (first and subsequent)', events=events)
    with torch.no_grad():
        forced = train.env_of(tower, episode(torch, 'equal', rows=6, step=1))
        executor.run(controller, forced, teacher=Random(torch), force_ops=1.0)
    log = forced.ops_log
    commit = torch.isin(log, torch.tensor([OPS20.index('act'), OPS20.index('miss')])).sum(1)
    suite.check(bool((commit <= 1).all()) and bool(((commit == 1) == (forced.outcome != 2)).all()),
                'exactly one commitment per transaction unless its event limit is reached')
    reads_then_writes = 0
    for row in log.tolist():
        ops = [o for o in row if o >= 0]
        if RECALL in ops:
            reads_then_writes += any(o in (WRITE, ERASE) for o in ops[ops.index(RECALL):])
    cap = tower.relational.r20.cfg.max_missing
    suite.check(reads_then_writes == 0 and int((log == COMBINE).sum(1).max()) <= MAX_COMBINES
                and int(forced.misses.max()) <= cap and int((log == COMBINE).sum()) > 0,
                'memory writes precede recalls; transformations and missed reads are bounded',
                combines=int((log == COMBINE).sum()), max_misses=int(forced.misses.max()))


def serial_parity(suite, torch):
    """Batched suspend/resume equals byte-serial sessions, including the persistent objective."""
    from elpis_unified.dispatch import executor
    from elpis_unified.dispatch.r20 import train
    from elpis_unified.dispatch.r20.env import R20Env
    from elpis_unified.dispatch.r20.serving import Session
    tower = make_tower(torch)
    controller = tower.relational.r20.controller
    for family in ('register_lookup', 'again', 'spell'):
        ep = episode(torch, family, rows=2, step=4)
        with torch.no_grad():
            env = train.env_of(tower, ep)
            executor.run(controller, env, teacher=Random(torch), force_ops=1.0)
        T = ep.x.shape[1]
        differ = 0
        for r in range(len(ep.x)):
            session = Session(tower, ep.pages[r], signal=None if ep.signal is None else ep.signal[r:r + 1])
            for t in range(T):
                byte = int(ep.x[r, t])
                x, tables, window = session._prepare(byte)
                with torch.no_grad():
                    h = tower.orient(x, session.state)
                    one = R20Env(tower, x, tables.pages, tables=tables, h=h, window=window, memory=session.bank,
                                 commit=session.commit, objective=session.objective,
                                 direct=env.direct[r * T + t:][:1])
                    executor.run(controller, one, teacher=Random(torch, r, t), force_ops=1.0)
                session.commit, session.objective = one.commit_after, one.objective_after
                session._finish(byte)
                i = r * T + t
                differ += not (torch.equal(one.ops_log[0], env.ops_log[i]) and int(one.answer[0]) == int(env.answer[i])
                               and torch.equal(one.keys_log[0], env.keys_log[i])
                               and int(one.recall[0]) == int(env.recall[i])
                               and bool(one.obj_has[0]) == bool(env.obj_has[i]))
        stored = int(env.stored.sum())
        suite.check(differ == 0 and int(env.recalls.sum()) > 0 and stored > 0,
                    f'{family}: batched suspend/resume equals byte-serial sessions (writes, recalls, commitments, '
                    'objectives)', transactions=env.n, stored_objectives=stored,
                    resumed=int(env.obj_has.sum()))


def lifecycle(suite, torch):
    """A transaction without a read keeps nothing (a direct byte never overwrites a waiting objective), and a context
    edit invalidates a stored objective."""
    from elpis_unified.dispatch import executor
    from elpis_unified.dispatch.banks import ACT
    from elpis_unified.dispatch.r20 import train
    tower = make_tower(torch)
    controller = tower.relational.r20.controller

    class ActOnly(Random):
        def next_op(self, rows, env):
            return torch.full((len(rows),), ACT)
    ep = episode(torch, 'local', rows=2, step=2)
    with torch.no_grad():
        env = train.env_of(tower, ep)
        executor.run(controller, env, teacher=ActOnly(torch), force_ops=1.0)
    suite.check(int(env.stored.sum()) == 0 and int(env.cleared.sum()) == 0,
                'direct transactions never store, overwrite or clear the objective')
    objective = {'vec': torch.ones(1, tower.relational.r20.cfg.width), 'key': torch.full((1, 8), 66),
                 'rec': torch.full((1, 8), 67), 'prog': torch.ones(1, dtype=torch.long),
                 'has': torch.ones(1, dtype=torch.bool)}
    one = ep.pages[0]
    from elpis_unified.dispatch.r20.env import R20Env
    loaded = []
    for switch in (-1, 0):
        probe = R20Env(tower, ep.x[:1, :1], one[None], pages2=one[None], switch=torch.tensor([switch]),
                       objective=objective, direct=torch.zeros(1, dtype=torch.long))
        probe._load_objective(0, 0, 0)
        loaded.append(bool(probe.obj_has[0]))
    suite.check(loaded == [True, False], 'a resident edit before the resume invalidates the stored objective',
                loaded=loaded)


def sessions_independent(suite, torch):
    from elpis_unified.dispatch.r20 import evaluate
    tower = make_tower(torch)
    ep, other = episode(torch, 'spell', rows=3, step=6), episode(torch, 'spell', rows=3, step=7)
    mixed = dataclasses.replace(ep, **{f: torch.cat((getattr(other, f)[:1], getattr(ep, f)[1:]))
                                       for f in ('x', 'pages', 'mask', 'y')})
    a, b = evaluate.run(tower, ep), evaluate.run(tower, mixed)
    T = ep.x.shape[1]
    suite.check(torch.equal(a.answer[T:], b.answer[T:]) and torch.equal(a.ops_log[T:], b.ops_log[T:]),
                'changing one session never changes another session\'s operations or answers')


def packed_serving(suite, torch):
    """The packed path returns the reference session's bytes."""
    from elpis_unified.dispatch.r20.serving import PackedSession, PackedTables, Session
    tower = make_tower(torch)
    tower.requires_grad_(False)
    tower.authority.capture()
    tables = PackedTables(tower)
    differ, packed, total = 0, 0, 0
    for family in ('local', 'lookup', 'again'):
        ep = episode(torch, family, rows=2, step=3)
        for r in range(len(ep.x)):
            signal = None if ep.signal is None else ep.signal[r:r + 1]
            reference = Session(tower, ep.pages[r], signal=signal)
            answers = [reference.step(int(ep.x[r, t]))[0] for t in range(ep.x.shape[1])]
            reference.close()
            fast = PackedSession(tower, ep.pages[r], tables=tables, signal=signal)
            got = [fast.step(int(ep.x[r, t]))[0] for t in range(ep.x.shape[1])]
            fast.close()
            differ += sum(a != b for a, b in zip(answers, got))
            packed += fast.stats['packed']
            total += len(got)
    suite.check(differ == 0 and packed > 0, 'packed serving returns the reference session\'s bytes exactly',
                differing=differ, packed=packed, bytes=total)


def isolation_cases(suite, torch):
    from elpis_unified.dispatch.r20 import isolation
    tower = make_tower(torch)
    report = isolation.run(tower, 7, warm_steps=18)
    for name, result in report['cases'].items():
        suite.check(result['pass'], f'{name}: gradients only on {result["expected_owners"]}; ineligible values, moments '
                    'and step counts unchanged under AdamW with weight decay', owners=result['owners_with_gradient'])
    suite.check(report['checkpoint_resume']['pass'], 'a saved state continues bit for bit')
    suite.check(not report['frozen_parameters_changed'], 'no frozen parameter changes under training')


def small_overfit(suite, torch):
    """The new mechanisms fit a small example collection: transformation through APRA, and the objective."""
    from elpis_unified.dispatch.r20 import evaluate, train
    for family in ('sum', 'spell'):
        tower = make_tower(torch)
        trainer = train.R20Trainer(tower, 7, variation=False)
        fixed = [train.episode_of(family, 7, 8, 3, 40_000 + k, trainer.gen) for k in range(2)]
        for i in range(200):
            trainer.train_step(fixed[i % 2], max(0.0, 1.0 - i / 120))
        tower.requires_grad_(False)
        right = total = 0
        for ep in fixed:
            env = evaluate.run(tower, ep)
            mask, status = ep.mask.reshape(-1), ep.status.reshape(-1).long()
            ok = torch.where(status == 0, (env.answer == ep.y.reshape(-1).long()) & (env.outcome == 0),
                             env.outcome == 1)
            right, total = right + int(ok[mask].sum()), total + int(mask.sum())
        suite.metric(f'overfit_{family}', {'correct': right, 'total': total})
        suite.check(right >= 0.95 * total, f'autonomous {family} answers after supervised training', correct=right,
                    total=total)


def main() -> int:
    add_repo_paths()
    import torch
    torch.set_num_threads(1)
    suite = Suite('q20_relational', 'R20', seed=7)
    group = lambda *parts: (lambda s: [part(s, torch) for part in parts])                    # noqa: E731
    suite.run_groups([('mechanics', group(ownership, recipe, supplied, legacy_raising, no_labels, authority, serial_parity,
                                          lifecycle, sessions_independent, packed_serving)),
                      ('learning', group(isolation_cases, small_overfit))])
    return suite.finish()


if __name__ == '__main__':
    run_main(main)
