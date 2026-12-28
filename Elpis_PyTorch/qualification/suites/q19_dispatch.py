"""R19 mechanics: opt-in ownership, the controller as the only chooser of operations, exact operands with supplied
operations, autonomous execution with every legacy decision made to raise and no label reachable, serial and batched
equivalence, mechanical legality; learning: optimizer isolation, the reference toy task on this controller and
executor, and a small overfit over the frozen components. Measured quality is tools/r19_*; nothing needs a
trained checkpoint or an external file."""
from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from harness import Suite, add_repo_paths, run_main  # noqa: E402

FAMILIES = ('tchain', 'chase', 'register_lookup', 'delayed', 'register', 'assoc', 'overwrite', 'held', 'multibyte',
            'again', 'movedq', 'unresolved')


def make_tower(torch, seed=7, native=False, **config):
    from elpis_unified import TowerConfig, UnifiedTower
    from elpis_unified.dispatch import banks
    from elpis_unified.dispatch.config import R19Config
    from elpis_unified.relational import RelationalConfig
    tower = UnifiedTower(TowerConfig(seed=seed, relational=RelationalConfig(dense_hidden=64)))
    if native:
        from elpis_unified.native.interfaces import NativeConfig, attach
        attach(tower, NativeConfig())
    banks.attach(tower, R19Config(**config))
    tower.set_mode(False)
    return tower


def episode(family, rows=4, step=0, seed=7):
    from elpis_unified.dispatch import train
    return train.episode_of(family, seed, rows, 3, step)


def ownership(suite, torch):
    from elpis_unified import TowerConfig, UnifiedTower
    from elpis_unified.dispatch import banks
    from elpis_unified.relational import RelationalConfig
    plain = UnifiedTower(TowerConfig(seed=7, relational=RelationalConfig(dense_hidden=64)))
    before = dict(plain.state_dict())
    tower = make_tower(torch)
    state = dict(tower.state_dict())
    suite.check(all(torch.equal(state[k], v) for k, v in before.items())
                and all(k.startswith('relational.r19.') for k in set(state) - set(before)),
                'attaching R19 changes no predecessor tensor; every addition is under relational.r19')
    counts = banks.ownership(tower.relational.r19)
    suite.check(set(counts) == set(banks.OWNERS) and all(counts.values()),
                'every R19 parameter has exactly one owner among si, observe, orient, decide, act; none shared',
                by_owner=counts)
    other = make_tower(torch)
    suite.check(all(torch.equal(a, b) for a, b in zip(tower.relational.r19.state_dict().values(),
                                                        other.relational.r19.state_dict().values())),
                'bank initialization is deterministic from the tower seed')


def blocks(suite, torch):
    from elpis_unified.dispatch.blocks import BlockAttnRes, Stack
    from elpis_unified.dispatch.config import R19Config
    torch.manual_seed(0)
    stack = Stack(R19Config(blocks=3))
    first, later = stack.layers[0].attn, stack.layers[1].attn
    suite.check(not first.use_value_residual and later.use_value_residual and later.v_lambda.item() == -2.0
                and first.k_proj.weight.shape[0] == 32 and first.q_proj.weight.shape[0] == 64
                and first.g_proj.weight.shape == (4, 64),
                'grouped key/value heads, per-head gates and the value residual from the first block (upstream layout)')
    single = BlockAttnRes(64)
    x = torch.randn(2, 5, 64)
    y = single([x], None)
    suite.check(torch.equal(x, y) and single.query.grad is None,
                'a single-source Block Attention Residual returns the source and uses no parameter')
    res = Stack(R19Config(blocks=2, depth='attn_res'))
    out = res(x, torch.ones(2, 5, dtype=torch.bool))
    suite.check(out.shape == x.shape and res.final_attn_res is not None, 'the upstream depth composition is selectable')


def supplied(suite, torch):
    """With the labelled operations and operands the frozen components answer exactly: the mechanics, not learning."""
    from elpis_unified.dispatch import evaluate
    from elpis_unified.dispatch.program import Teacher
    tower = make_tower(torch)
    for family in FAMILIES:
        ep = episode(family, rows=6, step=3)
        env = evaluate.run(tower, ep, mode='supplied_both')
        teacher = Teacher(evaluate.Env(tower, ep.x, ep.pages, pages2=ep.pages2, switch=ep.switch,
                                       signal=ep.signal), ep)
        mask, status = ep.mask.reshape(-1), ep.status.reshape(-1).long()
        content, cmask = env.candidates(torch.arange(env.n))
        visible = ((content[:, :, 0] == ep.y.reshape(-1).long()[:, None]) & cmask).any(-1)
        copy = mask & (status == 0) & ~teacher.compute & visible
        right = (env.answer == ep.y.reshape(-1).long()) & (env.outcome == 0)
        missing = mask & (status != 0)
        suite.check(bool((right | ~copy).all()) and bool(((env.outcome == 1) | ~missing).all())
                    and int((copy | missing).sum()) > 0,
                    f'{family}: supplied operations copy every visible answer and report every missing one',
                    copied=int(copy.sum()), missing=int(missing.sum()))


def legacy_raising(suite, torch):
    """Every R13/R16-R18 decision raises; R19 still runs on its own. Then, with the R13 direct byte removed, the R13
    path raises too: it is only ever a Decode source."""
    from elpis_unified.dispatch import evaluate
    from elpis_unified.native import engine, r17
    from elpis_unified.relational import memory_training
    from elpis_unified.si import core as si_core
    tower = make_tower(torch, native=True)
    nat = tower.relational.native
    eps = [episode(f, step=5) for f in ('tchain', 'register_lookup', 'equal', 'again')]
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
                f'autonomous R19 runs identically with {len(targets)} legacy decision functions raising')
    suite.check(not raised and all(torch.equal(a, b) for a, b in zip(without, alone)),
                'with the R13 direct byte removed, R19 runs with the R13 direct path raising as well')


def no_labels(suite, torch):
    """Autonomous execution cannot see labels: scrambling every label field changes nothing."""
    from elpis_unified.dispatch import evaluate, program
    tower = make_tower(torch)
    ep = episode('register_lookup', step=2)
    reference = evaluate.run(tower, ep)
    g = torch.Generator().manual_seed(3)
    shuffle = lambda t: t.reshape(-1)[torch.randperm(t.numel(), generator=g)].reshape(t.shape)   # noqa: E731
    scrambled = dataclasses.replace(ep, y=shuffle(ep.y), goal_op=shuffle(ep.goal_op), goal_key=shuffle(ep.goal_key),
                                    ops={k: shuffle(v) for k, v in ep.ops.items()}, engage=shuffle(ep.engage),
                                    compute=shuffle(ep.compute), status=shuffle(ep.status), mask=shuffle(ep.mask))
    saved = program.Teacher.__init__

    def refuse(*a, **kw):
        raise RuntimeError('a teacher was constructed in autonomous execution')
    try:
        program.Teacher.__init__ = refuse
        got = evaluate.run(tower, scrambled)
    finally:
        program.Teacher.__init__ = saved
    suite.check(torch.equal(reference.ops_log, got.ops_log) and torch.equal(reference.answer, got.answer),
                'autonomous execution constructs no teacher and ignores every label')


def authority(suite, torch):
    from elpis_unified.dispatch import evaluate
    from elpis_unified.dispatch.banks import OPS, RECALL, WRITE, ERASE
    tower = make_tower(torch)
    controller = tower.relational.r19.controller
    decisions = []
    original = controller.forward

    def counted(state, *a, **kw):
        decisions.append(len(state))
        return original(state, *a, **kw)
    ep = episode('register_lookup', rows=6, step=9)
    controller.forward = counted
    try:
        env = evaluate.run(tower, ep, trace=[])
    finally:
        del controller.forward
    events = int(env.events.sum())
    suite.check(sum(decisions) == events and events >= env.n,
                'every executed operation is one controller decision (first and subsequent)', events=events)
    log = env.ops_log
    commit = torch.isin(log, torch.tensor([OPS.index('act'), OPS.index('miss')])).sum(1)
    suite.check(bool((commit <= 1).all()) and bool(((commit == 1) == (env.outcome != 2)).all()),
                'exactly one commitment per transaction unless its event limit is reached')
    reads_then_writes = 0
    for row in log.tolist():
        ops = [o for o in row if o >= 0]
        if RECALL in ops:
            reads_then_writes += any(o in (WRITE, ERASE) for o in ops[ops.index(RECALL):])
    suite.check(reads_then_writes == 0, 'a memory write never follows a recall within one position')


class Random:
    """A forced random legal operation per (row, position, event): every path, identical in both executions."""

    def __init__(self, torch, row=None, t=None):
        self.torch, self.row, self.t = torch, row, t

    def next_op(self, rows, env):
        from elpis_unified.dispatch.banks import OPS
        torch, out = self.torch, []
        legal = env.legal(rows)
        for k, i in enumerate(rows.tolist()):
            row, t = (self.row, self.t) if env.n == 1 else divmod(i, env.T)
            g = torch.Generator().manual_seed(100003 * row + 101 * t + int(env.events[i]))
            options = legal[k].nonzero()[:, 0]
            weight = torch.tensor([0.25 if OPS[o] in ('act', 'miss') else 1.0 for o in options.tolist()])
            out.append(int(options[torch.multinomial(weight, 1, generator=g)]))
        return torch.tensor(out)

    def category(self, rows, gold):
        return gold

    def arguments(self, *a):
        return None

    def advance(self, *a):
        pass


def serial_parity(suite, torch):
    from elpis_unified.dispatch import executor, train
    from elpis_unified.dispatch.native_env import Env
    from elpis_unified.dispatch.session import Session
    tower = make_tower(torch)
    controller = tower.relational.r19.controller
    for family in ('register_lookup', 'again', 'erase'):
        ep = episode(family, rows=2, step=4)
        with torch.no_grad():
            env = train.env_of(tower, ep)
            executor.run(controller, env, teacher=Random(torch), force_ops=1.0)
        differ = 0
        for r in range(len(ep.x)):
            switch = -1 if ep.switch is None else int(ep.switch[r])
            session = Session(tower, ep.pages[r], pages2=None if ep.pages2 is None else ep.pages2[r], switch=switch,
                              signal=None if ep.signal is None else ep.signal[r:r + 1])
            for t in range(ep.x.shape[1]):
                byte = int(ep.x[r, t])
                x = torch.tensor([[byte]])
                tables = session.tables if session.tables2 is None or t < session.switch else session.tables2
                with torch.no_grad():
                    h = tower.orient(x, session.state)
                    one = Env(tower, x, tables.pages, tables=tables, h=h,
                              window=torch.tensor([[*session.history, byte]]), memory=session.bank,
                              commit=session.commit, direct=env.direct[r * ep.x.shape[1] + t:][:1])
                    executor.run(controller, one, teacher=Random(torch, r, t), force_ops=1.0)
                session.commit, session.history = one.commit_after, [*session.history[1:], byte]
                i = r * ep.x.shape[1] + t
                differ += not (torch.equal(one.ops_log[0], env.ops_log[i]) and int(one.answer[0]) == int(env.answer[i])
                               and torch.equal(one.keys_log[0], env.keys_log[i])
                               and int(one.recall[0]) == int(env.recall[i]))
        suite.check(differ == 0 and int(env.recalls.sum()) > 0 and int(env.write.sum()) > 0
                    and int(env.commit_read.sum()) > 0,
                    f'{family}: batched suspend/resume equals byte-serial sessions (writes, recalls, commitments)',
                    transactions=env.n)


def sessions_independent(suite, torch):
    from elpis_unified.dispatch import evaluate
    tower = make_tower(torch)
    ep, other = episode('again', rows=3, step=6), episode('again', rows=3, step=7)
    mixed = dataclasses.replace(ep, **{f: torch.cat((getattr(other, f)[:1], getattr(ep, f)[1:]))
                                       for f in ('x', 'pages', 'mask', 'y')})
    a, b = evaluate.run(tower, ep), evaluate.run(tower, mixed)
    T = ep.x.shape[1]
    suite.check(torch.equal(a.answer[T:], b.answer[T:]) and torch.equal(a.ops_log[T:], b.ops_log[T:]),
                'changing one session never changes another session\'s operations or answers')


def isolation_cases(suite, torch):
    from elpis_unified.dispatch import isolation
    tower = make_tower(torch)
    report = isolation.run(tower, 7, warm_steps=12)
    for name, result in report['cases'].items():
        suite.check(result['pass'], f'{name}: gradients only on {result["expected_owners"]}; ineligible values, moments '
                    'and step counts unchanged under AdamW with weight decay', owners=result['owners_with_gradient'])
    suite.check(report['checkpoint_resume']['pass'], 'a saved state continues bit for bit')
    suite.check(not report['frozen_parameters_changed'], 'no frozen parameter changes under training')


def reference_task(suite, torch):
    """The reference toy (Stage A): the same task, operators and teacher on this controller and executor."""
    from elpis_unified.dispatch import synthetic
    from elpis_unified.dispatch.config import R19Config
    tower = synthetic.train(R19Config(), seed=7, steps=400)
    result = synthetic.evaluate(tower)
    suite.metric('reference_task', result)
    # over 15 seeds: exact through depth 8 on all, at depth 16 on 14 (the other 446/512); 16 is beyond training
    suite.check(all(result[k]['exact'] == result[k]['n'] for k in ('mixed', 'depth_1', 'depth_4', 'depth_8'))
                and result['depth_16']['exact'] >= 0.85 * result['depth_16']['n'],
                'exact on held-out addresses at mixed depth and depths 1, 4 and 8; at depth 16 at least 85%',
                result={k: v['exact'] for k, v in result.items()})
    # the operator (XOR or ADD) is visible only at the first event, so without state it is a coin flip
    suite.check(all(result[k]['reset'] <= 0.6 * result[k]['n'] for k in ('depth_4', 'depth_8', 'depth_16')),
                'resetting the controller state reduces multi-step chains to chance on the retained operator',
                reset={k: v['reset'] for k, v in result.items()})


def small_overfit(suite, torch):
    """The controller and banks learn a chain program over the frozen HARP, ERSA, APRA and Decode components."""
    from elpis_unified.dispatch import evaluate, train
    tower = make_tower(torch)
    trainer = train.Trainer(tower, 7, relabel_rate=0.0)
    fixed = [train.episode_of('tchain', 7, 8, 2, k) for k in range(4)]
    for i in range(150):
        trainer.train_step(fixed[i % 4], max(0.0, 1.0 - 1.5 * i / 150))
    right = total = 0
    for ep in fixed:
        env = evaluate.run(tower, ep)
        mask, status = ep.mask.reshape(-1), ep.status.reshape(-1).long()
        ok = torch.where(status == 0, (env.answer == ep.y.reshape(-1).long()) & (env.outcome == 0), env.outcome == 1)
        right, total = right + int(ok[mask].sum()), total + int(mask.sum())
    suite.metric('overfit_chain', {'correct': right, 'total': total})
    suite.check(right >= 0.95 * total, 'autonomous chain answers after supervised training', correct=right, total=total)


def main() -> int:
    add_repo_paths()
    import torch
    torch.set_num_threads(1)
    suite = Suite('q19_dispatch', 'R19', seed=7)
    group = lambda *parts: (lambda s: [part(s, torch) for part in parts])                    # noqa: E731
    suite.run_groups([('mechanics', group(ownership, blocks, supplied, legacy_raising, no_labels, authority,
                                          serial_parity, sessions_independent)),
                      ('learning', group(isolation_cases, reference_task, small_overfit))])
    return suite.finish()


if __name__ == '__main__':
    run_main(main)
