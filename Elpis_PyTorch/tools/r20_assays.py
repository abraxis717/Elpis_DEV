"""R20 assays (PROTOCOL.md), for R19 and R20 checkpoints on the same generated episodes.

    python -B tools/r20_assays.py --arm r19|r20|TAG --seed 7 --cache DIR --r13 R13 --split test --out FILE
    python -B tools/r20_assays.py --arm r19|r20|TAG --seed 7 --cache DIR --r13 R13 --suite full --out FILE.json

Splits are separate generator seeds; ``sealed`` also renames identities into the sealed FRESH pool. Metrics come from
the executed transactions: ``correct`` (answer or unresolved as the program says), ``joint`` (R16 scorer),
``exact`` (correct with exactly the program's query keys in order, committed by ACT) and key accuracies.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))

import r19_experiments as r19                                                 # noqa: E402
import r19_runtime as rt19                                                    # noqa: E402
import r17_experiments as r17                                                 # noqa: E402
from elpis_unified.dispatch import evaluate as evaluate19, executor, train as train19   # noqa: E402
from elpis_unified.dispatch.native_env import EXHAUSTED, RESOLVED, UNRESOLVED  # noqa: E402
from elpis_unified.dispatch.r20 import evaluate as evaluate20, tasks as tasks20, train as train20   # noqa: E402
from elpis_unified.native import evaluate as native_evaluate, tasks           # noqa: E402

ASSAY_BASE = {'dev': 61_000, 'test': 62_000, 'sealed': 63_000}


def seed_of(seed: int, split: str, index: int) -> int:
    return tasks.episode_seed(seed, {'dev': 'dev', 'test': 'test', 'sealed': 'sealed'}[split],
                              ASSAY_BASE[split] + index)


class Model:
    """One interface over an R19 or R20 checkpoint."""

    def __init__(self, arm: str, seed: int, cache: Path, r13: Path, ablate: frozenset = frozenset(),
                 state_ablation: str | None = None):
        self.arm, self.ablate, self.state_ablation = arm, ablate, state_ablation
        if arm == 'r19':
            self.tower = r19.load(cache, 'base', seed, r13)
            self.module, self.train = evaluate19, train19
        else:
            import r20_experiments as r20x
            config = arm if arm in r20x.ARMS else 'r20'
            self.tower = r20x.load(cache, config, seed, r13, arm)
            self.module, self.train = evaluate20, train20

    def run(self, ep, **options):
        options.setdefault('ablate', self.ablate)
        options.setdefault('state_ablation', self.state_ablation)
        return self.module.run(self.tower, ep, **options)

    def records(self, ep, env, graph0: int) -> dict:
        base = torch.zeros(*ep.x.shape, 256)
        return native_evaluate.records(self.tower, ep, out=self.module.report(env, ep), base=base, graph0=graph0)


def measure(env, ep) -> dict:
    """Per scored transaction of ``ep``: correct, exact path, key accuracies, reads."""
    mask = ep.mask.reshape(-1)
    status, y = ep.status.reshape(-1).long(), ep.y.reshape(-1).long()
    right = torch.where(status == 0, (env.outcome == RESOLVED) & (env.answer == y), env.outcome == UNRESOLVED)
    goals = ep.goal_op.reshape(-1, ep.goal_op.shape[-1])
    gold = ep.goal_key.reshape(-1, goals.shape[-1], 16)
    out = {'scored': 0, 'correct': 0, 'exact': 0, 'first': 0, 'first_total': 0, 'second': 0, 'second_total': 0,
           'reads': 0, 'unresolved_said': 0, 'exhausted': 0, 'answers': [], 'outcomes': []}
    for i in mask.nonzero()[:, 0].tolist():
        keys = [gold[i, j].tolist() for j, g in enumerate(goals[i].tolist()) if g == tasks.QUERY]
        done = [env.keys_log[i, k].tolist() for k in range(int(env.reads[i]))]
        out['scored'] += 1
        out['correct'] += int(right[i])
        out['exact'] += int(right[i] and done == keys[:16] and (int(status[i]) != 0 or int(env.outcome[i]) == RESOLVED))
        if keys:
            out['first_total'] += 1
            ok = bool(done) and done[0] == keys[0]
            out['first'] += int(ok)
            if ok and len(keys) > 1:
                out['second_total'] += 1
                out['second'] += int(len(done) > 1 and done[1] == keys[1])
        out['reads'] += int(env.reads[i])
        out['unresolved_said'] += int(env.outcome[i] == UNRESOLVED)
        out['exhausted'] += int(env.outcome[i] == EXHAUSTED)
        out['answers'].append(int(env.answer[i]) if int(env.outcome[i]) == RESOLVED else -1)
        out['outcomes'].append(int(env.outcome[i]))
    return out


def add(total: dict, part: dict) -> dict:
    for k, v in part.items():
        total[k] = total.get(k, [] if isinstance(v, list) else 0) + v
    return total


def evaluate(model: Model, episodes: list) -> dict:
    total, records, env_seconds = {}, [], 0.0
    for k, ep in enumerate(episodes):
        started = time.time()
        env = model.run(ep)
        env_seconds += time.time() - started
        add(total, measure(env, ep))
        records.append(model.records(ep, env, 100_000 * k))
    summary = native_evaluate.summarize(native_evaluate.merge(records), ci=False)
    n = max(1, total['scored'])
    out = {'scored': total['scored'], 'correct': round(total['correct'] / n, 4), 'joint': round(summary['joint'], 4),
           'exact': round(total['exact'] / n, 4), 'mean_reads': round(total['reads'] / n, 3),
           'unresolved_rate': round(total['unresolved_said'] / n, 4), 'exhausted': total['exhausted']}
    if total['first_total']:
        out['first_key'] = round(total['first'] / total['first_total'], 4)
    if total['second_total']:
        out['second_key_given_first'] = round(total['second'] / total['second_total'], 4)
    out['counts'] = {k: total[k] for k in ('first', 'first_total', 'second', 'second_total')}
    return out


# ------------------------------------------------------------------ episodes
def family(name: str, seed: int, split: str, index: int, rows: int, **options):
    ep = tasks20.make(name, seed_of(seed, split, index), rows, **options)
    if split == 'sealed':                        # both sealed identity ranges: FRESH alone has one byte too few
        ep = tasks20.rename(ep, torch.Generator().manual_seed(seed_of(seed, split, index)),
                            pool=tuple(r17.FRESH) + tuple(tasks.UNSEEN))
    return ep


NEW_FAMILIES = ('diff', 'order', 'pickby', 'cond', 'comp2', 'comp3', 'recx', 'altrel', 'fallback')


def relation_question(q: str, seed: int, split: str, index: int, rows: int):
    return family('relation', seed, split, index, rows, questions_=(q,), questions=1, symbols=False)


def refilled(ep, seed: int, alphabet) -> object:
    return tasks20.refill(ep, alphabet, torch.Generator().manual_seed(seed))


def invariance(model: Model, seed: int, split: str, rows: int) -> dict:
    """Filler-only and identity-renaming pairs: the same answer (renamed, under renaming) and outcome."""
    out = {}
    for k, name in enumerate(('tchain', 'equal', 'works', 'lives', 'sum')):
        if name in ('works', 'lives'):
            ep = relation_question(name, seed, split, 700 + k, rows)
        else:
            ep = family(name, seed, split, 700 + k, rows, questions=1)
        base = measure(model.run(ep), ep)
        generator = torch.Generator().manual_seed(seed_of(seed, split, 800 + k))
        other = tasks20.subset(tasks20.FILLER_POOL, 10, generator)
        filler = refilled(ep, seed_of(seed, split, 810 + k), other)
        moved = measure(model.run(filler), filler)
        table = tasks20.renaming(generator)
        renamed_ep = tasks20._map_bytes(ep, table)
        renamed = measure(model.run(renamed_ep), renamed_ep)
        n = len(base['answers'])
        same = sum(a == b and c == d for a, b, c, d in zip(base['answers'], moved['answers'], base['outcomes'],
                                                             moved['outcomes']))
        equivariant = sum((a == -1 and b == -1 or a >= 0 and b == int(table[a])) and c == d
                          for a, b, c, d in zip(base['answers'], renamed['answers'], base['outcomes'],
                                                renamed['outcomes']))
        out[name] = {'filler_invariant': round(same / n, 4), 'renaming_equivariant': round(equivariant / n, 4),
                     'scored': n, 'correct': round(base['correct'] / n, 4)}
    return out


def sealed_filler(model: Model, seed: int, split: str, rows: int) -> dict:
    out = {}
    cases = [(q, lambda q=q, k=k: relation_question(q, seed, split, 900 + k, rows))
             for k, q in enumerate(('works', 'lives', 'owner', 'owned'))]
    cases += [('walk_c4', lambda: family('walk', seed, split, 910, rows, counts=(4,), cycle=8, symbols=False,
                                         questions=1)),
              ('tchain_d3', lambda: family('tchain', seed, split, 911, rows, depths=(3,), questions=1)),
              ('equal', lambda: family('equal', seed, split, 912, rows, questions=1))]
    for name, make in cases:
        ep = make()
        sealed = refilled(ep, seed_of(seed, split, 920), tasks20.SEALED_FILLER)
        out[name] = {'sealed_filler': evaluate(model, [sealed])['correct'],
                     'training_format': evaluate(model, [ep])['correct']}
    return out


def counted_long(model: Model, seed: int, split: str, rows: int) -> dict:
    out = {}
    for k, d in enumerate((1, 2, 4, 8, 16)):
        ep = family('counted', seed, split, 500 + k, rows, counts=(d,), cycle=24, questions=1)
        out[f'c{d}'] = evaluate(model, [ep])
    return out


def recovery(model: Model, seed: int, split: str, rows: int) -> dict:
    """Make the first (or second) executed query of each scored question wrong once, then let the model continue."""
    out = {}
    ep = family('tchain', seed, split, 600, rows, depths=(3,), questions=1)
    base_env = model.run(ep)
    base = measure(base_env, ep)
    mask = ep.mask.reshape(-1)
    for which in (1, 2):
        env_class = type(base_env)
        original = env_class._native_key
        wrong: dict = {}

        def native_key(env, rows_, key, targets, which=which, original=original):
            key = original(env, rows_, key, targets)
            hit = mask[rows_] & (env.reads[rows_] == which - 1)
            hit &= torch.tensor([int(r) not in wrong for r in rows_.tolist()], dtype=torch.bool)
            if not hit.any():
                return key
            key = key.clone()
            for j in hit.nonzero()[:, 0].tolist():
                row = int(rows_[j])
                wrong[row] = True
                name = int(key[j, 0])
                other = tasks.NAMES[(tasks.NAMES.index(name) + 7) % len(tasks.NAMES)] if name in tasks.NAMES else 1
                key[j, :8] = other
            return key
        env_class._native_key = native_key
        try:
            env = model.run(ep)
        finally:
            env_class._native_key = original
        got = measure(env, ep)
        hurt = sum(1 for r in wrong)
        n = base['scored']
        out[f'wrong_query_{which}'] = {'injected': hurt, 'correct': round(got['correct'] / n, 4),
                                       'intact': round(base['correct'] / n, 4),
                                       'mean_extra_reads': round((got['reads'] - base['reads']) / n, 3),
                                       'unresolved_rate': round(got['unresolved_said'] / n, 4)}
    lookup = tasks20.make('register_lookup', seed_of(seed, split, 601), rows)
    base = measure(model.run(lookup), lookup)
    env_class = type(model.run(lookup))
    original = env_class._recall_result
    seen: dict = {}

    def recall_result(env, rows_, byte, present, original=original):
        byte, present = original(env, rows_, byte, present)
        byte = byte.clone()
        for j, r in enumerate(rows_.tolist()):
            if r not in seen and int(byte[j]) > 0:
                seen[r] = True
                byte[j] = 1 + (int(byte[j]) % 200)
        return byte, present
    env_class._recall_result = recall_result
    try:
        env = model.run(lookup)
    finally:
        env_class._recall_result = original
    got = measure(env, lookup)
    out['wrong_recall'] = {'injected': len(seen), 'correct': round(got['correct'] / got['scored'], 4),
                           'intact': round(base['correct'] / base['scored'], 4)}
    return out


def multibyte(model: Model, seed: int, split: str, rows: int) -> dict:
    ep = family('spell', seed, split, 650, rows)
    env = model.run(ep)
    mask = ep.mask.reshape(-1)
    status, y = ep.status.reshape(-1).long(), ep.y.reshape(-1).long()
    right = torch.where(status == 0, (env.outcome == RESOLVED) & (env.answer == y), env.outcome == UNRESOLVED)
    kinds: dict = {}
    T = ep.x.shape[1]
    for r in range(ep.rows()):
        step, interrupted = 0, False
        for t in range(T):
            if not bool(ep.mask[r, t]):
                continue
            i = r * T + t
            if int(ep.x[r, t]) == tasks20.MORE:
                name = 'orphan' if int(status[i]) else f'continue_{step}' + ('_after_interrupt' if interrupted else '')
                step += 1
            elif t and int(ep.x[r, t - 1]) == tasks20.SPELL:
                name, step, interrupted = 'first', 1, False
            else:
                name, interrupted = 'interrupt', True
            got, total = kinds.get(name, (0, 0))
            kinds[name] = (got + int(right[i]), total + 1)
    return {'overall': round(float(right[mask].float().mean()), 4),
            'by_kind': {k: {'correct': round(a / b, 4), 'n': b} for k, (a, b) in sorted(kinds.items())}}


def suite_eval(model: Model, seed: int, suite: str, out: Path, entries: tuple = ()) -> dict:
    """R16-R18 entries in the R19 record format (JSON summaries and ``.npz`` records) plus key accuracies."""
    import numpy as np
    made, split = r19.suite_of(suite)
    if entries:
        made = {k: made[k] for k in entries}
    report, raw, keys = {}, {}, {}
    for name, make in made.items():
        parts, total = [], {}
        for k, ep in enumerate(make(seed, split)):                     # R16's episode numbering, so records pair
            env = model.run(ep)
            parts.append(model.records(ep, env, 100_000 * k))
            add(total, measure(env, ep))
        raw[name] = native_evaluate.merge(parts)
        report[name] = native_evaluate.summarize(raw[name], ci=True)
        keys[name] = {m: total[m] for m in ('scored', 'correct', 'exact', 'first', 'first_total', 'second',
                                            'second_total', 'answers', 'outcomes')}
    out.parent.mkdir(parents=True, exist_ok=True)
    flat = {f'{e}/{k}': v for e, rec in raw.items() for k, v in rec.items()}
    np.savez_compressed(out.with_suffix('.npz'), **flat)
    return {'split': split, 'entries': report, 'keys': keys}


TRACE_ENTRIES = ('r14_register_chain', 'lives', 'tchain_d16', 'tchain_fresh', 'equal', 'sum', 'accum_d3', 'movedq',
                 'again', 'tchain_missing', 'counted_c8')


def trace_of(model: Model, ep, row: int, question: int) -> dict:
    """Every transaction of one row up to ``question``: operations, keys, result, answer and target."""
    from elpis_unified.dispatch.r20.banks import CANDIDATES20, OPS20
    from elpis_unified.dispatch.banks import CANDIDATES, OPS
    ops, candidates = (OPS20, CANDIDATES20) if model.arm != 'r19' else (OPS, CANDIDATES)
    one = rt19.experiments_first(ep, row)
    env = model.run(one)
    steps = []
    for t in range(question + 1):
        done = [ops[o] for o in env.ops_log[t].tolist() if o >= 0]
        item = {'position': t, 'byte': int(one.x[0, t]), 'operations': done, 'answer': int(env.answer[t])}
        k = int(env.source[t])
        if 'act' in done and k >= 0:
            item['answer_source'] = candidates[k] if k < len(candidates) else 'computed'
        if int(env.reads[t]):
            item['keys'] = [env.keys_log[t, j].tolist() for j in range(int(env.reads[t]))]
        if 'combine' in done:
            item['result'] = int(env.result[t])
        if 'recall' in done and getattr(env, 'obj_has', None) is not None and bool(env.obj_has[t]):
            item['objective'] = {'key': env.obj_key[t].tolist(), 'progress': int(env.obj_prog[t])}
        steps.append(item)
    return {'target': int(one.y[0, question]), 'status': int(one.status[0, question]), 'transactions': steps}


def traces(model: Model, seed: int, entries=TRACE_ENTRIES) -> dict:
    """For each entry one solved and one failed question (when there is one) on the test split."""
    suite, split = r19.suite_of('full')
    out: dict = {}
    for name in entries:
        ep = suite[name](seed, split)[0]
        env = model.run(ep)
        mask = ep.mask.reshape(-1)
        status, y = ep.status.reshape(-1).long(), ep.y.reshape(-1).long()
        right = torch.where(status == 0, (env.outcome == RESOLVED) & (env.answer == y), env.outcome == UNRESOLVED)
        T = ep.x.shape[1]
        chosen = {}
        for label, want in (('success', right), ('failure', ~right)):
            at = (mask & want).nonzero()[:, 0]
            if len(at):
                i = int(at[0])
                chosen[label] = trace_of(model, ep, i // T, i % T)
        out[name] = chosen
    return out


INTERVENTION_ENTRIES = ('r13_local', 'r13_lookup', 'r14_register_chain', 'register_chase', 'lives', 'works',
                        'tchain_d4', 'tchain_d16', 'tchain_missing', 'tchain_fresh', 'equal', 'sum', 'three',
                        'accum_d3', 'movedq', 'again', 'counted_c4')
INTERVENTION_ASSAYS = ('order', 'diff', 'recx', 'altrel', 'comp2', 'spell')


def interventions(model: Model, seed: int, rows: int) -> dict:
    """§19: every intervention on the same episodes (R19: its autonomous run only)."""
    import r16_experiments as r16
    from elpis_unified.dispatch.r20 import diagnostics as diagnostics20
    suite, split = r19.suite_of('full')
    episodes = {n: r16._first(suite[n](seed, split)[0], rows) for n in INTERVENTION_ENTRIES}
    episodes.update({n: family(n, seed, 'test', 100 + NEW_FAMILIES.index(n), rows, questions=1) if n in NEW_FAMILIES
                     else family(n, seed, 'test', 650, rows) for n in INTERVENTION_ASSAYS})
    names = ('complete',) if model.arm == 'r19' else tuple(diagnostics20.INTERVENTIONS)
    out: dict = {}
    for name in names:
        started = time.time()
        table = {}
        for entry, ep in episodes.items():
            env = model.run(ep) if name == 'complete' else diagnostics20.run(model.tower, ep, name)
            got = measure(env, ep)
            joint = native_evaluate.summarize(model.records(ep, env, 0), ci=False)['joint']
            table[entry] = {'correct': round(got['correct'] / max(1, got['scored']), 4), 'joint': round(joint, 4),
                            'exact': round(got['exact'] / max(1, got['scored']), 4)}
        out[name] = table
        print(name, round(time.time() - started, 1), flush=True)
    return out


def localize20(model: Model, seed: int, rows: int = 64) -> dict:
    """R19's first-divergence localization on the screen suite, against R20's labelled program."""
    import collections
    import r16_experiments as r16
    from elpis_unified.dispatch import localize as localize19
    from elpis_unified.dispatch.r20.banks import OPS20
    from elpis_unified.dispatch.r20.program import R20Teacher

    class Recorder(R20Teacher):
        def __init__(self, env, ep, annotation):
            super().__init__(env, ep, annotation)
            self.diverged = [None] * env.n
            self.observes = torch.zeros(env.n, dtype=torch.long)
            self.gold_now: dict = {}

        def next_op(self, rows_, env):
            gold = super().next_op(rows_, env)
            self.gold_now = dict(zip(rows_.tolist(), gold.tolist()))
            return gold

        def advance(self, rows_, choice, env):
            for row, c in zip(rows_.tolist(), choice.tolist()):
                g = self.gold_now[row]
                if OPS20[c] == 'observe':
                    self.observes[row] += 1
                if self.diverged[row] is None and g >= 0 and (c != g or not bool(env.arg_right[row])):
                    self.diverged[row] = {'event': int(env.events[row]), 'gold': OPS20[g], 'chosen': OPS20[c],
                                          'observe_index': int(self.observes[row])}
            super().advance(rows_, choice, env)

    def classify(detail, outcome, source) -> str:
        if detail is not None and 'combine' in (detail['gold'], detail['chosen']):
            if detail['gold'] == detail['chosen']:
                return 'WRONG_TRANSFORMATION'
            return 'MISSING_TRANSFORMATION' if detail['gold'] == 'combine' else 'UNNECESSARY_TRANSFORMATION'
        return localize19.classify(detail, outcome, source)
    suite, split = r19.suite_of('screen')
    totals, out = collections.Counter(), {'entries': {}}
    for name, make in suite.items():
        entry = collections.Counter()
        for ep in make(seed, split):
            ep = r16._first(ep, rows)
            env = model.train.env_of(model.tower, ep)
            teacher = Recorder(env, ep, tasks20.annotate(ep))
            executor.run(model.tower.relational.r20.controller, env, teacher=teacher, force_ops=0.0, force_args=0.0)
            mask = ep.mask.reshape(-1)
            status, y = ep.status.reshape(-1).long(), ep.y.reshape(-1).long()
            right = torch.where(status == 0, (env.outcome == RESOLVED) & (env.answer == y), env.outcome == UNRESOLVED)
            T = ep.x.shape[1]
            for i in (mask & ~right).nonzero()[:, 0].tolist():
                category = classify(teacher.diverged[i], int(env.outcome[i]), -1)
                if teacher.diverged[i] is None and int(env.recalls[i]) > 0:
                    row = i // T
                    earlier = [d for d in teacher.diverged[row * T:i] if d and d['gold'] in ('write', 'erase')]
                    if earlier:
                        category = 'WRONG_REGISTER' if earlier[0]['chosen'] == earlier[0]['gold'] \
                            else 'MISSING_PUBLICATION'
                entry[category] += 1
            entry['_scored'] += int(mask.sum())
        out['entries'][name] = dict(entry)
        totals.update({k: v for k, v in entry.items() if k != '_scored'})
    out['totals'] = dict(totals.most_common())
    out['failed'] = sum(totals.values())
    return out


LEGACY_ENTRIES = ('r13_lookup', 'r14_register_lookup', 'tchain_d8', 'equal', 'sum', 'movedq', 'again', 'works')


def legacy(model: Model, seed: int, rows: int) -> dict:
    """Autonomous execution with every legacy decision function raising (and, with the R13 direct byte removed, the
    R13 path raising too) on a trained checkpoint: the answers must be identical."""
    import r16_experiments as r16
    from elpis_unified.native import engine, r17 as native_r17
    from elpis_unified.native.interfaces import NativeConfig, attach
    from elpis_unified.relational import memory_training
    from elpis_unified.si import core as si_core
    if not hasattr(model.tower.relational, 'native'):
        attach(model.tower, NativeConfig())
        model.tower.requires_grad_(False)
        model.tower.authority.capture()
    nat = model.tower.relational.native
    suite, split = r19.suite_of('full')
    episodes = [r16._first(suite[n](seed, split)[0], rows) for n in LEGACY_ENTRIES]
    reference = [model.run(ep) for ep in episodes]
    without = [model.run(ep, ablate=frozenset({'direct'})) for ep in episodes]

    class Legacy(RuntimeError):
        pass

    def refuse(*a, **kw):
        raise Legacy('legacy decision called')
    targets = [(nat, n) for n in ('request', 'memory_ops', 'next_operation', 'compose', 'point', 'relation', 'revise',
                                  'interpret', 'apra_inputs')] \
        + [(engine, n) for n in ('perceive', 'act', 'run_episode', 'prepare_episode')] \
        + [(native_r17, 'decide'), (native_r17, 'compose'), (native_r17, 'point'), (si_core.SIContext, 'control')]
    saved, raised = [], False
    try:
        for owner, name in targets:
            saved.append((owner, name, owner.__dict__.get(name)))
            setattr(owner, name, refuse)
        again = [model.run(ep) for ep in episodes]
        saved.append((memory_training, '_execute', memory_training.__dict__.get('_execute')))
        memory_training._execute = refuse
        alone = [model.run(ep, ablate=frozenset({'direct'})) for ep in episodes]
    except Legacy:
        raised, again, alone = True, [], []
    finally:
        for owner, name, value in saved:
            if value is None:
                delattr(owner, name)
            else:
                setattr(owner, name, value)

    def same(a, b):
        return all(torch.equal(x.answer, y.answer) and torch.equal(x.ops_log, y.ops_log) for x, y in zip(a, b))
    return {'entries': list(LEGACY_ENTRIES), 'rows': rows, 'legacy_functions': len(targets),
            'bytes': int(sum(ep.x.numel() for ep in episodes)), 'legacy_calls': 1 if raised else 0,
            'identical_with_legacy_raising': not raised and same(reference, again),
            'identical_without_direct_byte_and_r13_path_raising': not raised and same(without, alone)}


def run(model: Model, seed: int, split: str, rows: int, only: tuple = ()) -> dict:
    out: dict = {}
    with torch.no_grad():
        if not only or 'families' in only:
            out['families'] = {n: evaluate(model, [family(n, seed, split, 100 + k, rows, questions=1)])
                               for k, n in enumerate(NEW_FAMILIES)}
        if not only or 'counted' in only:
            out['counted'] = counted_long(model, seed, split, rows)
        if not only or 'multibyte' in only:
            out['multibyte'] = multibyte(model, seed, split, rows)
        if not only or 'sealed_filler' in only:
            out['sealed_filler'] = sealed_filler(model, seed, split, rows)
        if not only or 'invariance' in only:
            out['invariance'] = invariance(model, seed, split, rows)
        if not only or 'recovery' in only:
            out['recovery'] = recovery(model, seed, split, rows)
    return out


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument('--arm', required=True)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--r13', type=Path, required=True)
    p.add_argument('--split', default='dev', choices=('dev', 'test', 'sealed'))
    p.add_argument('--rows', type=int, default=64)
    p.add_argument('--only', default='')
    p.add_argument('--suite', default='', choices=('', 'screen', 'full', 'sealed'))
    p.add_argument('--entries', default='')
    p.add_argument('--traces', action='store_true')
    p.add_argument('--localize', action='store_true')
    p.add_argument('--legacy', action='store_true')
    p.add_argument('--interventions', action='store_true')
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    started = time.time()
    model = Model(a.arm, a.seed, a.cache, a.r13)
    if a.legacy:
        with torch.no_grad():
            out = {'arm': a.arm, 'seed': a.seed, **legacy(model, a.seed, a.rows)}
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(out, indent=1))
        print(out)
        return 0
    if a.localize:
        with torch.no_grad():
            out = {'arm': a.arm, 'seed': a.seed, **localize20(model, a.seed, a.rows)}
        out['seconds'] = round(time.time() - started, 1)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(out, indent=1))
        print(a.arm, a.seed, out['failed'], out['totals'])
        return 0
    if a.interventions:
        with torch.no_grad():
            out = {'arm': a.arm, 'seed': a.seed, 'rows': a.rows,
                   'interventions': interventions(model, a.seed, a.rows)}
        out['seconds'] = round(time.time() - started, 1)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(out, indent=1))
        return 0
    if a.traces:
        with torch.no_grad():
            out = {'arm': a.arm, 'seed': a.seed, 'traces': traces(model, a.seed)}
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(out, indent=1))
        print('traces', len(out['traces']))
        return 0
    if a.suite:
        with torch.no_grad():
            out = {'arm': a.arm, 'seed': a.seed, 'suite': a.suite,
                   **suite_eval(model, a.seed, a.suite, a.out, tuple(x for x in a.entries.split(',') if x))}
        out['seconds'] = round(time.time() - started, 1)
        a.out.write_text(json.dumps(out, sort_keys=True))
        joint = [v['joint'] for v in out['entries'].values()]
        print(a.arm, a.seed, a.suite, 'mean joint', round(sum(joint) / len(joint), 4), out['seconds'], 's')
        return 0
    out = {'arm': a.arm, 'seed': a.seed, 'split': a.split, 'rows': a.rows,
           **run(model, a.seed, a.split, a.rows, tuple(x for x in a.only.split(',') if x))}
    out['seconds'] = round(time.time() - started, 1)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1))
    for key in ('families', 'counted'):
        if key in out:
            print(key, {n: (v['correct'], v['exact']) for n, v in out[key].items()})
    for key in ('multibyte', 'sealed_filler', 'invariance', 'recovery'):
        if key in out:
            print(key, out[key])
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
