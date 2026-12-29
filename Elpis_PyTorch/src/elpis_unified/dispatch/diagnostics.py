"""R20A diagnostic interventions and their coverage ledger.

Autonomous execution constructs neither this environment nor a teacher, so none of these interventions is reachable
from it. Each level replaces one kind of decision or result with the value the labelled program (or a direct lookup
of the resident pages) gives, and counts what it actually replaced on the same episodes as the autonomous run.

Levels: GOLD_OPERATION, GOLD_ARGUMENT_IF_REPRESENTABLE, GOLD_OPERATION_AND_ARGUMENT, GOLD_NATIVE_KEY,
GOLD_NATIVE_RESULT, GOLD_RELATIONAL_PUBLICATION, GOLD_STOPPING, GOLD_ALL; and R19's own four supplied modes,
instrumented unchanged, for reconciliation.

In the levels defined here the program pointer advances when the executed operation is the labelled one (no
retries), and an unrepresentable key is still labelled OBSERVE. The program is one valid strategy, not the only one
(for example a memory write can be deferred), so GOLD_STOPPING supplies continuation and termination only on scored
question transactions and treats an extra refinement as neutral. R19's modes keep the R19 teacher (the pointer waits
for right arguments, and an unrepresentable key is relabelled MISS).
"""
from __future__ import annotations

import collections

import torch

from ..native.engine import segment_content
from . import executor, train
from .banks import ACT, BIND, ERASE, MISS, OBSERVE, RECALL, REFINE, WRITE
from .native_env import COMMIT_SOURCE, RESOLVED, UNRESOLVED, Env
from .program import LENGTH, RETRIEVED, Teacher

# name -> (teacher, force_ops, force_args, force_stop, flags, ablate)
LEVELS = {
    'GOLD_OPERATION': ('r20', 1.0, 0.0, (), (), ()),
    'GOLD_ARGUMENT_IF_REPRESENTABLE': ('r20', 0.0, 1.0, (), (), ('free_output',)),
    'GOLD_OPERATION_AND_ARGUMENT': ('r20', 1.0, 1.0, (), (), ('free_output',)),
    'GOLD_NATIVE_KEY': ('r20', 0.0, 0.0, (), ('key',), ()),
    'GOLD_NATIVE_RESULT': ('r20', 0.0, 0.0, (), ('result',), ()),
    'GOLD_RELATIONAL_PUBLICATION': ('r20', 0.0, 0.0, (), ('publication',), ()),
    'GOLD_STOPPING': ('r20', 0.0, 0.0, (ACT, MISS), ('stopping_only',), ()),
    'GOLD_ALL': ('r20', 1.0, 1.0, (ACT, MISS), ('key', 'result', 'publication'), ('free_output',)),
    'R19_SUPPLIED_OPERATIONS': ('r19', 1.0, 0.0, (), (), ()),
    'R19_SUPPLIED_ARGUMENTS': ('r19', 0.0, 1.0, (), (), ()),
    'R19_SUPPLIED_STOPPING': ('r19', 0.0, 0.0, (ACT, MISS), (), ()),
    'R19_SUPPLIED_BOTH': ('r19', 1.0, 1.0, (), (), ()),
}


def true_record(ep, row: int, t: int, key: list, namespace: bytes) -> torch.Tensor:
    """The resident page of ``key`` (32 bytes) by exact comparison, or zeros."""
    pages = ep.pages_at(row, t)
    want = torch.tensor(list(namespace) + list(key), dtype=torch.long)
    hit = (pages[:, :24].long() == want).all(-1).nonzero()
    return pages[int(hit[0])].long() if len(hit) else torch.zeros(32, dtype=torch.long)


class DiagnosticTeacher(Teacher):
    """The program as a supply of decisions: the pointer follows the executed operation."""

    def __init__(self, env, ep, *, stopping_only: bool = False):
        super().__init__(env, ep)
        B, T = ep.x.shape
        self.stopping_only = stopping_only
        self.scope = (ep.mask & ep.engage).reshape(-1)
        self.choice = torch.full((B * T,), -1)
        self.bind_value = torch.zeros(len(self.op), LENGTH, 8, dtype=torch.long)
        for i in range(B * T):
            row, t = divmod(i, T)
            last = None
            for k in range(LENGTH):
                op = int(self.op[i, k])
                if op == OBSERVE:
                    last = self.key[i, k].tolist()
                elif op == BIND and last is not None:
                    self.bind_value[i, k] = true_record(ep, row, t, last, env.namespace)[24:32]

    def peek(self, rows, choice):
        self.choice[rows] = choice

    def next_op(self, rows, env):
        stops = torch.tensor((ACT, MISS))
        for _ in range(16):
            gold = self._gold(rows)
            legal = env.legal(rows).gather(1, gold.clamp_min(0)[:, None])[:, 0]
            skip = (gold >= 0) & ~legal
            if self.stopping_only:                  # an optional refinement never delays or forbids stopping
                skip |= (gold == REFINE) & torch.isin(self.choice[rows], stops)
            if not skip.any():
                break
            self.ptr[rows[skip]] += 1
        if self.stopping_only:
            neutral = (self.choice[rows] == REFINE) & torch.isin(gold, stops)
            gold = torch.where(self.scope[rows] & ~neutral, gold, -1)
        return gold

    def arguments(self, op, rows, match, env):
        if op == 'bind':
            ptr = self.ptr[rows].clamp_max(LENGTH - 1)
            return match, {'record': self.bind_value[rows, ptr]}
        return super().arguments(op, rows, match, env)

    def advance(self, rows, choice, env):
        right = choice == self._gold(rows)
        self.ptr[rows[right]] += 1


def gold_memory(ep, teacher, namespace: bytes) -> torch.Tensor:
    """The byte each labelled recall should return: the program's writes and erases applied in position order (and,
    for the commitment register, the last scored question answer)."""
    B, T = ep.x.shape
    x = ep.x.tolist()
    out = torch.zeros(B * T, dtype=torch.long)
    for r in range(B):
        memory, commit = {}, 0
        for t in range(T):
            i = r * T + t

            def identity(source):
                if source in (3, 4):
                    return ('const', source)
                back = {0: 0, 1: 1, 2: 2}[source]
                return ('id', x[r][t - back] if t - back >= 0 else 0)
            for k in range(LENGTH):
                op = int(teacher.op[i, k])
                if op < 0:
                    break
                source = int(teacher.source[i, k])
                if op == WRITE:
                    value = int(teacher.value[i, k])
                    if value == RETRIEVED:
                        byte = int(true_record(ep, r, t, [x[r][t]] * 16, namespace)[24])
                    else:
                        byte = x[r][t - 1] if value == 1 and t > 0 else x[r][t]
                    memory[identity(source)] = byte
                elif op == ERASE:
                    memory.pop(identity(source), None)
                elif op == RECALL:
                    out[i] = commit if source == COMMIT_SOURCE else memory.get(identity(source), 0)
            if bool(ep.mask[r, t]) and bool(ep.engage[r, t]) and int(ep.status[r, t]) == 0:
                commit = int(ep.y[r, t])
    return out


class DiagnosticEnv(Env):
    """R19's environment with the replacement hooks filled in and counted."""

    def __init__(self, tower, ep, *, flags: tuple = (), ablate: frozenset = frozenset(), **options):
        super().__init__(tower, ep.x, ep.pages, pages2=ep.pages2, switch=ep.switch, signal=ep.signal,
                         ablate=ablate, direct=train.direct_bytes(tower, ep), **options)
        self.ep, self.flags = ep, set(flags)
        n = self.n
        self.count = collections.Counter()
        self.wrong_replaced = torch.zeros(n, dtype=torch.bool)    # an incorrect learned decision was replaced here
        self.learned_key = torch.zeros(n, 16, dtype=torch.long)
        self.pending_recall = torch.zeros(n, dtype=torch.bool)
        self.gold_recall = torch.zeros(n, dtype=torch.long)

    # ------------------------------------------------------------------ argument replacements (teacher-forced)
    def _supply(self, name, rows, learned, supplied, where, **info):
        out = torch.where(where, supplied, learned)
        match = info.get('match')
        if name == 'observe':
            available, content = info['available'], info['content']
            self.count['representable'] += int((match & available).sum())
            self.count['matched_argument_events'] += int(match.sum())
            self.learned_key[rows] = segment_content(content, learned)
            changed = where.any(-1) & (segment_content(content, out) != segment_content(content, learned)).any(-1)
            self.count['replacement_requested'] += int(where.any(-1).sum())
        else:
            if match is not None:
                self.count['matched_argument_events'] += int(match.sum())
                self.count['representable'] += int(match.sum())
            changed = where & (out != learned)
            self.count['replacement_requested'] += int(where.sum())
        self.count['replacement_occurred'] += int(changed.sum())
        self.count['argument_changed'] += int(changed.sum())
        if name in ('write_key', 'write_value', 'erase_key', 'recall', 'observe'):
            self.count['native_input_changed'] += int(changed.sum())
        self.wrong_replaced[rows] |= changed
        return out

    # ------------------------------------------------------------------ injected native values
    def _native_key(self, rows, key, targets):
        if targets is None:
            return key
        match, label = targets
        learned_wrong = match & (key != label['key']).any(-1)
        self.count['incorrect_learned_key'] += int((match & (self.learned_key[rows] != label['key']).any(-1)).sum())
        if 'key' not in self.flags:
            return key
        self.count['replacement_requested'] += int(match.sum())
        self.count['replacement_occurred'] += int(learned_wrong.sum())
        self.count['argument_changed'] += int(learned_wrong.sum())
        self.count['native_input_changed'] += int(learned_wrong.sum())
        self.wrong_replaced[rows] |= learned_wrong
        return torch.where(match[:, None], label['key'], key)

    def _native_result(self, rows, key, record, found, targets):
        if 'result' not in self.flags or targets is None:
            return record, found
        match, label = targets
        truth = record.clone()
        for j in match.nonzero()[:, 0].tolist():
            row, t = divmod(int(rows[j]), self.T)
            truth[j] = true_record(self.ep, row, t, label['key'][j].tolist(), self.namespace).to(record.dtype)
        there = found.clone()
        there[match] = truth[match].any(-1)
        changed = match & (truth != record).any(-1)
        self.count['replacement_requested'] += int(match.sum())
        self.count['replacement_occurred'] += int(changed.sum())
        self.wrong_replaced[rows] |= changed
        return torch.where(match[:, None], truth, record), there

    def _recall(self, rows, u, targets, forced, losses):
        if targets is not None:
            match = targets[0]
            self.pending_recall[rows] = match
        super()._recall(rows, u, targets, forced, losses)

    def _recall_result(self, rows, byte, present):
        if 'result' not in self.flags:
            return byte, present
        use = self.pending_recall[rows]
        gold = self.gold_recall[rows]
        changed = use & (byte != gold)
        self.count['replacement_requested'] += int(use.sum())
        self.count['replacement_occurred'] += int(changed.sum())
        self.wrong_replaced[rows] |= changed
        self.pending_recall[rows] = False
        return torch.where(use, gold, byte), torch.where(use, gold > 0, present)

    def _publication(self, rows, value, targets):
        if targets is None:
            return value
        match, label = targets
        self.count['representable'] += int(match.sum())
        self.count['matched_argument_events'] += int(match.sum())
        wrong = match & (value != label['record']).any(-1)
        self.count['incorrect_learned_publication'] += int(wrong.sum())
        if 'publication' not in self.flags:
            return value
        self.count['replacement_requested'] += int(match.sum())
        self.count['replacement_occurred'] += int(wrong.sum())
        self.count['native_input_changed'] += int(wrong.sum())
        self.wrong_replaced[rows] |= wrong
        return torch.where(match[:, None], label['record'], value)


def outcomes(env, ep) -> tuple:
    """``(scored mask, correct)`` per transaction, as the first-divergence localization defines failure."""
    mask = ep.mask.reshape(-1)
    status, y = ep.status.reshape(-1).long(), ep.y.reshape(-1).long()
    right = torch.where(status == 0, (env.outcome == RESOLVED) & (env.answer == y), env.outcome == UNRESOLVED)
    return mask, right & mask


def run(tower, ep, level: str | None, *, namespace: bytes | None = None) -> tuple:
    """``(env, trace)`` of one level (``None``: autonomous, instrumented but with nothing replaced)."""
    trace: list = []
    with torch.no_grad():
        if level is None:
            env = DiagnosticEnv(tower, ep)
            executor.run(tower.relational.r19.controller, env, trace=trace)
            return env, trace
        kind, force_ops, force_args, stop, flags, ablate = LEVELS[level]
        env = DiagnosticEnv(tower, ep, flags=flags, ablate=frozenset(ablate))
        teacher = DiagnosticTeacher(env, ep, stopping_only='stopping_only' in flags) if kind == 'r20' \
            else Teacher(env, ep)
        if 'result' in flags:
            env.gold_recall = gold_memory(ep, teacher, env.namespace)
        executor.run(tower.relational.r19.controller, env, teacher=teacher, force_ops=force_ops, force_args=force_args,
                     force_stop=stop, trace=trace, generator=torch.Generator().manual_seed(0))
    return env, trace


def events_of(env, trace, level: str | None) -> collections.Counter:
    """Operation-level counts from the executor trace: the learned choice is the legal argmax of its logits."""
    out = collections.Counter()
    force_ops = 0.0 if level is None else LEVELS[level][1]
    stop = () if level is None else LEVELS[level][3]
    for step in trace:
        rows, choice, gold, legal, logits = (step[k] for k in ('rows', 'choice', 'gold', 'legal', 'logits'))
        learned = logits.masked_fill(~legal, float('-inf')).argmax(-1)
        out['operation_events'] += len(rows)
        if gold is None:
            continue
        judged = (gold >= 0) & legal.gather(1, gold.clamp_min(0)[:, None])[:, 0]
        out['events_with_supervision'] += int(judged.sum())
        out['events_matching_expected_operation'] += int((judged & (learned == gold)).sum())
        requested = judged & torch.tensor(force_ops >= 1.0)
        if stop:
            stops = torch.tensor(stop)
            requested |= judged & (torch.isin(gold, stops) | torch.isin(learned, stops))
        changed = requested & (choice != learned)
        out['operation_replacement_requested'] += int(requested.sum())
        out['operation_replacement_occurred'] += int(changed.sum())
        env.wrong_replaced[rows] |= changed
    return out


def ledger(tower, episodes: list, levels=tuple(LEVELS)) -> dict:
    """``episodes``: ``[(entry, k, episode)]``. Paired counts of every level against the autonomous run of the same
    episodes and checkpoint."""
    base = {}
    for name, k, ep in episodes:
        env, _ = run(tower, ep, None)
        mask, right = outcomes(env, ep)
        base[name, k] = {'mask': mask, 'right': right, 'answer': env.answer.clone(), 'outcome': env.outcome.clone()}
    out = {'eligible_episodes': int(sum(v['mask'].sum() for v in base.values())),
           'failed_autonomous': int(sum((v['mask'] & ~v['right']).sum() for v in base.values())),
           'failed_ids': [], 'levels': {}}
    for name, k, ep in episodes:
        v = base[name, k]
        for i in (v['mask'] & ~v['right']).nonzero()[:, 0].tolist():
            out['failed_ids'].append(f'{name}:{k}:{i // ep.x.shape[1]}:{i % ep.x.shape[1]}')
    for level in levels:
        total, recovered, damaged, per_entry = collections.Counter(), [], [], {}
        for name, k, ep in episodes:
            env, trace = run(tower, ep, level)
            counts = events_of(env, trace, level)
            counts.update(env.count)
            mask, right = outcomes(env, ep)
            v = base[name, k]
            T = ep.x.shape[1]
            answer_changed = mask & ((env.answer != v['answer']) | (env.outcome != v['outcome']))
            rec, dam = mask & right & ~v['right'], mask & ~right & v['right']
            counts['answer_changed'] += int(answer_changed.sum())
            counts['relevant_incorrect_replaced'] += int((env.wrong_replaced & mask & ~v['right']).sum())
            recovered += [f'{name}:{k}:{i // T}:{i % T}' for i in rec.nonzero()[:, 0].tolist()]
            damaged += [f'{name}:{k}:{i // T}:{i % T}' for i in dam.nonzero()[:, 0].tolist()]
            total.update(counts)
            entry = per_entry.setdefault(name, collections.Counter())
            entry.update({'failed_autonomous': int((mask & ~v['right']).sum()), 'recovered': int(rec.sum()),
                          'damaged': int(dam.sum()), 'correct': int(right.sum()), 'scored': int(mask.sum()),
                          'relevant_incorrect_replaced': int((env.wrong_replaced & mask & ~v['right']).sum())})
        keys = ('operation_events', 'events_with_supervision', 'events_matching_expected_operation',
                'matched_argument_events', 'representable', 'operation_replacement_requested',
                'operation_replacement_occurred', 'replacement_requested', 'replacement_occurred',
                'argument_changed', 'native_input_changed', 'answer_changed', 'relevant_incorrect_replaced',
                'incorrect_learned_key', 'incorrect_learned_publication')
        row = {key: int(total.get(key, 0)) for key in keys}
        row.update({'recovered': len(recovered), 'damaged': len(damaged), 'recovered_ids': recovered,
                    'damaged_ids': damaged, 'per_entry': {n: dict(c) for n, c in per_entry.items()},
                    'classification': 'EFFECTIVE' if total['relevant_incorrect_replaced'] else
                    'NO_EFFECTIVE_COVERAGE'})
        out['levels'][level] = row
    return out
