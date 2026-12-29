"""Where register-derived retrieval first goes wrong (R21 §7): SI memory intent -> Orient adapter -> ERSA -> recalled
value -> publication/binding -> Observe adapter -> native key -> HARP -> answer.

    python -B tools/r21_chain_audit.py --seed 123 --cache R20CACHE --r13 R13 --split dev --out FILE [--arm act_compute_s8]

For every failed question the labelled program (R20Teacher, nothing forced) is compared with what ran, and the first
incorrect transformation is named. Run on the development split only; test splits are not used for diagnosis."""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))

import r16_experiments as r16                                                  # noqa: E402
import r19_experiments as r19                                                  # noqa: E402
import r20_experiments as r20x                                                 # noqa: E402
from elpis_unified.dispatch import executor                                    # noqa: E402
from elpis_unified.dispatch.native_env import RESOLVED, UNRESOLVED             # noqa: E402
from elpis_unified.dispatch.r20 import tasks as tasks20                        # noqa: E402
from elpis_unified.dispatch.r20.evaluate import env_of                         # noqa: E402
from elpis_unified.dispatch.r20.program import R20Teacher                      # noqa: E402

ENTRIES = ('r13_register_chain', 'r14_register_chain', 'register_chase')   # node at byte 0, asked by '!' later


class Recorder(R20Teacher):
    """Per flat transaction: each event's labelled and chosen operation, its labelled arguments and what was recalled."""

    def __init__(self, env, ep, annotation):
        super().__init__(env, ep, annotation)
        self.events = collections.defaultdict(list)
        self.gold_now, self.labels = {}, {}

    def next_op(self, rows, env):
        gold = super().next_op(rows, env)
        for row, g in zip(rows.tolist(), gold.tolist()):
            self.gold_now[row] = g
            if self.events[row] and self.events[row][-1]['chosen'] == 'recall':       # the recall has been delivered
                self.events[row][-1]['recalled'] = int(env.recall[row]) if bool(env.present[row]) else None
        return gold

    def arguments(self, op, rows, match, env):
        out = super().arguments(op, rows, match, env)
        if out is not None:
            m, label = out
            for i, row in enumerate(rows.tolist()):
                self.labels[row] = {k: v[i].tolist() for k, v in label.items() if torch.is_tensor(v) and bool(m[i])}
        return out

    def advance(self, rows, choice, env):
        for row, c in zip(rows.tolist(), choice.tolist()):
            g = self.gold_now.get(row, -1)
            chosen = env.ops[c]
            record = {'gold': None if g < 0 else env.ops[g], 'chosen': chosen, 'label': self.labels.pop(row, {}),
                      'arg_right': bool(env.arg_right[row])}
            if chosen == 'observe':
                record['key'] = env.keys_log[row, int(env.reads[row]) - 1].tolist()
            if chosen == 'recall':
                record['source'] = int(env.read_src[row])
            if chosen == 'write':
                record['byte'] = int(env.value_byte[row]) if bool(env.write[row]) else None
            self.events[row].append(record)
        super().advance(rows, choice, env)


def first_error(recorder, ep, r: int, t: int, T: int) -> str:
    """The first incorrect transformation on the way to question ``(r, t)``, judged by what was actually recalled and
    queried (a different but equivalent program, e.g. storing one byte later, is not an error)."""
    i = r * T + t
    events = recorder.events.get(i, [])
    node = int(ep.x[r, 0])                                             # the register-chain families ask about byte 0
    recalls = [e.get('recalled') for e in events if e['chosen'] == 'recall']
    keys = [e['key'] for e in events if e['chosen'] == 'observe']
    gold = [ep.pages_at(r, t)[p, 8:24].tolist() for p in ep.path[r, t].tolist() if p >= 0]
    if not recalls:
        return 'RECALL_INTENT'
    if node not in recalls:
        stored = any(e['chosen'] == 'write' and e.get('byte') == node
                     for j in range(r * T, i) for e in recorder.events.get(j, []))
        return 'WRONG_REGISTER_OR_OVERWRITTEN' if stored else 'NODE_NEVER_STORED'
    if not keys:
        return 'OBSERVE_INTENT'
    if gold and keys[0] != gold[0]:
        return 'KEY_FROM_RECALLED_VALUE'
    for hop, (a, b) in enumerate(zip(keys[1:], gold[1:]), 1):
        if a != b:
            used = ('the recalled node again' if a[0] == node else 'the previous key again' if a == keys[hop - 1]
                    else 'a gold key of another hop' if a in gold else 'another byte')
            return f'CHAIN_KEY: hop {hop + 1} used {used}'
    if len(keys) < len(gold):
        return 'STOPPED_EARLY'
    return 'ANSWER_SELECTION'


def audit(tower, entry: str, make, seed: int, split: str, rows: int) -> dict:
    out = collections.Counter()
    scored = correct = 0
    for ep in make(seed, split):
        ep = r16._first(ep, rows)
        env = env_of(tower, ep)
        recorder = Recorder(env, ep, tasks20.annotate(ep))
        executor.run(tower.relational.r20.controller, env, teacher=recorder, force_ops=0.0, force_args=0.0)
        mask = ep.mask.reshape(-1)
        status, y = ep.status.reshape(-1).long(), ep.y.reshape(-1).long()
        right = torch.where(status == 0, (env.outcome == RESOLVED) & (env.answer == y), env.outcome == UNRESOLVED)
        scored, correct = scored + int(mask.sum()), correct + int((right & mask).sum())
        T = ep.x.shape[1]
        for i in (mask & ~right).nonzero()[:, 0].tolist():
            out[first_error(recorder, ep, i // T, i % T, T)] += 1
    return {'scored': scored, 'correct': correct, 'first_error': dict(out.most_common())}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--r13', type=Path, required=True)
    p.add_argument('--arm', default='act_compute_s8')
    p.add_argument('--split', default='dev', choices=('dev',))
    p.add_argument('--rows', type=int, default=64)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args(argv)
    torch.set_num_threads(1)
    tower = r20x.load(a.cache, 'act_compute', a.seed, a.r13, a.arm)
    suite, _ = r19.suite_of('full')
    with torch.no_grad():
        report = {'seed': a.seed, 'arm': a.arm, 'split': a.split,
                  'entries': {e: audit(tower, e, suite[e], a.seed, a.split, a.rows) for e in ENTRIES}}
    total = collections.Counter()
    for v in report['entries'].values():
        total.update(v['first_error'])
    report['first_error_total'] = dict(total.most_common())
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=1) + '\n')
    print(a.seed, {e: (v['correct'], v['scored']) for e, v in report['entries'].items()}, report['first_error_total'])
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
