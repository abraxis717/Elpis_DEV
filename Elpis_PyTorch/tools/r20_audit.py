"""R20C: what the operand representation can express and where R19 failed to choose it.

    python -B tools/r20_audit.py collisions --r13 R13 --out FILE
    python -B tools/r20_audit.py representability --seed 40001 --cache DIR --r13 R13 --out FILE

``collisions`` builds candidate sets with chosen contents and compares the feature vectors R19 and R20 give them.
``representability`` follows the labelled program on the screen suite: whether each gold key can be composed from the
visible candidates, and how R19's autonomous first key divergence failed.
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))

import r19_experiments as r19                                                 # noqa: E402
from elpis_unified.dispatch import diagnostics, executor, train as train19    # noqa: E402
from elpis_unified.dispatch.banks import CANDIDATES, OPS                      # noqa: E402
from elpis_unified.dispatch.native_env import Env                             # noqa: E402
from elpis_unified.dispatch.localize import _Recorder                         # noqa: E402
from elpis_unified.native.engine import segment_targets                       # noqa: E402
from elpis_unified.native import tasks                                        # noqa: E402


# ------------------------------------------------------------------ collisions
def _state(env: Env, *, window=(0, 0, 0, 0), record=(0,) * 8, previous=(0,) * 8, slots=(), recall=0):
    env.window[0] = torch.tensor(window)
    env.record[0, 24:32], env.has[0] = torch.tensor(record), bool(any(record))
    env.previous[0, 24:32], env.prev_has[0] = torch.tensor(previous), bool(any(previous))
    env.slots[0] = 0
    for k, s in enumerate(slots):
        env.slots[0, k] = torch.tensor(s)
    env.nslot[0] = len(slots)
    env.recall[0], env.present[0] = recall, bool(recall)


def _pad(*values):
    return tuple(values) + (0,) * (8 - len(values))


# name -> (state, candidate a, candidate b, why they must be told apart or not)
CASES = {
    'same_first_byte_different_rest': (dict(window=(158, 48, 70, 71), slots=[_pad(160, 65, 66, 48),
                                             _pad(160, 65, 66, 49)]), 's0t', 's1t', 'distinct'),
    'same_last_byte_different_prefix': (dict(window=(32, 32, 65, 66), slots=[_pad(160, 65, 66, 48),
                                              _pad(160, 67, 68, 48)]), 's0t', 's1t', 'distinct'),
    'two_tuples_no_visible_relation': (dict(slots=[_pad(160, 65, 66, 48), _pad(160, 67, 68, 49)]), 's0t', 's1t',
                                       'provenance only'),
    'same_bytes_different_order': (dict(window=(32, 32, 66, 65), record=_pad(160, 65, 66)), 'w23', 'vt', 'distinct'),
    'window_byte_equals_record_byte': (dict(window=(32, 32, 32, 70), record=_pad(160, 70)), 'w3', 'v1',
                                       'equivalent'),
    'record_versus_previous_payload': (dict(record=_pad(160, 66), previous=_pad(160, 67)), 'v1', 'pv1', 'distinct'),
    'recall_versus_window': (dict(window=(32, 32, 32, 71), recall=72), 'recall', 'w3', 'distinct'),
    'zero_bytes_in_tuple': (dict(slots=[_pad(160, 65), _pad(160, 65, 66)]), 's0t', 's1t', 'distinct'),
    'unseen_bytes': (dict(window=(32, 32, 0xF5, 0xC1)), 'w2', 'w3', 'distinct'),
}


def collisions(r13: Path) -> dict:
    from elpis_unified.dispatch import r20
    from elpis_unified.dispatch.r20.env import R20Env
    tower = r19.build(40001, 'base', r13)
    r20.attach(tower)
    ep = tasks.make('tchain', tasks.episode_seed(40001, 'dev', 5), 1, questions=1)
    out = {}
    with torch.no_grad():
        for name, (state, a, b, expect) in CASES.items():
            row = {'expect': expect}
            for label, make in (('r19', lambda: train19.env_of(tower, ep)),
                                ('r20', lambda: R20Env(tower, ep.x, ep.pages))):
                env = make()
                _state(env, **state)
                rows = torch.tensor([0])
                content, mask = env.candidates(rows)
                features = env.features(rows, content, mask)[0]
                i, j = CANDIDATES.index(a), CANDIDATES.index(b)
                row[label] = {'content_equal': bool(torch.equal(content[0, i], content[0, j])),
                              'features_equal': bool(torch.equal(features[i], features[j])),
                              'content': [content[0, i].tolist(), content[0, j].tolist()]}
                row[label]['collision'] = row[label]['features_equal'] and not row[label]['content_equal']
            out[name] = row
    return out


# ------------------------------------------------------------------ representability and R19 key failures
class _Recording(diagnostics.DiagnosticEnv):
    def _supply(self, name, rows, learned, supplied, where, **info):
        if name == 'observe':
            content = info['content']
            for j, i in enumerate(rows.tolist()):
                if bool(info['match'][j]):
                    self.observed[i].append((int(self.events[i]) - 1, learned[j].tolist(), bool(info['available'][j]),
                                             content[j].clone()))
        return super()._supply(name, rows, learned, supplied, where, **info)


def representability(seed: int, cache: Path, r13: Path, rows: int = 32) -> dict:
    import r16_experiments as r16
    tower = r19.load(cache, 'base', seed, r13)
    suite, split = r19.suite_of('screen')
    totals, gold_keys = collections.Counter(), collections.Counter()
    for name, make in suite.items():
        if name in r19.UNLABELLED:
            continue
        for ep in make(seed, split):
            ep = r16._first(ep, rows)
            with torch.no_grad():
                env = _Recording(tower, ep)
                env.observed = collections.defaultdict(list)
                teacher = _Recorder(env, ep)
                executor.run(tower.relational.r19.controller, env, teacher=teacher, force_ops=0.0, force_args=0.0)
            mask = ep.mask.reshape(-1)
            status, y = ep.status.reshape(-1).long(), ep.y.reshape(-1).long()
            right = torch.where(status == 0, (env.outcome == 0) & (env.answer == y), env.outcome == 1)
            # every gold key of every labelled OBSERVE step: composable from the candidates when it was needed?
            for i, items in env.observed.items():
                for _, _, available, _ in items:
                    gold_keys['composable' if available else 'not_composable'] += 1
            for i in (mask & ~right).nonzero()[:, 0].tolist():
                totals['failed'] += 1
                detail = teacher.diverged[i]
                if detail is None or detail.get('gold') != 'observe' or detail.get('chosen') != 'observe':
                    totals['not_a_key_divergence'] += 1
                    continue
                gold = torch.tensor(detail['gold_key'])[None]
                chosen = torch.tensor(detail['chosen_key'])
                event = detail['event'] - 1
                item = next((o for o in env.observed[i] if o[0] == event), None)
                if item is None:
                    totals['unclassified'] += 1
                    continue
                _, picked, available, content = item
                if int(gold[0, 0]) not in range(256) or not available:
                    totals['KEY_NOT_REPRESENTABLE'] += 1
                    continue
                valid, _ = segment_targets(content[None], content.any(-1)[None], gold)
                first_wrong = not torch.equal(chosen[:8], gold[0, :8])
                second_wrong = not torch.equal(chosen[8:], gold[0, 8:])
                if first_wrong:
                    totals['FIRST_SEGMENT_WRONG'] += 1
                if second_wrong:
                    totals['SECOND_SEGMENT_WRONG'] += 1
                    totals['WRONG_RELATIONAL_ROLE'] += 1
                for segment, wrong in ((0, first_wrong), (1, second_wrong)):
                    if not wrong:
                        continue
                    c = picked[segment]
                    if c >= content.shape[0]:
                        totals['LITERAL_SELECTED_INCORRECTLY'] += 1
                    else:
                        totals['POINTER_SELECTED_INCORRECTLY'] += 1
                        sources = {CANDIDATES[k] for k in valid[0, segment, :len(CANDIDATES)].nonzero()[:, 0].tolist()}
                        totals[f'chosen_{CANDIDATES[c]}_for_{"/".join(sorted(sources))[:24]}'] += 1
                if detail.get('observe_index', 0) >= 2:
                    totals['WRONG_SUBSEQUENT_READ'] += 1
    return {'seed': seed, 'rows': rows, 'gold_keys': dict(gold_keys),
            'failures': dict(totals.most_common())}


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('collisions')
    p.add_argument('--r13', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p = sub.add_parser('representability')
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--r13', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = parser.parse_args()
    torch.set_num_threads(1)
    result = collisions(a.r13) if a.command == 'collisions' else representability(a.seed, a.cache, a.r13)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=1))
    if a.command == 'collisions':
        for name, row in result.items():
            print(f"{name:32s} expect {row['expect']:10s} R19 collision {row['r19']['collision']!s:5s} "
                  f"R20 collision {row['r20']['collision']}")
    else:
        print(result['gold_keys'])
        print(list(result['failures'].items())[:14])
    _ = OPS
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
