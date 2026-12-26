"""R16G: are the operands necessary? For each relational family on test graphs: does the answer follow an edit of
either operand, stay when an unrelated record changes, and fail when an operand is missing; and what the best single
visible field would score (the copy baseline).

python -B tools/r16_binding.py --cache DIR --r13 DIR --arm ARM --seeds 40001,7,123 --evidence evidence/R16
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / 'src')]

import r16_experiments as experiments                                           # noqa: E402
from elpis_unified.native import engine, evaluate, tasks                        # noqa: E402

DIGITS = tasks.DIGITS
ANSWERS = {'equal': lambda v: tasks.YES if v[0] == v[1] else tasks.NO,
           'larger': max,
           'sum': lambda v: DIGITS[(v[0] - 48 + v[1] - 48) % 10],
           'three': lambda v: DIGITS[sum(x - 48 for x in v) % 10]}
VALUES = {'equal': tasks.NAMES[:6], 'larger': DIGITS, 'sum': DIGITS, 'three': DIGITS}


def operand_pages(ep, r: int, t: int) -> list:
    """The page index of each operand's record, in query order."""
    out = []
    for op, key in zip(ep.goal_op[r, t].tolist(), ep.goal_key[r, t]):
        if op == tasks.QUERY:
            want = torch.tensor(list(tasks.fx.NAMESPACE) + key.tolist(), dtype=torch.uint8)
            out.append(int((ep.pages[r, :, :24] == want).all(-1).nonzero()[0]))
    return out


def edited(ep, family: str, which, g):
    """A copy with operand ``which``'s value (or an unrelated record's, or removed) and the answers it implies."""
    pages, y = ep.pages.clone(), ep.y.clone()
    changed = torch.zeros(len(ep.x), dtype=torch.bool)
    for r, t in ep.mask.nonzero().tolist():
        at = operand_pages(ep, r, t)
        values = [int(pages[r, i, 25]) for i in at]
        if which == 'unrelated':
            others = [i for i in range(pages.shape[1]) if i not in at and bytes(pages[r, i, :8].tolist()) ==
                      bytes(tasks.fx.NAMESPACE)]
            i = others[int(torch.randint(len(others), (), generator=g))]
            pages[r, i, 25] = VALUES[family][int(torch.randint(len(VALUES[family]), (), generator=g))]
            changed[r] = True
            continue
        if which.startswith('missing'):
            k = int(which[-1])
            pages[r, at[k], :8] = torch.tensor(list(tasks.fx.OTHER_NAMESPACE), dtype=torch.uint8)
            changed[r] = True
            continue
        k = int(which[-1])
        if k >= len(at):
            continue
        choices = [v for v in VALUES[family] if v != values[k] and
                   ANSWERS[family]([v if j == k else x for j, x in enumerate(values)]) != int(y[r, t])]
        if not choices:
            continue
        values[k] = choices[int(torch.randint(len(choices), (), generator=g))]
        pages[r, at[k], 25] = values[k]
        y[r, t] = ANSWERS[family](values)
        changed[r] = True
    return dataclasses.replace(ep, pages=pages, y=y), changed


def copy_baseline(tower, ep) -> dict:
    """Under every label, the answer's presence among the candidates and the best single candidate position."""
    module = tower.relational.native
    real, seen = module.point, []

    def capture(emb, window, r, h0, attr, status, slots_hot, reads_hot, z, content, mask):
        seen.append((content[..., 0].clone(), mask.clone()))
        return real(emb, window, r, h0, attr, status, slots_hot, reads_hot, z, content, mask)

    opt = engine.options(oracle=('engage', 'memory', 'ops', 'keys', 'status'))
    try:
        module.point = capture
        engine.run_episode(tower, ep, opt)
    finally:
        del module.point                                                # back to the class method
    content = torch.cat([c for c, _ in seen])
    mask = torch.cat([m for _, m in seen])
    y = ep.y[ep.mask]
    if len(content) != len(y):
        return {'rows': int(len(y)), 'note': 'candidates not collected in question order'}
    hit = (content == y[:, None]) & mask
    return {'rows': int(len(y)), 'answer_visible': round(float(hit.any(-1).float().mean()), 4),
            'best_single_field': round(float(hit.float().mean(0).max()), 4)}


def run(tower, family: str, seed: int) -> dict:
    ep = tasks.make(family, tasks.episode_seed(seed, 'test', 90_000 + list(ANSWERS).index(family)), 256,
                    questions=1)
    g = torch.Generator().manual_seed(seed)
    base = evaluate.records(tower, ep)
    out = {'accuracy': round(float(base['correct'].mean()), 4)}
    arity = len(operand_pages(ep, *ep.mask.nonzero()[0].tolist()))
    for which in [f'edit_operand_{k}' for k in range(arity)] + ['unrelated'] + \
            [f'missing_operand_{k}' for k in range(arity)]:
        other, changed = edited(ep, family, which, g)
        rec = evaluate.records(tower, other)
        where = changed.numpy()[base['graph'].astype(np.int64)]            # one question per graph
        if which == 'unrelated':
            out['invariant_to_unrelated'] = round(float((rec['pred'] == base['pred'])[where].mean()), 4)
        elif which.startswith('missing'):
            out[which] = {'still_correct': round(float(rec['correct'][where].mean()), 4),
                          'unresolved': round(float(1 - rec['resolved'][where].mean()), 4)}
        else:
            out[which] = {'correct_after_edit': round(float(rec['correct'][where].mean()), 4),
                          'rows': int(where.sum())}
    out['copy_baseline'] = copy_baseline(tower, ep)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--r13', type=Path, required=True)
    parser.add_argument('--arm', required=True)
    parser.add_argument('--seeds', default='40001,7,123')
    parser.add_argument('--evidence', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    report = {}
    for seed in (int(s) for s in args.seeds.split(',')):
        tower, _ = experiments.load(args.cache, args.arm, seed, args.r13)
        report[str(seed)] = {family: run(tower, family, seed) for family in ANSWERS}
        print(seed, {f: v['accuracy'] for f, v in report[str(seed)].items()}, flush=True)
    path = args.evidence / 'RELATIONAL_BINDING.json'
    value = json.loads(path.read_text()) if path.exists() else {}
    value['operand_necessity'] = {'arm': args.arm, 'seeds': report}
    path.write_text(json.dumps(value, indent=1, sort_keys=True) + '\n')


if __name__ == '__main__':
    main()
