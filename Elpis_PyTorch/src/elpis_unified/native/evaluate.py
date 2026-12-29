"""Autonomous evaluation: the trained policy chooses everything; the direct path (R13, untouched) answers every
position the control path does not engage; unresolved actions publish the direct byte and score as a miss on
answerable questions. Labels are read only to score."""
from __future__ import annotations

import dataclasses

import torch

from ..relational import forward, memory_training
from . import engine, tasks
from .tasks import FINISH, QUERY, TERMINAL, UNRESOLVED

FIELDS = ('graph', 'kind', 'depth', 'answerable', 'correct', 'joint', 'byte_right', 'engaged', 'resolved', 'reads',
          'queries_needed', 'queries_right', 'operands_right', 'terminal_tp', 'terminal_fp', 'terminal_fn',
          'first_wrong', 'premature', 'overshoot', 'ops', 'revisions', 'revisions_needed', 'missed', 'needed_control', 'pred')


def direct(tower, ep) -> torch.Tensor:
    """The direct path's logits ``[B, T, 256]``: R13 hard execution through its own library path."""
    with torch.no_grad():
        trace, _ = memory_training._execute(tower, ep, 'hard', (), None, forward.Routes(), None, False)
        logits = memory_training._logits(tower, trace)
    plan = trace.plan()
    return torch.gather(logits, 0, plan[None, :, :, None].expand(1, *logits.shape[1:]))[0]


def records(tower, ep, opt: engine.Options = engine.Options(), *, graph0: int = 0, base=None,
            control: bool = True, out: dict | None = None) -> dict:
    """One row per scored position; ``control=False`` scores the direct path alone (the paired reference).
    ``out`` scores an execution already run elsewhere (the ``run_episode`` report format)."""
    with torch.no_grad():
        if out is not None:
            pass
        elif control:
            out = engine.run_episode(tower, ep, opt)
        else:
            empty = torch.zeros(ep.x.shape, dtype=torch.bool)
            out = {'engaged': empty, 'rows': torch.zeros(0, dtype=torch.long), 'action': None}
        logits = direct(tower, ep) if base is None else base
    B, T = ep.x.shape
    rows = ep.mask.reshape(-1).nonzero()[:, 0]
    n = len(rows)
    flat = lambda t: t.reshape(B * T, *t.shape[2:])[rows]                                    # noqa: E731
    byte = flat(logits).argmax(-1)
    action = out['action']
    at = {int(r): i for i, r in enumerate(out['rows'].tolist())}
    engaged = flat(out['engaged'])
    values = {name: torch.zeros(n, dtype=torch.long) for name in FIELDS}
    y, gold_status = flat(ep.y), flat(ep.status)
    goal_op, goal_key, depth = flat(ep.goal_op), flat(ep.goal_key), flat(ep.depth)
    for k, position in enumerate(rows.tolist()):
        i = at.get(position)
        answerable = int(gold_status[k]) == 0
        keys = [tuple(goal_key[k, j].tolist()) for j in range(goal_op.shape[1]) if int(goal_op[k, j]) == QUERY]
        wants = [int(o) for o in goal_op[k].tolist() if o in (FINISH, UNRESOLVED)]
        v = values
        v['graph'][k] = graph0 + position // T
        v['kind'][k] = int(flat(ep.kind)[k])
        v['depth'][k] = int(depth[k])
        v['answerable'][k] = answerable
        v['engaged'][k] = bool(engaged[k])
        v['queries_needed'][k] = len(keys)
        v['revisions_needed'][k] = sum(int(o) == tasks.REVISE for o in goal_op[k].tolist())
        resolved, reads, made, ok_keys, pred, gold = True, 0, [], True, [], []
        if i is not None:
            resolved = int(action['status'][i]) == engine.RESOLVED
            reads = int(action['reads'][i])
            made = [tuple(action['keys'][i, j].tolist()) for j in range(reads)]
            pred = action['status_pred'][i, :reads].tolist()
            gold = action['status_gold'][i, :reads].tolist()
            if resolved:
                byte[k] = action['logits'][i].argmax()
            v['ops'][k] = int((action['ops'][i] >= 0).sum())
            v['revisions'][k] = int(action['revised'][i])
        right = 0
        for j, key in enumerate(keys):
            if j < len(made) and made[j] == key:
                right += 1
            else:
                v['first_wrong'][k] = j + 1
                break
        path_ok = right == len(keys) and len(made) == len(keys)
        if not keys:
            path_ok = not made
        v['resolved'][k], v['reads'][k], v['queries_right'][k] = resolved, reads, right
        v['operands_right'][k] = bool(path_ok)
        v['byte_right'][k] = bool(byte[k] == y[k])
        v['pred'][k] = int(byte[k])
        v['needed_control'][k] = bool(ep.engage.reshape(-1)[position])
        v['missed'][k] = sum(g == tasks.MISSING for g in gold)
        correct = bool(byte[k] == y[k]) and resolved if answerable else not resolved
        v['correct'][k] = correct
        v['joint'][k] = correct and path_ok and (bool(engaged[k]) == bool(ep.engage.reshape(-1)[position]))
        v['premature'][k] = answerable and resolved and reads < len(keys)
        v['overshoot'][k] = answerable and reads > len(keys)
        v['terminal_tp'][k] = sum(p == TERMINAL and g == TERMINAL for p, g in zip(pred, gold))
        v['terminal_fp'][k] = sum(p == TERMINAL and g != TERMINAL for p, g in zip(pred, gold))
        v['terminal_fn'][k] = sum(p != TERMINAL and g == TERMINAL for p, g in zip(pred, gold))
        del wants
    quiet = ~ep.mask.reshape(-1)
    extra = int((out['engaged'].reshape(-1) & quiet).sum())
    return {**{k: v.numpy() for k, v in values.items()}, 'unscored_engaged': extra, 'unscored': int(quiet.sum())}


def merge(parts: list) -> dict:
    import numpy as np
    out = {k: np.concatenate([p[k] for p in parts]) for k in FIELDS}
    out['unscored_engaged'] = sum(p['unscored_engaged'] for p in parts)
    out['unscored'] = sum(p['unscored'] for p in parts)
    return out


def summarize(rec: dict, *, ci: bool = True) -> dict:
    from ..recurrent.metrics import interval
    n = len(rec['graph'])
    if not n:
        return {'n': 0}
    out = {'n': n, 'graphs': int(len(set(rec['graph'].tolist())))}
    for key in ('correct', 'joint'):
        if ci:
            out[key], out[f'{key}_low'], out[f'{key}_high'] = interval(rec[key], rec['graph'])
        else:
            out[key] = round(float(rec[key].mean()), 4)
    needed, made = rec['revisions_needed'] > 0, rec['revisions'] > 0
    out['revised_when_needed'] = round(float(made[needed].mean()), 4) if needed.any() else None
    out['revised_when_not_needed'] = round(float(made[~needed].mean()), 4) if (~needed).any() else None
    for key in ('engaged', 'resolved', 'operands_right', 'premature', 'overshoot'):
        out[key] = round(float(rec[key].mean()), 4)
    needed = rec['queries_needed'].sum()
    out['operand_selection'] = round(float(rec['queries_right'].sum() / needed), 4) if needed else None
    out['reads_mean'] = round(float(rec['reads'].mean()), 3)
    out['reads_needed'] = round(float(rec['queries_needed'].mean()), 3)
    tp, fp, fn = (int(rec[f'terminal_{k}'].sum()) for k in ('tp', 'fp', 'fn'))
    out['terminal_precision'] = round(tp / (tp + fp), 4) if tp + fp else None
    out['terminal_recall'] = round(tp / (tp + fn), 4) if tp + fn else None
    out['unnecessary_engagement'] = round(rec['unscored_engaged'] / rec['unscored'], 4) if rec['unscored'] else None
    return out


def options(**kw) -> engine.Options:
    return engine.options(**kw)


def with_variant(opt: engine.Options, **kw) -> engine.Options:
    return dataclasses.replace(opt, **kw)


def family_of(kind: int) -> str:
    return tasks.KINDS[kind]
