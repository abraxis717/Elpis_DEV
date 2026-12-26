"""Question-level scores of an executed episode and graph-clustered summaries.

One graph (episode row) may hold several questions: intervals resample graphs, never positions.
"""
from __future__ import annotations

import numpy as np
import torch

from . import data

FIELDS = ('graph', 'kind', 'depth', 'status_gold', 'correct', 'byte', 'path', 'joint', 'reads', 'source_ok',
          'first_ok', 'first_failure', 'premature', 'overshoot', 'unresolved', 'storage', 'events')


def score(ep, out: dict, graph0: int = 0) -> dict:
    """``{field: array}`` over scored positions. ``path``: exactly the gold pages, in order, and nothing more.
    ``first_failure``: 1-based read at which the chain left the gold path (0: none; reads+1: stopped early)."""
    mask = ep.mask
    B, T = ep.x.shape
    status, reads, path = out['status'], out['reads'], out['path']
    gold, depth, want = ep.path, ep.depth, ep.status
    answerable = want == 0
    byte = out['byte'] == ep.y
    correct = torch.where(answerable, byte & (status == 0), status != 0)
    steps = torch.arange(data.MAX_PATH)[None, None, :]
    expected = torch.where(gold >= 0, gold, -1)
    length = (expected >= 0).sum(-1)                      # successful reads the gold path holds
    match = (path == expected) | (steps >= length[..., None])
    prefix = match.all(-1) & (reads >= length)
    exact = prefix & (reads == depth)
    unresolved_path = prefix                               # the successful part of an impossible chain
    path_ok = torch.where(answerable, torch.where(depth == 0, torch.ones_like(exact), exact), unresolved_path)
    bad = (path != expected) & (steps < length[..., None])
    first_bad = torch.where(bad.any(-1), bad.float().argmax(-1) + 1, 0)
    first_failure = torch.where((first_bad == 0) & (reads < length), reads + 1, first_bad)
    first_ok = torch.where(length > 0, path[..., 0] == expected[..., 0], reads == 0)
    allowed = torch.stack([(ep.source & bit) > 0 for bit in (1, 2, 4, 8, 16)], -1)
    source_ok = allowed.gather(-1, out['source'][..., None])[..., 0]
    graph = graph0 + torch.arange(B)[:, None].expand(B, T)
    values = {'graph': graph, 'kind': ep.kind, 'depth': depth, 'status_gold': want, 'correct': correct,
              'byte': byte, 'path': path_ok, 'joint': correct & path_ok, 'reads': reads, 'source_ok': source_ok,
              'first_ok': first_ok, 'first_failure': first_failure,
              'premature': answerable & (depth > 0) & (status == 0) & (reads < depth),
              'overshoot': answerable & (reads > depth), 'unresolved': status != 0,
              'storage': out['storage_reads'], 'events': out['events']}
    return {k: values[k][mask].to(torch.int64).numpy() for k in FIELDS}


def merge(parts: list) -> dict:
    return {k: np.concatenate([p[k] for p in parts]) if parts else np.zeros(0, np.int64) for k in FIELDS}


def interval(values: np.ndarray, graphs: np.ndarray, *, draws: int = 1000, seed: int = 0) -> tuple:
    """``(mean, low, high)``: 95% percentile interval of the ratio mean under graph resampling."""
    if not len(values):
        return None, None, None
    ids, inverse = np.unique(graphs, return_inverse=True)
    sums = np.bincount(inverse, weights=values.astype(float))
    counts = np.bincount(inverse).astype(float)
    mean = float(sums.sum() / counts.sum())
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(ids), size=(draws, len(ids)))
    boot = sums[pick].sum(1) / counts[pick].sum(1)
    low, high = np.percentile(boot, [2.5, 97.5])
    return round(mean, 4), round(float(low), 4), round(float(high), 4)


def paired_difference(a: dict, b: dict, key: str = 'joint', where=None, *, draws: int = 1000,
                      seed: int = 0) -> dict:
    """``a - b`` of per-question ``key`` on the same questions (same episodes, same order)."""
    if not (len(a['graph']) == len(b['graph']) and (a['graph'] == b['graph']).all()
            and (a['kind'] == b['kind']).all()):
        raise ValueError('paired records must cover the same questions')
    m = np.ones(len(a['graph']), bool) if where is None else where
    d = a[key][m].astype(float) - b[key][m].astype(float)
    mean, low, high = interval(d, a['graph'][m], draws=draws, seed=seed)
    return {'difference': mean, 'low': low, 'high': high, 'n': int(m.sum())}


def summarize(rec: dict, *, ci: bool = True) -> dict:
    """Totals of one record set (all kinds together)."""
    n = len(rec['graph'])
    if not n:
        return {'n': 0}
    out = {'n': n, 'graphs': int(len(np.unique(rec['graph'])))}
    for key in ('correct', 'joint', 'path', 'byte', 'source_ok', 'first_ok'):
        if ci and key in ('correct', 'joint'):
            out[key], out[f'{key}_low'], out[f'{key}_high'] = interval(rec[key], rec['graph'])
        else:
            out[key] = round(float(rec[key].mean()), 4)
    depth = rec['depth']
    needs = depth > 0
    out['route_recall'] = round(float((rec['reads'][needs] > 0).mean()), 4) if needs.any() else None
    direct = ~needs & (rec['status_gold'] == 0)
    out['unnecessary'] = round(float((rec['reads'][direct] > 0).mean()), 4) if direct.any() else None
    out['reads_mean'] = round(float(rec['reads'].mean()), 3)
    out['reads_needed'] = round(float(depth.mean()), 3)
    for key in ('premature', 'overshoot', 'unresolved'):
        out[key] = round(float(rec[key].mean()), 4)
    failures = rec['first_failure'][needs & (rec['first_failure'] > 0)]
    out['first_failure'] = {int(k): int(v) for k, v in zip(*np.unique(failures, return_counts=True))}
    stop_at = (rec['reads'] == depth) & needs
    finished = (rec['unresolved'] == 0) & needs
    out['stop_precision'] = round(float(stop_at[finished].mean()), 4) if finished.any() else None
    out['stop_recall'] = round(float((finished & stop_at)[needs].mean()), 4) if needs.any() else None
    return out


def by_kind(rec: dict, *, ci: bool = True) -> dict:
    return {data.KINDS[k]: summarize({f: v[rec['kind'] == k] for f, v in rec.items()}, ci=ci)
            for k in np.unique(rec['kind']).tolist()}


def survival(rec: dict, maximum: int = 16) -> list:
    """Conditional survival per read step among questions that need at least that many reads."""
    out = []
    needs = rec['depth']
    failure = rec['first_failure']
    for k in range(1, maximum + 1):
        reached = (needs >= k) & ((failure == 0) | (failure >= k))
        if not reached.any():
            break
        out.append({'step': k, 'reached': int(reached.sum()),
                    'survived': round(float(((failure == 0) | (failure > k))[reached].mean()), 4)})
    return out
