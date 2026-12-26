#!/usr/bin/env python3
"""Live per-event traces of one trained R15 checkpoint, and one small replayable failure per failed family.

  r15_traces.py --cache DIR --seed 40001 --out evidence/R15/traces.json [--failures evidence/R15/failures.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / p) for p in ('src', 'Tower/src', 'OODA/src', 'OODA/Hermes/src', 'UCB/src', 'tools')]

import torch  # noqa: E402

from elpis_unified.recurrent import data, evaluate, metrics  # noqa: E402

CASES = {                                  # name -> (family, options, what to show)
    'direct': ('local', {}, 'an action without a resident request'),
    'recall_then_query': ('register_chase', {'depths': (2,)}, 'a stored node recalled, then followed'),
    'sixteen_reads_revisits': ('walk', {'counts': (16,), 'cycle': 8, 'questions': 1}, 'sixteen reads over a cycle'),
    'changed_binding': ('held', {'role': 'live', 'edit': 'relevant'}, 'the current value after an edit'),
    'snapshot_binding': ('held', {'role': 'snapshot', 'edit': 'relevant'}, 'the earlier value after an edit'),
    'revised_hypothesis': ('redirect', {'share': 1.0, 'questions': 1}, 'a redirect found, the orientation revised'),
    'unresolved_budget': ('unresolved', {'variant': 'long', 'questions': 1}, 'seventeen reads needed, sixteen allowed'),
    'missing_support': ('unresolved', {'variant': 'missing', 'questions': 1}, 'a missing page'),
}


def load(cache: Path, seed: int, arm: str = 'r15'):
    import r15_experiments as exp
    tower, _ = exp.load_tower(cache, arm, seed)
    for p in tower.parameters():
        p.requires_grad_(False)
    tower.authority.capture()
    return tower


def live(tower, ep, row: int = 0, stop_at: int | None = None) -> list:
    """Run one episode row through a ``ControlSession``; the report of every scored position."""
    from elpis_unified.recurrent.session import ControlSession
    session = ControlSession(tower)
    session.admit_initial(ep.pages[row], ep.x[row, :1])
    out, reads_before = [], 0
    last = int(ep.mask[row].nonzero()[-1]) if ep.mask[row].any() else ep.x.shape[1] - 2
    last = last if stop_at is None else stop_at
    for t in range(ep.x.shape[1]):
        if ep.switch is not None and int(ep.switch[row]) == t:
            session.evict_oldest(1)
            session.ingest_resident(bytes(ep.pages2[row, -1].tolist()))
        ticket, logits, report = session.prepare_relational()
        if bool(ep.mask[row, t]) and data.KINDS[int(ep.kind[row, t])] != 'local' or ep.family == 'local' and t == last:
            out.append({'position': t, 'kind': data.KINDS[int(ep.kind[row, t])], 'target': int(ep.y[row, t]),
                        'byte': int(logits[0].argmax()), 'gold_reads': int(ep.depth[row, t]),
                        'events': report, 'ledger': list(session.control_ledger.log)[-8:],
                        'read_counters': dict(session.reads.counters)})
        if t >= last:
            break
        session.commit(ticket, torch.tensor([[int(ep.x[row, t + 1])]]))
    session.discard(session._pending) if session._pending is not None else None
    session.retire()
    return out


def mixed_drones(tower, episodes: list, positions: int = 12) -> dict:
    """Several drones with different tasks in one exact runtime; per-drone reports and the batch record."""
    from elpis_unified.recurrent.swarm import ControlSwarmRuntime
    from elpis_unified.swarm.runtime import RuntimeConfig
    runtime = ControlSwarmRuntime(tower, RuntimeConfig(capacity=len(episodes), exact=True))
    ids = [runtime.create(ep.pages[0], ep.x[0, :1]) for ep in episodes]
    reads = {i: [] for i in ids}
    for t in range(positions):
        proposals = [runtime.propose(i, 'relational') for i in ids]
        runtime.run(proposals)
        commits = []
        for i, ep, request in zip(ids, episodes, proposals):
            ticket = request.result()[0]
            reads[i].append(runtime.drones[i].session.last_report['reads'])
            commits.append(runtime.commit(i, ticket, int(ep.x[0, t + 1])))
        runtime.run(commits)
    sizes = {}
    for kind, size, *_ in runtime.batches:
        sizes.setdefault(str(kind), []).append(size)
    return {'reads_per_action': {ep.family: reads[i] for i, ep in zip(ids, episodes)},
            'batches': {k: {'count': len(v), 'largest': max(v)} for k, v in sizes.items()}}


def failures(tower, seed: int, path: Path) -> None:
    """The first failing test-split question of each family that fails at all, with what it takes to replay it."""
    import r15_evaluation as ev
    out = {}
    for name, build in ev.full_entries().items():
        episodes = build(seed, 'test')
        for k, ep in enumerate(episodes):
            result = evaluate.run(tower, ep)
            rec = metrics.score(ep, result)
            bad = ((rec['joint'] == 0) & (rec['kind'] != data.KIND['local']))
            if bad.any():
                at = int(bad.nonzero()[0][0])
                rows, ts = ep.mask.nonzero(as_tuple=True)
                r, t = int(rows[at]), int(ts[at])
                out[name] = {'episode': k, 'row': r, 'position': t, 'x': ep.x[r, :t + 1].tolist(),
                             'target': int(ep.y[r, t]), 'byte': int(result['byte'][r, t]),
                             'status': int(result['status'][r, t]), 'source': int(result['source'][r, t]),
                             'gold_path': [p for p in ep.path[r, t].tolist() if p >= 0],
                             'path': [p for p in result['path'][r, t].tolist() if p >= 0],
                             'ops': [o for o in result['ops'][r, t].tolist() if o >= 0],
                             'failed': int(bad.sum()), 'of': int((rec['kind'] != data.KIND['local']).sum()),
                             'replay': f'r15_evaluation.full_entries()[{name!r}]({seed}, "test")[{k}], '
                                       f'evaluate.run, row {r}, position {t}'}
                break
    path.write_text(json.dumps(out, indent=1, sort_keys=True) + '\n')


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', type=Path, required=True)
    ap.add_argument('--seed', type=int, default=40001)
    ap.add_argument('--arm', default='r15')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--failures', type=Path)
    args = ap.parse_args()
    torch.set_num_threads(1)
    tower = load(args.cache, args.seed, args.arm)
    report = {'checkpoint': f'{args.arm}-{args.seed}.pt', 'cases': {}}
    for name, (family, options, shows) in CASES.items():
        ep = data.make(family, data.episode_seed(args.seed, 'sealed', len(report['cases'])), 1, **options)
        report['cases'][name] = {'shows': shows, 'family': family, 'options': {k: list(v) if isinstance(v, tuple)
                                 else v for k, v in options.items()}, 'trace': live(tower, ep)}
    mixed = [data.make(f, data.episode_seed(args.seed, 'sealed', 40 + i), 1, **o) for i, (f, o) in enumerate(
        (('local', {}), ('chase', {'depths': (8,)}), ('register_lookup', {}), ('redirect', {}), ('relation', {})))]
    report['mixed_drones'] = mixed_drones(tower, mixed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1, sort_keys=True) + '\n')
    if args.failures:
        failures(tower, args.seed, args.failures)
    print('traces', {k: [(q['events']['reads'], q['events']['status'], int(q['byte'] == q['target']))
                        for q in v['trace'][:3]] for k, v in report['cases'].items()})


if __name__ == '__main__':
    main()
