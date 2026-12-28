"""R19 experiments: training, autonomous and diagnostic evaluation, causal interventions, small overfit,
first-divergence localization and optimizer isolation. Entries and scorer are those of R16-R18, so records are
paired with theirs episode by episode (split 'dev' for screen, 'test' for full). ``--r13`` holds the selected R13
checkpoints (``compact_cost_0.05-SEED.pt``, reproducible with tools/r13_experiments.py); the direct path is frozen.

    python -B tools/r19_experiments.py train --seed 7 --cache DIR --r13 R13 [--arm base] [--scale 1.3]
    python -B tools/r19_experiments.py evaluate --seed 7 --cache DIR --r13 R13 --suite full [--mode autonomous]
    python -B tools/r19_experiments.py interventions --seed 7 --cache DIR --r13 R13
    python -B tools/r19_experiments.py localize --seed 7 --cache DIR --r13 R13 --suite screen
    python -B tools/r19_experiments.py diagnose --seed 7 --cache DIR --r13 R13
    python -B tools/r19_experiments.py overfit --seed 7 --r13 R13 --out FILE [--families a,b]
    python -B tools/r19_experiments.py isolation --seed 7 --out FILE
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))

from elpis_unified.config import TowerConfig                                  # noqa: E402
from elpis_unified.relational.config import RelationalConfig                  # noqa: E402
from elpis_unified.tower import UnifiedTower                                  # noqa: E402
from elpis_unified.dispatch import banks as banks19                           # noqa: E402
from elpis_unified.dispatch import evaluate, isolation, localize, train       # noqa: E402
from elpis_unified.dispatch.config import R19Config                           # noqa: E402

ARMS = {'base': {}, 'gru_controller': {'controller': 'gru'}, 'attn_res': {'depth': 'attn_res'},
        'gru_update': {'update': 'gru'}, 'no_latch': {'latch': False}}
# R13-era episodes carry no ERSA read labels, so their labelled programs lack the recall: excluded from diagnostics
# that compare with the program (autonomous scores are unaffected)
UNLABELLED = ('r13_register', 'r13_delayed', 'r13_register_lookup')
OVERFIT = {'direct': 'local', 'lookup': 'lookup', 'register_recall': 'register', 'register_to_lookup':
           'register_lookup', 'two_operand_selection': 'equal', 'multi_hop_chain': 'tchain', 'accumulation': 'accum',
           'missing_evidence': 'unresolved', 'revision': 'movedq', 'delayed_recall': 'delayed'}
INTERVENTION_ENTRIES = ('r13_local', 'r13_lookup', 'r13_register', 'r14_register_lookup', 'r14_delayed',
                        'r14_assoc4', 'tchain_d4', 'tchain_d8', 'tchain_missing', 'equal', 'sum', 'select', 'movedq',
                        'accum_d3', 'again')
# intervention -> entries, at full rows, for the carried-forward R16 (oracle_* / no_* / supplied_count) and R18 causal
# gates: supplied_both ~ oracle_all, supplied_operands ~ oracle_supported, supplied_stopping ~ supplied_count,
# harp/ersa/slots/apra/revision removal ~ no_evidence/memory/slots/apra/feedback, state_reset ~ no_si on 'again'
GATE_CASES = {
    'supplied_both': ('tchain_d4', 'tchain_d8', 'tchain_d16', 'chase_d4', 'chase_d8', 'walk_c4', 'movedq', 'equal',
                      'sum', 'shared', 'join'),
    'supplied_operands': ('equal', 'sum', 'larger', 'join', 'negq'),
    'supplied_stopping': ('tchain_d16', 'chase_d16'),
    'harp_removed': ('tchain_d4',), 'ersa_removed': ('r14_register_lookup',), 'slots_removed': ('equal',),
    'apra_removed': ('accum_d3',), 'revision_removed': ('movedq',), 'state_reset': ('again',),
    'remove_commit_publication': ('again',),
}
INTERVENTIONS = {
    'intact': {},
    'state_reset': {'state_ablation': 'reset'},
    'state_permute': {'state_ablation': 'permute'},
    'no_latch': {'state_ablation': 'no_latch'},
    'remove_observe_publications': {'ablate': frozenset({'record', 'previous'})},
    'remove_orient_publications': {'ablate': frozenset({'recall'})},
    'remove_decide_publications': {'ablate': frozenset({'hypothesis', 'operand0', 'operand1', 'operand2', 'operand3'})},
    'remove_commit_publication': {'ablate': frozenset({'commit'})},
    'destination_replaced': {'ablate': frozenset({'destination'})},
    'identity_permuted': {'ablate': frozenset({'identity_perm'})},
    'identity_features_removed': {'ablate': frozenset({'identity'})},
    'harp_removed': {'ablate': frozenset({'harp'})},
    'harp_permuted': {'ablate': frozenset({'harp_perm'})},
    'ersa_removed': {'ablate': frozenset({'ersa'})},
    'ersa_permuted': {'ablate': frozenset({'ersa_perm'})},
    'apra_removed': {'ablate': frozenset({'apra'})},
    'apra_permuted': {'ablate': frozenset({'apra_perm'})},
    'revision_removed': {'ablate': frozenset({'revise'})},
    'direct_removed': {'ablate': frozenset({'direct'})},
    'slots_removed': {'ablate': frozenset({'slots'})},
    'supplied_operands': {'mode': 'supplied_both', 'ablate': frozenset({'free_output'})},
    'supplied_operations': {'mode': 'supplied_ops'},
    'supplied_arguments': {'mode': 'supplied_args'},
    'supplied_both': {'mode': 'supplied_both'},
    'supplied_stopping': {'mode': 'supplied_stopping'},
}


def r13_path(r13: Path, seed: int) -> Path:
    return r13 / f'compact_cost_0.05-{seed}.pt'


def build(seed: int, arm: str = 'base', r13: Path | None = None):
    """The frozen tower of ``seed`` with the selected R13 direct path (as R16-R18 load it; untrained without
    ``r13``) and R19 banks attached."""
    tower = UnifiedTower(TowerConfig(seed=seed, relational=RelationalConfig(dense_hidden=64)))
    if r13 is not None:
        tower.relational.load_state_dict(torch.load(r13_path(r13, seed), map_location='cpu', weights_only=True))
    tower.set_mode(False)
    banks19.attach(tower, R19Config(**ARMS[arm]))
    return tower


def frozen_digest(tower) -> str:
    h = hashlib.sha256()
    for name, value in sorted(tower.state_dict().items()):
        if not name.startswith('relational.r19.'):
            h.update(name.encode())
            h.update(value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def checkpoint(cache: Path, arm: str, seed: int) -> Path:
    return cache / f'{arm}-{seed}.pt'


def load(cache: Path, arm: str, seed: int, r13: Path | None):
    tower = build(seed, arm, r13)
    state = torch.load(checkpoint(cache, arm, seed), map_location='cpu', weights_only=False)
    tower.relational.r19.load_state_dict(state['banks'])
    tower.requires_grad_(False)                        # evaluation and serving use a frozen tower
    tower.authority.capture()                          # sessions bind to this weight generation
    return tower


def suite_of(name: str) -> tuple:
    import r18_experiments as r18
    return r18.entries_of(name), {'screen': 'dev', 'full': 'test', 'sealed': 'sealed'}[name]


def battery(tower, seed: int) -> dict:
    """Small probes, one per capability (interference tracking between stages)."""
    import r16_experiments as r16
    report, _ = evaluate.entries(tower, r16.battery_entries(), seed, 'dev', ci=False)
    return {name: {'correct': r.get('correct'), 'operands': r.get('operand_selection')} for name, r in report.items()}


def cmd_train(a) -> int:
    torch.set_num_threads(1)
    a.cache.mkdir(parents=True, exist_ok=True)
    tower = build(a.seed, a.arm, a.r13)
    before = frozen_digest(tower)
    log = a.cache / f'train-{a.arm}-{a.seed}.jsonl'
    trainer = train.Trainer(tower, a.seed, rows=a.rows, log=log)
    started = time.time()
    history = a.cache / f'battery-{a.arm}-{a.seed}.json'
    seen = json.loads(history.read_text()) if history.exists() else {}
    for stage in train.plan(a.scale):
        done = a.cache / f'{a.arm}-{a.seed}-{stage.name}.pt'
        if done.exists():
            trainer.load(torch.load(done, map_location='cpu', weights_only=False))
            continue
        partial = a.cache / f'{a.arm}-{a.seed}-{stage.name}.partial.pt'
        trainer.run(stage, checkpoint=partial, every=500)
        partial.rename(done)
        seen[stage.name] = {'seconds': round(time.time() - started, 1), 'step': trainer.step,
                            'battery': battery(tower, a.seed)}
        history.write_text(json.dumps(seen, indent=1))
    trainer.save(checkpoint(a.cache, a.arm, a.seed))
    info = {'arm': a.arm, 'seed': a.seed, 'scale': a.scale, 'steps': trainer.step,
            'seconds': round(time.time() - started, 1), 'parameters': banks19.ownership(tower.relational.r19),
            'config': tower.relational.r19.cfg.to_dict(), 'relabel_rate': trainer.relabel_rate,
            'r13_checkpoint': r13_path(a.r13, a.seed).name,
            'r13_sha256': hashlib.sha256(r13_path(a.r13, a.seed).read_bytes()).hexdigest(),
            'frozen_sha256': before, 'frozen_unchanged': frozen_digest(tower) == before,
            'checkpoint_sha256': hashlib.sha256(checkpoint(a.cache, a.arm, a.seed).read_bytes()).hexdigest()}
    (a.cache / f'{a.arm}-{a.seed}.train.json').write_text(json.dumps(info, indent=1))
    print('done', a.arm, a.seed, info['seconds'], 's')
    return 0


def cmd_evaluate(a) -> int:
    import numpy as np
    torch.set_num_threads(1)
    tower = load(a.cache, a.arm, a.seed, a.r13)
    suite, split = suite_of(a.suite)
    if a.entries:
        suite = {k: suite[k] for k in a.entries.split(',')}
    started = time.time()
    report, raw = evaluate.entries(tower, suite, a.seed, split, mode=a.mode)
    out = {'arm': a.arm, 'seed': a.seed, 'split': split, 'mode': a.mode, 'entries': report,
           'seconds': round(time.time() - started, 1)}
    stem = f'{a.arm}-{a.seed}-{split}-{a.suite}' + ('' if a.mode == 'autonomous' else f'-{a.mode}')
    (a.cache / f'{stem}.json').write_text(json.dumps(out, sort_keys=True))
    flat = {f'{e}/{k}': v for e, rec in raw.items() for k, v in rec.items()}
    np.savez_compressed(a.cache / f'{stem}.npz', **flat)
    print(stem, out['seconds'], 's')
    return 0


def cmd_interventions(a) -> int:
    """The matrix (every intervention over the intervention entries, ``--rows`` rows) and, at the full entry rows,
    the cases the carried-forward gates read (their records are kept, so differences are paired with ``full``)."""
    import numpy as np
    torch.set_num_threads(1)
    tower = load(a.cache, a.arm, a.seed, a.r13)
    suite, split = suite_of('full')
    out = {'arm': a.arm, 'seed': a.seed, 'split': split, 'rows': a.rows, 'entries': {}, 'gate_cases': {}, 'seconds': {}}
    import r16_experiments as r16
    native = evaluate.native_evaluate

    def keep(summary):
        return {k: summary[k] for k in ('correct', 'joint', 'engaged', 'resolved', 'operand_selection')}
    episodes = {name: suite[name](a.seed, split) for name in INTERVENTION_ENTRIES}
    for label, options in INTERVENTIONS.items():
        started = time.time()
        for name in INTERVENTION_ENTRIES:
            parts, graph = [], 0
            for ep in episodes[name]:
                ep = r16._first(ep, a.rows)
                parts.append(evaluate.records(tower, ep, graph0=graph, **options))
                graph += ep.rows()
            out['entries'].setdefault(name, {})[label] = keep(native.summarize(native.merge(parts), ci=False))
        out['seconds'][label] = round(time.time() - started, 1)
        print(label, out['seconds'][label], flush=True)
    records = {}
    for label, entries in GATE_CASES.items():
        for name in entries:
            report, raw = evaluate.entries(tower, {name: suite[name]}, a.seed, split, ci=False, **INTERVENTIONS[label])
            out['gate_cases'].setdefault(label, {})[name] = keep(report[name])
            records.update({f'{label}/{name}/{k}': v for k, v in raw[name].items()})
        print('gate', label, flush=True)
    (a.cache / f'{a.arm}-{a.seed}-interventions.json').write_text(json.dumps(out, sort_keys=True))
    np.savez_compressed(a.cache / f'{a.arm}-{a.seed}-interventions.npz', **records)
    return 0


def cmd_localize(a) -> int:
    torch.set_num_threads(1)
    tower = load(a.cache, a.arm, a.seed, a.r13)
    suite, split = suite_of(a.suite)
    import r16_experiments as r16
    totals, out = collections.Counter(), {'arm': a.arm, 'seed': a.seed, 'split': split, 'entries': {}}
    for name, make in suite.items():
        entry = {'scored': 0, 'failed': 0, 'categories': collections.Counter(), 'examples': []}
        for ep in make(a.seed, split):
            result = localize.localize(tower, r16._first(ep, a.rows), examples=2)
            entry['scored'] += result['scored']
            entry['failed'] += result['failed']
            entry['categories'].update(result['categories'])
            entry['examples'] = (entry['examples'] + result['examples'])[:2]
        totals.update(entry['categories'])
        entry['categories'] = dict(entry['categories'])
        out['entries'][name] = entry
    out['totals'] = dict(totals.most_common())
    (a.cache / f'{a.arm}-{a.seed}-{split}-localize.json').write_text(json.dumps(out, indent=1))
    print(json.dumps(out['totals']))
    return 0


def cmd_diagnose(a) -> int:
    """Routing (A), termination (E) and state-evolution (F) diagnostics over the screen suite."""
    torch.set_num_threads(1)
    tower = load(a.cache, a.arm, a.seed, a.r13)
    suite, split = suite_of('screen')
    from elpis_unified.dispatch.banks import OPS
    total = None
    drift: dict = {}
    for name, make in suite.items():
        if name in UNLABELLED:
            continue
        for ep in make(a.seed, split):
            d = localize.diagnose(tower, ep)
            for k, (norm, cos, count) in d.pop('state_drift').items():
                old = drift.get(k, [0.0, 0.0, 0])
                drift[k] = [old[0] + norm * count, old[1] + cos * count, old[2] + count]
            if total is None:
                total = d
            else:
                for key, value in d.items():
                    total[key] = (torch.tensor(total[key]) + torch.tensor(value)).tolist()
    confusion = torch.tensor(total.pop('confusion'))
    per_op = {OPS[i]: {'labelled': int(confusion[i].sum()), 'recall': round(float(confusion[i, i]) /
                       max(1, int(confusion[i].sum())), 4), 'precision': round(float(confusion[i, i]) /
                       max(1, int(confusion[:, i].sum())), 4)} for i in range(len(OPS)) if confusion[i].sum() > 0}
    needed, unneeded, missed = total['engaged_needed'], total['engaged_unneeded'], total['missed_needed']
    out = {'arm': a.arm, 'seed': a.seed, 'split': split, **total, 'operations': list(OPS),
           'confusion': confusion.tolist(), 'per_operation': per_op,
           'initial_operation_accuracy': round(total['first_correct'] / max(1, total['first_total']), 4),
           'engagement_precision': round(needed / max(1, needed + unneeded), 4),
           'engagement_recall': round(needed / max(1, needed + missed), 4),
           'illegal_argmax_rate': round(total['illegal_argmax'] / max(1, total['events']), 5),
           'state_drift_by_event': {k: {'mean_step_norm': round(v[0] / v[2], 4), 'mean_cosine': round(v[1] / v[2], 4),
                                        'rows': v[2]} for k, v in sorted(drift.items())}}
    (a.cache / f'{a.arm}-{a.seed}-diagnose.json').write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in ('initial_operation_accuracy', 'engagement_precision', 'engagement_recall',
                                          'illegal_argmax_rate')}))
    return 0


TRACE_ENTRIES = ('r13_local', 'r14_register_lookup', 'tchain_d4', 'equal', 'accum_d3', 'movedq', 'again',
                 'tchain_missing', 'r14_delayed')


def cmd_traces(a) -> int:
    """One question per probe: every transaction up to it, its operations, answer and target (autonomous)."""
    torch.set_num_threads(1)
    tower = load(a.cache, a.arm, a.seed, a.r13)
    suite, split = suite_of('full')
    import r16_experiments as r16
    from elpis_unified.dispatch.banks import CANDIDATES, OPS
    out = {'arm': a.arm, 'seed': a.seed, 'split': split, 'traces': {}}
    for name in TRACE_ENTRIES:
        ep = r16._first(suite[name](a.seed, split)[0], 1)
        env = evaluate.run(tower, ep)
        asked = ep.mask[0].nonzero()[:, 0]
        question = int(asked[1 if name == 'again' and len(asked) > 1 else 0])   # 'again': the repeated ask
        rows = []
        for t in range(question + 1):
            ops = [OPS[o] for o in env.ops_log[t].tolist() if o >= 0]
            item = {'position': t, 'byte': int(ep.x[0, t]), 'operations': ops, 'answer': int(env.answer[t])}
            if 'act' in ops and int(env.source[t]) >= 0:
                k = int(env.source[t])
                item['answer_source'] = CANDIDATES[k] if k < len(CANDIDATES) else 'computed'
            reads = int(env.reads[t])
            if reads:
                item['queries'] = [env.keys_log[t, j].tolist() for j in range(reads)]
            rows.append(item)
        out['traces'][name] = {'family': ep.family, 'question_position': question, 'target': int(ep.y[0, question]),
                               'status': int(ep.status[0, question]), 'transactions': rows}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1) + '\n')
    print('traces', len(out['traces']))
    return 0


def cmd_refinements(a) -> int:
    """Native APRA calls and repeated refinement at 1, 2, 4, 8 and 16 hops (counted chains; the count byte is
    visible). Autonomous and with supplied operations (the arguments stay learned)."""
    torch.set_num_threads(1)
    tower = load(a.cache, a.arm, a.seed, a.r13)
    suite, split = suite_of('full')
    import r16_experiments as r16
    from elpis_unified.dispatch.banks import OBSERVE, REFINE, REVISE
    out = {'arm': a.arm, 'seed': a.seed, 'split': split, 'rows': a.rows, 'hops': {},
           'note': 'every retrieval is a resident HARP query (no paging or result cache in R19)'}
    for hops in (1, 2, 4, 8, 16):
        ep = r16._first(suite[f'counted_c{hops}'](a.seed, split)[0], a.rows)
        cell = {}
        for mode in ('autonomous', 'supplied_ops'):
            env = evaluate.run(tower, ep, mode=mode)
            rows = ep.mask.reshape(-1).nonzero()[:, 0]
            right = (env.answer[rows] == ep.y.reshape(-1)[rows]) & (env.outcome[rows] == 0)
            refine = (env.ops_log[rows] == REFINE).sum(1)
            cell[mode] = {'correct': round(float(right.float().mean()), 4),
                          'refinements_per_question': round(float(refine.float().mean()), 3),
                          'max_refinements': int(refine.max()),
                          'observations_per_question': round(float((env.ops_log[rows] == OBSERVE).sum(1).float().mean()), 3),
                          'revisions_per_question': round(float((env.ops_log[rows] == REVISE).sum(1).float().mean()), 3),
                          'events_per_question': round(float(env.events[rows].float().mean()), 3),
                          'native_calls': dict(env.calls), 'committed_bytes': int((env.outcome == 0).sum())}
        out['hops'][str(hops)] = cell
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1) + '\n')
    print(json.dumps({h: v['autonomous']['correct'] for h, v in out['hops'].items()}))
    return 0


def cmd_overfit(a) -> int:
    """R19 section 13: 32 episodes per family, annealed supervision, autonomous score on the same episodes."""
    torch.set_num_threads(1)
    names = a.families.split(',') if a.families else list(OVERFIT)
    out = {'seed': a.seed, 'steps': a.steps, 'episodes_per_family': 32, 'families': {}}
    for name in names:
        family = OVERFIT[name]
        tower = build(a.seed, r13=a.r13)
        trainer = train.Trainer(tower, a.seed, relabel_rate=0.0)
        fixed = [train.episode_of(family, a.seed, 8, 2, k) for k in range(4)]
        started = time.time()
        for i in range(a.steps):
            trainer.train_step(fixed[i % 4], max(0.0, 1.0 - 1.5 * i / a.steps))
        scored = failed = 0
        categories, examples = collections.Counter(), []
        for ep in fixed:
            result = localize.localize(tower, ep, examples=2)
            scored += result['scored']
            failed += result['failed']
            categories.update(result['categories'])
            examples = (examples + result['examples'])[:2]
        out['families'][name] = {'family': family, 'scored': scored, 'correct': scored - failed,
                                 'first_divergence': dict(categories), 'examples': examples,
                                 'seconds': round(time.time() - started, 1)}
        print(name, f'{scored - failed}/{scored}', dict(categories), flush=True)
        if a.out:
            a.out.parent.mkdir(parents=True, exist_ok=True)
            a.out.write_text(json.dumps(out, indent=1) + '\n')
    return 0


def cmd_isolation(a) -> int:
    torch.set_num_threads(1)
    tower = build(a.seed)
    report = isolation.run(tower, a.seed, warm_steps=a.steps)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(report, indent=1) + '\n')
    print(json.dumps({n: c['pass'] for n, c in report['cases'].items()}),
          'resume', report['checkpoint_resume']['pass'], 'pass', report['pass'])
    return 0 if report['pass'] else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='command', required=True)
    for name in ('train', 'evaluate', 'interventions', 'localize', 'diagnose', 'traces', 'refinements', 'overfit',
                 'isolation'):
        p = sub.add_parser(name)
        p.add_argument('--seed', type=int, default=7)
        p.add_argument('--arm', default='base', choices=sorted(ARMS))
        p.add_argument('--cache', type=Path, default=Path('r19-cache'))
        p.add_argument('--out', type=Path)
        p.add_argument('--r13', type=Path, required=name != 'isolation')
    for name, p in sub.choices.items():
        if name == 'train':
            p.add_argument('--scale', type=float, default=1.0)
            p.add_argument('--rows', type=int, default=8)
        if name in ('evaluate', 'localize'):
            p.add_argument('--suite', default='screen', choices=('screen', 'full', 'sealed'))
        if name == 'evaluate':
            p.add_argument('--mode', default='autonomous', choices=sorted(evaluate.MODES))
            p.add_argument('--entries', default='')
        if name in ('interventions', 'localize', 'refinements'):
            p.add_argument('--rows', type=int, default=64)
        if name == 'overfit':
            p.add_argument('--steps', type=int, default=400)
            p.add_argument('--families', default='')
        if name == 'isolation':
            p.add_argument('--steps', type=int, default=24)
    args = ap.parse_args(argv)
    return {'train': cmd_train, 'evaluate': cmd_evaluate, 'interventions': cmd_interventions,
            'localize': cmd_localize, 'diagnose': cmd_diagnose, 'traces': cmd_traces, 'refinements': cmd_refinements,
            'overfit': cmd_overfit,
            'isolation': cmd_isolation}[args.command](args)


if __name__ == '__main__':
    raise SystemExit(main())
