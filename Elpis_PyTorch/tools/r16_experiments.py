"""R16 experiments: train an arm with stage checkpoints and a capability battery, evaluate it, run interventions.

python -B tools/r16_experiments.py run ARM SEED --cache DIR --r13 DIR [--scale S]     # train (resumes)
python -B tools/r16_experiments.py eval ARM SEED --cache DIR --r13 DIR [--suite full]
python -B tools/r16_experiments.py interventions ARM SEED --cache DIR --r13 DIR
python -B tools/r16_experiments.py batch --runs ARM:SEED,... --jobs 4 --do run,eval --cache DIR --r13 DIR [--scale S]

``--r13`` holds the R13 compact checkpoints ``compact_cost_0.05-{seed}.pt`` (evidence/R13 reproduction); R16
keeps them unchanged as the direct path.
"""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / 'src')]

from elpis_unified import TowerConfig, UnifiedTower                             # noqa: E402
from elpis_unified.native import engine, evaluate, tasks, train                 # noqa: E402
from elpis_unified.native.interfaces import BUDGETS, NativeConfig, attach       # noqa: E402
from elpis_unified.relational import RelationalConfig                           # noqa: E402

ARMS = {
    'native': {},
    'joint': {'plan': 'joint'},
    'anchored': {'config': {'apra': 'anchored'}},
    'recursive': {'config': {'apra': 'recursive'}},
    'gated': {'config': {'apra': 'gated'}},
    'interpretation': {'config': {'apra': 'interpretation'}},
    'compact': {'config': BUDGETS['compact']},
    'expanded': {'config': BUDGETS['expanded']},
    'large': {'config': BUDGETS['large']},
    'xl': {'config': BUDGETS['xl']},
    'slots2': {'config': {'slots': 2}},
    'slots8': {'config': {'slots': 8}},
    'depth4': {'depth': 4},
    'modulo': {'config': {'addressing': 'modulo'}},
    'joint_forced': {'plan': 'joint', 'teacher': (1.0, 1.0)},
    'joint_self': {'plan': 'joint', 'teacher': (0.0, 0.0)},
    'joint_answer': {'plan': 'joint', 'losses': ('answer', 'engage')},
    'joint_cf': {'plan': 'joint', 'credit': 'counterfactual'},
    'c_all': {'plan': 'corrective'},                                  # PROTOCOL_AMENDMENT_1
    'c_compute': {'plan': 'corrective', 'fixes': ('compute',)},
    'c_memory': {'plan': 'corrective', 'fixes': ('memory',)},
    'c_sampling': {'plan': 'corrective', 'fixes': ('replay', 'adaptive')},
    'c_depth4': {'plan': 'corrective', 'depth': 4},
    'c_joint': {'plan': 'joint', 'matched': 'c_all'},
    'c_all2': {'plan': 'corrective', 'fixes': train.ROUND2},          # PROTOCOL_AMENDMENT_2
    'c2_depth4': {'plan': 'corrective', 'fixes': train.ROUND2, 'depth': 4},
    'c2_joint': {'plan': 'joint', 'matched': 'c_all2'},
    'c_preserve': {'plan': 'corrective', 'fixes': train.ROUND4},      # PROTOCOL_AMENDMENT_5
    'c_all3': {'plan': 'corrective', 'fixes': train.ROUND3, 'config': {'counter': True}},    # PROTOCOL_AMENDMENT_3
    'c3_depth4': {'plan': 'corrective', 'fixes': train.ROUND3, 'config': {'counter': True}, 'depth': 4},
    'c3_joint': {'plan': 'joint', 'matched': 'c_all3', 'config': {'counter': True}},
}


def build(seed: int, config: NativeConfig, r13: Path):
    tower = UnifiedTower(TowerConfig(seed=seed, relational=RelationalConfig(dense_hidden=64)))
    path = r13 / f'compact_cost_0.05-{seed}.pt'
    tower.relational.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    attach(tower, config)
    tower.set_mode(False)
    return tower, {'r13_checkpoint': path.name, 'r13_sha256': hashlib.sha256(path.read_bytes()).hexdigest()}


def stages_of(arm: str, scale: float) -> tuple:
    spec = ARMS[arm]
    if spec.get('plan') == 'corrective':
        stages = train.corrective_plan(scale, spec.get('fixes', train.FIXES))
    elif spec.get('plan') == 'joint':
        stages = train.joint_plan(scale)
    else:
        stages = train.plan(scale)
    if 'matched' in spec:            # joint from scratch with the corrective updates, loss and sampling
        total = sum(st.steps for st in stages_of(spec['matched'], scale))
        half = dict(owners=train.ALL_OWNERS, losses=train.ALL_LOSSES + ('compute',), mix=train.ALL, adaptive=True)
        stages = (train.Stage('joint_anneal', int(total * 0.6), teacher=(1.0, 0.0), **half),
                  train.Stage('joint_auto', total - int(total * 0.6), teacher=(0.0, 0.0), lr_end=0.1, **half))
    if 'depth' in spec:
        stages = tuple(dataclasses.replace(s, depth=min(s.depth, spec['depth'])) for s in stages)
    if 'teacher' in spec:
        stages = tuple(dataclasses.replace(s, teacher=spec['teacher']) for s in stages)
    if 'credit' in spec:
        stages = tuple(dataclasses.replace(s, credit=spec['credit']) for s in stages)
    if 'losses' in spec:
        stages = tuple(dataclasses.replace(s, losses=spec['losses']) for s in stages)
    return stages


def checkpoint(cache: Path, arm: str, seed: int) -> Path:
    return cache / f'{arm}-{seed}.pt'


def load(cache: Path, arm: str, seed: int, r13: Path):
    payload = torch.load(checkpoint(cache, arm, seed), map_location='cpu', weights_only=False)
    tower, info = build(seed, NativeConfig(**payload['config']), r13)
    named = dict(tower.named_parameters())
    with torch.no_grad():
        for n, v in payload['native'].items():
            named['relational.native.' + n].copy_(v)
    tower.set_mode(False)
    for p in tower.parameters():
        p.requires_grad_(False)
    tower.authority.capture()
    return tower, {**info, 'checkpoint': checkpoint(cache, arm, seed).name, 'step': payload['step'],
                   'config': payload['config']}


# ------------------------------------------------------------------ entries
def native_entry(family: str, index: int, rows: int = 256, **options):
    return lambda seed, split: [tasks.make(family, tasks.episode_seed(seed, split, 1000 * index + 7), rows,
                                           **options)]


def battery_entries() -> dict:
    """Small probes, one per capability, measured after every stage."""
    one = lambda family, index, **kw: native_entry(family, index, 64, questions=1, **kw)          # noqa: E731
    return {'lookup': native_entry('lookup', 1, 64), 'chain': native_entry('chain', 2, 64), 'chase_d4': one('chase', 3, depths=(4,),
                                                                                  symbols=False),
            'tchain_d4': one('tchain', 4, depths=(4,)), 'counted_c6': one('counted', 5, counts=(6,)),
            'missing': one('tchain', 6, variant='missing'), 'register_lookup': native_entry('register_lookup', 7, 64),
            'live': native_entry('held', 8, 64, role='live'), 'snapshot': native_entry('held', 9, 64, role='snapshot'),
            'assoc4': native_entry('assoc', 10, 64, load=4), 'equal': one('equal', 11), 'sum': one('sum', 12),
            'accum': one('accum', 13), 'movedq': one('movedq', 14), 'works': one('relation', 15, questions_=('works',),
                                                                                  symbols=False),
            'multi': one('multi', 16), 'local': native_entry('local', 17, 16)}


def full_entries() -> dict:
    """The evaluation battery: every graph independent (one question per row)."""
    import r15_evaluation as r15e
    out = {}
    for name, build_entry in r15e.full_entries().items():
        out[name] = (lambda b: lambda seed, split: [tasks.convert(e) for e in b(seed, split)])(build_entry)
    one = lambda family, index, **kw: native_entry(family, index, 256, questions=1, **kw)        # noqa: E731
    i = 200
    for d in (1, 2, 3, 4, 6, 8, 12, 16):
        out[f'tchain_d{d}'] = one('tchain', i + d, depths=(d,))
        out[f'counted_c{d}'] = one('counted', i + 20 + d, counts=(d,))
    out['chase_d6'] = one('chase', 260, depths=(6,), symbols=False)
    out['walk_c6'] = one('walk', 261, counts=(6,), cycle=8, symbols=False)
    for variant, name in (('missing', 'tchain_missing'), ('loop', 'tchain_loop'), ('long', 'tchain_long')):
        out[name] = one('tchain', 262 + len(name), variant=variant, depths=(1, 2, 3, 4))
    for k, family in enumerate(('equal', 'larger', 'sum', 'three', 'select', 'shared', 'negq', 'inverse', 'movedq',
                                'conflict')):
        out[family] = one(family, 300 + k)
    for d in (2, 3, 4):
        out[f'accum_d{d}'] = one('accum', 320 + d, depths=(d,))
    for d in (1, 2, 3):
        out[f'multi_d{d}'] = one('multi', 330 + d, depths=(d,))
    out['tchain_unseen'] = one('tchain', 340, depths=(2, 3, 4), names=tasks.UNSEEN)
    out['equal_unseen'] = one('equal', 341, names=tasks.UNSEEN)
    out['multi_unseen'] = one('multi', 342, names=tasks.UNSEEN)
    for edit in ('relevant', 'irrelevant'):
        out[f'tchain_base_{edit}'] = one('tchain', 350, depths=(2, 3))
        out[f'tchain_{edit}'] = one('tchain', 350, depths=(2, 3), edit=edit)
    return out


def calibration_entries() -> dict:
    """The selection set on development graphs (64 per entry)."""
    keep = ('r13_local', 'r13_lookup', 'r13_chain', 'r13_register', 'r13_temporal', 'r14_register_lookup',
            'r14_delayed', 'r14_erase', 'r14_overwrite', 'r14_assoc4', 'r14_retain128', 'live', 'snapshot',
            'chase_d2', 'chase_d8', 'walk_c4', 'works', 'redirect', 'tchain_d4', 'tchain_d8', 'tchain_missing',
            'counted_c6', 'equal', 'sum', 'larger', 'shared', 'negq', 'accum_d3', 'movedq', 'multi_d2', 'conflict',
            'select', 'inverse', 'unresolved_loop', 'join')
    full = full_entries()
    out = {}
    for name in keep:
        out[name] = (lambda b: lambda seed, split: [_first(e, 64) for e in b(seed, split)])(full[name])
    return out


def _first(ep, rows: int):
    """The first ``rows`` rows of an episode."""
    if ep.rows() <= rows:
        return ep
    values = {}
    for f in dataclasses.fields(ep):
        v = getattr(ep, f.name)
        if torch.is_tensor(v) and v.dim() and len(v) == ep.rows():
            v = v[:rows]
        elif isinstance(v, dict):
            v = {k: (t[:rows] if torch.is_tensor(t) else t) for k, t in v.items()}
        values[f.name] = v
    return type(ep)(**values)


def evaluate_entries(tower, entries: dict, seed: int, split: str, *, opt=engine.Options(), ci: bool = True,
                     control: bool = True) -> tuple:
    report, raw = {}, {}
    for name, make in entries.items():
        recs = []
        for k, ep in enumerate(make(seed, split)):
            recs.append(evaluate.records(tower, ep, opt, graph0=100_000 * k, control=control))
        rec = evaluate.merge(recs)
        report[name] = evaluate.summarize(rec, ci=ci)
        raw.update({f'{name}/{k}': v for k, v in rec.items() if isinstance(v, np.ndarray)})
    return report, raw


def battery(tower, seed: int) -> dict:
    report, _ = evaluate_entries(tower, battery_entries(), seed, 'dev', ci=False)
    return {k: [v.get('correct'), v.get('joint'), v.get('operand_selection')] for k, v in report.items()}


# ------------------------------------------------------------------ commands
def stage_checkpoint(trainer, cache: Path, arm: str, seed: int, stage: str) -> dict:
    """The stage's native weights, saved and read back exactly."""
    path = cache / f'{arm}-{seed}-{stage}.pt'
    native = {n: p.detach().clone() for n, p in trainer.named}
    torch.save({'native': native, 'step': trainer.step_count}, path)
    back = torch.load(path, map_location='cpu', weights_only=False)['native']
    return {'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
            'reloads_exactly': all(torch.equal(back[n], v) for n, v in native.items())}


def run(arm: str, seed: int, cache: Path, r13: Path, scale: float) -> dict:
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    config = NativeConfig(**ARMS[arm].get('config', {}))
    tower, info = build(seed, config, r13)
    trainer = train.Trainer(tower, stages_of(arm, scale), seed)
    state = cache / f'{arm}-{seed}.state.pt'
    report = {'arm': arm, 'seed': seed, 'scale': scale, **info, 'config': config.to_dict(),
              'stages': [dataclasses.asdict(s) for s in trainer.stages], 'curve': [], 'battery': {}, 'seconds': 0.0}
    log = cache / f'{arm}-{seed}.train.json'
    if state.exists():
        trainer.load_state_dict(torch.load(state, map_location='cpu', weights_only=False))
        report = json.loads(log.read_text())
    started, recent = time.perf_counter(), []
    every = max(1, trainer.total // 40)
    while trainer.step_count < trainer.total:
        metrics = trainer.step()
        recent.append(metrics)
        done = trainer.stage_done()
        if done or trainer.step_count % every == 0:
            keys = sorted({k for m in recent for k, v in m.items() if isinstance(v, float)})
            report['curve'].append({'step': trainer.step_count, 'stage': recent[-1]['stage'],
                                    **{k: round(sum(m.get(k, 0.0) for m in recent) / sum(k in m for m in recent), 4)
                                       for k in keys}})
            recent = []
        if done or trainer.step_count % max(every * 4, 1) == 0:
            if done:
                for p in tower.parameters():
                    p.requires_grad_(False)
                report['battery'][done] = battery(tower, seed)
                report.setdefault('stage_checkpoints', {})[done] = stage_checkpoint(trainer, cache, arm, seed, done)
            report['seconds'] = round(report['seconds'] + time.perf_counter() - started, 1)
            started = time.perf_counter()
            torch.save(trainer.state_dict(), state)
            log.write_text(json.dumps(report, sort_keys=True))
            print(arm, seed, trainer.step_count, trainer.total, done or '', flush=True)
    payload = trainer.state_dict()
    payload.pop('optimizer')
    torch.save(payload, checkpoint(cache, arm, seed))
    report['frozen'] = trainer.frozen_conservation()
    report['checkpoint_sha256'] = hashlib.sha256(checkpoint(cache, arm, seed).read_bytes()).hexdigest()
    log.write_text(json.dumps(report, sort_keys=True))
    state.unlink(missing_ok=True)
    return report


def evaluate_run(arm: str, seed: int, cache: Path, r13: Path, suite: str, split: str) -> None:
    torch.set_num_threads(1)
    tower, info = load(cache, arm, seed, r13)
    entries = full_entries() if suite == 'full' else calibration_entries()
    started = time.perf_counter()
    report, raw = evaluate_entries(tower, entries, seed, split)
    out = {'arm': arm, 'seed': seed, 'split': split, **info, 'entries': report,
           'seconds': round(time.perf_counter() - started, 1)}
    stem = f'{arm}-{seed}-{split}-{suite}'
    (cache / f'{stem}.json').write_text(json.dumps(out, sort_keys=True))
    np.savez_compressed(cache / f'{stem}.npz', **raw)
    print(stem, out['seconds'], 's', flush=True)


def direct_run(seed: int, cache: Path, r13: Path, suite: str, split: str) -> None:
    """The direct path alone (R13 unchanged) on the same entries: the paired preservation reference."""
    torch.set_num_threads(1)
    tower, info = build(seed, NativeConfig(), r13)
    for p in tower.parameters():
        p.requires_grad_(False)
    entries = full_entries() if suite == 'full' else calibration_entries()
    report, raw = evaluate_entries(tower, {k: v for k, v in entries.items() if k.startswith('r1')}, seed, split,
                                   control=False)
    stem = f'direct-{seed}-{split}-{suite}'
    (cache / f'{stem}.json').write_text(json.dumps({'seed': seed, **info, 'entries': report}, sort_keys=True))
    np.savez_compressed(cache / f'{stem}.npz', **raw)
    print(stem, flush=True)


def intervention_plan() -> dict:
    """name -> (engine options, entries)."""
    o = engine.options
    deep = ('tchain_d4', 'tchain_d8', 'tchain_d16', 'chase_d4', 'chase_d8', 'chase_d16', 'walk_c4')
    compose = ('equal', 'sum', 'shared', 'conflict', 'join')
    memory = ('r14_register_lookup', 'r14_delayed', 'live', 'snapshot', 'r14_assoc4')
    return {
        'no_memory': (o(no_memory=True), memory + ('tchain_d4',)),
        'no_slots': (o(no_slots=True), compose + ('negq',)),
        'no_feedback': (o(no_feedback=True), ('movedq', 'redirect', 'tchain_d4')),
        'no_apra': (o(no_apra=True), ('accum_d3', 'tchain_d4', 'movedq', 'sum')),
        'anchored': (o(apra='anchored'), ('accum_d3', 'tchain_d4', 'movedq', 'sum')),
        'no_evidence': (o(no_evidence=True), ('tchain_d4', 'chase_d4', 'equal', 'sum')),
        'ranking_only': (o(verify_ties=False), ('multi_d2', 'multi_d3', 'tchain_d4')),
        'supplied_count': (o(supplied_count=True), deep),
        'oracle_engage': (o(oracle=('engage',)), ('r13_local', 'tchain_d4')),
        'oracle_memory': (o(oracle=('memory',)), memory),
        'oracle_ops': (o(oracle=('ops',)), deep + ('movedq',) + compose),
        'oracle_keys': (o(oracle=('keys',)), deep + ('movedq',) + compose),
        'oracle_output': (o(oracle=('output',)), deep + compose),
        'oracle_status': (o(oracle=('status',)), deep + ('movedq',)),
        'oracle_supported': (o(oracle=('engage', 'memory', 'ops', 'keys', 'status')),
                             ('equal', 'sum', 'larger', 'join', 'negq', 'three', 'shared')),
        'oracle_all': (o(oracle=('engage', 'memory', 'ops', 'keys', 'output', 'status')),
                       deep + compose + ('movedq',)),
    }


def interventions(arm: str, seed: int, cache: Path, r13: Path) -> None:
    torch.set_num_threads(1)
    tower, info = load(cache, arm, seed, r13)
    entries = full_entries()
    report, raw = {'arm': arm, 'seed': seed, **info, 'interventions': {}}, {}
    for label, (opt, names) in intervention_plan().items():
        report['interventions'][label], values = evaluate_entries(tower, {n: entries[n] for n in names}, seed,
                                                                  'test', opt=opt)
        raw.update({f'{label}/{k}': v for k, v in values.items()})
    (cache / f'{arm}-{seed}-interventions.json').write_text(json.dumps(report, sort_keys=True))
    np.savez_compressed(cache / f'{arm}-{seed}-interventions.npz', **raw)
    print(arm, seed, 'interventions', flush=True)


def batch(args) -> int:
    """Run ``--do`` steps for each ``arm:seed`` in ``--jobs`` processes; finished outputs are skipped."""
    runs = [r.split(':') for r in args.runs.split(',')]
    logs = args.cache / 'logs'
    logs.mkdir(parents=True, exist_ok=True)

    def command(arm, seed):
        steps = []
        for what in args.do.split(','):
            done = {'run': checkpoint(args.cache, arm, int(seed)),
                    'direct': args.cache / f'direct-{seed}-{args.split}-{args.suite}.json',
                    'eval': args.cache / f'{arm}-{seed}-{args.split}-{args.suite}.json',
                    'interventions': args.cache / f'{arm}-{seed}-interventions.json'}[what]
            if done.exists():
                continue
            line = [sys.executable, '-B', str(Path(__file__)), what, arm, seed, '--cache', str(args.cache),
                    '--r13', str(args.r13), '--scale', str(args.scale), '--suite', args.suite, '--split', args.split]
            steps.append(line)
        return steps

    pending = [(arm, seed, command(arm, seed)) for arm, seed in runs]
    active: list = []
    failed = 0
    while pending or active:
        while pending and len(active) < args.jobs:
            arm, seed, steps = pending.pop(0)
            if not steps:
                continue
            log = (logs / f'{arm}_{seed}.log').open('a')
            proc = subprocess.Popen(steps[0], stdout=log, stderr=subprocess.STDOUT)
            active.append((arm, seed, steps, proc, log, time.perf_counter()))
            print('start', arm, seed, steps[0][3], flush=True)
        time.sleep(5)
        for item in list(active):
            arm, seed, steps, proc, log, started = item
            code = proc.poll()
            if code is None:
                continue
            active.remove(item)
            print('done', arm, seed, steps[0][3], 'exit', code, round(time.perf_counter() - started), 's', flush=True)
            if code:
                failed += 1
            elif len(steps) > 1:
                proc = subprocess.Popen(steps[1], stdout=log, stderr=subprocess.STDOUT)
                active.append((arm, seed, steps[1:], proc, log, time.perf_counter()))
                print('start', arm, seed, steps[1][3], flush=True)
                continue
            log.close()
    return 1 if failed else 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command', choices=('run', 'eval', 'interventions', 'direct', 'batch'))
    parser.add_argument('arm', nargs='?')
    parser.add_argument('seed', nargs='?', type=int)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--r13', type=Path, required=True)
    parser.add_argument('--scale', type=float, default=1.0)
    parser.add_argument('--suite', default='full', choices=('full', 'calibration'))
    parser.add_argument('--split', default='test', choices=('dev', 'test', 'sealed'))
    parser.add_argument('--runs')
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--do', default='run,eval')
    args = parser.parse_args(argv)
    args.cache.mkdir(parents=True, exist_ok=True)
    if args.command == 'batch':
        return batch(args)
    if args.command == 'direct':
        direct_run(args.seed, args.cache, args.r13, args.suite, args.split)
    elif args.command == 'run':
        run(args.arm, args.seed, args.cache, args.r13, args.scale)
    elif args.command == 'eval':
        evaluate_run(args.arm, args.seed, args.cache, args.r13, args.suite, args.split)
    else:
        interventions(args.arm, args.seed, args.cache, args.r13)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
