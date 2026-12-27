"""R17 experiments: the arms of evidence/R17/PLAN.json on the R16 experiment tooling.

python -B tools/r17_experiments.py run ARM SEED --cache DIR --r13 DIR [--scale S]           # train (resumes)
python -B tools/r17_experiments.py eval ARM SEED --cache DIR --r13 DIR --suite screen|full|sealed
python -B tools/r17_experiments.py probe ARM SEED --family pick3|switchq --cache DIR --r13 DIR
python -B tools/r17_experiments.py interventions ARM SEED --cache DIR --r13 DIR
python -B tools/r17_experiments.py queue --queue FILE --jobs 4 --cache DIR --r13 DIR

A queue line is ``ARM SEED SCALE STEP[,STEP...]`` with steps run, screen, full, sealed, direct, probe:FAMILY and
interventions. The queue is re-read while running, so lines can be appended; finished outputs are skipped.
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

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'src')]

import r16_experiments as base                                                  # noqa: E402
import r17_training                                                             # noqa: E402
from elpis_unified import TowerConfig, UnifiedTower                             # noqa: E402
from elpis_unified.native import engine, evaluate, tasks, train                 # noqa: E402
from elpis_unified.native.interfaces import NativeConfig, attach                # noqa: E402
from elpis_unified.native.r17 import R17Config                                  # noqa: E402
from elpis_unified.relational import RelationalConfig                           # noqa: E402

PLAN = HERE.parent / 'evidence' / 'R17' / 'PLAN.json'
FRESH = tuple(range(0xC0, 0xC8)) + tuple(range(0xF1, 0x100))        # identities no earlier split contains
SEALED_OFFSET = 950_000
SCREEN_FULL = ('works', 'lives', 'owned', 'owner', 'register_chase', 'tchain_d16')
SCREEN_EXTRA = ('r14_register_chain', 'tchain_d12', 'multi_d3')


def plan() -> dict:
    return json.loads(PLAN.read_text())


def spec_of(arm: str) -> dict:
    return plan()['arms'][arm]


def r17_config(spec: dict) -> R17Config | None:
    return R17Config(**spec['r17']) if spec.get('r17') else None


def build(seed: int, r17: R17Config | None, r13: Path):
    tower = UnifiedTower(TowerConfig(seed=seed, relational=RelationalConfig(dense_hidden=64)))
    path = r13 / f'compact_cost_0.05-{seed}.pt'
    tower.relational.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    attach(tower, NativeConfig(), r17=r17)
    tower.set_mode(False)
    return tower, {'r13_checkpoint': path.name, 'r13_sha256': hashlib.sha256(path.read_bytes()).hexdigest()}


def stages_of(arm: str, scale: float) -> tuple:
    return base.stages_of('c2_joint' if spec_of(arm).get('plan') == 'joint' else 'c_all2', scale)


def trainer_of(arm: str, tower, seed: int, scale: float):
    stages = stages_of(arm, scale)
    if arm == 'parent':                                  # the R16 trainer itself, for exact parent parity
        return train.Trainer(tower, stages, seed)
    return r17_training.Trainer(tower, stages, seed, regime=spec_of(arm).get('regime'))


def checkpoint(cache: Path, name: str, seed: int) -> Path:
    return cache / f'{name}-{seed}.pt'


def load(cache: Path, name: str, seed: int, r13: Path):
    payload = torch.load(checkpoint(cache, name, seed), map_location='cpu', weights_only=False)
    r17 = R17Config(**payload['r17']) if payload.get('r17') else None
    tower, info = build(seed, r17, r13)
    named = dict(tower.named_parameters())
    with torch.no_grad():
        for n, v in payload['native'].items():
            named['relational.native.' + n].copy_(v)
    tower.set_mode(False)
    for p in tower.parameters():
        p.requires_grad_(False)
    tower.authority.capture()
    return tower, {**info, 'checkpoint': checkpoint(cache, name, seed).name, 'step': payload['step'],
                   'r17': payload.get('r17'), 'regime': payload.get('regime')}


def run(arm: str, seed: int, cache: Path, r13: Path, scale: float) -> dict:
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    r17 = r17_config(spec_of(arm))
    tower, info = build(seed, r17, r13)
    trainer = trainer_of(arm, tower, seed, scale)
    state = cache / f'{arm}-{seed}.state.pt'
    report = {'arm': arm, 'seed': seed, 'scale': scale, **info, 'r17': None if r17 is None else r17.to_dict(),
              'regime': spec_of(arm).get('regime'), 'stages': [dataclasses.asdict(s) for s in trainer.stages],
              'curve': [], 'battery': {}, 'seconds': 0.0}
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
                report['battery'][done] = base.battery(tower, seed)
                report.setdefault('stage_checkpoints', {})[done] = base.stage_checkpoint(trainer, cache, arm, seed, done)
            report['seconds'] = round(report['seconds'] + time.perf_counter() - started, 1)
            started = time.perf_counter()
            if isinstance(trainer, r17_training.Trainer):
                report.update({'preserved': trainer.preserved, 'preservation_skipped': trainer.skipped,
                               'muon_parameters': trainer.muon_parameters})
            torch.save(trainer.state_dict(), state)
            log.write_text(json.dumps(report, sort_keys=True))
            print(arm, seed, trainer.step_count, trainer.total, done or '', flush=True)
    payload = trainer.state_dict()
    payload.pop('optimizer')
    payload.pop('targets', None)
    payload['r17'], payload['regime'] = None if r17 is None else r17.to_dict(), spec_of(arm).get('regime')
    torch.save(payload, checkpoint(cache, arm, seed))
    report['frozen'] = trainer.frozen_conservation()
    report['native_parameters'] = report['frozen']['native_parameters']
    report['checkpoint_sha256'] = hashlib.sha256(checkpoint(cache, arm, seed).read_bytes()).hexdigest()
    log.write_text(json.dumps(report, sort_keys=True))
    state.unlink(missing_ok=True)
    return report


# ------------------------------------------------------------------ entries
def screen_entries() -> dict:
    full = base.full_entries()
    out = base.calibration_entries()
    for name in SCREEN_FULL:
        out[name] = full[name]
    for name in SCREEN_EXTRA:
        out[name] = (lambda b: lambda seed, split: [base._first(e, 64) for e in b(seed, split)])(full[name])
    return out


def _sealed(family: str, index: int, rows: int = 256, **options):
    return lambda seed, split: [tasks.make(family, seed * 1_000_000 + SEALED_OFFSET + 1000 * index + 7, rows,
                                           **options)]


def sealed_entries() -> dict:
    """New identities, depths and cycle sizes for the families that take them; new graphs for the rest."""
    one = lambda family, index, **kw: _sealed(family, index, questions=1, **kw)                # noqa: E731
    out = {}
    for d in (5, 7, 10, 14):
        out[f'tchain_d{d}'] = one('tchain', 100 + d, depths=(d,), names=FRESH)
    for d, cycle in ((5, 7), (7, 5), (11, 11)):
        out[f'counted_c{d}'] = one('counted', 120 + d, counts=(d,), cycle=cycle, names=FRESH)
    for variant, name in (('missing', 'tchain_missing'), ('loop', 'tchain_loop')):
        out[name] = one('tchain', 140 + len(name), variant=variant, depths=(1, 2, 3, 4), names=FRESH)
    for k, family in enumerate(('equal', 'sum', 'three', 'shared', 'select', 'negq', 'inverse', 'conflict')):
        out[family] = one(family, 160 + k, names=FRESH)
    for d in (3, 5):
        out[f'accum_d{d}'] = one('accum', 180 + d, depths=(d,), names=FRESH)
    out['movedq_d6'] = one('movedq', 190, depths=(6,), names=FRESH)
    out['multi_d3'] = one('multi', 191, depths=(3,), names=FRESH)
    out['pick3'] = one('pick3', 192, names=FRESH)
    out['switchq'] = one('switchq', 193, names=FRESH)
    for k, role in enumerate(('live', 'snapshot')):
        out[role] = _sealed('held', 200 + k, role=role)
    for k, name in enumerate(('works', 'lives', 'owner', 'owned')):
        out[name] = _sealed('relation', 210 + k, questions=1, questions_=(name,), symbols=False)
    out['register_chase'] = _sealed('register_chase', 220)
    out['r14_register_lookup'] = _sealed('register_lookup', 221)
    out['r14_delayed'] = _sealed('delayed', 222)
    out['join'] = _sealed('join', 223, questions=1)
    out['r13_local'] = _sealed('local', 224, 64)
    return out


def entries_of(suite: str) -> dict:
    return {'screen': screen_entries, 'full': base.full_entries, 'sealed': sealed_entries}[suite]()


def evaluate_run(name: str, seed: int, cache: Path, r13: Path, suite: str, split: str) -> None:
    torch.set_num_threads(1)
    tower, info = load(cache, name, seed, r13)
    started = time.perf_counter()
    report, raw = base.evaluate_entries(tower, entries_of(suite), seed, split)
    out = {'arm': name, 'seed': seed, 'split': split, **info, 'entries': report,
           'seconds': round(time.perf_counter() - started, 1)}
    stem = f'{name}-{seed}-{split}-{suite}'
    (cache / f'{stem}.json').write_text(json.dumps(out, sort_keys=True))
    np.savez_compressed(cache / f'{stem}.npz', **raw)
    print(stem, out['seconds'], 's', flush=True)


# ------------------------------------------------------------------ probes: can the trained arm learn the family
PROBE_RETENTION = ('works', 'lives', 'register_chase', 'tchain_d8', 'r14_register_lookup', 'join', 'movedq', 'equal')


def probe(arm: str, seed: int, family: str, cache: Path, r13: Path) -> None:
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    spec = plan()['schedules']['probe']
    name = f'{arm}+{family}'
    if not checkpoint(cache, name, seed).exists():
        tower, _ = load(cache, arm, seed, r13)
        nat = tower.relational.native
        named = [(n[len('relational.native.'):], p) for n, p in tower.named_parameters()
                 if n.startswith('relational.native.')]
        for _, p in named:
            p.requires_grad_(True)
        optimizer = torch.optim.AdamW([p for _, p in named], lr=spec['lr'], weight_decay=0.0)
        updates, curve = spec['updates'], []
        for step in range(updates):
            fam = family if step % 2 == 0 else train.ALL[(step // 2) % len(train.ALL)]
            index = spec['seed_index'] + step
            ep = train.episode(fam, seed, 8, 6, index)
            teacher = spec['teacher'][0] + (spec['teacher'][1] - spec['teacher'][0]) * step / max(1, updates - 1)
            losses = engine.Losses()
            engine.run_episode(tower, ep, engine.Options(teacher=teacher, supervise=True,
                                                         seed=seed * 1_000_003 + index), losses)
            parts = [losses.mean(k) for k in train.ALL_LOSSES + ('compute',) if k in losses.items]
            optimizer.zero_grad(set_to_none=True)
            total = sum(parts)
            if torch.is_tensor(total) and total.requires_grad:
                total.backward()
                for _, p in named:
                    if p.grad is not None:
                        torch.nn.utils.clip_grad_norm_([p], 1.0)
                optimizer.step()
                if fam == family:
                    curve.append(float(total.detach()))
        payload = {'native': {n: p.detach().clone() for n, p in named}, 'step': updates,
                   'r17': None if getattr(nat, 'r17', None) is None else nat.r17.to_dict(),
                   'regime': {'probe': family, 'from': arm},
                   'curve': [round(sum(curve[i:i + 50]) / len(curve[i:i + 50]), 4) for i in range(0, len(curve), 50)]}
        torch.save(payload, checkpoint(cache, name, seed))
    tower, info = load(cache, name, seed, r13)
    full = base.full_entries()
    entries = {family: base.native_entry(family, 340 if family == 'pick3' else 341, questions=1),
               **{k: full[k] for k in PROBE_RETENTION if k in full}}
    report, raw = base.evaluate_entries(tower, entries, seed, 'dev')
    if family == 'switchq':
        for label in ('payload_zero', 'payload_shuffled', 'counter_hidden', 'revise_removed'):
            extra, values = base.evaluate_entries(tower, {'switchq': entries['switchq'], 'movedq': full['movedq']},
                                                  seed, 'dev', opt=engine.options(ablate=(label,)))
            report.update({f'{label}/{k}': v for k, v in extra.items()})
            raw.update({f'{label}/{k}': v for k, v in values.items()})
    stem = f'{name}-{seed}-dev-probe'
    (cache / f'{stem}.json').write_text(json.dumps({'arm': name, 'seed': seed, **info, 'entries': report},
                                                   sort_keys=True))
    np.savez_compressed(cache / f'{stem}.npz', **raw)
    print(stem, flush=True)


# ------------------------------------------------------------------ causal removals
def removals(r17: dict | None) -> dict:
    """R16 interventions plus, for every R17 adapter the arm has, its removal."""
    o = engine.options
    compose = ('works', 'lives', 'owned', 'owner', 'register_chase', 'tchain_d12', 'tchain_d16', 'equal', 'join', 'accum_d3')
    out = dict(base.intervention_plan())
    if r17:
        active = [a for a, on in (('composer_z', r17.get('composer_z') != 'none'),
                                  ('segment', r17.get('segment') == 'full'), ('suff', r17.get('stop') == 'factored'),
                                  ('present', r17.get('recall_valid')), ('anchor', r17.get('anchor') != 'none'), ('count', r17.get('count_view') == 'window'),
                                  ('expert', r17.get('expert') != 'none'), ('reader', r17.get('reader') != 'none'))
                  if on]
        for a in active:
            out[f'remove_{a}'] = (o(ablate=(f'adapter:{a}',)), compose)
    if r17 and r17.get('composer_z') != 'none':                       # swap the result the added composer input reads
        out['composer_z_swapped'] = (o(ablate=('composer_z_swapped',)), compose)
    out['evidence_swapped'] = (o(ablate=('evidence_swapped',)), ('tchain_d4', 'equal', 'sum', 'works'))
    out['z_shuffled'] = (o(ablate=('z_shuffled',)), ('movedq', 'redirect', 'tchain_d4', 'equal', 'sum', 'accum_d3'))
    out['operands_swapped'] = (o(ablate=('operands_swapped',)), ('equal', 'sum', 'larger', 'join'))
    out['key0_oracle'] = (o(oracle=('key0',)), compose)
    out['key1_oracle'] = (o(oracle=('key1',)), compose)
    out['oracle_ops_keys'] = (o(oracle=('ops', 'keys')), compose)
    out['oracle_engage_memory_keys'] = (o(oracle=('engage', 'memory', 'keys')), compose)
    for label in ('payload_zero', 'payload_shuffled', 'counter_hidden', 'revise_removed'):
        out[label] = (o(ablate=(label,)), ('movedq', 'redirect', 'tchain_d4'))
    return out


def interventions(name: str, seed: int, cache: Path, r13: Path) -> None:
    torch.set_num_threads(1)
    tower, info = load(cache, name, seed, r13)
    entries = base.full_entries()
    report, raw = {'arm': name, 'seed': seed, **info, 'interventions': {}}, {}
    for label, (opt, names) in removals(info['r17']).items():
        report['interventions'][label], values = base.evaluate_entries(tower, {n: entries[n] for n in names}, seed,
                                                                       'test', opt=opt)
        raw.update({f'{label}/{k}': v for k, v in values.items()})
    (cache / f'{name}-{seed}-interventions.json').write_text(json.dumps(report, sort_keys=True))
    np.savez_compressed(cache / f'{name}-{seed}-interventions.npz', **raw)
    print(name, seed, 'interventions', flush=True)


# ------------------------------------------------------------------ the queue
def output_of(cache: Path, arm: str, seed: int, step: str) -> Path:
    if step == 'run':
        return checkpoint(cache, arm, seed)
    if step.startswith('probe:'):
        return cache / f'{arm}+{step.split(":", 1)[1]}-{seed}-dev-probe.json'
    if step == 'interventions':
        return cache / f'{arm}-{seed}-interventions.json'
    if step == 'direct':
        return cache / f'direct-{seed}-test-full.json'
    split = {'screen': 'dev', 'full': 'test', 'sealed': 'sealed'}[step]
    return cache / f'{arm}-{seed}-{split}-{step}.json'


def command_of(args, arm: str, seed: int, scale: str, step: str) -> list:
    common = ['--cache', str(args.cache), '--r13', str(args.r13), '--scale', scale]
    me = [sys.executable, '-B', str(Path(__file__).resolve())]
    if step == 'run':
        return me + ['run', arm, str(seed)] + common
    if step.startswith('probe:'):
        return me + ['probe', arm, str(seed), '--family', step.split(':', 1)[1]] + common
    if step == 'interventions':
        return me + ['interventions', arm, str(seed)] + common
    if step == 'direct':
        return [sys.executable, '-B', str(HERE / 'r16_experiments.py'), 'direct', 'c_all2', str(seed), '--cache',
                str(args.cache), '--r13', str(args.r13)]
    split = {'screen': 'dev', 'full': 'test', 'sealed': 'sealed'}[step]
    return me + ['eval', arm, str(seed), '--suite', step, '--split', split] + common


def queue(args) -> int:
    logs = args.cache / 'logs'
    logs.mkdir(parents=True, exist_ok=True)
    stop = args.queue.with_suffix('.stop')
    active: dict = {}
    started: set = set()
    idle_since = time.time()
    while True:
        lines = [ln.split() for ln in args.queue.read_text().splitlines() if ln.strip() and not ln.startswith('#')]
        for parts in lines:
            if len(active) >= args.jobs:
                break
            arm, seed, scale, steps = parts
            key = ' '.join(parts)
            if key in started or key in active:
                continue
            todo = [s for s in steps.split(',') if not output_of(args.cache, arm, int(seed), s).exists()]
            if not todo:
                started.add(key)
                continue
            if any(k.split()[0] == arm and k.split()[1] == seed for k in active):
                continue                                          # one arm/seed at a time
            log = (logs / f'{arm}_{seed}.log').open('a')
            proc = subprocess.Popen(command_of(args, arm, int(seed), scale, todo[0]), stdout=log,
                                    stderr=subprocess.STDOUT)
            active[key] = (arm, int(seed), scale, todo, proc, log, time.time())
            print('start', arm, seed, todo[0], flush=True)
        time.sleep(5)
        for key, (arm, seed, scale, todo, proc, log, began) in list(active.items()):
            code = proc.poll()
            if code is None:
                continue
            print('done', arm, seed, todo[0], 'exit', code, round(time.time() - began), 's', flush=True)
            del active[key]
            if code == 0 and len(todo) > 1:
                proc = subprocess.Popen(command_of(args, arm, seed, scale, todo[1]), stdout=log,
                                        stderr=subprocess.STDOUT)
                active[key] = (arm, seed, scale, todo[1:], proc, log, time.time())
                print('start', arm, seed, todo[1], flush=True)
                continue
            started.add(key)
            log.close()
        if active:
            idle_since = time.time()
        elif stop.exists() or time.time() - idle_since > args.idle:
            print('queue finished', flush=True)
            return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command', choices=('run', 'eval', 'probe', 'interventions', 'queue'))
    parser.add_argument('arm', nargs='?')
    parser.add_argument('seed', nargs='?', type=int)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--r13', type=Path, required=True)
    parser.add_argument('--scale', type=float, default=0.5)
    parser.add_argument('--suite', default='screen', choices=('screen', 'full', 'sealed'))
    parser.add_argument('--split', default='dev', choices=('dev', 'test', 'sealed'))
    parser.add_argument('--family')
    parser.add_argument('--queue', type=Path)
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--idle', type=int, default=1800)
    args = parser.parse_args(argv)
    args.cache.mkdir(parents=True, exist_ok=True)
    if args.command == 'queue':
        return queue(args)
    if args.command == 'run':
        run(args.arm, args.seed, args.cache, args.r13, args.scale)
    elif args.command == 'eval':
        evaluate_run(args.arm, args.seed, args.cache, args.r13, args.suite, args.split)
    elif args.command == 'probe':
        probe(args.arm, args.seed, args.family, args.cache, args.r13)
    else:
        interventions(args.arm, args.seed, args.cache, args.r13)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
