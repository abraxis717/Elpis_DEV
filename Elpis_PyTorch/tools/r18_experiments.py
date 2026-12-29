"""R18 experiments: the arms of evidence/R18/PLAN.json.

python -B tools/r18_experiments.py run ARM SEED --cache DIR --r13 DIR --base DIR [--scale S]
python -B tools/r18_experiments.py eval ARM SEED --suite screen|full|sealed --cache DIR --r13 DIR --base DIR
python -B tools/r18_experiments.py interventions ARM SEED --cache DIR --r13 DIR --base DIR
python -B tools/r18_experiments.py queue --queue FILE --jobs 4 --cache DIR --r13 DIR --base DIR

``--base`` holds the trained R17 checkpoints (``parent-SEED.pt``, ``factored_nocounter-SEED.pt``) that continuation
arms start from; arms with ``"base": null`` train from the R13 reference on the parent's own schedule. Arms that
only evaluate a checkpoint (``"evaluate_only"``) are scored directly. A queue line is ``ARM SEED SCALE
STEP[,STEP...]`` with steps run, screen, full, sealed, interventions. The queue is re-read while running.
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

import r16_experiments as base16                                                            # noqa: E402
import r17_experiments as base17                                                            # noqa: E402
from elpis_unified import TowerConfig, UnifiedTower                                         # noqa: E402
from elpis_unified.native import engine, evaluate, tasks, train                             # noqa: E402
from elpis_unified.native.interfaces import NativeConfig, attach                            # noqa: E402
from elpis_unified.native.r17 import R17Config                                              # noqa: E402
from elpis_unified.relational import RelationalConfig                                       # noqa: E402
from elpis_unified.si import ownership, tasks as tasks18, training                          # noqa: E402
from elpis_unified.si.attach import attach as attach18                                      # noqa: E402
from elpis_unified.si.config import SIConfig                                                # noqa: E402

PLAN = HERE.parent / 'evidence' / 'R18' / 'PLAN.json'
FRESH = base17.FRESH
SEGMENT_ENTRIES = ('works', 'lives', 'owned', 'owner', 'register_chase', 'tchain_d4', 'equal', 'sum', 'shared')


def plan() -> dict:
    return json.loads(PLAN.read_text())


def spec_of(arm: str) -> dict:
    return plan()['arms'][arm]


# ------------------------------------------------------------------ building
def build(spec: dict, seed: int, r13: Path, base_dir: Path, weights: dict | None = None):
    """The tower of an arm: R13 loaded, the R16/R17 interfaces (and weights) of its base, then the R18 modules.
    ``weights`` replaces every native weight with a trained checkpoint of the same arm."""
    tower = UnifiedTower(TowerConfig(seed=seed, relational=RelationalConfig(dense_hidden=64)))
    path = r13 / f'compact_cost_0.05-{seed}.pt'
    tower.relational.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    info = {'r13_checkpoint': path.name, 'r13_sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
    payload = None
    if spec.get('base'):
        ckpt = base_dir / f"{spec['base']}-{seed}.pt"
        payload = torch.load(ckpt, map_location='cpu', weights_only=False)
        info.update(base=ckpt.name, base_sha256=hashlib.sha256(ckpt.read_bytes()).hexdigest(),
                    base_step=payload['step'])
    r17 = R17Config(**payload['r17']) if payload and payload.get('r17') else None
    attach(tower, NativeConfig(), r17=r17)
    named = dict(tower.named_parameters())
    if payload:
        with torch.no_grad():
            for name, value in payload['native'].items():
                named['relational.native.' + name].copy_(value)
    if spec.get('si') or spec.get('identity') or spec.get('sufficiency'):
        si = SIConfig.from_dict(spec['si']) if spec.get('si') else None
        attach18(tower, si=si, identity=spec.get('identity') or 'none', sufficiency=spec.get('sufficiency') or 'none')
    if weights is not None:
        named = dict(tower.named_parameters())
        with torch.no_grad():
            for name, value in weights.items():
                named['relational.native.' + name].copy_(value)
    tower.set_mode(False)
    return tower, info


def stages_of(spec: dict, scale: float) -> tuple:
    if spec.get('base'):
        return training.continuation(scale)
    stages = []
    for stage in base16.stages_of('c_all2', scale):          # the parent's own corrective schedule
        if not stage.pool:
            mix = stage.mix + (tasks18.NEW18 if stage.name.startswith(('s4_', 's5_', 's6_')) else ())
            stage = dataclasses.replace(stage, owners=stage.owners + ('si',), mix=mix,
                                        losses=stage.losses + tuple(x for x in ('pair', 'ponder')
                                                                    if x not in stage.losses))
        stages.append(stage)
    return tuple(stages)


def checkpoint(cache: Path, arm: str, seed: int) -> Path:
    return cache / f'{arm}-{seed}.pt'


def load(arm: str, seed: int, cache: Path, r13: Path, base_dir: Path):
    spec = spec_of(arm)
    if spec.get('evaluate_only'):
        ckpt = base_dir / f"{spec['evaluate_only']}-{seed}.pt"
        payload = torch.load(ckpt, map_location='cpu', weights_only=False)
        tower, info = build({'base': spec['evaluate_only']}, seed, r13, base_dir)
        info.update(step=payload['step'])
    else:
        payload = torch.load(checkpoint(cache, arm, seed), map_location='cpu', weights_only=False)
        tower, info = build(spec, seed, r13, base_dir, weights=payload['native'])
        info.update(step=payload['step'], checkpoint=checkpoint(cache, arm, seed).name)
    for p in tower.parameters():
        p.requires_grad_(False)
    tower.authority.capture()
    return tower, info


# ------------------------------------------------------------------ representation drift
DRIFT_FAMILIES = ('tchain', 'equal', 'movedq', 'relation', 'accum', 'join')


def publications(tower, seed: int) -> dict:
    """Publications and decisions on fixed supplied trajectories (the same actions for any weights)."""
    out: dict = {}
    for i, family in enumerate(DRIFT_FAMILIES):
        ep = train.episode(family, seed, 8, 6, 490_000 + i)
        record: list = []
        with torch.no_grad():
            engine.run_episode(tower, ep, engine.Options(teacher=1.0, supervise=True, seed=i, record=record),
                               engine.Losses())
        for j, (name, value, mask, _) in enumerate(record):
            out[f'{family}/{j}/{name}'] = (value.detach().clone(), mask.clone())
    return out


def drift(before: dict, after: dict) -> dict:
    sums: dict = {}
    for key, (value, mask) in before.items():
        name = key.rsplit('/', 1)[1]
        other = after.get(key)
        if other is None or other[0].shape != value.shape:
            continue
        if name in ('request', 'attr'):
            cos = torch.nn.functional.cosine_similarity(value, other[0], dim=-1)
            entry = sums.setdefault(f'{name}_drift', [0.0, 0])
            entry[0] += float((1 - cos).sum())
            entry[1] += len(cos)
        else:
            agree = value.argmax(-1) == other[0].argmax(-1)
            entry = sums.setdefault(f'{name}_agreement', [0.0, 0])
            entry[0] += float(agree.sum())
            entry[1] += len(agree)
    return {k: round(v / n, 4) for k, (v, n) in sums.items() if n}


# ------------------------------------------------------------------ training
def run(arm: str, seed: int, cache: Path, r13: Path, base_dir: Path, scale: float) -> None:
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    spec = spec_of(arm)
    tower, info = build(spec, seed, r13, base_dir)
    stages = stages_of(spec, scale)
    trainer = training.Trainer(tower, stages, seed, lr=1e-3 if spec.get('base') else 2e-3, **spec.get('train', {}))
    state = cache / f'{arm}-{seed}.state.pt'
    log = cache / f'{arm}-{seed}.train.json'
    commit = subprocess.run(['git', '-C', str(HERE), 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
    report = {'arm': arm, 'seed': seed, 'scale': scale, **info, 'spec': spec, 'code_commit': commit,
              'stages': [dataclasses.asdict(s) for s in stages], 'curve': [], 'battery': {}, 'drift': {},
              'seconds': 0.0}
    reference = publications(tower, seed)
    if state.exists():
        trainer.load_state_dict(torch.load(state, map_location='cpu', weights_only=False))
        report = json.loads(log.read_text())
    started, recent = time.perf_counter(), []
    every, save = max(1, trainer.total // 40), max(1, trainer.total // 10)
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
        if done or trainer.step_count % save == 0:
            if done:
                for p in tower.parameters():
                    p.requires_grad_(False)
                report['battery'][done] = base16.battery(tower, seed)
                report['drift'][done] = drift(reference, publications(tower, seed))
            report['seconds'] = round(report['seconds'] + time.perf_counter() - started, 1)
            started = time.perf_counter()
            report.update(updates_by_owner=trainer.updates_by_owner, signatures=trainer.events['signatures'],
                          preserved=trainer.preserved, preservation_skipped=trainer.skipped)
            torch.save(trainer.state_dict(), state)
            log.write_text(json.dumps(report, sort_keys=True))
            print(arm, seed, trainer.step_count, trainer.total, done or '', flush=True)
    native = {n: p.detach().clone() for n, p in trainer.named}
    torch.save({'native': native, 'spec': spec, 'seed': seed, 'step': trainer.step_count}, checkpoint(cache, arm, seed))
    report['frozen'] = trainer.frozen_conservation()
    report['parameters'] = ownership.parameter_table(tower)
    report['checkpoint_sha256'] = hashlib.sha256(checkpoint(cache, arm, seed).read_bytes()).hexdigest()
    report['seconds'] = round(report['seconds'] + time.perf_counter() - started, 1)
    log.write_text(json.dumps(report, sort_keys=True))
    state.unlink(missing_ok=True)


# ------------------------------------------------------------------ evaluation entries
def _new(family: str, index: int, rows: int, names=None):
    def make(seed, split, family=family, index=index, rows=rows, names=names):
        kw = {'questions': 1} if family in tasks18.NEW18 else {'questions': 1}
        if names is not None:
            kw['names'] = names
        if family == 'tchain':
            kw['depths'] = (4,)
        return [tasks18.make(family, tasks.episode_seed(seed, split, 1000 * index + 7), rows, **kw)]
    return make


def r18_entries(rows: int) -> dict:
    out = {name: _new(name, 900 + i, rows) for i, name in enumerate(tasks18.NEW18)}
    for i, family in enumerate(('tchain', 'equal', 'sum', 'select', 'inverse', 'shared', 'again', 'compare_prev')):
        out[f'{family}_fresh'] = _new(family, 920 + i, rows, FRESH)
    return out


def sealed_r18(rows: int = 256) -> dict:
    out = {}
    for i, family in enumerate(tasks18.NEW18):
        out[f'{family}_sealed'] = (lambda family=family, i=i: lambda seed, split: [tasks18.make(
            family, seed * 1_000_000 + base17.SEALED_OFFSET + 1000 * (300 + i) + 7, rows, questions=1,
            names=FRESH)])()
    return out


def entries_of(suite: str) -> dict:
    if suite == 'screen':
        fresh = r18_entries(64)
        out = base17.screen_entries()
        out.update({k: fresh[k] for k in ('again', 'compare_prev', 'multibyte', 'tchain_fresh', 'equal_fresh',
                                          'select_fresh')})
        return out
    if suite == 'full':
        out = base16.full_entries()
        out.update(r18_entries(256))
        return out
    out = base17.sealed_entries()
    out.update(sealed_r18())
    return out


def segments(tower, entries: dict, seed: int, split: str, opt=engine.Options()) -> dict:
    """Fraction of queries whose first (identity) and second (relation) key segment matched the program's query at
    the same place."""
    out = {}
    for name in SEGMENT_ENTRIES:
        if name not in entries:
            continue
        right, total = [0, 0], 0
        for ep in entries[name](seed, split):
            with torch.no_grad():
                res = engine.run_episode(tower, ep, opt)
            action, rows = res['action'], res['rows']
            goal_op = ep.goal_op.reshape(-1, ep.goal_op.shape[-1])[rows]
            goal_key = ep.goal_key.reshape(-1, ep.goal_key.shape[-2], 16)[rows]
            for i in range(len(rows)):
                wanted = goal_key[i][goal_op[i] == tasks.QUERY]
                made = int(action['reads'][i])
                for j, key in enumerate(wanted):
                    total += 1
                    if j < made:
                        right[0] += int(torch.equal(action['keys'][i, j, :8], key[:8]))
                        right[1] += int(torch.equal(action['keys'][i, j, 8:], key[8:]))
        if total:
            out[name] = {'queries': total, 'segment1': round(right[0] / total, 4), 'segment2': round(right[1] / total, 4)}
    return out


def evaluate_run(arm: str, seed: int, cache: Path, r13: Path, base_dir: Path, suite: str) -> None:
    torch.set_num_threads(1)
    split = {'screen': 'dev', 'full': 'test', 'sealed': 'sealed'}[suite]
    tower, info = load(arm, seed, cache, r13, base_dir)
    started = time.perf_counter()
    entries = entries_of(suite)
    direct = spec_of(arm).get('direct_only', False)
    report, raw = base16.evaluate_entries(tower, entries, seed, split, control=not direct)
    out = {'arm': arm, 'seed': seed, 'split': split, **info, 'entries': report,
           'segments': {} if direct else segments(tower, entries, seed, split),
           'seconds': round(time.perf_counter() - started, 1)}
    stem = f'{arm}-{seed}-{split}-{suite}'
    (cache / f'{stem}.json').write_text(json.dumps(out, sort_keys=True))
    np.savez_compressed(cache / f'{stem}.npz', **raw)
    print(stem, out['seconds'], 's', flush=True)


# ------------------------------------------------------------------ interventions
DEEP = ('tchain_d4', 'tchain_d8', 'tchain_d16')
COMPOSE = ('works', 'lives', 'owned', 'owner', 'register_chase', 'equal', 'join', 'accum_d3')


def removals(spec: dict) -> dict:
    """``label -> (engine options, entry names)``: the inherited R16 set plus R18 removals for what the arm has."""
    o = engine.options
    out = dict(base16.intervention_plan())
    out['evidence_swapped'] = (o(ablate=('evidence_swapped',)), ('tchain_d4', 'equal', 'works'))
    out['operands_swapped'] = (o(ablate=('operands_swapped',)), ('equal', 'sum', 'larger', 'join'))
    si = spec.get('si')
    r18 = ('again', 'compare_prev', 'tchain_d4', 'tchain_d8', 'works', 'register_chase', 'equal', 'join')
    if si:
        out['no_si'] = (o(ablate=('si',)), r18 + COMPOSE)
        out['si_attention'] = (o(ablate=('si_attention',)), r18)
        out['si_reset_events'] = (o(ablate=('si_reset_events',)), r18)
        out['si_shuffle_state'] = (o(ablate=('si_shuffle_state',)), r18)
        if si.get('recurrence', 1) > 1:
            out['si_recurrence'] = (o(ablate=('si_recurrence',)), r18)
        if si.get('depth', 'residual') != 'residual':
            out['si_depth'] = (o(ablate=('si_depth',)), r18)
        if si.get('history', 0):
            out['si_history'] = (o(ablate=('si_history',)), r18)
        if si.get('persist'):
            out['si_persist'] = (o(ablate=('si_persist',)), ('again', 'compare_prev', 'multibyte', 'tchain_d4'))
        if si.get('pair'):
            out['si_pair'] = (o(ablate=('si_pair',)), ('equal', 'sum', 'join', 'shared'))
        for dest in ('decide', 'composer', 'apra', 'output', 'compute', 'revision'):
            out[f'si_query_{dest}'] = (o(ablate=(f'si_query:{dest}',)), r18)
        out['si_perturb_harp'] = (o(ablate=('si_source:harp',)), r18)
        out['si_only_apra'] = (o(ablate=('si_only:apra',)), r18)
    if spec.get('identity'):
        out['no_identity'] = (o(ablate=('identity',)), COMPOSE + ('tchain_fresh', 'equal_fresh'))
    if spec.get('sufficiency'):
        out['no_sufficiency'] = (o(ablate=('sufficiency',)), DEEP + ('register_chase', 'tchain_missing'))
    return out


def interventions(arm: str, seed: int, cache: Path, r13: Path, base_dir: Path) -> None:
    torch.set_num_threads(1)
    tower, info = load(arm, seed, cache, r13, base_dir)
    entries = entries_of('full')
    report, raw = {'arm': arm, 'seed': seed, **info, 'interventions': {}}, {}
    for label, (opt, names) in removals(spec_of(arm)).items():
        report['interventions'][label], values = base16.evaluate_entries(
            tower, {n: entries[n] for n in names if n in entries}, seed, 'test', opt=opt)
        raw.update({f'{label}/{k}': v for k, v in values.items()})
    (cache / f'{arm}-{seed}-interventions.json').write_text(json.dumps(report, sort_keys=True))
    np.savez_compressed(cache / f'{arm}-{seed}-interventions.npz', **raw)
    print(arm, seed, 'interventions', flush=True)


# ------------------------------------------------------------------ the queue
def output_of(cache: Path, arm: str, seed: int, step: str) -> Path:
    if step == 'run':
        return checkpoint(cache, arm, seed)
    if step == 'interventions':
        return cache / f'{arm}-{seed}-interventions.json'
    split = {'screen': 'dev', 'full': 'test', 'sealed': 'sealed'}[step]
    return cache / f'{arm}-{seed}-{split}-{step}.json'


def command_of(args, arm: str, seed: int, scale: str, step: str) -> list:
    common = ['--cache', str(args.cache), '--r13', str(args.r13), '--base', str(args.base), '--scale', scale]
    me = [sys.executable, '-B', str(Path(__file__).resolve())]
    if step in ('run', 'interventions'):
        return me + [step, arm, str(seed)] + common
    return me + ['eval', arm, str(seed), '--suite', step] + common


def queue(args) -> int:
    logs = args.cache / 'logs'
    logs.mkdir(parents=True, exist_ok=True)
    stop = args.queue.with_suffix('.stop')
    active: dict = {}
    finished: set = set()
    failed: list = []
    idle_since = time.time()
    while True:
        lines = [ln.split() for ln in args.queue.read_text().splitlines() if ln.strip() and not ln.startswith('#')]
        for parts in lines:
            if len(active) >= args.jobs:
                break
            arm, seed, scale, steps = parts
            key = ' '.join(parts)
            if key in finished or key in active:
                continue
            todo = [s for s in steps.split(',') if not output_of(args.cache, arm, int(seed), s).exists()]
            if not todo:
                finished.add(key)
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
            if code != 0:
                failed.append(f'{arm} {seed} {todo[0]}')
            if code == 0 and len(todo) > 1:
                proc = subprocess.Popen(command_of(args, arm, seed, scale, todo[1]), stdout=log,
                                        stderr=subprocess.STDOUT)
                active[key] = (arm, seed, scale, todo[1:], proc, log, time.time())
                print('start', arm, seed, todo[1], flush=True)
                continue
            finished.add(key)
            log.close()
        if active:
            idle_since = time.time()
        elif stop.exists() or time.time() - idle_since > args.idle:
            print('queue finished; failed:', failed or 'none', flush=True)
            return 1 if failed else 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command', choices=('run', 'eval', 'interventions', 'queue'))
    parser.add_argument('arm', nargs='?')
    parser.add_argument('seed', nargs='?', type=int)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--r13', type=Path, required=True)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--scale', type=float, default=0.5)
    parser.add_argument('--suite', default='screen', choices=('screen', 'full', 'sealed'))
    parser.add_argument('--queue', type=Path)
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--idle', type=int, default=60)
    args = parser.parse_args(argv)
    args.cache.mkdir(parents=True, exist_ok=True)
    if args.command == 'queue':
        return queue(args)
    if args.command == 'run':
        run(args.arm, args.seed, args.cache, args.r13, args.base, args.scale)
    elif args.command == 'eval':
        evaluate_run(args.arm, args.seed, args.cache, args.r13, args.base, args.suite)
    else:
        interventions(args.arm, args.seed, args.cache, args.r13, args.base)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
