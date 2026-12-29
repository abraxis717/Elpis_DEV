"""R20 experiments. R19 checkpoints load through the R19 tool; R20 commands are added beside them.

    python -B tools/r20_experiments.py coverage --seed 7 --cache DIR --r13 R13 --population screen --out FILE
    python -B tools/r20_experiments.py overfit  --seed 7 --r13 R13 --warm R19DIR --families a,b --out FILE
    python -B tools/r20_experiments.py train    --seed 7 --cache DIR --r13 R13 --warm R19DIR [--arm r20] [--scale 1.0]
    python -B tools/r20_experiments.py evaluate --seed 7 --cache DIR --r13 R13 --suite full [--arm r20]

``--warm`` holds R19 checkpoints (``base-SEED.pt``); R20 starts from them unless ``--fresh``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))

import r19_experiments as r19                                                 # noqa: E402
from elpis_unified.dispatch import diagnostics, r20                           # noqa: E402
from elpis_unified.dispatch.r20 import banks as banks20                       # noqa: E402
from elpis_unified.dispatch.r20 import evaluate as evaluate20                 # noqa: E402
from elpis_unified.dispatch.r20 import tasks as tasks20                       # noqa: E402
from elpis_unified.dispatch.r20 import train as train20                       # noqa: E402
from elpis_unified.dispatch.r20.config import ARMS, R20Config                 # noqa: E402


# ------------------------------------------------------------------ towers
def build(seed: int, arm: str, r13: Path, warm: Path | None):
    """The frozen tower of ``seed`` with R20 banks, warm-started from the R19 checkpoint in ``warm``."""
    tower = r19.build(seed, 'base', r13)
    banks = r20.attach(tower, R20Config(**ARMS[arm]))
    report = None
    if warm is not None:
        state = torch.load(warm / f'base-{seed}.pt', map_location='cpu', weights_only=False)
        tower.relational.r19.load_state_dict(state['banks'])
        report = banks20.warm_start(banks, tower.relational.r19.state_dict())
    return tower, report


def load(cache: Path, arm: str, seed: int, r13: Path, tag: str = ''):
    """The checkpoint's own configuration (``arm`` only names the file when ``tag`` is empty)."""
    state = torch.load(cache / f'{tag or arm}-{seed}.pt', map_location='cpu', weights_only=False)
    tower = r19.build(seed, 'base', r13)
    r20.attach(tower, R20Config.from_dict(state['config']))
    tower.relational.r20.load_state_dict(state['banks'])
    tower.requires_grad_(False)
    tower.authority.capture()
    return tower


def frozen_digest(tower) -> str:
    h = hashlib.sha256()
    for name, value in sorted(tower.state_dict().items()):
        if not name.startswith('relational.r20.'):
            h.update(name.encode())
            h.update(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


# ------------------------------------------------------------------ training
def cmd_train(a) -> int:
    torch.set_num_threads(1)
    a.cache.mkdir(parents=True, exist_ok=True)
    tower, warm = build(a.seed, a.arm, a.r13, None if a.fresh else a.warm)
    before = frozen_digest(tower)
    tag = a.tag or a.arm
    log = a.cache / f'train-{tag}-{a.seed}.jsonl'
    trainer = train20.R20Trainer(tower, a.seed, rows=a.rows, log=log)
    if a.init:                                             # continue from a trained R20 checkpoint
        state = torch.load(a.init, map_location='cpu', weights_only=False)
        trainer.banks.load_state_dict(state['banks'])
    stages = {'counted': train20.counted_plan, 'rehearsal': train20.rehearsal_plan}[a.plan]() \
        if a.plan != 'main' else train20.plan(a.scale)
    started = time.time()
    for stage in stages:
        done = a.cache / f'{tag}-{a.seed}-{stage.name}.pt'
        if done.exists():
            trainer.load(torch.load(done, map_location='cpu', weights_only=False))
            continue
        partial = a.cache / f'{tag}-{a.seed}-{stage.name}.partial.pt'
        trainer.run(stage, checkpoint=partial, every=500)
        partial.rename(done)
        print(stage.name, round(time.time() - started, 1), 's', flush=True)
    out = a.cache / f'{tag}-{a.seed}.pt'
    trainer.save(out)
    info = {'arm': a.arm, 'tag': tag, 'seed': a.seed, 'scale': a.scale, 'plan': a.plan, 'steps': trainer.step,
            'seconds': round(time.time() - started, 1), 'fresh': a.fresh,
            'parameters': banks20.ownership(tower.relational.r20),
            'relational_parameters': banks20.relational_parameters(tower.relational.r20),
            'config': tower.relational.r20.cfg.to_dict(),
            'warm_start': None if warm is None else {k: (v if isinstance(v, int) else len(v)) for k, v in warm.items()},
            'r13_sha256': hashlib.sha256(r19.r13_path(a.r13, a.seed).read_bytes()).hexdigest(),
            'r19_sha256': None if a.fresh else hashlib.sha256((a.warm / f'base-{a.seed}.pt').read_bytes()).hexdigest(),
            'init_sha256': hashlib.sha256(Path(a.init).read_bytes()).hexdigest() if a.init else None,
            'frozen_sha256': before, 'frozen_unchanged': frozen_digest(tower) == before,
            'checkpoint_sha256': hashlib.sha256(out.read_bytes()).hexdigest()}
    (a.cache / f'{tag}-{a.seed}.train.json').write_text(json.dumps(info, indent=1))
    print('done', tag, a.seed, info['seconds'], 's')
    return 0


# ------------------------------------------------------------------ small overfit
OVERFIT_STEP = 40_000                                  # episode indices no training stage reaches
def cmd_overfit(a) -> int:
    """Each family on two fixed episodes of eight rows: can the new mechanism fit them at all?"""
    torch.set_num_threads(1)
    results = {}
    for family in a.families.split(','):
        tower, _ = build(a.seed, a.arm, a.r13, a.warm)
        trainer = train20.R20Trainer(tower, a.seed, variation=False)
        episodes = [train20.episode_of(family, a.seed, 8, 4, OVERFIT_STEP + k, trainer.gen) for k in range(2)]
        started = time.time()
        for i in range(a.steps):
            teacher = max(0.0, 1.0 - i / (0.6 * a.steps))
            trainer.train_step(episodes[i % 2], teacher, 1.0)
            trainer.step += 1
        tower.requires_grad_(False)
        right = total = 0
        for ep in episodes:
            env = evaluate20.run(tower, ep)
            mask = ep.mask.reshape(-1)
            status, y = ep.status.reshape(-1).long(), ep.y.reshape(-1).long()
            ok = torch.where(status == 0, (env.outcome == 0) & (env.answer == y), env.outcome == 1)
            right, total = right + int((ok & mask).sum()), total + int(mask.sum())
        results[family] = {'correct': right, 'scored': total, 'seconds': round(time.time() - started, 1)}
        print(family, results[family], flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({'arm': a.arm, 'seed': a.seed, 'steps': a.steps, 'families': results}, indent=1))
    return 0


# ------------------------------------------------------------------ evaluation
def cmd_evaluate(a) -> int:
    import numpy as np
    torch.set_num_threads(1)
    tower = load(a.cache, a.arm, a.seed, a.r13, a.tag)
    suite, split = r19.suite_of(a.suite)
    if a.entries:
        suite = {k: suite[k] for k in a.entries.split(',')}
    started = time.time()
    report, raw = evaluate20.entries(tower, suite, a.seed, split, mode=a.mode)
    tag = a.tag or a.arm
    out = {'arm': a.arm, 'tag': tag, 'seed': a.seed, 'split': split, 'mode': a.mode, 'entries': report,
           'seconds': round(time.time() - started, 1)}
    stem = f'{tag}-{a.seed}-{split}-{a.suite}' + ('' if a.mode == 'autonomous' else f'-{a.mode}')
    (a.cache / f'{stem}.json').write_text(json.dumps(out, sort_keys=True))
    flat = {f'{e}/{k}': v for e, rec in raw.items() for k, v in rec.items()}
    np.savez_compressed(a.cache / f'{stem}.npz', **flat)
    print(stem, out['seconds'], 's')
    return 0


def population(name: str, seed: int, rows: int) -> list:
    """``[(entry, k, episode)]``: 'screen' is the development screen that first-divergence localization reads;
    'intervention' is R19's own intervention entries (test split)."""
    import r16_experiments as r16
    if name == 'screen':
        suite, split = r19.suite_of('screen')
        names = list(suite)
    else:
        suite, split = r19.suite_of('full')
        names = list(r19.INTERVENTION_ENTRIES)
    out = []
    for entry in names:
        if name == 'screen' and entry in r19.UNLABELLED:   # no labelled recall in these: no program to supply
            continue
        for k, ep in enumerate(suite[entry](seed, split)):
            out.append((entry, k, r16._first(ep, rows)))
    return out


def cmd_coverage(a) -> int:
    torch.set_num_threads(1)
    tower = r19.load(a.cache, a.arm, a.seed, a.r13)
    episodes = population(a.population, a.seed, a.rows)
    levels = tuple(a.levels.split(',')) if a.levels else tuple(diagnostics.LEVELS)
    started = time.time()
    result = diagnostics.ledger(tower, episodes, levels)
    result.update({'arm': a.arm, 'seed': a.seed, 'population': a.population, 'rows': a.rows,
                   'episodes': len(episodes), 'seconds': round(time.time() - started, 1)})
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result))
    print(a.population, a.seed, 'failed', result['failed_autonomous'], '/', result['eligible_episodes'])
    for name, row in result['levels'].items():
        print(f"  {name:32s} recovered {row['recovered']:5d} damaged {row['damaged']:4d} "
              f"replaced {row['relevant_incorrect_replaced']:5d} {row['classification']}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('coverage')
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--arm', default='base')
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--r13', type=Path, required=True)
    p.add_argument('--population', default='screen', choices=('screen', 'intervention'))
    p.add_argument('--rows', type=int, default=64)
    p.add_argument('--levels', default='')
    p.add_argument('--out', type=Path, required=True)
    p.set_defaults(run=cmd_coverage)
    for name, run in (('train', cmd_train), ('overfit', cmd_overfit), ('evaluate', cmd_evaluate)):
        p = sub.add_parser(name)
        p.add_argument('--seed', type=int, required=True)
        p.add_argument('--arm', default='r20', choices=tuple(ARMS))
        p.add_argument('--r13', type=Path, required=True)
        p.add_argument('--tag', default='')
        if name != 'overfit':
            p.add_argument('--cache', type=Path, required=True)
        if name != 'evaluate':
            p.add_argument('--warm', type=Path, default=None)
        if name == 'train':
            p.add_argument('--scale', type=float, default=1.0)
            p.add_argument('--rows', type=int, default=8)
            p.add_argument('--fresh', action='store_true')
            p.add_argument('--init', default='')
            p.add_argument('--plan', default='main', choices=('main', 'counted', 'rehearsal'))
        if name == 'overfit':
            p.add_argument('--families', required=True)
            p.add_argument('--steps', type=int, default=300)
            p.add_argument('--out', type=Path, required=True)
        if name == 'evaluate':
            p.add_argument('--suite', default='full', choices=('screen', 'full', 'sealed'))
            p.add_argument('--entries', default='')
            p.add_argument('--mode', default='autonomous')
        p.set_defaults(run=run)
    a = parser.parse_args()
    return a.run(a)


if __name__ == '__main__':
    raise SystemExit(main())
