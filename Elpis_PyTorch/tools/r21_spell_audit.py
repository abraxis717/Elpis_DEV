"""Where multi-byte answers fail (R21 §11): per letter position of the ``spell`` family on development episodes,
whether the objective was resumed, its progress, and which letter was answered.

    python -B tools/r21_spell_audit.py --seed 123 --cache R20CACHE --r13 R13 --out FILE [--arm act_compute_s8]"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))

import r20_experiments as r20x                                                 # noqa: E402
from elpis_unified.dispatch.r20 import evaluate                                # noqa: E402
from elpis_unified.dispatch.r20 import tasks as tasks20                        # noqa: E402
from elpis_unified.native import tasks                                         # noqa: E402


def classify(env, ep, r: int, t: int, at: int, T: int) -> str:
    """``at``: letters already asked for this request (0: the request itself)."""
    i = r * T + t
    gold = int(ep.y[r, t])
    if int(env.outcome[i]) == 0 and int(env.answer[i]) == gold:
        return 'correct'
    if at > 0 and not bool(env.obj_has[i]):
        return 'objective lost'
    if at > 0 and int(env.obj_prog[i]) != at:
        return 'wrong progress'
    if int(env.outcome[i]) != 0:
        return 'unresolved'
    letters = env.obj_rec[i, 1:4].tolist() if at > 0 else []
    if int(env.answer[i]) in letters:
        return f'answered letter {letters.index(int(env.answer[i])) + 1}'
    return 'other byte'


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--r13', type=Path, required=True)
    p.add_argument('--arm', default='act_compute_s8')
    p.add_argument('--episodes', type=int, default=4)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args(argv)
    torch.set_num_threads(1)
    tower = r20x.load(a.cache, 'act_compute', a.seed, a.r13, a.arm)
    by_letter: dict = collections.defaultdict(collections.Counter)
    for k in range(a.episodes):
        ep = tasks20.spell(tasks.episode_seed(a.seed, 'dev', 500 + k), 64, interrupt=0.3, change=0.1)
        env = evaluate.run(tower, ep)
        T = ep.x.shape[1]
        for r in range(ep.x.shape[0]):
            at = 0
            for t in ep.mask[r].nonzero()[:, 0].tolist():
                head = ep.x[r, max(0, t - 1)].item()
                if head == tasks20.SPELL:
                    at = 0
                elif int(ep.x[r, t]) == tasks20.MORE and int(ep.status[r, t]) == 0:
                    at += 1
                else:
                    continue
                by_letter[at + 1][classify(env, ep, r, t, at, T)] += 1
    report = {'seed': a.seed, 'arm': a.arm, 'split': 'dev',
              'by_letter': {k: dict(v.most_common()) for k, v in sorted(by_letter.items())}}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=1) + '\n')
    print(a.seed, report['by_letter'])
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
