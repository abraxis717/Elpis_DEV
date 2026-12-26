"""Bias of the straight-through estimators the R15 trainer uses, on cases small enough to enumerate (R15G item 5).

Two estimators are checked:
* the page-field pick (``train.read_code``): forward is the field of the best-scoring page, backward is the
  softmax mixture of the candidate fields;
* a binary write gate: forward is ``logit > 0``, backward is the sigmoid.
Each is compared with the exact gradient of the expected loss over the corresponding categorical or Bernoulli
choice, obtained by enumerating every outcome. The downstream losses are random linear read-outs, so the numbers
characterise the estimators, not any trained checkpoint.

python -B tools/r15_estimator.py --out evidence/R15/estimator_bias.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from elpis_unified import TowerConfig, UnifiedTower                     # noqa: E402
from elpis_unified.recurrent import data, train                         # noqa: E402
from elpis_unified.relational import RelationalConfig                   # noqa: E402


def quantiles(values: list) -> dict:
    x = torch.tensor(values, dtype=torch.float64)
    return {'mean': round(float(x.mean()), 4), 'p10': round(float(x.quantile(0.1)), 4),
            'median': round(float(x.median()), 4), 'p90': round(float(x.quantile(0.9)), 4), 'n': len(values)}


def pick_cases(tower, trials: int, seed: int, peaked: bool) -> dict:
    gen = torch.Generator().manual_seed(seed)
    tables = train.tables_of(tower, data.make('chase', seed, rows=1))
    table = torch.zeros(1, dtype=torch.long)
    mask = tables.mask[0]
    fields = tables.fields[0]
    temperature = tower.relational.config.temperature
    cosine, ratio, top = [], [], []
    finite = True
    for _ in range(trials):
        with torch.no_grad():
            if peaked:                                       # a query close to one stored key
                key = tables.keys[0, mask.nonzero()[int(torch.randint(int(mask.sum()), (), generator=gen)), 0]]
                noise = torch.randn(key.shape, generator=gen)
                scores = tables.keys[0] @ (key + 0.25 * key.norm() * noise / noise.norm())
            else:
                scores = tables.scores(tower, torch.randn(1, fields.shape[-1], generator=gen), table)[0]
            scores = scores.masked_fill(~mask, float('-inf'))
        readout = torch.randn(256, fields.shape[-1], generator=gen) / fields.shape[-1] ** 0.5
        target = torch.randint(256, (1,), generator=gen)
        loss = lambda f: F.cross_entropy(f @ readout.T, target.expand(len(f)), reduction='none')   # noqa: E731

        s = scores.clone().requires_grad_(True)
        picked = train.read_code(tower, tables, s[None], table, s.argmax()[None])
        loss(picked).sum().backward()
        straight = s.grad[mask]

        s = scores.clone().requires_grad_(True)
        p = torch.softmax(s[mask] * temperature, -1)
        (p * loss(fields[mask]).detach()).sum().backward()
        exact = s.grad[mask]

        finite &= bool(torch.isfinite(straight).all() and torch.isfinite(exact).all())
        if exact.norm() > 1e-12:
            cosine.append(float(F.cosine_similarity(straight, exact, dim=0)))
            ratio.append(float(straight.norm() / exact.norm()))
            top.append(float(straight[exact.abs().argmax()].sign() == exact[exact.abs().argmax()].sign()))
    return {'candidates': int(mask.sum()), 'temperature': temperature, 'finite': finite,
            'cosine': quantiles(cosine), 'norm_ratio': quantiles(ratio),
            'sign_agreement_on_largest_exact_coordinate': round(sum(top) / len(top), 4)}


def gate_cases(trials: int, seed: int, width: int = 64, decided: bool = False) -> dict:
    """``decided``: the target lies near one of the two outcomes, so one choice is right. Otherwise the target is
    unrelated to both, which leaves the exact gradient near zero and the estimator to the loss curvature."""
    gen = torch.Generator().manual_seed(seed)
    agree, ratio, by_choice = [], [], {True: [], False: []}
    finite = True
    for _ in range(trials):
        logit = 2.0 * torch.randn((), generator=gen)
        register, published, target = (torch.randn(width, generator=gen) for _ in range(3))
        write = bool(torch.rand((), generator=gen) < 0.5)
        if decided:
            target = (published if write else register) + 0.5 * target
        loss = lambda g: ((register + g * (published - register) - target) ** 2).mean()          # noqa: E731

        x = logit.clone().requires_grad_(True)
        g = float(x.detach() > 0) + torch.sigmoid(x) - torch.sigmoid(x).detach()
        loss(g).backward()
        straight = float(x.grad)
        s = float(torch.sigmoid(logit))
        exact = s * (1.0 - s) * float(loss(1.0) - loss(0.0))
        finite &= bool(torch.isfinite(x.grad))
        if abs(exact) > 1e-12:
            same = float((straight > 0) == (exact > 0))
            agree.append(same)
            ratio.append(straight / exact)
            if decided:
                by_choice[bool(logit > 0) == write].append(same)
    out = {'finite': finite, 'sign_agreement': round(sum(agree) / len(agree), 4), 'ratio': quantiles(ratio)}
    if decided:
        for key, name in ((True, 'hard_choice_already_right'), (False, 'hard_choice_wrong')):
            out[name] = {'sign_agreement': round(sum(by_choice[key]) / len(by_choice[key]), 4), 'n': len(by_choice[key])}
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--trials', type=int, default=400)
    parser.add_argument('--seed', type=int, default=1)
    args = parser.parse_args()
    torch.set_num_threads(1)
    tower = UnifiedTower(TowerConfig(seed=args.seed, relational=RelationalConfig(dense_hidden=64)))
    report = {'seed': args.seed, 'trials': args.trials,
              'page_pick_random_query': pick_cases(tower, args.trials, args.seed, peaked=False),
              'page_pick_near_key_query': pick_cases(tower, args.trials, args.seed + 1, peaked=True),
              'write_gate_unrelated_target': gate_cases(args.trials, args.seed + 2),
              'write_gate_one_choice_right': gate_cases(args.trials, args.seed + 3, decided=True)}
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + '\n')
    print(json.dumps(report, sort_keys=True))


if __name__ == '__main__':
    main()
