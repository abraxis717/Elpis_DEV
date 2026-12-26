"""How often the learned read path equals plain field copying (R15E: was learned composition direct copying?).

For each chase graph the trained r15 executor runs twice with the same weights: as served, and with every read
after the first replaced by the page whose key is the last value byte (``Options.direct_copy``).

python -B tools/r15_copy_agreement.py --cache DIR --out evidence/R15/copy_agreement.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1] / 'src')]

import r15_evaluation as evaluation                                     # noqa: E402
from elpis_unified.recurrent import evaluate                            # noqa: E402


def agreement(predict, episodes: list) -> dict:
    total = same = later = later_same = 0
    for ep in episodes:
        served, copied = predict(ep), predict(ep, evaluate.options(direct_copy=True))
        asked = ep.mask.reshape(-1)
        a = served['path'].reshape(len(asked), -1)[asked]
        b = copied['path'].reshape(len(asked), -1)[asked]
        total += len(a)
        same += int((a == b).all(-1).sum())
        both = (a[:, 1:] >= 0) & (b[:, 1:] >= 0)
        later += int(both.sum())
        later_same += int(((a[:, 1:] == b[:, 1:]) & both).sum())
    return {'questions': total, 'full_path_identical': round(same / total, 4), 'later_reads': later,
            'later_reads_identical': round(later_same / later, 4) if later else None}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--seeds', default='40001,7,123')
    args = parser.parse_args()
    torch.set_num_threads(1)
    entries = evaluation.full_entries()
    report = {}
    for seed in map(int, args.seeds.split(',')):
        predict, info = evaluation.predictor(args.cache, 'r15', seed)
        report[str(seed)] = {**info, **{name: agreement(predict, entries[name](seed, 'test'))
                                        for name in ('chase_d4', 'chase_d16')}}
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + '\n')
    print(json.dumps(report, sort_keys=True))


if __name__ == '__main__':
    main()
