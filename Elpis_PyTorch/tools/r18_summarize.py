"""Tables over R18 runs: every arm against a reference arm on the same questions, and the predeclared advancement
rule for screens.

python -B tools/r18_summarize.py screen --cache DIR --out FILE.json --markdown FILE.md
python -B tools/r18_summarize.py confirm --cache DIR --arms A,B,... --reference ct --out FILE.json --markdown FILE.md
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'src')]

from elpis_unified.recurrent.metrics import paired_difference                              # noqa: E402

TARGETS = ('works', 'lives', 'owned', 'owner', 'tchain_d12', 'tchain_d16', 'again', 'compare_prev')
KEY = ('works', 'lives', 'owned', 'owner', 'register_chase', 'tchain_d8', 'tchain_d12', 'tchain_d16', 'equal', 'join',
       'accum_d3', 'movedq', 'again', 'compare_prev', 'multibyte', 'tchain_fresh', 'equal_fresh')


def load(cache: Path, arm: str, seed: int, split: str, suite: str):
    path = cache / f'{arm}-{seed}-{split}-{suite}.json'
    if not path.exists():
        return None
    report = json.loads(path.read_text())
    raw = dict(np.load(path.with_suffix('.npz')))
    records: dict = {}
    for name, value in raw.items():
        entry, field = name.rsplit('/', 1)
        records.setdefault(entry, {})[field] = value
    return report, records


def macro(report: dict) -> float:
    return round(float(np.mean([e['joint'] for e in report['entries'].values() if e.get('n')])), 4)


def table(rows: list, header: list) -> str:
    lines = ['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)]
    lines += ['| ' + ' | '.join(str(x) for x in row) + ' |' for row in rows]
    return '\n'.join(lines) + '\n'


def screen(cache: Path, seed: int = 1) -> tuple:
    plan = json.loads((HERE.parent / 'evidence' / 'R18' / 'PLAN.json').read_text())
    ct = load(cache, 'ct', seed, 'dev', 'screen')
    out, rows = {}, []
    for arm, spec in plan['arms'].items():
        got = load(cache, arm, seed, 'dev', 'screen')
        if got is None:
            continue
        report, records = got
        cells = {k: v.get('joint') for k, v in report['entries'].items()}
        entry = {'arm': spec['arm'], 'macro': macro(report), 'cells': cells,
                 'segments': report.get('segments', {})}
        if ct is not None and arm != 'ct':
            base = {k: v.get('joint') for k, v in ct[0]['entries'].items()}
            gains = {k: round(cells[k] - base[k], 4) for k in TARGETS if k in cells and cells[k] - base[k] >= 0.10}
            drops = {k: round(cells[k] - base[k], 4) for k in cells
                     if base.get(k, 0) >= 0.98 and cells[k] < base[k] - 0.02}
            entry['macro_minus_ct'] = round(entry['macro'] - macro(ct[0]), 4)
            entry['target_gains'], entry['protected_drops'] = gains, drops
            entry['advances'] = bool((entry['macro_minus_ct'] >= 0.01 or gains) and not drops
                                     and not spec.get('evaluate_only') and not spec.get('direct_only'))
        out[arm] = entry
        rows.append([arm, spec['arm'], entry['macro'], entry.get('macro_minus_ct', '-'),
                     *[cells.get(k, '-') for k in KEY],
                     'yes' if entry.get('advances') else ('drop' if entry.get('protected_drops') else '-')])
    rows.sort(key=lambda r: -r[2])
    text = f'# R18 screen (seed {seed}, dev split, joint)\n\n' + table(rows, ['arm', 'id', 'macro', 'vs ct', *KEY,
                                                                               'advances'])
    return out, text


def confirm(cache: Path, arms: list, reference: str, seeds=(40001, 7, 123), splits=(('test', 'full'),
                                                                                  ('sealed', 'sealed'))) -> tuple:
    out: dict = {'reference': reference, 'seeds': list(seeds), 'arms': {}}
    blocks = []
    for split, suite in splits:
        loaded = {(a, s): load(cache, a, s, split, suite) for a in [reference, *arms] for s in seeds}
        names = None
        for value in loaded.values():
            if value:
                names = list(value[0]['entries'])
                break
        if names is None:
            continue
        for arm in arms:
            block = out['arms'].setdefault(arm, {}).setdefault(split, {})
            for seed in seeds:
                got, ref = loaded.get((arm, seed)), loaded.get((reference, seed))
                if not got or not ref:
                    continue
                cells = {}
                for name in names:
                    if name not in got[1] or name not in ref[1]:
                        continue
                    diff = paired_difference(got[1][name], ref[1][name], 'joint')
                    cells[name] = {'joint': got[0]['entries'][name].get('joint'),
                                   'reference': ref[0]['entries'][name].get('joint'), **diff}
                block[str(seed)] = {'macro': macro(got[0]), 'reference_macro': macro(ref[0]), 'cells': cells,
                                    'segments': got[0].get('segments', {})}
        rows = []
        for name in names:
            row = [name]
            for arm in [reference, *arms]:
                values = [loaded[(arm, s)][0]['entries'].get(name, {}).get('joint') for s in seeds
                          if loaded.get((arm, s))]
                row.append('/'.join('-' if v is None else f'{v:.2f}' for v in values) or '-')
            rows.append(row)
        macros = ['MACRO']
        for arm in [reference, *arms]:
            macros.append('/'.join(f'{macro(loaded[(arm, s)][0]):.3f}' for s in seeds if loaded.get((arm, s))) or '-')
        blocks.append(f'## {split} (seeds {"/".join(map(str, seeds))}, joint)\n\n'
                      + table([macros, *rows], ['entry', reference, *arms]))
    return out, '# R18 confirmation\n\n' + '\n'.join(blocks)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('command', choices=('screen', 'confirm'))
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--arms', default='')
    parser.add_argument('--reference', default='ct')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--markdown', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'screen':
        result, text = screen(args.cache)
    else:
        result, text = confirm(args.cache, args.arms.split(','), args.reference)
    args.out.write_text(json.dumps(result, indent=1, sort_keys=True) + '\n')
    args.markdown.write_text(text)


if __name__ == '__main__':
    main()
