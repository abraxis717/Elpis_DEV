"""R17 G: score the screens against the predeclared plan (screen floors, primary targets, viability, 2x2 interactions,
preservation through training, cost). Unrun arms are listed.

python -B tools/r17_summarize.py --cache DIR --out FILE.json [--markdown FILE.md] [--full]

``--full`` reports the full-schedule runs instead: every arm with all three confirmation seeds, per seed, on the test
and sealed batteries, with paired differences against the parent of the same seed on each mechanism's target entries.

Scores per question: ``joint`` for typed-chain entries (the R16 depth measure), ``correct`` otherwise. Intervals are
paired 95% percentile bootstraps over graphs (1000 draws); a screen is one development seed and only ranks arms.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / 'src')]

from elpis_unified.recurrent.metrics import interval                           # noqa: E402

ROOT = HERE.parent
SQUARES = {'z_by_segment': ('parent', 'zproj', 'seg', 'zproj_seg'),
           'replay_by_preservation': ('parent', 'replay', 'preserve', 'replay_preserve'),
           'typed_by_conditional': ('reader_static', 'typed_static', 'reader_cond', 'typed_cond'),
           'gate_by_anchor': ('gate_none', 'anchor_reader_nogate', 'reader_cond', 'anchor_reader'),
           'replay_by_destination': ('zproj', 'combo_z_replay', 'combo_z_stop', 'combo_z_replay_stop')}
FULL_SQUARES = {'z_by_count_view': ('parent', 'zproj', 'nocounter', 'combo_z_stop')}      # base, A, B, both
SQUARE_ENTRIES = ('works', 'lives', 'owned', 'owner', 'register_chase', 'multi_d3', 'tchain_d12', 'tchain_d16')


def key_of(entry: str) -> str:
    return 'joint' if entry.startswith('tchain') else 'correct'


SPLITS = {'test': 'test-full', 'sealed': 'sealed-sealed'}


class Screens:
    def __init__(self, cache: Path, seed: int = 1, stem: str = 'dev-screen'):
        self.cache, self.seed, self.stem, self._data = cache, seed, stem, {}

    def records(self, arm: str) -> dict | None:
        if arm not in self._data:
            path = self.cache / f'{arm}-{self.seed}-{self.stem}.npz'
            data = dict(np.load(path)) if path.exists() else None
            out: dict = {}
            for k, v in ({} if data is None else data).items():
                entry, field = k.rsplit('/', 1)
                out.setdefault(entry, {})[field] = v
            self._data[arm] = out or None
        return self._data[arm]

    def score(self, arm: str, entry: str) -> float | None:
        rec = self.records(arm)
        return None if rec is None or entry not in rec else round(float(rec[entry][key_of(entry)].mean()), 4)


def difference(screens: Screens, weights: dict, entries) -> dict | None:
    """Mean over ``entries`` of a weighted per-question contrast of arms, with a paired graph bootstrap."""
    values, graphs = [], []
    for i, entry in enumerate(entries):
        recs = {arm: (screens.records(arm) or {}).get(entry) for arm in weights}
        if any(r is None for r in recs.values()):
            return None
        first = next(iter(recs.values()))
        if any(not np.array_equal(r['graph'], first['graph']) for r in recs.values()):
            raise ValueError(f'{entry}: arms were not scored on the same questions')
        values.append(sum(w * recs[arm][key_of(entry)].astype(float) for arm, w in weights.items()))
        graphs.append(first['graph'] + 10_000_000 * i)
    mean, low, high = interval(np.concatenate(values), np.concatenate(graphs))
    return {'difference': mean, 'low': low, 'high': high}


def summarize(screens: Screens, plan: dict) -> dict:
    arms = list(dict.fromkeys(['parent', 'r16parent', *plan['arms']]))
    ran = [a for a in arms if screens.records(a)]
    entries = sorted(screens.records('parent'))
    parent_params = 475_169
    out: dict = {'seed': screens.seed, 'arms': {}, 'not_run': [a for a in arms if a not in ran], 'squares': {}}
    for arm in ran:
        row: dict = {'scores': {e: screens.score(arm, e) for e in entries}}
        row['floors_failed'] = {e: row['scores'][e] for e, f in plan['floors'].items()
                                if row['scores'].get(e) is not None and row['scores'][e] < f}
        row['macro_minus_parent'] = round(float(np.mean([row['scores'][e] - screens.score('parent', e)
                                                         for e in entries if row['scores'][e] is not None])), 4)
        v = plan['viability']
        row['protected_drops'] = {e: round(screens.score(arm, e) - screens.score('parent', e), 4)
                                  for e in v['protected']
                                  if screens.score(arm, e) is not None
                                  and screens.score(arm, e) - screens.score('parent', e) < -v['protected_drop']}
        targets = {}
        for mechanism, spec in plan['primary_targets'].items():
            if arm not in spec['arms'] or 'entries' not in spec:
                continue
            found = [c for c in spec['controls'] if screens.records(c)]
            versus = {c: difference(screens, {arm: 1, c: -1}, spec['entries']) for c in found}
            strongest = min(versus, key=lambda c: versus[c]['difference']) if versus else None
            gain_parent = difference(screens, {arm: 1, 'parent': -1}, spec['entries'])
            falls = {e: round(screens.score(arm, e) - screens.score('parent', e), 4) for e in spec.get('guard', [])
                     if screens.score(arm, e) is not None and screens.score(arm, e) < screens.score('parent', e)}
            viable = None if len(found) < len(spec['controls']) else \
                (gain_parent['difference'] >= v['gain'] and versus[strongest]['difference'] >= v['gain']
                 and not row['protected_drops'] and row['macro_minus_parent'] >= -v['macro_drop'] and not falls)
            targets[mechanism] = {'entries': spec['entries'], 'mean': round(float(np.mean(
                [screens.score(arm, e) for e in spec['entries']])), 4), 'vs_parent': gain_parent, 'vs_controls': versus,
                'strongest_control': strongest, 'controls_not_run': [c for c in spec['controls'] if c not in found],
                'guard_falls': falls, 'viable': viable}
        row['targets'] = targets
        train = screens.cache / f'{arm}-{screens.seed}.train.json'
        if train.exists():
            t = json.loads(train.read_text())
            row['cost'] = {'native_parameters': t.get('native_parameters'),
                           'added_parameters': (t.get('native_parameters') or parent_params) - parent_params,
                           'updates': sum(s['steps'] for s in t.get('stages', [])), 'train_seconds': t.get('seconds'),
                           'preserved_targets': t.get('preserved')}
            stages = [s['name'] for s in t.get('stages', [])]
            battery = t.get('battery', {})
            if battery and stages and stages[-1] in battery:
                final = battery[stages[-1]]
                row['retention'] = {probe: [battery[s][probe][0] for s in stages if s in battery] for probe in final}
                best = {probe: max(values) for probe, values in row['retention'].items()}
                # the R16 preservation rule: a capability that reached .95 must end within .03 of its best
                row['lost_capabilities'] = {probe: {'best': best[probe], 'final': final[probe][0]} for probe in final
                                            if best[probe] >= 0.95 and final[probe][0] < best[probe] - 0.03}
                if 'works' in final:
                    row['works_final_minus_best'] = round(final['works'][0] - best['works'], 4)
                row['stages'] = [s for s in stages if s in battery]
        out['arms'][arm] = row
    combos = [a for a in plan['waves'].get('combination_arms', []) if a in out['arms']]
    if combos:
        union = sorted({e for spec in plan['primary_targets'].values()
                        if set(spec['arms']) & set(combos) for e in spec.get('entries', [])})
        v = plan['viability']
        out['combinations'] = {a: {'union_mean': round(float(np.mean([out['arms'][a]['scores'][e] for e in union])), 4),
                                   'eligible': not out['arms'][a]['protected_drops']
                                   and out['arms'][a]['macro_minus_parent'] >= -v['macro_drop'],
                                   'added_parameters': out['arms'][a].get('cost', {}).get('added_parameters')}
                               for a in combos}
        eligible = [a for a in combos if out['combinations'][a]['eligible']]
        out['best_combination'] = max(eligible, key=lambda a: (out['combinations'][a]['union_mean'],
                                                               -(out['combinations'][a]['added_parameters'] or 0)),
                                      default=None)
    for name, (o, a, b, ab) in SQUARES.items():
        if not all(screens.records(x) for x in (o, a, b, ab)):
            out['squares'][name] = 'NOT RUN'
            continue
        out['squares'][name] = {e: difference(screens, {ab: 1, a: -1, b: -1, o: 1}, [e]) for e in SQUARE_ENTRIES}
        out['squares'][name]['mean_of_targets'] = difference(screens, {ab: 1, a: -1, b: -1, o: 1}, SQUARE_ENTRIES)
    return out


def full_runs(cache: Path, plan: dict, seeds=(40001, 7, 123)) -> dict:
    arms = [a for a in dict.fromkeys(['parent', *plan['arms']])
            if all((cache / f'{a}-{s}-{SPLITS["test"]}.npz').exists() for s in seeds)]
    out: dict = {'seeds': list(seeds), 'arms': {a: {} for a in arms}}
    for split, stem in SPLITS.items():
        for seed in seeds:
            runs = Screens(cache, seed, stem)
            for arm in arms:
                records = runs.records(arm)
                if records is None:
                    continue
                row = out['arms'][arm].setdefault(split, {}).setdefault(str(seed), {})
                row['scores'] = {e: runs.score(arm, e) for e in sorted(records)}
                row['targets'] = {}
                for mechanism, spec in plan['primary_targets'].items():
                    entries = [e for e in spec.get('entries', []) if e in records and e in (runs.records('parent') or {})]
                    if arm in spec['arms'] and entries:
                        row['targets'][mechanism] = {'entries': entries,
                                                     'mean': round(float(np.mean([row['scores'][e] for e in entries])), 4),
                                                     'vs_parent': difference(runs, {arm: 1, 'parent': -1}, entries)}
    for arm in arms:
        for seed in seeds:
            train = cache / f'{arm}-{seed}.train.json'
            if train.exists():
                t = json.loads(train.read_text())
                out['arms'][arm].setdefault('cost', {})[str(seed)] = {
                    'native_parameters': t.get('native_parameters'), 'train_seconds': t.get('seconds'),
                    'updates': sum(st['steps'] for st in t.get('stages', []))}
    out['squares'] = {}
    for name, (o, a, b, ab) in FULL_SQUARES.items():
        weights = {ab: 1, a: -1, b: -1, o: 1}
        for split, stem in SPLITS.items():
            for seed in seeds:
                runs = Screens(cache, seed, stem)
                if not all(runs.records(x) for x in weights):
                    continue
                entries = [e for e in SQUARE_ENTRIES if all(e in runs.records(x) for x in weights)]
                cell = {e: difference(runs, weights, [e]) for e in entries}
                cell['mean_of_entries'] = difference(runs, weights, entries)
                out['squares'].setdefault(name, {}).setdefault(split, {})[str(seed)] = cell
    return out


FULL_COLUMNS = {'test': ('works', 'lives', 'owned', 'owner', 'register_chase', 'tchain_d8', 'tchain_d16', 'walk_c4', 'movedq',
                         'equal', 'join', 'accum_d3', 'live', 'r14_delayed', 'r14_register_lookup', 'r13_local'),
                'sealed': ('works', 'lives', 'owned', 'owner', 'register_chase', 'tchain_d10', 'tchain_d14', 'counted_c11',
                           'movedq_d6', 'equal', 'join', 'accum_d5', 'live', 'r14_delayed', 'r14_register_lookup',
                           'r13_local')}


def square_lines(out: dict) -> list:
    lines = []
    for name, splits in out.get('squares', {}).items():
        lines += [f'## interaction {name} (both - A - B + base, 95% interval over graphs)', '',
                  '| split | seed | mean of entries | low | high |', '|---|---|---|---|---|']
        for split, seeds in splits.items():
            for seed, cell in seeds.items():
                m = cell['mean_of_entries']
                lines.append(f'| {split} | {seed} | {m["difference"]:+.3f} | {m["low"]:+.3f} | {m["high"]:+.3f} |')
        lines.append('')
    return lines


def full_markdown(out: dict) -> str:
    lines = []
    for split in SPLITS:
        names = [e for e in FULL_COLUMNS[split] if any(e in cell['scores'] for row in out['arms'].values()
                                                 for cell in row.get(split, {}).values())]
        lines += [f'## {split}', '', '| arm | seed | ' + ' | '.join(names) + ' |', '|---' * (len(names) + 2) + '|']
        for arm, row in out['arms'].items():
            for seed, cell in row.get(split, {}).items():
                lines.append(f'| {arm} | {seed} | ' + ' | '.join(
                    f"{cell['scores'][e]:.2f}" if e in cell['scores'] else '-' for e in names) + ' |')
        lines.append('')
    return '\n'.join(lines + square_lines(out))


INTERVENTION_COLUMNS = ('works', 'lives', 'owned', 'owner', 'register_chase', 'tchain_d12', 'tchain_d16', 'equal', 'join',
                        'accum_d3', 'movedq', 'redirect', 'tchain_d4', 'sum', 'larger')


def retention(cache: Path, plan: dict, margin: float) -> dict:
    """The retention matrix after every stage, per arm and seed with a training log, and what each run lost under
    the R16 preservation rule (a probe that reached .95 and ended more than ``margin`` below its best)."""
    out: dict = {'margin': margin, 'arms': {}}
    for arm in dict.fromkeys(['parent', *plan['arms']]):
        for path in sorted(cache.glob(f'{arm}-*.train.json')):
            seed = path.name[len(arm) + 1:].split('.')[0]
            battery = json.loads(path.read_text()).get('battery')
            if not seed.isdigit() or not battery:
                continue
            stages = list(battery)
            matrix = {s: {k: v[0] for k, v in battery[s].items()} for s in stages}
            lost = {}
            for probe, final in matrix[stages[-1]].items():
                best = max(matrix[s][probe] for s in stages if probe in matrix[s])
                if best >= 0.95 and final < best - margin:
                    lost[probe] = {'best': round(best, 4), 'final': round(final, 4)}
            out['arms'].setdefault(arm, {})[seed] = {'stages': stages, 'matrix': matrix, 'lost': lost}
    return out


def intervention_runs(cache: Path, plan: dict, seeds=(40001, 7, 123)) -> dict:
    """Each intervention's score next to the unchanged one (``full``), per arm, seed and entry."""
    arms = [a for a in dict.fromkeys(['parent', *plan['arms']])
            if all((cache / f'{a}-{s}-interventions.json').exists() for s in seeds)]
    out: dict = {'seeds': list(seeds), 'arms': {}}
    for arm in arms:
        rows = out['arms'].setdefault(arm, {})
        for seed in seeds:
            full = json.loads((cache / f'{arm}-{seed}-{SPLITS["test"]}.json').read_text())['entries']
            rows.setdefault('full', {})[str(seed)] = {e: full[e][key_of(e)] for e in INTERVENTION_COLUMNS if e in full}
            data = json.loads((cache / f'{arm}-{seed}-interventions.json').read_text())['interventions']
            for name, entries in data.items():
                rows.setdefault(name, {})[str(seed)] = {e: v[key_of(e)] for e, v in entries.items()}
    return out


def intervention_markdown(out: dict) -> str:
    """Seed mean (and the range over seeds) of every intervention, per arm."""
    lines = []
    for arm, rows in out['arms'].items():
        names = [e for e in INTERVENTION_COLUMNS if any(e in cell for row in rows.values() for cell in row.values())]
        lines += [f'## {arm}', '', '| intervention | ' + ' | '.join(names) + ' |', '|---' * (len(names) + 1) + '|']
        for name in ['full', *sorted(k for k in rows if k != 'full')]:
            cells = []
            for e in names:
                values = [cell[e] for cell in rows[name].values() if e in cell]
                cells.append(f'{np.mean(values):.2f} ({min(values):.2f}-{max(values):.2f})' if values else '-')
            lines.append(f'| {name} | ' + ' | '.join(cells) + ' |')
        lines.append('')
    return '\n'.join(lines)


def markdown(out: dict) -> str:
    cols = ('works', 'lives', 'owned', 'owner', 'register_chase', 'multi_d3', 'tchain_d8', 'tchain_d12', 'tchain_d16',
            'counted_c6', 'walk_c4', 'movedq', 'equal', 'live', 'r13_local')
    lines = ['| arm | +params | macro vs parent | ' + ' | '.join(cols) + ' | floors failed | lost in training | viable for |',
             '|---' * (len(cols) + 6) + '|']
    for arm, row in out['arms'].items():
        viable = ', '.join(m for m, t in row['targets'].items() if t['viable']) or '-'
        lines.append(f"| {arm} | {row.get('cost', {}).get('added_parameters', '-')} | {row['macro_minus_parent']:+.3f} | "
                     + ' | '.join(f"{row['scores'][c]:.2f}" if row['scores'].get(c) is not None else '-' for c in cols)
                     + f" | {len(row['floors_failed'])} | {len(row.get('lost_capabilities', {}))} | {viable} |")
    lines.append('')
    lines.append(f"Not run: {', '.join(out['not_run']) or 'none'}")
    return '\n'.join(lines) + '\n'


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--markdown', type=Path)
    parser.add_argument('--full', action='store_true')
    parser.add_argument('--interventions', action='store_true')
    parser.add_argument('--retention', action='store_true')
    args = parser.parse_args(argv)
    plan = json.loads((ROOT / 'evidence' / 'R17' / 'PLAN.json').read_text())
    if args.interventions:
        out, table = (lambda o: (o, intervention_markdown(o)))(intervention_runs(args.cache, plan))
    elif args.retention:
        gates = json.loads((ROOT / 'evidence' / 'R16' / 'predeclared_gates.json').read_text())
        out = retention(args.cache, plan, gates['gates']['preservation']['faculty_margin'])
        table = '\n'.join(f"{arm} {seed}: lost {sorted(r['lost'])}" for arm, runs in out['arms'].items()
                          for seed, r in runs.items())
    elif args.full:
        out, table = (lambda o: (o, full_markdown(o)))(full_runs(args.cache, plan))
    else:
        out, table = (lambda o: (o, markdown(o)))(summarize(Screens(args.cache), plan))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1, sort_keys=True) + '\n')
    if args.markdown:
        args.markdown.write_text(table)
    print(table)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
