"""Assemble evidence/R20 from the run directories (PROTOCOL.md). Missing inputs are listed, never filled.

    python -B tools/r20_evidence.py --work DIR --r18 DIR --out evidence/R20 [--tag act_compute]

``--work`` holds ``confirm/ records/ baseline/ assays/ interventions/ localize/ traces/ legacy/ overfit/ audit/
state/ params/ runtime.json``.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))

import r19_report as rep19                                                    # noqa: E402
import r20_report as rep20                                                    # noqa: E402

SEEDS = (40001, 7, 123)


def read(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def write(out: Path, name: str, value) -> None:
    (out / name).write_text(json.dumps(value, indent=1, sort_keys=True) + '\n')


def mean(values):
    values = [v for v in values if v is not None]
    return round(sum(values) / len(values), 4) if values else None


def causal(work: Path, tag: str, missing: list) -> dict:
    out: dict = {'rows': None, 'seeds': {}}
    for seed in SEEDS:
        ours = read(work / 'interventions' / f'{tag}-{seed}.json')
        if ours is None:
            missing.append(f'interventions {tag} {seed}')
            continue
        out['rows'] = ours['rows']
        table = ours['interventions']
        complete = table['complete']
        rows = {}
        for name, entries in table.items():
            drops = {e: round(complete[e]['joint'] - v['joint'], 4) for e, v in entries.items()}
            rows[name] = {'mean_joint': mean(v['joint'] for v in entries.values()),
                          'mean_joint_drop': mean(drops.values()), 'drop_by_entry': drops}
        block = {'interventions': rows}
        theirs = read(work / 'interventions' / f'r19-{seed}.json')
        if theirs:
            block['r19_complete'] = {e: v['joint'] for e, v in theirs['interventions']['complete'].items()}
            block['r19_complete_mean_joint'] = mean(block['r19_complete'].values())
        out['seeds'][str(seed)] = block
    return out


def localization(work: Path, tag: str, missing: list) -> dict:
    out: dict = {}
    for arm, pattern in (('r20', f'localize/{tag}-{{}}.json'), ('r19', 'baseline/base-{}-dev-localize.json')):
        total, seeds = collections.Counter(), {}
        for seed in SEEDS:
            d = read(work / pattern.format(seed))
            if d is None:
                missing.append(f'localization {arm} {seed}')
                continue
            seeds[str(seed)] = d['totals']
            total.update(d['totals'])
        out[arm] = {'per_seed': seeds, 'totals': dict(total.most_common()), 'failed': sum(total.values())}
    return out


def training(work: Path, tag: str, missing: list) -> dict:
    out = {}
    stage = suffix(tag)
    names = [f'{tag}-{s}' for s in SEEDS] + [f'{tag}c16-{s}' for s in SEEDS] + [f'conditioned_reads{stage}-40001',
                                                                               f'{tag}fresh-40001']
    if stage:                                           # the checkpoints a consolidation continued from
        names += [f'act_compute-{s}' for s in SEEDS] + ['conditioned_reads-40001', 'act_computefresh-40001']
    for name in names:
        d = read(work / 'confirm' / f'{name}.train.json')
        if d is None:
            missing.append(f'training {name}')
        else:
            out[name] = d
    return out


def suffix(tag: str) -> str:
    return tag[len('act_compute'):] if tag.startswith('act_compute') else ''


def comparison(work: Path, tag: str, other: str, missing: list) -> dict | None:
    """Two checkpoints of seed 40001 on the same entries and assays."""
    out = {}
    for name in (tag, other):
        records = rep19.Records(work / 'records', name, 40001)
        assay = read(work / 'assays' / f'{name}-40001-test.json')
        info = read(work / 'confirm' / f'{name}-40001.train.json')
        if records.report is None:
            missing.append(f'comparison records {name}')
            return None
        caps = rep20.capability_values(records)
        out[name] = {'mean_joint': mean(e['joint'] for e in records.report['entries'].values()),
                     'capabilities': {k: v for k, v in caps.items() if not isinstance(v, dict)},
                     'assays': None if assay is None else {k: v['joint'] for k, v in assay['families'].items()},
                     'multibyte': None if assay is None else assay['multibyte']['overall'],
                     'parameters': None if info is None else info['parameters'],
                     'total_parameters': None if info is None else sum(info['parameters'].values())}
    pair = rep19.paired(rep19.Records(work / 'records', tag, 40001), rep19.Records(work / 'records', other, 40001))
    out['paired'] = pair
    return out


def overfit(work: Path, missing: list) -> dict:
    out = {}
    for path in sorted((work / 'overfit').glob('group*.json')) + [work / 'overfit' / 'spell.json']:
        d = read(path)
        if d is None:
            missing.append(f'overfit {path.name}')
            continue
        for family, row in d['families'].items():
            out[family] = {**row, 'steps': d['steps'], 'arm': d['arm'], 'seed': d['seed']}
    return out


def representability(work: Path, missing: list) -> dict:
    out = {'collisions': read(work / 'audit' / 'collisions.json'), 'screen_programs': {}}
    for seed in SEEDS:
        d = read(work / 'audit' / f'representability-{seed}.json')
        if d is None:
            missing.append(f'representability {seed}')
        else:
            out['screen_programs'][str(seed)] = d
    return out


def state(work: Path, out: Path, tag: str, missing: list) -> None:
    runs = {}
    for arm in ('r19', tag):
        for seed in SEEDS:
            d = read(work / 'state' / f'{arm}-{seed}.json')
            if d is not None:
                runs[f'{arm}-{seed}'] = d
    if not runs:
        missing.append('state analysis')
        return
    write(out, 'SI_STATE_CONTENT.json', {k: v['probes'] for k, v in runs.items()})
    write(out, 'SI_COUNTERFACTUALS.json', {k: v['exchanges'] for k, v in runs.items()})
    lines = ['# R20B: the recurrent state over internal events', '',
             'Probes are linear classifiers on detached states of the screen suite (even rows train, odd rows test);',
             'exchanges swap one representation between the two members of matched pairs (`tools/r20_state.py`).', '']
    for key, v in runs.items():
        lines += [f'## {key}', '', '| probe | accuracy | majority | first event |', '|---|---|---|---|']
        lines += [f"| {n} | {p['accuracy']:.3f} | {p['majority']:.3f} | {p['first_event']:.3f} |"
                  for n, p in v['probes'].items()]
        lines += ['', '| event | norm | variance | between-example cosine | cosine to first event | effective rank | '
                  'first-operand probe |', '|---|---|---|---|---|---|---|']
        lines += [f"| {e} | {r['norm']} | {r['variance']} | {r['between_examples_cosine']} | "
                  f"{r['cosine_to_first_event']} | {r['effective_rank']} | {r['first_operand_probe']['accuracy']} |"
                  for e, r in v['evolution'].items()]
        lines += ['', 'Operation-loss gradient norm reaching the state after each event (teacher forced): '
                  + ', '.join(f'{e}: {g:g}' for e, g in v['gradient_norm_by_event'].items()), '',
                  '| pair differs in | ' + ' | '.join(next(iter(v['exchanges'].values()))) + ' |',
                  '|---|' + '---|' * len(next(iter(v['exchanges'].values())))]
        lines += [f"| {pair} | " + ' | '.join(f"{x['own']:.2f} / {x['donor_answer']:.2f}" for x in row.values()) + ' |'
                  for pair, row in v['exchanges'].items()]
        lines += ['', 'Exchange cells: fraction following their own behaviour / the partner\'s answer, over pairs '
                  'whose behaviour differs.', '']
    (out / 'SI_STATE_EVOLUTION.md').write_text('\n'.join(lines))


def parameters(work: Path, missing: list) -> dict:
    out = {}
    for path in sorted((work / 'params').glob('*.json')):
        out[path.stem] = read(path)
    if not out:
        missing.append('parameter audit')
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument('--work', type=Path, required=True)
    p.add_argument('--r18', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--tag', default='act_compute')
    a = p.parse_args(argv)
    missing: list = []
    a.out.mkdir(parents=True, exist_ok=True)
    rep20.main(['--records', str(a.work / 'records'), '--r19', str(a.work / 'baseline'), '--assays',
                str(a.work / 'assays'), '--r18', str(a.r18), '--tag', a.tag, '--out', str(a.out)])
    write(a.out, 'CAUSAL_INTERVENTIONS.json', causal(a.work, a.tag, missing))
    write(a.out, 'FAILURE_LOCALIZATION.json', localization(a.work, a.tag, missing))
    write(a.out, 'TRAINING.json', training(a.work, a.tag, missing))
    for name, other in (('ALLOCATION_COMPARISON.json', f'conditioned_reads{suffix(a.tag)}'), ('FRESH_COMPARISON.json',
                                                                              f'{a.tag}fresh')):
        result = comparison(a.work, a.tag, other, missing)
        if result:
            write(a.out, name, result)
    traces = read(a.work / 'traces' / f'{a.tag}-40001.json')
    if traces:
        write(a.out, 'EVENT_TRACES.json', traces)
    else:
        missing.append('traces')
    legacy = {str(s): read(a.work / 'legacy' / f'{a.tag}-{s}.json') for s in SEEDS}
    write(a.out, 'LEGACY_CHECK.json', legacy)
    write(a.out, 'SMALL_OVERFIT.json', overfit(a.work, missing))
    write(a.out, 'KEY_REPRESENTABILITY.json', representability(a.work, missing))
    state(a.work, a.out, a.tag, missing)
    write(a.out, 'PARAMETER_AUDIT.json', parameters(a.work, missing))
    decision = read(a.work / 'devcheck' / 'summary.json')
    if decision:
        write(a.out, 'CONSOLIDATION_ADOPTION.json', decision)
    runtime = a.work / 'runtime.json'
    if runtime.exists():
        shutil.copy(runtime, a.out / 'PERFORMANCE.json')
    else:
        missing.append('runtime')
    sums = [f'{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.name}'
            for f in sorted(a.out.iterdir()) if f.is_file() and f.name != 'SHA256SUMS']
    (a.out / 'SHA256SUMS').write_text('\n'.join(sums) + '\n')
    print('missing:', missing)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
