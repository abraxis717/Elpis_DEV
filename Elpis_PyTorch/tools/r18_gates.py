"""Apply R16's gates (unchanged) and R18's predeclared ones to the confirmation runs, per seed.

python -B tools/r18_gates.py --cache DIR --r13 DIR --base DIR --arms ct,combined,... --out DIR

Inherited: ``r16_gates`` mechanical, representation, faculty, depth, composition and preservation, with the
thresholds of ``evidence/R16/predeclared_gates.json``. R18 (``evidence/R18/PREDECLARED_GATES.json``): restated
targets, protected cells against the parent, causal evidence, and the claim rule on each arm's target cells
(``PLAN.json``), against ``ct`` and, for architecture claims, against the matched controls. Writes
CAPABILITY_GATES.json, INTERVENTIONS.json and PER_SEED_RESULTS.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import types
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'src')]

import r16_gates                                                                # noqa: E402
import r18_experiments as experiments                                           # noqa: E402
from elpis_unified.recurrent.metrics import paired_difference                   # noqa: E402

SEEDS = r16_gates.SEEDS
EVIDENCE = HERE.parent / 'evidence'
CONTROLS = ('dense_matched', 'compute_matched')
ARCHITECTURE = ('combined', 'si_gru', 'si_dest')


def direct_files(cache: Path) -> None:
    """R16's preservation gate reads the R13 direct path as ``direct-SEED``: the r13_direct arm's evaluation."""
    for seed in SEEDS:
        for suffix in ('json', 'npz'):
            source, target = cache / f'r13_direct-{seed}-test-full.{suffix}', cache / f'direct-{seed}-test-full.{suffix}'
            if source.exists() and not target.exists():
                target.write_bytes(source.read_bytes())


def mechanical(runs, arm: str, qualification: Path | None) -> list:
    out = []
    for name in ('q16_native', 'q18_si'):
        receipt = None if qualification is None else r16_gates.read(qualification / f'{name}.json')
        out.append({'check': name, 'ok': None if receipt is None else receipt['checks_failed'] == 0})
    for seed in SEEDS:
        train = r16_gates.read(runs.cache / f'{arm}-{seed}.train.json')
        path = runs.cache / f'{arm}-{seed}.pt'
        out.append({'check': f'frozen_unchanged_{seed}',
                    'ok': None if train is None else train.get('frozen', {}).get('unchanged')})
        out.append({'check': f'checkpoint_matches_record_{seed}',
                    'ok': None if train is None or not path.exists()
                    else hashlib.sha256(path.read_bytes()).hexdigest() == train['checkpoint_sha256']})
    return out


def restated(runs, arm: str, seed: int, targets: dict, missing_entries: tuple = ()) -> list:
    stem, cut = f'{arm}-{seed}-test-full', f'{arm}-{seed}-interventions'
    report = runs.report(stem)
    if report is None:
        return [r16_gates.check('evaluation', None, 1.0)]
    selection = []
    for name in report['entries']:
        rec = runs.records(stem, name)
        needed = int(rec['queries_needed'].sum())
        if needed:
            selection.append(int(rec['queries_right'].sum()) / needed)
    check, mean = r16_gates.check, r16_gates.mean
    out = [check('operand_selection', round(float(np.mean(selection)), 4), targets['operand_selection'])]
    for depth in (4, 8, 16):
        out.append(check(f'autonomous_depth{depth}', mean(runs.records(stem, f'tchain_d{depth}'), 'joint'),
                         targets[f'autonomous_depth{depth}']))
    out.append(check('heldout_register_chain', mean(runs.records(stem, 'register_chase'), 'joint'),
                     targets['heldout_register_chain']))
    out.append(check('supplied_count16', mean(runs.records(cut, 'supplied_count/tchain_d16'), 'joint'),
                     targets['supplied_count16']))
    entries = missing_entries or ('tchain_missing', 'unresolved_missing', 'works_missing')
    missing = [mean(runs.records(stem, e)) for e in entries]
    out.append(check('missing_support_unresolved', None if any(v is None for v in missing) else min(missing),
                     targets['missing_support_unresolved'], entries=dict(zip(entries, missing))))
    return out


def protected(runs, arm: str, seed: int) -> dict:
    ours, parent = runs.report(f'{arm}-{seed}-test-full'), runs.report(f'parent-{seed}-test-full')
    if ours is None or parent is None:
        return {'status': 'BLOCKED'}
    cells, fallen = 0, {}
    for name, entry in parent['entries'].items():
        if entry.get('joint') is None or entry['joint'] < 0.98 or name not in ours['entries']:
            continue
        cells += 1
        delta = round(ours['entries'][name]['joint'] - entry['joint'], 4)
        if delta < -0.01:
            fallen[name] = {'parent': entry['joint'], 'arm': ours['entries'][name]['joint']}
    return {'status': 'PASS' if not fallen else 'FAIL', 'cells': cells, 'fallen': fallen}


def causal(runs, arm: str, seed: int, cases: dict) -> list:
    stem, cut = f'{arm}-{seed}-test-full', f'{arm}-{seed}-interventions'
    spec = experiments.spec_of(arm)
    out = []
    for name, (label, entry) in ((k, v) for k, v in cases.items() if k != 'rule'):
        if name in ('si', 'persistent_state') and not spec.get('si'):
            out.append({'check': name, 'ok': True, 'not_applicable': 'no SI in this arm'})
            continue
        base, removed = runs.records(stem, entry), runs.records(cut, f'{label}/{entry}')
        diff = None if base is None or removed is None else paired_difference(base, removed, 'joint')
        ok = None if diff is None else diff['difference'] >= 0.2 and diff['low'] > 0
        out.append({'check': name, 'intervention': label, 'entry': entry, 'ok': ok, 'drop': diff})
    return out


def claim(runs, arm: str, reference: str, cells: list, protected_by_seed: dict) -> dict:
    """The predeclared claim rule: paired (arm - reference) on every seed and target cell with every lower bound
    above 0, **and** no protected cell lost (against the parent) on any seed. Also lists the cells the arm loses that
    the reference keeps, so damage that training alone causes can be told apart from the mechanism's."""
    out, holds = {}, True
    for entry in cells:
        out[entry] = {}
        for seed in SEEDS:
            a = runs.records(f'{arm}-{seed}-test-full', entry)
            b = runs.records(f'{reference}-{seed}-test-full', entry)
            diff = None if a is None or b is None else paired_difference(a, b, 'joint')
            out[entry][str(seed)] = diff
            holds = holds and diff is not None and diff['low'] > 0
    kept = all(protected_by_seed[str(seed)]['status'] == 'PASS' for seed in SEEDS)
    beyond = {str(seed): sorted(set(protected_by_seed[str(seed)].get('fallen', {}))
                                - set(protected(runs, reference, seed).get('fallen', {}))) for seed in SEEDS}
    return {'reference': reference, 'target_cells_established': holds, 'protected_cells_kept': kept,
            'established': holds and kept, 'lost_beyond_reference': beyond, 'cells': out}


def interventions(runs, arm: str) -> dict:
    out = {}
    for seed in SEEDS:
        report = runs.report(f'{arm}-{seed}-interventions')
        if report:
            out[str(seed)] = {label: {name: e.get('joint') for name, e in entries.items()}
                              for label, entries in report['interventions'].items()}
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--r13', type=Path, required=True)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--arms', required=True)
    parser.add_argument('--qualification', type=Path, help='directory with q16_native.json and q18_si.json')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    direct_files(args.cache)
    r16_evidence = EVIDENCE / 'R16'
    gates = json.loads((r16_evidence / 'predeclared_gates.json').read_text())['gates']
    r18 = json.loads((EVIDENCE / 'R18' / 'PREDECLARED_GATES.json').read_text())
    plan = experiments.plan()
    runs = r16_gates.Runs(args.cache, r16_evidence)
    runs.r13 = args.r13
    r16_gates.experiments = types.SimpleNamespace(                              # R16 loads an R18 arm through R18
        load=lambda cache, arm, seed, r13: experiments.load(arm, seed, cache, r13, args.base))
    capability, causal_report, per_seed = {}, {}, {}
    arms = args.arms.split(',')
    for arm in arms:
        status = r16_gates.status
        rows = mechanical(runs, arm, args.qualification)
        block = {'mechanical': {'status': status(rows), 'checks': rows}}
        rows = r16_gates.representation(runs, arm, gates)
        block['representation'] = {'status': status(rows), 'checks': rows}
        for name in ('faculty', 'depth', 'composition', 'preservation'):
            block[name] = {}
            for seed in SEEDS:
                rows = getattr(r16_gates, name)(runs, arm, seed, gates)
                block[name][str(seed)] = {'status': status(rows), 'checks': rows}
        block['r18_targets'], block['r18_protected'], block['r18_causal'] = {}, {}, {}
        for seed in SEEDS:
            rows = restated(runs, arm, seed, r18['targets_restated'], gates['composition']['missing_unresolved']['entries'])
            block['r18_targets'][str(seed)] = {'status': status(rows), 'checks': rows}
            block['r18_protected'][str(seed)] = protected(runs, arm, seed)
            rows = causal(runs, arm, seed, r18['causal_evidence'])
            block['r18_causal'][str(seed)] = {'status': status(rows), 'checks': rows}
        targets = plan['target_cells'].get(arm)
        if targets:
            block['claim_vs_ct'] = claim(runs, arm, 'ct', targets, block['r18_protected'])
            if arm in ARCHITECTURE:
                block['claim_vs_controls'] = {c: claim(runs, arm, c, targets, block['r18_protected'])
                                              for c in CONTROLS}
        capability[arm] = block
        causal_report[arm] = interventions(runs, arm)
        print(arm, 'done', flush=True)
    for split, suite in (('test', 'full'), ('sealed', 'sealed')):
        for arm in (*arms, 'parent', 'factored', 'r13_direct'):
            for seed in SEEDS:
                report = runs.report(f'{arm}-{seed}-{split}-{suite}')
                if report:
                    per_seed.setdefault(split, {}).setdefault(arm, {})[str(seed)] = {
                        'joint': {k: e.get('joint') for k, e in report['entries'].items()},
                        'segments': report.get('segments', {})}
    args.out.mkdir(parents=True, exist_ok=True)
    dump = lambda name, value: (args.out / name).write_text(json.dumps(value, indent=1, sort_keys=True) + '\n')  # noqa
    dump('CAPABILITY_GATES.json', capability)
    dump('INTERVENTIONS.json', causal_report)
    dump('PER_SEED_RESULTS.json', per_seed)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
