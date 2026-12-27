#!/usr/bin/env python3
"""CI profiles over the existing qualification suites (CI.md). run_all.py stays the full historical qualification.

    python -B qualification/run_ci.py --profile fast|regression|extended|experimental [--evidence DIR] [--jobs N]
    python -B qualification/run_ci.py --list
    python -B qualification/run_ci.py --validate

qualification/ci_manifest.json says which check groups each profile runs, their category and how many checks each
must execute. A profile fails on any failed check, a missing or extra check, a crashed or timed-out suite, a gate
newly blocked, an unclassified suite, a package imported from outside this checkout, or a checkout left dirty.
Evidence is written outside the repository.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REPO = ROOT.parent
MANIFEST = HERE / 'ci_manifest.json'
PACKAGES = ('elpis_unified', 'elpis_torch', 'elpis_tower', 'elpis_ooda', 'ooda_dev')
PROFILES = ('fast', 'regression', 'extended', 'experimental')
# The only variables ci_manifest.json's suite_env may set for one suite: which CPU kernels the maths libraries pick.
KERNEL_VARIABLES = ('ATEN_CPU_CAPABILITY', 'MKL_CBWR')
EXPERIMENT_CLASSES = {'EXPERIMENTAL_CAPABILITY': 'experimental', 'PERFORMANCE_MEASUREMENT': 'performance'}
RESOLVE = ('import importlib, json, sys\n'
           'print(json.dumps({n: str(importlib.import_module(n).__path__[0]) for n in sys.argv[1:]}))\n')


def discover() -> dict:
    found = {'predecessor': HERE / 'predecessor.py'}
    found.update({p.stem: p for p in sorted((HERE / 'suites').glob('q*.py'))})
    return found


def load(manifest_path: Path = MANIFEST) -> dict:
    return json.loads(manifest_path.read_text())


def script_of(name: str, entry: dict) -> Path:
    if 'script' in entry:
        return HERE / entry['script']
    return HERE / 'predecessor.py' if name == 'predecessor' else HERE / 'suites' / f'{name}.py'


def receipt_of(name: str, evidence: Path) -> Path:
    if name == 'predecessor':
        return evidence / 'predecessor' / 'predecessor_regression.json'
    phase = 'ci' if name == 'ci_smoke' else 'R' + name.split('_')[0][1:]
    return evidence / phase / f'{name}.json'


def validate(manifest: dict) -> list:
    """Every suite file is classified, every entry has a script, every group a known category and a count."""
    problems = []
    suites = manifest['suites']
    for name in discover():
        if name not in suites:
            problems.append(f'unclassified suite: {name} has no entry in ci_manifest.json')
    for name, entry in suites.items():
        if not script_of(name, entry).is_file():
            problems.append(f'missing suite: {name} is classified but {script_of(name, entry).name} does not exist')
        for group, spec in entry['groups'].items():
            where = f'{name}:{group}'
            if spec.get('category') not in manifest['categories']:
                problems.append(f'{where}: unknown category {spec.get("category")!r}')
            if not spec.get('profiles') or set(spec['profiles']) - set(PROFILES):
                problems.append(f'{where}: profiles must name some of {PROFILES}')
            if not isinstance(spec.get('checks'), int) or spec['checks'] <= 0:
                problems.append(f'{where}: expected check count missing')
            if spec.get('category') in EXPERIMENT_CLASSES and set(spec['profiles']) & {'fast', 'regression'}:
                problems.append(f'{where}: an experimental or measurement group may not gate fast or regression')
            if 'regression' not in spec['profiles'] and not spec.get('rationale'):
                problems.append(f'{where}: a group kept out of regression needs a rationale')
    for name, spec in manifest.get('suite_env', {}).items():
        if name not in suites or not spec.get('set') or set(spec['set']) - set(KERNEL_VARIABLES):
            problems.append(f'suite_env {name}: a classified suite, setting only {KERNEL_VARIABLES}')
        if not spec.get('rationale'):
            problems.append(f'suite_env {name}: needs a rationale')
    return problems


def selection(manifest: dict, profile: str, only: list | None = None) -> list:
    out = []
    for name, entry in manifest['suites'].items():
        if only and name not in only:
            continue
        groups = [g for g, spec in entry['groups'].items() if profile in spec['profiles']]
        if groups:
            out.append((name, entry, groups))
    return out


def module_paths(env: dict) -> dict:
    """Where each package resolves, in an isolated interpreter (installed packages only) and in the suites' own."""
    out = {}
    for label, flags in (('isolated', ['-I', '-B']), ('suite', ['-B'])):
        proc = subprocess.run([sys.executable, *flags, '-c', RESOLVE, *PACKAGES], capture_output=True, text=True,
                              env=env, cwd=str(ROOT), timeout=300)
        if proc.returncode:
            return {'error': proc.stderr.strip().splitlines()[-1] if proc.stderr else 'import failed'}
        out[label] = {k: str(Path(v).resolve()) for k, v in json.loads(proc.stdout).items()}
    return out


def git(*args) -> str | None:
    try:
        proc = subprocess.run(['git', '-C', str(REPO), *args], capture_output=True, text=True, timeout=120)
    except OSError:
        return None
    return proc.stdout if proc.returncode == 0 else None


def checkout_state() -> set | None:
    out = git('status', '--porcelain', '--untracked-files=all')
    return None if out is None else set(out.splitlines())


def cpu_model() -> str | None:
    try:
        lines = Path('/proc/cpuinfo').read_text().splitlines()
    except OSError:
        return None
    return next((line.split(':', 1)[1].strip() for line in lines if line.startswith('model name')), None)


def versions(env: dict) -> dict:
    code = ('import json, platform, torch, numpy; print(json.dumps({"python": platform.python_version(), '
            '"torch": torch.__version__, "numpy": numpy.__version__, "cuda": torch.cuda.is_available(), '
            '"cpu_kernels": torch.backends.cpu.get_cpu_capability()}))')
    proc = subprocess.run([sys.executable, '-B', '-c', code], capture_output=True, text=True, env=env, timeout=300)
    info = json.loads(proc.stdout) if proc.returncode == 0 else {'error': proc.stderr.strip()[-400:]}
    info.update(platform=platform.platform(), cpu_count=os.cpu_count(), cpu_model=cpu_model())
    return info


def run_one(name: str, entry: dict, groups: list, evidence: Path, env: dict, timeout: int) -> dict:
    script = script_of(name, entry)
    specs = entry['groups']
    expected = sum(specs[g]['checks'] for g in groups)
    child = dict(env)
    if list(specs) != ['all']:
        child['ELPIS_CHECK_GROUPS'] = ','.join(groups)
    log = evidence / 'logs' / f'{name}.log'
    log.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    try:
        proc = subprocess.run([sys.executable, '-B', str(script)], cwd=str(ROOT), env=child, capture_output=True,
                              text=True, timeout=timeout)
        output, code = proc.stdout + proc.stderr, proc.returncode
    except subprocess.TimeoutExpired as exc:
        output = f'{exc.stdout or ""}{exc.stderr or ""}\nTIMEOUT after {timeout} s\n'
        code = None
    log.write_text(output)
    result = {'suite': name, 'groups': groups, 'categories': sorted({specs[g]['category'] for g in groups}),
              'expected_checks': expected, 'seconds': round(time.time() - started, 1), 'returncode': code,
              'log': str(log.relative_to(evidence)), 'checks_total': 0, 'checks_passed': 0, 'failed': [],
              'blocked': [], 'problems': []}
    path = receipt_of(name, evidence)
    if code is None:
        result['problems'].append(('engineering', f'timed out after {timeout} s'))
    if not path.is_file():
        missing = 'ModuleNotFoundError' in output or 'ImportError' in output
        result['problems'].append(('dependency' if missing else 'engineering', 'no receipt: the suite did not finish: '
                                   + (output.strip().splitlines()[-1] if output.strip() else 'no output')))
        return result
    receipt = json.loads(path.read_text())
    result['receipt_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
    result['checks_total'], result['checks_passed'] = receipt['checks_total'], receipt['checks_passed']
    result['blocked'] = sorted(b['gate'] for b in receipt.get('blocked', []))
    for check in receipt['checks']:
        if not check['ok']:
            group = check.get('group') or groups[0]
            category = specs[group]['category']
            result['failed'].append({'check': check['check'], 'group': group, 'category': category,
                                     'detail': check.get('detail')})
            result['problems'].append((EXPERIMENT_CLASSES.get(category, 'engineering'), check['check']))
    if receipt['checks_total'] != expected:
        kind = 'missing' if receipt['checks_total'] < expected else 'unclassified extra'
        result['problems'].append(('engineering', f'{kind} checks: executed {receipt["checks_total"]}, the manifest '
                                                  f'expects {expected}'))
    if list(specs) != ['all'] and sorted(receipt.get('groups') or []) != sorted(groups):
        result['problems'].append(('engineering', f'groups run {receipt.get("groups")} are not the groups asked'))
    new = sorted(set(result['blocked']) - set(entry.get('blocked_gates', [])))
    if new:
        result['problems'].append(('dependency', f'gates newly blocked: {new}'))
    if code not in (0, 3) and not result['failed']:
        result['problems'].append(('engineering', f'exit status {code} without a failed check'))
    return result


def summarize(report: dict) -> str:
    """A short Markdown summary: what ran, what failed and in which class."""
    t = report['totals']
    lines = [f'## Elpis PyTorch CI: {report["profile"]} profile, {"PASS" if report["passed"] else "FAIL"}', '',
             f'Commit `{(report["commit"] or "unknown")[:12]}`; {report["environment"].get("python")} / torch '
             f'{report["environment"].get("torch")}; {report["jobs"]} parallel suites; {report["seconds"]} s.', '',
             f'CPU {report["environment"].get("cpu_model")}; native maths kernels'
             + ''.join(f', except {name}: {" ".join(f"{k}={v}" for k, v in s.items())}'
                       for name, s in report['kernel_settings'].items()) + '.', '',
             f'Checks executed {t["executed"]}, passed {t["passed"]}, failed {t["failed"]}, blocked gates '
             f'{t["blocked_gates"]}, not run by this profile {t["not_selected"]}.', '']
    for kind, title in (('engineering', 'Engineering failures'), ('dependency', 'Missing dependencies'),
                        ('experimental', 'Experimental failures'), ('performance', 'Measurement failures')):
        items = report['failures'].get(kind)
        if items:
            lines += [f'### {title}', ''] + [f'- `{suite}`: {text}' for suite, text in items[:40]] + ['']
    slow = sorted(report['suites'], key=lambda s: -s['seconds'])[:6]
    lines += ['| slowest suite | seconds | checks |', '|---|---|---|']
    lines += [f'| {s["suite"]} | {s["seconds"]} | {s["checks_passed"]}/{s["checks_total"]} |' for s in slow]
    return '\n'.join(lines) + '\n'


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--profile', choices=PROFILES)
    parser.add_argument('--evidence', type=Path, help='output directory outside the repository (default: temporary)')
    parser.add_argument('--jobs', type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument('--suites', help='comma-separated subset, for local debugging')
    parser.add_argument('--list', action='store_true')
    parser.add_argument('--validate', action='store_true')
    args = parser.parse_args(argv)
    manifest = load()
    problems = validate(manifest)
    for problem in problems:
        print('INVENTORY:', problem)
    if args.validate or problems:
        print('inventory', 'FAIL' if problems else 'OK', f'({len(manifest["suites"])} suites)')
        return 1 if problems else 0
    if args.list:
        for name, entry in manifest['suites'].items():
            for group, spec in entry['groups'].items():
                print(f'{name:24s} {group:20s} {spec["category"]:28s} {spec["checks"]:4d}  {",".join(spec["profiles"])}')
        return 0
    if not args.profile:
        parser.error('--profile, --list or --validate is required')
    evidence = (args.evidence or Path(tempfile.mkdtemp(prefix='elpis-ci-', dir=os.environ.get('RUNNER_TEMP')))).resolve()
    if evidence.is_relative_to(REPO):
        parser.error(f'evidence must be outside the repository: {evidence}')
    evidence.mkdir(parents=True, exist_ok=True)

    env = dict(os.environ, ELPIS_EVIDENCE_DIR=str(evidence), PYTHONDONTWRITEBYTECODE='1', PYTHONNOUSERSITE='1',
               PYTHONHASHSEED='0', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
               # several suites set 4 threads; spin-waiting OpenMP pools run side by side stall for minutes
               OMP_WAIT_POLICY='PASSIVE', GOMP_SPINCOUNT='0', KMP_BLOCKTIME='0')
    env.pop('PYTHONPATH', None)
    env.pop('ELPIS_CHECK_GROUPS', None)
    for variable in KERNEL_VARIABLES:
        env.pop(variable, None)
    started = time.time()
    before = checkout_state()
    failures: dict = {}
    paths = module_paths(env)
    print('imported module paths:', json.dumps(paths, indent=1), flush=True)
    outside = [f'{label}:{name} -> {path}' for label, found in paths.items() if label != 'error'
               for name, path in found.items() if not Path(path).is_relative_to(ROOT)]
    if 'error' in paths:
        failures.setdefault('dependency', []).append(('imports', paths['error']))
    if outside:
        failures.setdefault('engineering', []).append(
            ('imports', f'packages resolve outside the checkout under test (stale or global install): {outside}'))

    chosen = selection(manifest, args.profile, args.suites.split(',') if args.suites else None)
    weights = manifest.get('suite_weight_seconds', {})
    chosen.sort(key=lambda item: -weights.get(item[0], 1))
    timeouts = manifest['suite_timeout_seconds']
    kernels = {name: spec['set'] for name, spec in manifest.get('suite_env', {}).items()}
    results = []
    if not failures:
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
            futures = [pool.submit(run_one, name, entry, groups, evidence, dict(env, **kernels.get(name, {})),
                                   timeouts.get(name, timeouts['default'])) for name, entry, groups in chosen]
            for future in concurrent.futures.as_completed(futures):
                r = future.result()
                results.append(r)
                status = 'PASS' if not r['problems'] else 'FAIL'
                print(f'[{status}] {r["suite"]:24s} {r["checks_passed"]}/{r["checks_total"]} checks '
                      f'{r["seconds"]}s', flush=True)
                for kind, text in r['problems']:
                    failures.setdefault(kind, []).append((r['suite'], text))
    after = checkout_state()
    if before is not None and after is not None and after != before:
        failures.setdefault('engineering', []).append(('checkout', f'qualification changed the checkout: '
                                                                    f'{sorted(after ^ before)[:20]}'))
    ran = {r['suite'] for r in results}
    if not failures and ran != {name for name, _, _ in chosen}:
        failures.setdefault('engineering', []).append(('selection', 'selected suites did not all report'))

    not_selected = [{'suite': name, 'group': g, 'checks': spec['checks'], 'category': spec['category'],
                     'rationale': spec.get('rationale', f'not part of the {args.profile} profile')}
                    for name, entry in manifest['suites'].items() for g, spec in entry['groups'].items()
                    if args.profile not in spec['profiles'] and not spec.get('optional')]
    report = {
        'schema': 'elpis-pytorch-ci-report/1', 'profile': args.profile, 'passed': not failures,
        'commit': (git('rev-parse', 'HEAD') or '').strip() or None,
        'checkout_clean_after': None if after is None else after == before,
        'environment': versions(env), 'module_paths': paths,
        'kernel_settings': {name: kernels[name] for name, _, _ in chosen if name in kernels}, 'jobs': args.jobs,
        'manifest_sha256': hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
        'seconds': round(time.time() - started, 1),
        'totals': {'executed': sum(r['checks_total'] for r in results),
                   'passed': sum(r['checks_passed'] for r in results),
                   'failed': sum(len(r['failed']) for r in results),
                   'blocked_gates': sum(len(r['blocked']) for r in results),
                   'not_selected': sum(n['checks'] for n in not_selected)},
        'failures': failures, 'suites': sorted(results, key=lambda r: r['suite']), 'not_selected': not_selected,
    }
    (evidence / 'ci_manifest.json').write_bytes(MANIFEST.read_bytes())
    (evidence / 'summary.json').write_text(json.dumps(report, indent=1) + '\n')
    text = summarize(report)
    (evidence / 'summary.md').write_text(text)
    if os.environ.get('GITHUB_STEP_SUMMARY'):
        with open(os.environ['GITHUB_STEP_SUMMARY'], 'a') as handle:
            handle.write(text)
    print(text)
    print('evidence:', evidence)
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    sys.exit(main())
