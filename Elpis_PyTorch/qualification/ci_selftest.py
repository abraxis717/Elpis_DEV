#!/usr/bin/env python3
"""Plant each kind of breakage in a throwaway checkout of this commit and require the CI runner to fail on it.

    python -B qualification/ci_selftest.py [--out FILE]

Run it with an interpreter that has the pinned dependencies (environment/setup_ci.sh). It adds a temporary git
worktree and a temporary environment that installs that worktree, and removes both afterwards.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent


def sh(*args, cwd=None, env=None, check=True) -> subprocess.CompletedProcess:
    proc = subprocess.run(args, cwd=cwd, env=env, capture_output=True, text=True, timeout=1800)
    if check and proc.returncode:
        raise RuntimeError(f'{args}: {proc.stdout[-800:]}{proc.stderr[-800:]}')
    return proc


def append(path: Path, text: str) -> None:
    path.write_text(path.read_text() + text)


def replace(path: Path, old: str, new: str) -> None:
    text = path.read_text()
    if text.count(old) != 1:
        raise RuntimeError(f'fixture anchor not found once in {path.name}: {old!r}')
    path.write_text(text.replace(old, new))


# name -> (mutation of the fixture's Elpis_PyTorch/, run_ci arguments, text its output must contain)
CASES = {
    'broken import': (lambda t: append(t / 'src/elpis_unified/__init__.py', '\nimport elpis_fixture_missing\n'),
                      ['--profile', 'fast', '--suites', 'q2_ownership'], 'elpis_fixture_missing'),
    'deterministic regression': (lambda t: replace(t / 'src/elpis_unified/native/r17.py', "reader: str = 'none'",
                                                   "reader: str = 'both'"),
                                 ['--profile', 'fast', '--suites', 'ci_smoke'], 'Engineering failures'),
    'unclassified suite': (lambda t: (t / 'qualification/suites/q99_fixture.py').write_text('raise SystemExit(0)\n'),
                           ['--validate'], 'unclassified suite: q99_fixture'),
    'missing suite': (lambda t: (t / 'qualification/suites/q12_topology.py').unlink(),
                      ['--validate'], 'missing suite: q12_topology'),
    'missing expected check': (lambda t: replace(t / 'qualification/suites/q2_ownership.py',
                                                 "'same seed, same weights')", "'same seed, same weights') if 0 else None"),
                               ['--profile', 'fast', '--suites', 'q2_ownership'], 'missing checks'),
    'checkout left dirty': (lambda t: replace(t / 'qualification/ci_smoke.py', "    suite = Suite('ci_smoke', 'ci')",
                                              "    suite = Suite('ci_smoke', 'ci')\n"
                                              "    Path(__file__).with_name('leftover.txt').write_text('x')"),
                            ['--profile', 'fast', '--suites', 'ci_smoke'], 'changed the checkout'),
    'intact checkout passes': (lambda t: None, ['--profile', 'fast', '--suites', 'ci_smoke,q2_ownership'], 'PASS'),
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    work = Path(tempfile.mkdtemp(prefix='elpis-selftest-'))
    tree, venv = work / 'repo', work / 'venv'
    results = {}
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PYTHONNOUSERSITE='1')
    env.pop('PYTHONPATH', None)
    env.pop('GITHUB_STEP_SUMMARY', None)
    try:
        sh('git', '-C', str(REPO), 'worktree', 'add', '--detach', str(tree), 'HEAD')
        sh(sys._base_executable, '-m', 'venv', str(venv))
        python = str(venv / 'bin/python')
        purelib = sh(python, '-c', 'import sysconfig; print(sysconfig.get_path("purelib"))').stdout.strip()
        # every site-packages directory this interpreter sees (a .pth inside one of them is not followed)
        Path(purelib, 'zz_parent.pth').write_text(''.join(p + '\n' for p in sys.path if p.endswith('site-packages')))
        sh(python, '-m', 'pip', 'install', '-q', '--no-deps', '--no-build-isolation', '-e', str(tree / 'Elpis_PyTorch'))
        target = tree / 'Elpis_PyTorch'
        for name, (mutate, argv, needle) in CASES.items():
            sh('git', '-C', str(tree), 'checkout', '-q', '--', '.')
            sh('git', '-C', str(tree), 'clean', '-qfd')
            mutate(target)
            proc = sh(python, '-B', 'qualification/run_ci.py', *argv, '--evidence', str(work / name.replace(' ', '_')),
                      cwd=target, env=env, check=False)
            expect_pass = name == 'intact checkout passes'
            ok = (proc.returncode == 0) == expect_pass and needle in proc.stdout
            results[name] = {'ok': ok, 'returncode': proc.returncode, 'expected_text': needle,
                             'tail': proc.stdout.strip().splitlines()[-6:]}
            print(f'[{"PASS" if ok else "FAIL"}] {name}: run_ci exit {proc.returncode}', flush=True)
            if not ok:
                print('\n'.join((proc.stdout + proc.stderr).strip().splitlines()[-25:]), flush=True)
    finally:
        sh('git', '-C', str(REPO), 'worktree', 'remove', '--force', str(tree), check=False)
        shutil.rmtree(work, ignore_errors=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(results, indent=1) + '\n')
    passed = bool(results) and all(r['ok'] for r in results.values()) and len(results) == len(CASES)
    print('self-test', 'PASS' if passed else 'FAIL', f'({sum(r["ok"] for r in results.values())}/{len(CASES)})')
    return 0 if passed else 1


if __name__ == '__main__':
    sys.exit(main())
