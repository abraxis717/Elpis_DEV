#!/usr/bin/env python3
"""Which CI systems a change needs, from complete Git diffs.

Reads the GitHub event, writes ``core``, ``pytorch`` and ``reason`` to $GITHUB_OUTPUT and explains the decision in
$GITHUB_STEP_SUMMARY. It fails open: whatever cannot be classified runs both.

* ``Elpis_PyTorch/`` and the PyTorch workflow belong to Elpis PyTorch CI.
* The rest of ``.github/`` and root Git attribute files are shared infrastructure: both.
* Everything else belongs to the repository CI.

Renames count as a deletion and an addition, so a move across the boundary selects both sides. Pull requests and
merge groups compare their merge base with their head. Pushes to the default branch compare before with after; other
pushes (new branches and force pushes included) compare the branch's merge base with the default branch.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

PYTORCH_PREFIXES = ('Elpis_PyTorch/',)
PYTORCH_FILES = ('.github/workflows/elpis-pytorch.yml',)
SHARED_PREFIXES = ('.github/',)
SHARED_FILES = ('.gitattributes', '.gitmodules')
ZERO = '0' * 40


def owners(path: str) -> set:
    if path in PYTORCH_FILES or path.startswith(PYTORCH_PREFIXES):
        return {'pytorch'}
    if path in SHARED_FILES or path.startswith(SHARED_PREFIXES):
        return {'core', 'pytorch'}
    return {'core'}


class Git:
    def __init__(self, root: str):
        self.root = root

    def __call__(self, *args: str) -> str | None:
        proc = subprocess.run(['git', '-C', self.root, *args], capture_output=True)
        return proc.stdout.decode('utf-8', 'surrogateescape') if proc.returncode == 0 else None

    def commit(self, rev: str | None) -> str | None:
        if not rev or rev == ZERO:
            return None
        out = self('rev-parse', '--verify', '--quiet', f'{rev}^{{commit}}')
        return out.strip() if out else None

    def merge_base(self, a: str, b: str) -> str | None:
        out = self('merge-base', a, b)
        return out.strip() if out else None

    def changed(self, base: str, head: str) -> list | None:
        out = self('diff', '--name-only', '-z', '--no-renames', base, head)
        return None if out is None else [p for p in out.split('\0') if p]


def comparison(event: str, payload: dict, git: Git, ref: str, default: str) -> tuple:
    """``(base, head, how)``, or ``(None, None, why)`` when the change cannot be determined."""
    if event in ('pull_request', 'pull_request_target'):
        pr = payload.get('pull_request') or {}
        head = git.commit((pr.get('head') or {}).get('sha'))
        base = git.commit((pr.get('base') or {}).get('sha'))
        if head and base:
            merge = git.merge_base(base, head)
            if merge:
                return merge, head, 'pull request: merge base with the target branch'
        return None, None, 'pull request base or head is missing from the checkout'
    if event == 'merge_group':
        group = payload.get('merge_group') or {}
        base, head = git.commit(group.get('base_sha')), git.commit(group.get('head_sha'))
        if base and head:
            return base, head, 'merge group: base to head'
        return None, None, 'merge group base or head is missing'
    if event == 'push':
        if payload.get('deleted'):
            return None, None, 'push deleted a ref'
        head = git.commit(payload.get('after'))
        if not head:
            return None, None, 'pushed head is missing from the checkout'
        before = git.commit(payload.get('before'))
        if ref == f'refs/heads/{default}':
            if before:
                return before, head, 'push to the default branch: before to after'
            return None, None, 'push to the default branch without a usable previous commit'
        tip = git.commit(f'refs/remotes/origin/{default}') or git.commit(f'refs/heads/{default}')
        if ref.startswith('refs/heads/') and tip:
            merge = git.merge_base(tip, head)
            if merge and merge != head:
                return merge, head, f'branch push: merge base with {default}'
            if before and before != head:
                return before, head, 'branch push with no commit beyond the default branch: before to after'
        return None, None, 'no comparison base for this push'
    return None, None, f'{event or "unknown"} event'


def classify(event: str, payload: dict, git: Git, ref: str = '', default: str = 'main') -> dict:
    if event == 'workflow_dispatch':
        return {'core': True, 'pytorch': True, 'reason': 'manual dispatch runs everything', 'files': None}
    base, head, how = comparison(event, payload, git, ref, default)
    if base is None:
        return {'core': True, 'pytorch': True, 'reason': f'ambiguous, so both: {how}', 'files': None}
    files = git.changed(base, head)
    if files is None:
        return {'core': True, 'pytorch': True, 'reason': f'ambiguous, so both: the diff failed ({how})', 'files': None}
    if not files:
        return {'core': True, 'pytorch': True, 'reason': f'ambiguous, so both: empty diff ({how})', 'files': []}
    needed = set()
    for path in files:
        needed |= owners(path)
    return {'core': 'core' in needed, 'pytorch': 'pytorch' in needed, 'reason': how, 'files': files,
            'base': base, 'head': head}


def profiles(event: str, payload: dict, ref: str, default: str = 'main') -> list:
    """The PyTorch profiles an event runs: fast on every push; regression too for anything that can merge."""
    if event == 'workflow_dispatch':
        return [(payload.get('inputs') or {}).get('profile') or 'regression']
    if event in ('pull_request', 'pull_request_target', 'merge_group') or ref == f'refs/heads/{default}':
        return ['fast', 'regression']
    return ['fast']


def summary(result: dict) -> str:
    lines = ['### CI routing', '', f'- Repository CI: **{"run" if result["core"] else "not applicable"}**',
             f'- Elpis PyTorch CI: **{"run" if result["pytorch"] else "not applicable"}**',
             f'- Basis: {result["reason"]}']
    files = result.get('files')
    if files:
        lines.append(f'- {len(files)} changed paths, from `{result["base"][:12]}` to `{result["head"][:12]}`')
        for label, want in (('repository', 'core'), ('PyTorch', 'pytorch')):
            sample = [p for p in files if want in owners(p)][:5]
            if sample:
                lines.append(f'- {label} examples: ' + ', '.join(f'`{p}`' for p in sample))
    return '\n'.join(lines) + '\n'


def main() -> int:
    event = os.environ.get('GITHUB_EVENT_NAME', '')
    try:
        with open(os.environ['GITHUB_EVENT_PATH'], encoding='utf-8') as handle:
            payload = json.load(handle)
    except (KeyError, OSError, ValueError):
        payload = {}
    default = (payload.get('repository') or {}).get('default_branch') or 'main'
    git = Git(os.environ.get('GITHUB_WORKSPACE') or '.')
    try:
        result = classify(event, payload, git, os.environ.get('GITHUB_REF', ''), default)
    except Exception as exc:                     # fail open, and say why
        result = {'core': True, 'pytorch': True, 'reason': f'ambiguous, so both: router error {exc!r}', 'files': None}
    result['profiles'] = profiles(event, payload, os.environ.get('GITHUB_REF', ''), default)
    text = summary(result)
    print(text)
    for env, chunk in (('GITHUB_STEP_SUMMARY', text),
                       ('GITHUB_OUTPUT', ''.join(f'{k}={str(result[k]).lower()}\n' for k in ('core', 'pytorch'))
                        + 'reason=' + result['reason'].replace('\n', ' ') + '\n'
                        + 'profiles=' + json.dumps(result['profiles']) + '\n')):
        if os.environ.get(env):
            with open(os.environ[env], 'a', encoding='utf-8') as handle:
                handle.write(chunk)
    return 0


if __name__ == '__main__':
    sys.exit(main())
