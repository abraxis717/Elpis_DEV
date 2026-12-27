"""Routing and gate tests (stdlib only): python3 -m unittest discover -s .github/scripts

Each routing case builds real commits in a temporary repository and classifies a synthetic event payload.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ci_gate  # noqa: E402
import ci_route  # noqa: E402

FILES = ('Elpis_PyTorch/src/elpis_unified/a.py', 'Elpis_PyTorch/src/elpis_unified/b.py', 'Elpis_PyTorch/README.md',
         'Elpis_PyTorch/qualification/suites/q1.py', 'Elpis_PyTorch/evidence/R1/r.json', 'native/ECS/kernel.c',
         'native/runtime/src/lib.rs', 'research/elpis_torch/model.py', '.github/workflows/ci.yml',
         '.github/workflows/elpis-pytorch.yml', 'ELPIS_SYSTEM.json', 'README.md')
ZERO = '0' * 40


class Repo:
    def __init__(self, path: str):
        self.path = path
        self.env = dict(os.environ, GIT_AUTHOR_NAME='t', GIT_AUTHOR_EMAIL='t@example.invalid',
                        GIT_COMMITTER_NAME='t', GIT_COMMITTER_EMAIL='t@example.invalid', HOME=path)
        self.run('init', '-q', '-b', 'main')
        for name in FILES:
            self.write(name, f'{name}\n' * 20)
        self.base = self.commit('base')
        self.run('update-ref', 'refs/remotes/origin/main', self.base)

    def run(self, *args: str) -> str:
        return subprocess.run(['git', '-C', self.path, *args], check=True, capture_output=True, text=True,
                              env=self.env).stdout.strip()

    def write(self, name: str, text: str) -> None:
        target = Path(self.path, name)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text)

    def commit(self, message: str) -> str:
        self.run('add', '-A')
        self.run('commit', '-q', '--allow-empty', '-m', message)
        return self.run('rev-parse', 'HEAD')

    def branch(self, name: str, start: str | None = None) -> None:
        self.run('checkout', '-q', '-f', '-B', name, start or self.base)


class Routing(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.repo = Repo(cls.tmp.name)
        cls.git = ci_route.Git(cls.tmp.name)
        cls.count = 0

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def change(self, *edits) -> str:
        """A new branch off main with the edits committed. An edit is a path, ('rm', p) or ('mv', a, b)."""
        type(self).count += 1
        self.repo.branch(f'case{self.count}')
        for edit in edits:
            if isinstance(edit, str):
                self.repo.write(edit, f'changed {self.count}\n')
            elif edit[0] == 'rm':
                self.repo.run('rm', '-q', edit[1])
            else:
                Path(self.tmp.name, edit[2]).parent.mkdir(parents=True, exist_ok=True)
                self.repo.run('mv', edit[1], edit[2])
        return self.repo.commit('change')

    def pr(self, head: str, base: str | None = None) -> dict:
        payload = {'pull_request': {'head': {'sha': head}, 'base': {'sha': base or self.repo.base}}}
        return ci_route.classify('pull_request', payload, self.git)

    def expect(self, result: dict, core: bool, pytorch: bool):
        self.assertEqual((result['core'], result['pytorch']), (core, pytorch), result['reason'])

    def test_01_pytorch_source(self):
        self.expect(self.pr(self.change('Elpis_PyTorch/src/elpis_unified/a.py')), False, True)

    def test_02_pytorch_documentation(self):
        self.expect(self.pr(self.change('Elpis_PyTorch/README.md')), False, True)

    def test_03_pytorch_qualification(self):
        self.expect(self.pr(self.change('Elpis_PyTorch/qualification/suites/q1.py')), False, True)

    def test_04_pytorch_evidence(self):
        self.expect(self.pr(self.change('Elpis_PyTorch/evidence/R1/r.json')), False, True)

    def test_05_native_source(self):
        self.expect(self.pr(self.change('native/ECS/kernel.c')), True, False)

    def test_06_rust(self):
        self.expect(self.pr(self.change('native/runtime/src/lib.rs')), True, False)

    def test_07_legacy_research_torch(self):
        self.expect(self.pr(self.change('research/elpis_torch/model.py')), True, False)

    def test_08_mixed_pytorch_and_native(self):
        self.expect(self.pr(self.change('Elpis_PyTorch/src/elpis_unified/a.py', 'native/ECS/kernel.c')), True, True)

    def test_09_shared_workflow(self):
        self.expect(self.pr(self.change('.github/workflows/ci.yml')), True, True)

    def test_09b_shared_router(self):
        self.expect(self.pr(self.change('.github/scripts/ci_route.py')), True, True)

    def test_10_pytorch_workflow(self):
        self.expect(self.pr(self.change('.github/workflows/elpis-pytorch.yml')), False, True)

    def test_11_deleted_pytorch_file(self):
        self.expect(self.pr(self.change(('rm', 'Elpis_PyTorch/src/elpis_unified/b.py'))), False, True)

    def test_11b_deleted_native_file(self):
        self.expect(self.pr(self.change(('rm', 'native/ECS/kernel.c'))), True, False)

    def test_12_rename_out_of_pytorch(self):
        head = self.change(('mv', 'Elpis_PyTorch/src/elpis_unified/a.py', 'src/elpis/a.py'))
        self.expect(self.pr(head), True, True)

    def test_13_rename_into_pytorch(self):
        head = self.change(('mv', 'native/ECS/kernel.c', 'Elpis_PyTorch/reference/kernel.c'))
        self.expect(self.pr(head), True, True)

    def test_14_large_changeset(self):
        many = [f'Elpis_PyTorch/evidence/many/{i}.json' for i in range(3500)]
        self.expect(self.pr(self.change(*many)), False, True)
        self.expect(self.pr(self.change(*many, 'native/ECS/kernel.c')), True, True)

    def test_15_new_branch_without_push_base(self):
        head = self.change('Elpis_PyTorch/src/elpis_unified/a.py')
        payload = {'before': ZERO, 'after': head}
        self.expect(ci_route.classify('push', payload, self.git, 'refs/heads/new', 'main'), False, True)

    def test_15b_branch_push_judges_the_whole_branch(self):
        first = self.change('native/ECS/kernel.c')
        self.repo.write('Elpis_PyTorch/README.md', 'later\n')
        head = self.repo.commit('second push, PyTorch only')
        self.expect(ci_route.classify('push', {'before': first, 'after': head}, self.git, 'refs/heads/x', 'main'),
                    True, True)

    def test_16_missing_base(self):
        head = self.change('Elpis_PyTorch/README.md')
        self.expect(ci_route.classify('pull_request', {'pull_request': {'head': {'sha': head},
                    'base': {'sha': 'd' * 40}}}, self.git), True, True)
        self.expect(ci_route.classify('push', {'before': 'd' * 40, 'after': head}, self.git, 'refs/heads/main', 'main'),
                    True, True)
        self.expect(ci_route.classify('push', {'before': ZERO, 'after': 'e' * 40}, self.git, 'refs/heads/x', 'main'),
                    True, True)

    def test_17_manual_dispatch(self):
        self.expect(ci_route.classify('workflow_dispatch', {}, self.git), True, True)

    def test_merge_commit_on_main(self):
        side = self.change('Elpis_PyTorch/README.md')
        self.repo.branch('main', self.repo.base)
        self.repo.run('merge', '-q', '--no-ff', '-m', 'merge', side)
        merged = self.repo.run('rev-parse', 'HEAD')
        self.repo.run('update-ref', 'refs/remotes/origin/main', merged)
        try:
            self.expect(ci_route.classify('push', {'before': self.repo.base, 'after': merged}, self.git,
                                          'refs/heads/main', 'main'), False, True)
        finally:
            self.repo.run('update-ref', 'refs/remotes/origin/main', self.repo.base)
            self.repo.branch('main', self.repo.base)

    def test_merge_group(self):
        head = self.change('native/ECS/kernel.c')
        payload = {'merge_group': {'base_sha': self.repo.base, 'head_sha': head}}
        self.expect(ci_route.classify('merge_group', payload, self.git), True, False)

    def test_base_branch_moved_on(self):
        head = self.change('Elpis_PyTorch/README.md')
        other = self.change('native/ECS/kernel.c')           # the target branch gained native work meanwhile
        self.expect(self.pr(head, base=other), False, True)

    def test_empty_diff_unknown_event_and_tags(self):
        self.expect(self.pr(self.repo.base), True, True)
        self.expect(ci_route.classify('schedule', {}, self.git), True, True)
        self.expect(ci_route.classify('push', {'before': ZERO, 'after': self.repo.base}, self.git, 'refs/tags/v', 'main'),
                    True, True)

    def test_unusual_paths(self):
        self.expect(self.pr(self.change('Elpis_PyTorch/docs/a b é.md')), False, True)
        self.expect(self.pr(self.change('Elpis_PyTorch-old/x.py')), True, False)

    def test_profiles(self):
        self.assertEqual(ci_route.profiles('push', {}, 'refs/heads/feature'), ['fast'])
        self.assertEqual(ci_route.profiles('push', {}, 'refs/heads/main'), ['fast', 'regression'])
        self.assertEqual(ci_route.profiles('pull_request', {}, 'refs/pull/1/merge'), ['fast', 'regression'])
        self.assertEqual(ci_route.profiles('workflow_dispatch', {'inputs': {'profile': 'experimental'}}, ''),
                         ['experimental'])


class Gate(unittest.TestCase):
    def needs(self, wanted: str, **results) -> dict:
        needs = {'route': {'result': 'success', 'outputs': {'core': wanted}}}
        needs.update({k: {'result': v} for k, v in results.items()})
        return needs

    def test_applicable_jobs_must_succeed(self):
        self.assertTrue(ci_gate.judge(self.needs('true', a='success', b='success'), 'core')[0])
        for bad in ('failure', 'cancelled', 'skipped', None):
            self.assertFalse(ci_gate.judge(self.needs('true', a='success', b=bad), 'core')[0], bad)

    def test_excluded_jobs_must_be_skipped(self):
        self.assertTrue(ci_gate.judge(self.needs('false', native='skipped'), 'core')[0])
        self.assertFalse(ci_gate.judge(self.needs('false', native='success'), 'core')[0])
        self.assertFalse(ci_gate.judge(self.needs('false', native='failure'), 'core')[0])

    def test_routing_failure_or_silence_fails(self):
        for route in ({'result': 'failure', 'outputs': {}}, {'result': 'cancelled'}, {'result': 'success'}, None):
            needs = {'route': route, 'a': {'result': 'skipped'}} if route else {'a': {'result': 'skipped'}}
            self.assertFalse(ci_gate.judge(needs, 'core')[0], route)
        self.assertFalse(ci_gate.judge(self.needs('true'), 'core')[0])

    def test_command_line(self):
        env = dict(os.environ, NEEDS=json.dumps(self.needs('true', a='failure')), SYSTEM='core')
        env.pop('GITHUB_STEP_SUMMARY', None)
        proc = subprocess.run([sys.executable, str(HERE / 'ci_gate.py')], env=env, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 1, proc.stdout)


def jobs_of(workflow: Path) -> dict:
    body = workflow.read_text(encoding='utf-8').split('\njobs:\n', 1)[1]
    parts = re.split(r'(?m)^  ([A-Za-z0-9_-]+):\n', body)
    return {parts[i]: parts[i + 1] for i in range(1, len(parts), 2)}


class Workflows(unittest.TestCase):
    """Every job is routed and every job is gated, in both workflows."""

    def check(self, name: str, system: str):
        path = HERE.parent / 'workflows' / name
        if not path.is_file():
            self.skipTest(f'{name} not present')
        jobs = jobs_of(path)
        self.assertIn('route', jobs)
        gate = jobs['gate']
        self.assertIn(f'SYSTEM: {system}', gate)
        self.assertRegex(gate, r'(?m)^    if: always\(\)$')
        listed = set(re.search(r'(?m)^    needs: \[([^\]]*)\]', gate).group(1).replace(' ', '').split(','))
        self.assertEqual(listed, set(jobs) - {'gate'})
        for job, block in jobs.items():
            if job not in ('route', 'gate'):
                self.assertRegex(block, r'(?m)^    needs: route$', job)
                self.assertRegex(block, rf"(?m)^    if: needs\.route\.outputs\.{system} == 'true'$", job)

    def test_repository_ci(self):
        self.check('ci.yml', 'core')

    def test_pytorch_ci(self):
        self.check('elpis-pytorch.yml', 'pytorch')


if __name__ == '__main__':
    unittest.main()
