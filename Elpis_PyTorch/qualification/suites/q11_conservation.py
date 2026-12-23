#!/usr/bin/env python3
"""R11J: output conservation gates (a lighter version of tools/conservation_study.py).

Against reference sessions run by the R10 commit's own code (BLOCKED where that
commit is not in the repository): mixed policies, near ties and the seal
correction. Against current reference sessions: a 4096-step autoregressive
horizon.
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))
from harness import ROOT, Suite, run_main  # noqa: E402


def r10_checks(suite, C):
    repository = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', '--show-toplevel'], capture_output=True,
                                text=True).stdout.strip()
    present = repository and subprocess.run(['git', '-C', repository, 'cat-file', '-e', f'{C.R10_COMMIT}^{{commit}}'],
                                            capture_output=True).returncode == 0
    if not present:
        suite.block('r10_reference', f'the R10 commit {C.R10_COMMIT[:12]} is not available here')
        return
    with tempfile.TemporaryDirectory() as tmp:
        tree = Path(tmp) / 'r10'
        subprocess.run(['git', '-C', repository, 'worktree', 'add', '--detach', str(tree), C.R10_COMMIT],
                       check=True, capture_output=True)
        try:
            names = ['unchanged/full', 'unchanged/experts', 'near_ties/duplicate_pages', 'near_ties/tied_logits']
            reference = C.reference_from_r10(tree / ROOT.name, names, False, 4)
            for name in names:
                row = C.run_case(name, C.CASES[name], reference[name], 4)
                suite.check(row['equal'] and row['max_abs_logit_error'] == 0.0
                            and row['max_recurrent_state_error'] == 0.0,
                            f'{name}: equal to the R10 commit bit for bit, parameters unchanged', result=row)
                suite.metric(f'{name}/compared_actions', row['compared_actions'])
            sealed = C.reference_from_r10(tree / ROOT.name, ['unchanged/evidence'], True, 4)
            row = C.seal_classification('unchanged/evidence', C.CASES['unchanged/evidence'],
                                        sealed['unchanged/evidence'], 4)
            suite.check(row['equals_corrected_reference'] and not row['unexplained_differences']
                        and row['differences_from_r10'] > 0,
                        'seal(): the swarm equals the corrected reference; every difference from R10 follows a seal',
                        result=row)
        finally:
            subprocess.run(['git', '-C', repository, 'worktree', 'remove', '--force', str(tree)], capture_output=True)


def long_horizon(suite, C):
    import torch
    torch.set_num_threads(4)
    q, config, specs, scripts = C.build(C.CASES['long/direct_4096'], False)
    references = []
    for i in range(len(specs)):
        reference = q.Reference(q.configs()[config], specs[i][0], specs[i][1], specs[i][2])
        reference.run(scripts[i])
        references.append(reference)
    swarm = q.SwarmDrones(q.frozen(q.configs()[config]), specs)
    logs = swarm.run(scripts)
    problems = [p for i in range(len(specs)) if (p := q.compare_logs(references[i].log, logs[i])
                                                  or q.same_state(references[i].session, swarm.session(i)))]
    suite.check(not problems, '4096 autoregressive steps per drone: every byte, logit and state bit for bit',
                problems=problems[:4])
    suite.metric('long_horizon_steps_per_drone', 4096)


def main() -> int:
    import conservation_study as C
    suite = Suite('q11_conservation', 'R11', seed=40001)
    r10_checks(suite, C)
    long_horizon(suite, C)
    return suite.finish()


if __name__ == '__main__':
    sys.exit(run_main(main))
