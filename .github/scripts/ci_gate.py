#!/usr/bin/env python3
"""The one status a branch rule needs: the routed jobs succeeded and the others did not run.

NEEDS is ``toJSON(needs)`` of the gate job, which needs ``route`` and every other job; SYSTEM names the route output
that decides them (``core`` or ``pytorch``). A failed, cancelled or unexpectedly skipped job fails the gate, as does a
job that ran although routing excluded it, and a route job that did not succeed.
"""
from __future__ import annotations

import json
import os
import sys


def judge(needs: dict, system: str) -> tuple:
    """``(passed, rows)`` with one ``(job, result, verdict)`` row per job."""
    route = needs.get('route') or {}
    if route.get('result') != 'success':
        return False, [('route', route.get('result'), 'routing did not succeed')]
    wanted = (route.get('outputs') or {}).get(system)
    if wanted not in ('true', 'false'):
        return False, [('route', 'success', f'no {system!r} routing output')]
    jobs = {k: v for k, v in needs.items() if k != 'route'}
    if not jobs:
        return False, [('gate', None, 'the gate needs no jobs')]
    rows, passed = [], True
    for job, info in sorted(jobs.items()):
        result = info.get('result')
        ok = result == ('success' if wanted == 'true' else 'skipped')
        verdict = ('passed' if wanted == 'true' else 'not applicable') if ok else \
            ('failed' if wanted == 'true' else 'ran although routing excluded it')
        passed = passed and ok
        rows.append((job, result, verdict))
    return passed, rows


def main() -> int:
    needs = json.loads(os.environ['NEEDS'])
    system = os.environ['SYSTEM']
    passed, rows = judge(needs, system)
    wanted = (needs.get('route', {}).get('outputs') or {}).get(system)
    text = '\n'.join([f'### {system} gate: {"PASS" if passed else "FAIL"}', '',
                      f'Routing: {(needs.get("route", {}).get("outputs") or {}).get("reason", "unknown")}; '
                      f'applicable: {wanted}', '', '| job | result | disposition |', '|---|---|---|',
                      *[f'| {j} | {r} | {v} |' for j, r, v in rows]]) + '\n'
    print(text)
    if os.environ.get('GITHUB_STEP_SUMMARY'):
        with open(os.environ['GITHUB_STEP_SUMMARY'], 'a', encoding='utf-8') as handle:
            handle.write(text)
    return 0 if passed else 1


if __name__ == '__main__':
    sys.exit(main())
