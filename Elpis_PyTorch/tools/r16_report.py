"""Collate the R16 evidence: runtime, disposition, blockers and digests, from gates.json and the measurements.

python -B tools/r16_report.py --evidence evidence/R16
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

PER_SEED = ('faculty', 'depth', 'composition', 'preservation')
STANDING = [
    {'blocker': 'No accelerator: CPU only, so nothing is qualified on the deployment device (RTX PRO 4000 '
                'Blackwell) and no production qualification is claimed.', 'kind': 'hardware'},
    {'blocker': 'Models of 0.2B, 5B and 1B parameters cannot be trained on this host; sizes above ~1.2M are '
                'measured for parameter count and cost only, or trained at reduced scale.', 'kind': 'hardware'},
    {'blocker': 'Capability is lost across training stages; freezing orient and observe (amendment 5) did not '
                'fix it.', 'kind': 'architecture'},
    {'blocker': 'The revision interface has no measurable causal effect on any revision task.',
     'kind': 'architecture'},
    {'blocker': 'No sparse experts were built or tested, although cross-family gradient agreement is near zero '
                'on most interfaces.', 'kind': 'architecture'},
    {'blocker': 'ERSA state was not evaluated as an operand store; only bounded operand slots were.',
     'kind': 'architecture'},
    {'blocker': 'Sessions pass no temporal signal to the geometry.', 'kind': 'architecture'},
    {'blocker': 'Scheduling is row-by-row Python: tensor operators are about a fifth of wall time and the '
                'sub-millisecond byte target is not met.', 'kind': 'runtime'},
]


def read(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def failures(gates: dict) -> list:
    """Every check that did not pass, with the seeds it failed on."""
    found: dict = {}
    for group, body in gates.items():
        if group in ('arm', 'selection'):
            continue
        rows = {'all': body} if 'checks' in body else body
        for seed, part in rows.items():
            for c in part['checks']:
                if c['ok'] is not True:
                    key = (group, c['check'])
                    entry = found.setdefault(key, {'gate': group, 'check': c['check'], 'seeds': {}})
                    entry['seeds'][seed] = {k: v for k, v in c.items() if k not in ('check', 'ok')} | \
                        {'result': 'BLOCKED' if c['ok'] is None else 'FAIL'}
    return [found[k] for k in sorted(found)]


def counts(gates: dict) -> dict:
    total = {'PASS': 0, 'FAIL': 0, 'BLOCKED': 0}
    for group, body in gates.items():
        if group in ('arm', 'selection'):
            continue
        for part in ([body] if 'checks' in body else body.values()):
            for c in part['checks']:
                total['BLOCKED' if c['ok'] is None else 'PASS' if c['ok'] else 'FAIL'] += 1
    return total


def runtime(evidence: Path) -> dict | None:
    single = read(evidence / 'latency_single.json')
    swarm = [read(p) for p in sorted(evidence.glob('swarm_*.json'))]
    if single is None and not swarm:
        return None
    return {'host': 'CPU only; not the deployment device', 'single_session': single,
            'swarm': sorted(swarm, key=lambda s: (s['threads'], s['size']))}


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--evidence', type=Path, required=True)
    args = parser.parse_args(argv)
    evidence = args.evidence
    write = lambda name, value: (evidence / name).write_text(                                  # noqa: E731
        json.dumps(value, indent=1, sort_keys=True) + '\n')
    measured = runtime(evidence)
    if measured is not None:
        write('RUNTIME_PERFORMANCE.json', measured)
    gates = read(evidence / 'gates.json')
    if gates is not None:
        failed = failures(gates)
        total = counts(gates)
        write('ARCHITECTURAL_DISPOSITION.json', {
            'selection': gates['selection'], 'arm': gates['arm'], 'gate_checks': total,
            'selected_configuration': 'R13 compact' if gates['selection']['status'] != 'PASS'
            else 'R16 native control (opt-in)', 'production_qualified': False,
            'group_status': {g: (b['status'] if 'status' in b else {s: p['status'] for s, p in b.items()})
                             for g, b in gates.items() if g not in ('arm', 'selection')}})
        write('REMAINING_BLOCKERS.json', {'standing': STANDING, 'gate_checks_not_passed': failed})
    digests = {p.relative_to(evidence).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
               for p in sorted(evidence.rglob('*')) if p.is_file() and p.name != 'EVIDENCE_SHA256.json'}
    write('EVIDENCE_SHA256.json', digests)
    print(json.dumps({'files': len(digests), 'gates': None if gates is None else counts(gates)}))


if __name__ == '__main__':
    main()
