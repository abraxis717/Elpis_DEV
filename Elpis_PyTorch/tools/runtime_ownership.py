#!/usr/bin/env python3
"""R10A: classify every runtime item and measure which bytes each drone owns.

    python -B tools/runtime_ownership.py                        # starting runtime -> evidence/R10/RUNTIME_OWNERSHIP.json
    python -B tools/runtime_ownership.py --runtime swarm        # adds the shared-tower runtime

Classes: ``global`` (shareable by every drone of a tower), ``configuration``
(shareable among drones with a compatible configuration or identical content),
``drone`` (owned per drone), ``operation`` (owned per in-flight operation),
``temporary``, ``pooled`` (reusable from a bounded pool), ``lazy`` (created on
first use) and ``unshareable`` (not safely shareable in the current code).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEED = 40001

ITEMS = [
    # (item, owner object, class in the starting runtime, class in the swarm runtime, note)
    ('learned parameters (core, harp, geometry, evidence, lexical, experts)', 'UnifiedTower', 'global', 'global',
     'frozen for inference; the starting runtime forces one tower per drone, so they are copied per drone'),
    ('deterministic operator tables (walsh, geometry.key)', 'UnifiedTower buffers', 'global', 'global', ''),
    ('inference plan (traced graphs)', 'OODAModel._plan', 'global', 'global', 'core configuration only'),
    ('byte-code table codes [256,128]', 'harp.resident.codes', 'drone', 'global',
     'function of the weights only; identical for every drone of one weight generation'),
    ('address token table [259,128]', 'AddressProvider.table', 'drone', 'global', 'function of the weights only'),
    ('resident pages and page keys', 'harp.resident (model submodule)', 'unshareable', 'configuration',
     'the starting carrier lives on the model: one context per tower. Identical content is shared copy-on-write'),
    ('resident directory (sorted cues, order) and pending lists', 'harp.resident', 'unshareable', 'configuration', ''),
    ('address bank rows [pages,4,64] and ids', 'ResidentEvidence.provider', 'drone', 'lazy',
     'function of weights and page bytes; built at first use, append or eviction; shared for identical content'),
    ('trigram index postings', 'ResidentEvidence.index', 'drone', 'configuration', 'copied before the first append'),
    ('evidence query bytes', 'ResidentEvidence.query', 'operation', 'operation', ''),
    ('ERSA cells [1,4,32,32], conv tail [1,3,128], hidden h [1,128]', 'Session._s / _h', 'drone', 'drone',
     'immutable by convention: identical states may alias until a drone diverges'),
    ('n-gram history [1,max_order-1]', 'State.history', 'drone', 'drone', 'lexical configurations only'),
    ('recent bytes (<=64)', 'TowerSession.recent', 'drone', 'drone', ''),
    ('revision and accounting counters, rejection log', 'Session/OODASession/TowerSession', 'drone', 'drone', ''),
    ('action ticket and pending logits', 'Session._pending', 'operation', 'operation', ''),
    ('resident evidence product (code, selection, revisions)', 'OODASession.evidence', 'operation', 'operation', ''),
    ('temporal history window, policy state, publication log', 'TemporalChannel', 'drone', 'drone',
     'a channel may be subscribed by several drones observing one series'),
    ('temporal worker thread and queue', 'TemporalLane', 'drone', 'global', 'one shared executor for all channels'),
    ('hop transform', 'EvidenceRefiner.interpretation.hop_transform', 'unshareable', 'operation',
     'was assigned on the shared module during each call; now a context variable'),
    ('expert usage tallies', 'ExpertSubstrate.usage_by_site', 'global', 'global',
     'accounting over all drones; unsynchronized under concurrent execution'),
    ('expert ablation switch', 'ExpertSubstrate.disabled', 'global', 'global', 'a configuration, not per drone'),
    ('PLE report / last_gate diagnostics', 'PLE.report, PLE.last_gate', 'unshareable', 'global',
     'overwritten per call on the shared module; diagnostic only, outputs unaffected'),
    ('authority counters', 'Authority.cheap_checks', 'global', 'global', 'diagnostic'),
    ('batched kernel graphs (single, batch, compiled)', 'swarm.Kernels', 'global', 'global',
     'built per weight generation'),
    ('admitted-prefix states', 'SwarmRuntime._prefixes', 'pooled', 'pooled', 'bounded LRU (prefix_cache)'),
    ('request queues, ready queues, batch records', 'SwarmRuntime', 'operation', 'pooled',
     'bounded by queue_limit, max_pending and a 65536-record batch log'),
    ('Python objects (session, view, carrier, drone record)', 'per drone', 'drone', 'drone',
     'about 10 KB of Python heap per idle drone beyond tensor storage (scheduler_profile.json)'),
    ('append buffers (copy-on-write spare capacity)', 'swarm.context.Rows', 'drone', 'drone',
     'shared while contexts are identical; a diverged drone holds its own with 1/8 spare'),
    ('kernel intermediates (gathered state, activations)', 'call frames', 'temporary', 'temporary', ''),
]


def drones_starting(n: int, config, pages: int):
    from elpis_unified import UnifiedTower
    from elpis_unified.session import TowerSession

    from swarm_baseline import context
    towers, sessions = [], []
    for i in range(n):
        tower = UnifiedTower(config).eval().requires_grad_(False)
        tower.authority.capture()
        session = TowerSession(tower)
        resident = context(pages, SEED)
        session.admit_initial(resident, resident.reshape(-1)[:64])
        for _ in range(4):
            ticket, logits, _ = session.hypothesize('direct')
            session.commit(ticket, logits.argmax(-1, keepdim=True))
        towers.append(tower)
        sessions.append(session)
    return towers, sessions


def analyse_starting(n: int, config_name: str, pages: int) -> dict:
    from elpis_unified.swarm.ownership import analyse

    from swarm_baseline import tower_config
    towers, sessions = drones_starting(n, tower_config(config_name), pages)
    # each drone's private objects: its session and its tower's carrier; the first tower is "the" tower
    drones = {f'drone{i}': [s, t.resident] + ([t] if i else []) for i, (t, s) in enumerate(zip(towers, sessions))}
    report = analyse([towers[0]], drones, tower_exclude=[towers[0].resident])
    report['note'] = 'drone0 is charged no parameters; drone i>0 is charged its own tower (identical weights)'
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--runtime', choices=('starting', 'swarm'), default='starting')
    parser.add_argument('--drones', type=int, default=4)
    parser.add_argument('--pages', type=int, default=128)
    parser.add_argument('--out', default=str(ROOT / 'evidence' / 'R10' / 'RUNTIME_OWNERSHIP.json'))
    args = parser.parse_args(argv)
    sys.path[:0] = [str(ROOT / 'tools'), str(ROOT / 'qualification')]
    from harness import environment, git_head
    out = Path(args.out)
    previous = json.loads(out.read_text()) if out.is_file() else {}
    report = {'schema': 'elpis-runtime-ownership/1', 'environment': environment(), 'git': git_head(),
              'classes': __doc__.split('Classes:')[1].strip(),
              'items': [dict(zip(('item', 'held_by', 'starting_class', 'swarm_class', 'note'), row)) for row in ITEMS],
              'measured': previous.get('measured', {})}
    for config in ('core', 'evidence'):
        key = f'{args.runtime}/{config}/{args.drones}drones/{args.pages}pages'
        if args.runtime == 'starting':
            report['measured'][key] = analyse_starting(args.drones, config, args.pages)
        else:
            from elpis_unified.swarm.runtime import measure_ownership

            from swarm_baseline import tower_config
            for suffix, options in (('', {}), ('/distinct', {'identical': False})):
                report['measured'][key + suffix] = measure_ownership(tower_config(config), args.drones,
                                                                     args.pages, **options)
                if config == 'evidence':
                    report['measured'][key + suffix + '/after_recurrence'] = measure_ownership(
                        tower_config(config), args.drones, args.pages, recurrence=True, **options)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1) + '\n')
    for key, m in report['measured'].items():
        private = list(m['private_bytes_per_drone'].values())
        print(f"{key}: tower {m['tower_bytes']:,} B, private per drone {private}, shared between drones "
              f"{m['shared_between_drones_bytes']:,} B, duplicated content {m['duplicated_content_redundant_bytes']:,} B")
    return 0


if __name__ == '__main__':
    sys.exit(main())
