#!/usr/bin/env python3
"""R12B: typed faculty interfaces and relational contracts, each independently testable.

Writes ``FACULTY_INTERFACE_MATRIX.json`` and ``RELATIONAL_CONTRACTS.json`` from the
code that is executed.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from harness import Suite, add_repo_paths, run_main  # noqa: E402

add_repo_paths()

PRESERVED = {
    'orient': 'ERSA recurrence, tied embedding and reserved state columns unchanged; stimulation only adds to the '
              'next input embedding',
    'observe': 'page encoder, query projection, byte-code projection, exact cue filter, address validity and resident '
               'ownership unchanged; the substrate only constructs the query vector',
    'decide': 'APRA anchored refinement, gain and displacement cap unchanged; termination bounded by max_hops',
    'act': 'tied Decode readout unchanged; commitment exactly once through the session ticket',
    'geometry': 'protected columns, invariants and the learned code of the conditioner unchanged; read only',
    'temporal': 'TEMP policy and publication unchanged; never waited for; no parameter mutation',
    'state': 'a per-drone register, revision tagged; not a parameter',
}


def matrix(layout, relationships) -> dict:
    out = {}
    for faculty, (inputs, heads) in layout.items():
        sends = sorted({h.removesuffix('.gate').removesuffix('.value') for h in heads} & set(relationships))
        out[faculty] = {
            'interfaces': inputs, 'heads': heads, 'relationships': sends,
            'destinations': sorted({relationships[r].destination for r in sends}),
            'preserved_mathematics': PRESERVED[faculty],
            'differentiability': {r: relationships[r].differentiable for r in sends},
        }
    return out


def main() -> int:
    import torch
    torch.set_num_threads(1)
    from elpis_unified import TowerConfig, UnifiedTower
    from elpis_unified.relational import RelationalConfig, fixtures, forward
    from elpis_unified.relational.contracts import FACULTIES, RELATIONSHIPS, Proposal, Revisions, validate
    from elpis_unified.relational.substrate import faculty_layout
    suite = Suite('q12_interfaces', 'R12', seed=40001)
    fields = ('source', 'destination', 'purpose', 'payload', 'ownership', 'differentiable', 'validity', 'cost', 'test')
    for name, r in RELATIONSHIPS.items():
        complete = all(getattr(r, f) for f in fields) and r.source in FACULTIES and r.destination in FACULTIES \
            and r.differentiable in ('continuous', 'relaxed', 'none')
        suite.check(complete, f'{name}: source, destination, purpose, ownership, differentiability, validity, cost '
                              'and test declared')
    layout = faculty_layout(RelationalConfig())
    owners = {h.removesuffix('.gate').removesuffix('.value') for _, heads in layout.values() for h in heads}
    relationships_from_heads = owners - {'act.integrate'}
    suite.check(relationships_from_heads == set(RELATIONSHIPS),
                'every relationship has exactly one learnable interface and every interface is a relationship',
                extra=sorted(relationships_from_heads ^ set(RELATIONSHIPS)))

    now = Revisions(3, 1, 1, 0)
    u = torch.ones(1, 128)
    ok = dict(relation='orient.query', source='orient', destination='observe', payload=u, revisions=now,
              cue=b'CTXT:ns0')
    cases = {
        'accepted': ({}, None),
        'unknown relationship': ({'relation': 'act.query'}, 'unknown relationship'),
        'source mismatch': ({'source': 'decide'}, 'source or destination'),
        'destination mismatch': ({'destination': 'act'}, 'source or destination'),
        'hop budget': ({'hop': 2}, 'hop budget'),
        'negative hop': ({'hop': -1}, 'hop budget'),
        'query shape': ({'payload': torch.ones(1, 64)}, 'query geometry'),
        'missing query': ({'payload': None}, 'query geometry'),
        'non-finite query': ({'payload': torch.full((1, 128), float('nan'))}, 'non-finite'),
        'bad cue': ({'cue': b'short'}, 'cue geometry'),
    }
    for label, (change, expected) in cases.items():
        reason = validate(Proposal(**{**ok, **change}), now, max_hops=2)
        suite.check(reason is None if expected is None else reason is not None and expected in reason,
                    f'executor validation: {label}', reason=reason)
    suite.check(validate(Proposal(**ok), now, max_hops=2, enabled=('decide.query',)) == 'relationship disabled',
                'executor validation: a disabled relationship is refused')

    # each relationship independently testable: disabling it changes execution once interfaces are non-zero
    tower = UnifiedTower(TowerConfig(relational=RelationalConfig(
        relationships=RelationalConfig().relationships + ('observe.stimulate',)))).eval().requires_grad_(False)
    g = torch.Generator().manual_seed(11)
    with torch.no_grad():
        for f in tower.relational.faculties.values():
            for head in f.heads.values():
                head.weight.copy_(torch.randn(head.weight.shape, generator=g) * 0.05)
                head.bias.copy_(torch.randn(head.bias.shape, generator=g) * 0.05)
        for faculty, head in (('orient', 'orient_route'), ('decide', 'decide_continue'),
                              ('orient', 'orient_publish_gate'), ('observe', 'observe_publish_gate')):
            tower.relational.faculties[faculty].heads[head].bias.fill_(3.0)
    episodes = [fixtures.FAMILIES[f](5, rows=4) for f in ('chain', 'temporal', 'geometric', 'register')]
    with torch.no_grad():                   # a non-zero learned code, so the conditioned state carries a signal
        tower.geometry.code.copy_(torch.randn(tower.geometry.code.shape, generator=g))
    tower.authority.capture()

    def run(ablate=()):
        with torch.no_grad():
            return [forward.selected_logits(tower, forward.run(tower, ep, decisions='hard', ablate=frozenset(ablate)))
                    for ep in episodes]
    effects = dict.fromkeys(RELATIONSHIPS, 0.0)
    for evidence_gate in (3.0, -3.0):        # the second setting keeps evidence publications from overwriting
        with torch.no_grad():                # the orientation publications in the register
            tower.relational.faculties['observe'].heads['observe_publish_gate'].bias.fill_(evidence_gate)
        tower.authority.capture()
        base = run()
        for name in RELATIONSHIPS:
            changed = run((f'relation:{name}',))
            effects[name] = max(effects[name], float(max((a - b).abs().max() for a, b in zip(base, changed))))
    for name, effect in effects.items():
        suite.check(effect > 1e-3, f'{name}: disabling it alone changes the execution', max_logit_change=effect)
    suite.metric('relationship_effects', effects)
    neutral = UnifiedTower(TowerConfig(relational=RelationalConfig())).eval().requires_grad_(False)
    ep = episodes[0]
    with torch.no_grad():
        a = forward.selected_logits(neutral, forward.run(neutral, ep, decisions='hard'))
        b = forward.selected_logits(neutral, forward.run(neutral, ep, decisions='hard',
                                                         ablate=frozenset(f'relation:{n}' for n in RELATIONSHIPS)))
    suite.check(torch.equal(a, b), 'at initialization every relationship is exactly neutral')

    out = suite.evidence_dir / 'R12'
    out.mkdir(parents=True, exist_ok=True)
    (out / 'FACULTY_INTERFACE_MATRIX.json').write_text(json.dumps({
        'schema': 'elpis-faculty-interface-matrix/1', 'faculties': FACULTIES,
        'substrates': matrix(layout, RELATIONSHIPS),
        'note': 'shared tensor width does not imply shared meaning: every input has its own RMS-normalized '
                'projection, and every message is produced for one declared relationship'}, indent=1) + '\n')
    (out / 'RELATIONAL_CONTRACTS.json').write_text(json.dumps({
        'schema': 'elpis-relational-contracts/1',
        'relationships': {n: {f: getattr(r, f) for f in fields} for n, r in RELATIONSHIPS.items()},
        'proposal': {'fields': ['relation', 'source', 'destination', 'payload', 'revisions', 'hop', 'cue'],
                     'revisions': ['position', 'context_revision', 'address_epoch', 'weight_generation'],
                     'validation': 'contracts.validate: known and enabled relationship, declared endpoints, current '
                                   'revisions, hop budget, query geometry and finiteness, cue geometry',
                     'omitted_fields': 'utility and priority are not used: routing is a thresholded logit and the '
                                       'runtime schedules by readiness; resource budget is max_hops'},
        'executor_guarantees': ['address validity and cue filtering stay in the carrier', 'protected state is read '
                                'only', 'sessions own their register and ticket', 'at most max_hops retrievals',
                                'commitment only through the single-use ticket'],
        'relationship_effects_when_interfaces_nonzero': effects}, indent=1) + '\n')
    return suite.finish()


if __name__ == '__main__':
    sys.exit(run_main(main))
