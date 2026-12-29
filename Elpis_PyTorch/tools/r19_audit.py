"""Who decides each step of the legacy (R16-R18) control path, and how much authority SI has in it.

python -B tools/r19_audit.py --cache R18_CONFIRM_DIR --r13 DIR --base DIR --seed 40001 --out FILE

The static part is read from the code. The measured part runs a trained R18 ``combined`` checkpoint (SI and
sufficiency over the trained R17 parent) on test episodes and counts how often SI's residual changes the choice the
legacy head would have made alone: the only way SI can influence that decision at all.
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'src')]

import r18_experiments as experiments                                           # noqa: E402
from elpis_unified.native import engine                                         # noqa: E402
from elpis_unified.si import core as si_core                                    # noqa: E402

ENTRIES = ('r14_lookup', 'r14_chain', 'tchain_d4', 'r14_register_lookup', 'r14_delayed', 'redirect', 'works',
           'equal', 'tchain_missing', 'accum_d3')

STATIC = [
    {'decision': 'engagement (does this byte need control at all)', 'decided_by': 'nat.request (legacy orient head)',
     'arguments_by': '-', 'visible_state': 'window bytes, frozen ERSA orientation, recalled byte',
     'loss': 'engage BCE against ep.engage', 'parameters': 'relational.native.orient, byte.orient, h.orient',
     'train_vs_infer': 'DIFFERENT: training runs the action loop on the labelled engaged positions (ep.engage); '
                       'serving on the engage head (engage_logit > 0)', 'si': 'none: SI is built after this choice'},
    {'decision': 'memory publication and access (ERSA write/erase/read, key and value sources)',
     'decided_by': 'nat.memory_ops (legacy memory head), every byte', 'arguments_by': 'nat.memory_ops',
     'visible_state': 'three latest bytes, frozen orientation', 'loss': 'memory_gate BCE, memory_operand CE',
     'parameters': 'relational.native.memory, byte.memory, h.memory',
     'train_vs_infer': 'DIFFERENT: teacher forcing replaces the head with the annotation on mandatory rows',
     'si': 'none'},
    {'decision': 'operation at each event (query, store, refine, revise, finish, unresolved)',
     'decided_by': 'argmax of nat.next_operation / r17.decide + sufficiency + SI residual, over legal operations',
     'arguments_by': '-', 'visible_state': 'request, orientation, record interpretation, hypothesis, status, counters',
     'loss': 'operation CE (set of the program step)', 'parameters': 'relational.native.decide (+ si, adapters.decide)',
     'train_vs_infer': 'DIFFERENT: the labelled operation is executed with probability teacher (1.0 to 0)',
     'si': 'additive residual only'},
    {'decision': 'Observe query (two 8-byte key segments)', 'decided_by': 'nat.compose (+ SI bias)',
     'arguments_by': 'nat.compose pointer over visible segments or literal byte', 'visible_state':
     'request, orientation, attributes, status, slot and read counts, candidate bytes',
     'loss': 'operand set CE', 'parameters': 'relational.native.composer (+ adapters.composer)',
     'train_vs_infer': 'DIFFERENT: labelled keys executed under teaching', 'si': 'additive bias only'},
    {'decision': 'evidence refinement (APRA)', 'decided_by': 'the executor: every query is followed by one APRA hop;'
     ' the refine operation adds hops', 'arguments_by': 'nat.apra_inputs (+ SI residual)',
     'visible_state': 'attributes, hypothesis, request, evidence', 'loss': 'none of its own (downstream losses)',
     'parameters': 'relational.native.apra, observe.evidence (+ adapters.apra_*)',
     'train_vs_infer': 'same', 'si': 'additive residual; cannot prevent the automatic hop'},
    {'decision': 'revision', 'decided_by': 'the operation head; nat.revise makes the capped orientation delta',
     'arguments_by': 'nat.revise (+ SI residual)', 'visible_state': 'orientation, hypothesis, correction, status',
     'loss': 'operation CE; delta trained by later losses', 'parameters': 'relational.native.revision',
     'train_vs_infer': 'DIFFERENT (taught operation)', 'si': 'additive residual only'},
    {'decision': 'termination and missing-evidence disposition', 'decided_by': 'the operation head (finish or '
     'unresolved) and the executor (event and read limits)', 'arguments_by': '-', 'visible_state': 'as operation',
     'loss': 'operation CE', 'parameters': 'as operation', 'train_vs_infer': 'DIFFERENT (taught)',
     'si': 'additive residual only'},
    {'decision': 'answer: copy a visible byte or decode the computed latent', 'decided_by': 'nat.point (+ SI bias)',
     'arguments_by': 'nat.point / nat.relation (+ SI residual)', 'visible_state': 'request, hypothesis, slots, window',
     'loss': 'output set CE, answer CE, compute CE', 'parameters': 'relational.native.output, compute',
     'train_vs_infer': 'DIFFERENT (taught source)', 'si': 'additive bias and residual only'},
    {'decision': 'direct output on unengaged bytes', 'decided_by': 'the R13 direct path (its own learned routing)',
     'arguments_by': 'R13', 'visible_state': 'R13 state', 'loss': 'R13 training (frozen since R13)',
     'parameters': 'relational.* outside native', 'train_vs_infer': 'not run during R16-R18 training', 'si': 'none'},
]


def flips(tower, entries: dict, seed: int) -> dict:
    """Share of decisions where SI's residual changed the legacy head's argmax."""
    nat = tower.relational.native
    counts, changed = collections.Counter(), collections.Counter()
    legacy: dict = {}
    original = {name: getattr(nat, name) for name in ('next_operation', 'compose', 'point')}
    control = si_core.SIContext.control

    def next_operation(*a, **kw):
        legacy['decide'] = original['next_operation'](*a, **kw)
        return legacy['decide']

    def compose(*a, bias=None, **kw):
        out = original['compose'](*a, bias=bias, **kw)
        alone = original['compose'](*a, **kw)
        counts['operand_segment'] += alone.shape[0] * 2
        changed['operand_segment'] += int((alone.argmax(-1) != out.argmax(-1)).sum())
        return out

    def point(*a, bias=None, **kw):
        out = original['point'](*a, bias=bias, **kw)
        alone = original['point'](*a, **kw)
        counts['answer_source'] += len(alone)
        changed['answer_source'] += int((alone.argmax(-1) != out.argmax(-1)).sum())
        return out

    nat.next_operation, nat.compose, nat.point = next_operation, compose, point
    try:
        for make in entries.values():
            for ep in make(seed, 'test'):
                trace: list = []
                captured: list = []

                def wrapped(self, rows, soft):
                    return control(self, rows, soft)

                si_core.SIContext.control = wrapped
                original_next = nat.next_operation

                def recording(*a, **kw):
                    out = next_operation(*a, **kw)
                    captured.append(out.detach().clone())
                    return out
                nat.next_operation = recording
                with torch.no_grad():
                    engine.run_episode(tower, ep, engine.options(trace=trace))
                nat.next_operation = original_next
                events = [t for t in trace if 'logits' in t]
                for alone, event in zip(captured, events):
                    legal = event['legal']
                    counts['operation'] += len(alone)
                    changed['operation'] += int((alone.masked_fill(~legal, -1e30).argmax(-1)
                                                 != event['logits'].masked_fill(~legal, -1e30).argmax(-1)).sum())
    finally:
        si_core.SIContext.control = control
        for name, value in original.items():
            setattr(nat, name, value)
    by = {'operation': 'SI residual and sufficiency correction together', 'operand_segment': 'SI composer bias',
          'answer_source': 'SI output bias'}
    return {k: {'decisions': counts[k], 'changed': changed[k], 'share': round(changed[k] / counts[k], 4),
                'changed_by': by[k]} for k in sorted(counts)}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--r13', type=Path, required=True)
    parser.add_argument('--base', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=40001)
    parser.add_argument('--arm', default='combined')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    tower, info = experiments.load(args.arm, args.seed, args.cache, args.r13, args.base)
    full = experiments.entries_of('full')
    entries = {name: full[name] for name in ENTRIES}
    out = {'programme': 'ELPIS_SI_AUTHORITATIVE_CONTROL_R19', 'ownership_rule':
           'a module owns a decision when its output determines the selected operation or argument, subject only to '
           'legality; adding a residual to another module\'s output is not ownership',
           'decisions': STATIC,
           'si_can_determine': {name: 'no (residual only)' if name in (
               'continued_retrieval', 'termination', 'initial_operand_selection', 'revision', 'evidence_refinement',
               'missing_evidence') else 'no' for name in (
               'initial_engagement', 'initial_memory_access', 'initial_resident_query', 'initial_operand_selection',
               'continued_retrieval', 'evidence_refinement', 'revision', 'memory_publication', 'termination',
               'direct_output', 'missing_evidence')},
           'other_mechanisms': {
               'SI reads': 'destination queries (decide, composer, apra, output, compute, revision, dispatch) only '
                           'read the publication set; none selects anything',
               'SI output initialization': 'every SI adapter starts at zero, so an untrained SI changes nothing',
               'CARRY_EVERY': 'training carries SI state on the persistence families and every 8th step; serving '
                              'always carries it',
               'credit': 'R18 selective routing permits decide+si for operation labels, composer+si for operands; '
                         'ordinary routing follows every gradient path (evidence/R18/GRADIENT_ISOLATION.json)',
               'sufficiency': 'an additive finish/unresolved correction on the decide logits'},
           'measured': {'arm': args.arm, 'seed': args.seed, 'entries': list(ENTRIES),
                        'si_changes': flips(tower, entries, args.seed),
                        'engagement': 'SI does not run before nat.request: 0 by construction',
                        'memory_operations': 'SI does not run before nat.memory_ops: 0 by construction',
                        'direct_bytes': 'the R13 direct path: 0 by construction'}}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1) + '\n')
    print(json.dumps(out['measured']['si_changes']))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
