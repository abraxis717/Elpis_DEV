#!/usr/bin/env python3
"""R14C/R14J: the causal access inventory and interventions that each sever one route.

    python -B tools/r14_causal.py --cache R13_CACHE --r14-cache R14_CACHE --models selected,composition \
        --out evidence/R14/CAUSAL_ACCESS_MATRIX.json

Every intervention is applied to the same held-out episodes as the intact run. ``resident`` severs every resident
read (no page: no code, no index, no byte of any page); ``harp`` only zeroes the retrieved codes (index-derived
paths survive it, which is why it is not a no-access control). Retrained no-access arms are evaluated as their
own models. Nothing is trained here.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))

import relational_experiments as r12  # noqa: E402

SEEDS = (40001, 7, 123)
PATHS = [
    {'path': 'retrieved HARP code (query -> page -> byte-table code)', 'consumers': ['observe.evidence -> APRA',
     'observe.publish', 'observe.stimulate', 'orient.query (extension lookup sources)'],
     'severed_by': ['resident', 'harp']},
    {'path': 'selected page index', 'consumers': ['operand value bytes (observe.retain, decide.lookup value source)',
     'R14 memory value source "retrieved"'], 'severed_by': ['resident'], 'survives': ['harp', 'apra']},
    {'path': 'page bytes by index (value operand, retrieved memory value)', 'consumers': ['state.copy',
     'state.operand', 'explicit memory writes'], 'severed_by': ['resident', 'relation:observe.retain',
     'relation:state.copy', 'memory']},
    {'path': 'operand lookups (R13 extension)', 'consumers': ['orient.lookup', 'decide.lookup'],
     'severed_by': ['resident', 'relation:orient.lookup', 'relation:decide.lookup']},
    {'path': 'published register and retained operand', 'consumers': ['state.recall', 'state.operand', 'state.copy'],
     'severed_by': ['register']},
    {'path': 'APRA refinement of the evidence', 'consumers': ['decide.correct message', 'decide.query (second hop)',
     'the latent'], 'severed_by': ['apra']},
    {'path': 'ERSA recurrence (orientation across bytes)', 'consumers': ['every head'],
     'severed_by': ['ersa_recurrence', 'ersa']},
    {'path': 'ERSA stimulation (input of the next byte step)', 'consumers': ['orientation'],
     'severed_by': ['relation:observe.stimulate', 'relation:orient.stimulate']},
    {'path': 'explicit ERSA memory (R14 operations)', 'consumers': ['read message', 'copy into the latent'],
     'severed_by': ['memory']},
]
MODELS = {
    'selected': {'source': ('r13', 'economy_selected', 'compact_cost_0.05'), 'weights': 'compact_cost_0.05-{seed}.pt',
                 'families': ['local', 'lookup', 'chain', 'register', 'register_lookup', 'delayed', 'temporal']},
    'composition': {'source': ('r13', 'composition', 'compose_learned'), 'weights': 'compose_learned-{seed}.pt',
                    'families': ['recall_lookup', 'update', 'operand_lookup', 'local', 'register']},
    'composition_retrained_no_access': {'source': ('r13', 'composition', 'compose_learned'),
                                        'weights': 'compose_no_resident_evidence-{seed}.pt',
                                        'families': ['recall_lookup', 'update', 'operand_lookup', 'local', 'register'],
                                        'always': ['resident'],
                                        'note': 'R13 control trained with HARP, APRA and the recurrence removed but '
                                                'resident reads available: not a resident no-access control'},
    'explicit_memory': {'source': ('r14', 'memory', 'mem_exact'), 'weights': 'mem_exact-random-{seed}.pt',
                        'families': ['assoc4', 'register', 'register_lookup', 'delayed', 'memory_mixed', 'local',
                                     'lookup']},
    'integrated': {'source': ('r14', 'integrated', 'integ_integrated'), 'suite': 'integrated',
                   'weights': 'integ_integrated-random-{seed}.pt',
                   'families': ['lookup', 'chain', 'register_chain', 'assoc4', 'register_lookup', 'memory_mixed',
                                'local']},
    'integrated_no_access': {'source': ('r14', 'integrated', 'integ_no_access'), 'suite': 'integrated',
                             'weights': 'integ_no_access-random-{seed}.pt', 'always': ['resident'],
                             'families': ['lookup', 'chain', 'register_chain', 'assoc4', 'memory_mixed', 'local']},
}


def r13_config(study: str, label: str, seed: int) -> dict:
    if label == 'compact_cost_0.05':
        return {'arm': 'relational', 'seed': seed, 'condition': 'random', 'relational': {'dense_hidden': 64}}
    report = json.loads((ROOT / 'evidence' / 'R13' / 'runs' / f'{study}.json').read_text())
    for run in report['runs']:
        if run['config']['name'] == f'{label}/random/seed{seed}':
            return run['config']
    raise KeyError((study, label, seed))


def r14_config(study: str, label: str, seed: int) -> dict:
    report = json.loads((ROOT / 'evidence' / 'R14' / 'runs' / f'{study}.json').read_text())
    for run in report['runs']:
        if run['config']['label'] == label and run['config']['seed'] == seed:
            return run['config']
    raise KeyError((study, label, seed))


def interventions(tower) -> list:
    cfg = tower.relational.config
    names = ['resident', 'harp', 'apra', 'register', 'ersa', 'ersa_recurrence']
    if cfg.memory is not None:
        names = ['resident', 'harp', 'apra', 'register', 'ersa', 'memory']
        if cfg.memory.policy != 'partition':
            names.remove('ersa')
    relations = list(cfg.relationships) + list(cfg.extension.relationships if cfg.extension else ())
    wanted = ('observe.stimulate', 'orient.stimulate', 'orient.lookup', 'decide.lookup', 'observe.retain',
              'state.operand', 'state.copy', 'state.recall', 'orient.query', 'decide.query')
    return names + [f'relation:{r}' for r in relations if r in wanted]


def measure(tower, family: str, seed: int, ablate: tuple, suite: str | None = None) -> dict:
    """Accuracy per scored kind on the same held-out episodes for every intervention."""
    from elpis_unified.relational import fixtures13, fixtures14
    if tower.relational.config.memory is not None or suite == 'integrated':
        from elpis_unified.relational import memory_training as mt
        evaluation = fixtures14.INTEGRATED_EVALUATION if suite == 'integrated' else fixtures14.EVALUATION
        report = mt.evaluate(tower, (family,), seed, ablate=ablate, evaluation=evaluation)[family]
        return {k: v['accuracy'] for k, v in report['kinds'].items()}
    from elpis_unified.relational.training import evaluate
    report = evaluate(tower, fixtures13.heldout(family, seed, 4), ablate=ablate)
    return {k: v['accuracy'] for k, v in report['kinds'].items()}


def analyse(model: str, spec: dict, cache: Path, r14_cache: Path | None) -> dict:
    import torch

    from elpis_unified.relational import fixtures14
    out: dict = {}
    for seed in SEEDS:
        origin, study, label = spec['source']
        config = r13_config(study, label, seed) if origin == 'r13' else r14_config(study, label, seed)
        directory = cache if origin == 'r13' else r14_cache
        tower = r12.build_tower(config, directory)
        path = directory / spec['weights'].format(seed=seed)
        tower.relational.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
        tower.seal_inference()
        families, suite = spec['families'], spec.get('suite')
        if tower.relational.config.memory is not None and suite is None:
            families = [f for f in families if f in fixtures14.EVALUATION]
        always = tuple(spec.get('always', ()))
        entry = out[str(seed)] = {'intact': {}, 'interventions': {}}
        for family in families:
            entry['intact'][family] = measure(tower, family, seed, always, suite)
        for name in interventions(tower):
            entry['interventions'][name] = {f: measure(tower, f, seed, always + (name,), suite) for f in families}
        print(model, seed, json.dumps({n: {f: round(sum(v.values()) / len(v), 2) for f, v in r.items()}
                                       for n, r in [('intact', entry['intact'])] + list(entry['interventions'].items())
                                       if n in ('intact', 'resident', 'harp', 'apra', 'register', 'memory')}),
              flush=True)
    return out


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--cache', required=True)
    parser.add_argument('--r14-cache', default=None)
    parser.add_argument('--models', default=','.join(MODELS))
    parser.add_argument('--extra', default=None, help='JSON of further model specifications')
    parser.add_argument('--out', default=str(ROOT / 'evidence' / 'R14' / 'CAUSAL_ACCESS_MATRIX.json'))
    args = parser.parse_args(argv)
    sys.path[:0] = [str(ROOT / p) for p in r12.PATHS] + [str(ROOT / 'qualification')]
    import torch
    from harness import environment, git_head
    torch.set_num_threads(1)
    models = dict(MODELS)
    if args.extra:
        models.update(json.loads(args.extra))
    out = Path(args.out)
    report = json.loads(out.read_text()) if out.is_file() else {'models': {}}
    report.update(schema='elpis-r14-causal-access/1', environment=environment(), git=git_head(), paths=PATHS)
    for name in args.models.split(','):
        spec = models[name]
        report['models'][name] = {'spec': spec, 'seeds': analyse(name, spec, Path(args.cache),
                                                                 None if args.r14_cache is None else
                                                                 Path(args.r14_cache))}
        out.write_text(json.dumps(report, indent=1) + '\n')
    return 0


if __name__ == '__main__':
    sys.exit(main())
