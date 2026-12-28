"""Which parameters receive gradient, and how many one optimizer step updates (R21 §18, §26).

    python -B tools/r21_coverage.py --out evidence/R21/COVERAGE.json

A new 5 M model runs ``--steps`` optimizer updates in each trainable curriculum stage, spread over the stage's
schedule; a parameter is covered once it has had a nonzero gradient. A short run cannot reach every expert, because an
expert only learns after its router picks it. The 200 M preset then takes two corpus updates to record what one step
touches. Untrained frozen components, one CPU thread."""
from __future__ import annotations

import argparse
import json
import resource
import tempfile
import time
from pathlib import Path

import torch

from elpis_unified.scale import corpus, factory, training
from elpis_unified.scale.experts import Expert
from elpis_unified.scale.substrate import modules_of, owner_of

ROOT = Path(__file__).resolve().parents[1]
DOCS = ('CLAUDE.md', 'CI.md', 'RELATIONAL_GROUNDING_R20.md', 'SI_CONTROL_R19.md')


def corpus_of(directory: Path) -> corpus.Corpus:
    directory.mkdir(parents=True)
    for name in DOCS:
        (directory / name).write_bytes((ROOT / name).read_bytes())
    return corpus.Corpus(directory)


def coverage(steps: int, work: Path) -> dict:
    model = factory.build_elpis(target_parameters='5M')
    stages = training.curriculum(1.0, 3e-4, 3)
    stream = corpus.Stream(corpus_of(work / 'corpus'), 4, 32, 7)
    run = training.Curriculum(model, stream, stages, work / 'run', {}, options=training.CorpusOptions(budget=3),
                              rows=4, report=lambda *_: None)
    covered: set = set()

    def record():
        covered.update(n for n, p in modules_of(model.tower).named_parameters()
                       if p.grad is not None and bool(p.grad.ne(0).any()))
    update = run.corpus.update
    run.corpus.update = lambda: (record(), update())                # a corpus update clears its gradients
    ran = {}
    for stage in stages:
        if stage.kind == 'native':
            continue
        run.eligible(stage.eligible)
        for group in run.corpus.opt.param_groups:
            group['lr'] = stage.lr
        for j in range(steps):
            run.step(stage, j * (stage.steps - 1) // max(1, steps - 1))
            record()                                                # a structured step leaves them on the parameters
        ran[stage.name] = steps
    owners: dict = {}
    for name, p in modules_of(model.tower).named_parameters():
        row = owners.setdefault(owner_of(name), {'parameters': 0, 'covered': 0, 'experts': 0, 'experts_covered': 0,
                                                 'other_parameters': 0, 'other_covered': 0})
        row['parameters'] += p.numel()
        row['covered'] += p.numel() * (name in covered)
        if '.experts.' not in name:
            row['other_parameters'] += p.numel()
            row['other_covered'] += p.numel() * (name in covered)
    for name, module in modules_of(model.tower).named_modules():
        if isinstance(module, Expert):
            row = owners[owner_of(name + '.gate.weight')]
            row['experts'] += 1
            row['experts_covered'] += f'{name}.gate.weight' in covered
    for row in owners.values():
        row['fraction'] = round(row['covered'] / row['parameters'], 4)
        row['fraction_outside_experts'] = round(row['other_covered'] / max(1, row['other_parameters']), 4)
    return {'model': '5M', 'trainable': model.trainable(), 'updates_per_stage': ran, 'owners': owners,
            'uncovered_outside_experts': sorted(n for n, _ in modules_of(model.tower).named_parameters()
                                                if n not in covered and '.experts.' not in n)}


def one_step(name: str, work: Path, updates: int = 2) -> dict:
    model = factory.build_elpis(preset=name)
    trainer = training.CorpusTrainer(model, corpus.Stream(corpus_of(work / 'corpus'), 2, 16, 7),
                                     training.CorpusOptions(budget=3, prior_steps=1))
    steps = []
    for _ in range(updates):
        started = time.perf_counter()
        stats = trainer.train_step()
        steps.append({'updated_parameters': stats['updated_parameters'],
                      'expert_tensors_updated': stats['expert_tensors_updated'], 'loss': stats['total'],
                      'seconds': round(time.perf_counter() - started, 1)})
    return {'preset': name, 'trainable': model.trainable(), 'streams': 2, 'length': 16, 'budget': 3,
            'optimizer_steps': steps, 'utilization': trainer.utilization(),
            'peak_process_memory_gib': round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2, 2)}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--steps', type=int, default=8)
    p.add_argument('--large', default='elpis-200m')
    a = p.parse_args(argv)
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as tmp:
        out = {'coverage': coverage(a.steps, Path(tmp) / 'small')}
        for owner, row in out['coverage']['owners'].items():
            print(owner, row['fraction'], row['fraction_outside_experts'], f"{row['experts_covered']}/{row['experts']}",
                  flush=True)
        if a.large:
            out['large'] = one_step(a.large, Path(tmp) / 'large')
            print(out['large']['optimizer_steps'], out['large']['peak_process_memory_gib'])
    a.out.write_text(json.dumps(out, indent=1) + '\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
