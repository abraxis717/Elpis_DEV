#!/usr/bin/env python3
"""R14D: why held-value recall (register-lookup, delayed) fails in the explicit-memory principal.

    python -B tools/r14_held_value.py --cache R14_CACHE --out evidence/R14/held_value_diagnostic.json

Evaluation only, on the principal's saved weights and held-out episodes: is the right page selected where the value
is taken, how accurate is the answer with learned and with oracle pages, and how often later operations write the
constant cell that holds the value (address source ``const1``).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))

import r14_experiments as experiments  # noqa: E402

SEEDS = (40001, 7, 123)
FAMILIES = {'register_lookup': 0, 'delayed': 1}       # family -> position of the key whose value is held


def measure(torch, tower, seed: int, family: str, position: int) -> dict:
    from elpis_unified.relational import fixtures14, forward, memory_training as mt
    from elpis_unified.relational.memory_control import KEY_SOURCES
    held = KEY_SOURCES.index('const1')
    totals = {'learned': [0, 0], 'oracle_pages': [0, 0]}
    page_right = rows = later = writes = positions = 0
    for ep in fixtures14.heldout(family, seed):
        for label, oracle in (('learned', False), ('oracle_pages', True)):
            with torch.no_grad():
                trace, record = mt._execute(tower, ep, 'hard', (), None, forward.Routes(), None, oracle)
                logits = mt._logits(tower, trace)
                chosen = torch.gather(logits, 0, trace.plan()[None, :, :, None].expand(1, *logits.shape[1:]))[0]
            totals[label][0] += int((chosen.argmax(-1) == ep.y)[ep.mask].sum())
            totals[label][1] += int(ep.mask.sum())
            if label == 'learned':
                at = torch.arange(ep.rows())
                page_right += int((trace.index[at, position, 0] == ep.gold[at, position, 0]).sum())
                rows += ep.rows()
                props = record.props
                written = props.write > 0.5
                after = torch.zeros_like(written)
                after[:, position + 1:] = True
                later += int((written & after & (props.write_key.argmax(-1) == held)).sum())
                writes += int(written.sum())
                positions += written.numel()
    return {'page_top1_at_key': page_right / rows,
            'accuracy': totals['learned'][0] / totals['learned'][1],
            'accuracy_oracle_pages': totals['oracle_pages'][0] / totals['oracle_pages'][1],
            'later_writes_into_held_cell_per_row': later / rows,
            'positions_written': writes / positions}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--cache', required=True)
    parser.add_argument('--label', default='mem_exact', help='memory-study arm whose weights are measured')
    parser.add_argument('--out', default=str(ROOT / 'evidence' / 'R14' / 'held_value_diagnostic.json'))
    args = parser.parse_args(argv)
    sys.path[:0] = [str(ROOT / p) for p in experiments.r12.PATHS] + [str(ROOT / 'qualification')]
    import torch
    from harness import environment, git_head, sha256_file
    torch.set_num_threads(1)
    cache = Path(args.cache)
    report = {'schema': 'elpis-r14-held-value-diagnostic/1', 'environment': environment(), 'git': git_head(),
              'arm': args.label, 'seeds': {}}
    for seed in SEEDS:
        config = experiments.cfg(args.label, seed, experiments.relational_config(memory={}), {}, {})
        tower = experiments.r12.build_tower(config, cache)
        weights = cache / config['save']
        tower.relational.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True))
        tower.eval()
        report['seeds'][str(seed)] = {'weights_sha256': sha256_file(weights),
                                      **{family: measure(torch, tower, seed, family, position)
                                         for family, position in FAMILIES.items()}}
        print(seed, json.dumps(report['seeds'][str(seed)]), flush=True)
    Path(args.out).write_text(json.dumps(report, indent=1) + '\n')
    return 0


if __name__ == '__main__':
    sys.exit(main())
