#!/usr/bin/env python3
"""Post-hoc diagnostic for the R6 placement comparison. It is NOT a qualification gate.

q6 predeclared a >= 5% held-out contribution gate that was not met in three of four
task/seed cells. This tool asks whether the frozen-base gain is limited by the residual
cap (lineage value 0.125) or by the expert step budget. It reuses q6's fixtures, seeds
and base budget, and writes evidence/R6/post_hoc_budget_probe.json.

    python -B tools/probe_expert_budget.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'qualification' / 'suites'))
sys.path.insert(0, str(ROOT / 'qualification'))

import torch  # noqa: E402

import q6_experts as q6  # noqa: E402

CELLS = (('smallsum', 40001), ('delay4', 40001))
PLACEMENTS = (('cross', ('cross',)), ('all', q6.SITES))
BUDGETS = ((0.125, 120), (0.125, 360), (0.5, 120), (1.0, 120), (1.0, 360))     # (cap, expert steps)


def main() -> None:
    from elpis_unified import ExpertConfig, TowerConfig, UnifiedTower
    from elpis_unified.training import Trainer, TrainingConfig
    results = {}
    for task, seed in CELLS:
        torch.manual_seed(q6.SEED)
        base = q6.tower(seed=seed)
        trainer = Trainer(base, TrainingConfig(tbptt=32))
        for step in range(q6.BASE_STEPS):
            trainer.step([q6.batch(seed * 10_000 + step, task)])
        held = [q6.batch(seed * 10_000 + 9_000 + i, task) for i in range(3)]
        base_ce = trainer.evaluate(held)['byte_ce']
        state = {k: v.clone() for k, v in base.state_dict().items()}
        for name, sites in PLACEMENTS:
            for cap, steps in BUDGETS:
                tower = UnifiedTower(TowerConfig(seed=seed, experts=ExpertConfig(sites=sites, cap=cap)))
                tower.load_state_dict(state, strict=False)
                substrate = Trainer(tower, TrainingConfig(tbptt=32, only=('experts.',)))
                for step in range(steps):
                    substrate.step([q6.batch(seed * 10_000 + 1_000 + step, task)])
                ce = substrate.evaluate(held)['byte_ce']
                key = f'{task}/seed{seed}/{name}/cap{cap}/steps{steps}'
                results[key] = {'base_ce': base_ce, 'held_ce': ce, 'relative_gain': (base_ce - ce) / base_ce}
                print(f'{key:44s} {base_ce:.4f} -> {ce:.4f}  gain {(base_ce - ce) / base_ce:+.1%}', flush=True)
    out = ROOT / 'evidence' / 'R6' / 'post_hoc_budget_probe.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({'kind': 'post-hoc diagnostic, not a gate', 'torch': torch.__version__,
                               'threads': torch.get_num_threads(), 'base_steps': q6.BASE_STEPS,
                               'results': results}, indent=1) + '\n')
    print('wrote', out.relative_to(ROOT))


if __name__ == '__main__':
    main()
