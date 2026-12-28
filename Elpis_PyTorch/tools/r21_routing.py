"""Top-1 against top-2 expert routing on the small sparse qualification model (R21 §40; PROTOCOL: top-1 unless top-2 is
better by more than 0.01 in mean development-split screen joint over two seeds).

    python -B tools/r21_routing.py --seed 40001 --top 1 --cache OUT --r13 R13 --init R20/act_compute_s8-40001.pt

The 2M plan with ``top`` experts per event (same total and active budget) around R20's trained interface, which it
computes exactly at start; one R20 rehearsal stage trains interface and substrate together; the development screen is
then scored with R20's assay records."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))

import r20_assays as assays                                                    # noqa: E402
from elpis_unified.dispatch.r20 import evaluate as evaluate20                  # noqa: E402
from elpis_unified.dispatch.r20 import train as train20                        # noqa: E402
from elpis_unified.scale import factory, runtime                               # noqa: E402
from elpis_unified.scale.planner import parse_count, plan_architecture         # noqa: E402


class Scaled(assays.Model):
    """R20's assay interface over a scaled model (autonomous runs through the scaled controller)."""

    def __init__(self, tower):
        self.arm, self.ablate, self.state_ablation = 'scaled', frozenset(), None
        self.tower, self.train = tower, train20
        self.module = argparse.Namespace(run=lambda t, ep, **_: runtime.run(t, ep), report=evaluate20.report)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--top', type=int, required=True, choices=(1, 2))
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--r13', type=Path, required=True)
    p.add_argument('--init', type=Path, required=True)
    a = p.parse_args(argv)
    torch.set_num_threads(1)
    plan = plan_architecture(parse_count('2M'), experts_per_event=a.top)
    model = factory.build_elpis(config=plan.config, seed=a.seed,
                                native_checkpoint=a.r13 / f'compact_cost_0.05-{a.seed}.pt')
    state = torch.load(a.init, map_location='cpu', weights_only=False)
    model.tower.relational.r20.load_state_dict(state['banks'])
    trainer = runtime.ScaleTrainer(model.tower, a.seed, lr=3e-3, rows=8)
    a.cache.mkdir(parents=True, exist_ok=True)
    started = time.time()
    trainer.run(train20.rehearsal_plan()[0])
    torch.save(trainer.state(), a.cache / f'top{a.top}-{a.seed}.pt')
    model.tower.requires_grad_(False)
    out = a.cache / f'top{a.top}-{a.seed}-screen.json'
    record = assays.suite_eval(Scaled(model.tower), a.seed, 'screen', out)
    record.update(seed=a.seed, top=a.top, trainable=model.trainable(), active=max(x['per_event'] for x in plan.active.values()),
                  seconds=round(time.time() - started, 1),
                  mean_joint=round(sum(v['joint'] for v in record['entries'].values()) / len(record['entries']), 4))
    out.write_text(json.dumps(record, sort_keys=True))
    print('top', a.top, a.seed, record['mean_joint'], record['seconds'], 's')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
