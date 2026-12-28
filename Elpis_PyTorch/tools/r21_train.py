"""R21 recipe arms on the R20 development candidate: the unchanged R20 schedule (main, rehearsal s8, counted c16),
optionally with identity-embedding redraw.

    python -B tools/r21_train.py --seed 40001 --cache OUT --r13 R13 --warm R19DIR --redraw 0.5

Identity redraw (training only): for a fraction of batches, every identity byte's row in the table the learned
adapters read is replaced by a fresh random vector of the same norm, consistently within the batch. The frozen
components (orientation, memory, decode, exact keys) always see the real embeddings, so only the adapters are pushed to
rely on exact identity rather than on particular vectors. Evaluate with tools/r20_experiments.py evaluate."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))

import r19_experiments as r19                                                 # noqa: E402
import r20_experiments as r20x                                                # noqa: E402
from elpis_unified.dispatch.banks import Bytes                                # noqa: E402
from elpis_unified.dispatch.r20 import banks as banks20                       # noqa: E402
from elpis_unified.dispatch.r20 import tasks as tasks20                       # noqa: E402
from elpis_unified.dispatch.r20 import train as train20                       # noqa: E402

TAG = 'act_r21'


class RedrawTrainer(train20.R20Trainer):
    rate = 0.0

    def __init__(self, tower, seed: int, **options):
        super().__init__(tower, seed, **options)
        self.draw = torch.Generator().manual_seed(seed + 71)          # batches stay identical to the baseline's

    def table(self) -> torch.Tensor | None:
        if float(torch.rand((), generator=self.draw)) >= self.rate:
            return None
        emb = self.tower.core.backbone.embed.weight.detach()
        pool = torch.tensor(tasks20.IDENTITY_POOL)
        out = emb.clone()
        rows = torch.randn(len(pool), emb.shape[1], generator=self.draw)
        out[pool] = F.normalize(rows, dim=-1) * emb[pool].norm(dim=-1).mean()
        return out

    def losses_of(self, ep, teacher_rate: float) -> tuple:
        table = self.table()
        adapters = [m for m in self.banks.modules() if isinstance(m, Bytes)]
        for m in adapters:
            m.augment = table
        try:
            return super().losses_of(ep, teacher_rate)
        finally:
            for m in adapters:
                m.augment = None


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--r13', type=Path, required=True)
    p.add_argument('--warm', type=Path, required=True)
    p.add_argument('--redraw', type=float, default=0.5, help='fraction of batches with redrawn identity rows')
    p.add_argument('--tag', default=TAG)
    a = p.parse_args(argv)
    torch.set_num_threads(1)
    a.cache.mkdir(parents=True, exist_ok=True)
    tower, warm = r20x.build(a.seed, 'act_compute', a.r13, a.warm)
    before = r20x.frozen_digest(tower)
    trainer = RedrawTrainer(tower, a.seed, rows=8, log=a.cache / f'train-{a.tag}-{a.seed}.jsonl')
    trainer.rate = a.redraw
    started = time.time()
    stages = [*train20.plan(1.0), *train20.rehearsal_plan(), *train20.counted_plan()]
    for stage in stages:
        done = a.cache / f'{a.tag}-{a.seed}-{stage.name}.pt'
        if done.exists():
            trainer.load(torch.load(done, map_location='cpu', weights_only=False))
            continue
        partial = a.cache / f'{a.tag}-{a.seed}-{stage.name}.partial.pt'
        trainer.run(stage, checkpoint=partial, every=500)
        partial.rename(done)
        print(stage.name, round(time.time() - started, 1), 's', flush=True)
    out = a.cache / f'{a.tag}-{a.seed}.pt'
    trainer.save(out)
    info = {'tag': a.tag, 'seed': a.seed, 'redraw': a.redraw, 'steps': trainer.step,
            'seconds': round(time.time() - started, 1), 'parameters': banks20.ownership(tower.relational.r20),
            'r13_sha256': hashlib.sha256(r19.r13_path(a.r13, a.seed).read_bytes()).hexdigest(),
            'r19_sha256': hashlib.sha256((a.warm / f'base-{a.seed}.pt').read_bytes()).hexdigest(),
            'frozen_unchanged': r20x.frozen_digest(tower) == before,
            'checkpoint_sha256': hashlib.sha256(out.read_bytes()).hexdigest()}
    (a.cache / f'{a.tag}-{a.seed}.train.json').write_text(json.dumps(info, indent=1))
    print('done', a.tag, a.seed, info['seconds'], 's')
    return 0


if __name__ == '__main__':
    sys.exit(main())
