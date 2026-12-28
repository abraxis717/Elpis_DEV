"""R21 recipe arms on the R20 development candidate: the unchanged R20 schedule (main, rehearsal s8, counted c16),
optionally with identity-embedding redraw and a register-derived relation family.

    python -B tools/r21_train.py --seed 40001 --cache OUT --r13 R13 --warm R19DIR --redraw 0.5 --register --lookahead

Identity redraw (training only): for a fraction of batches, every identity byte's row in the table the learned
adapters read is replaced by a fresh random vector of the same norm, consistently within the batch. The frozen
components (orientation, memory, decode, exact keys) always see the real embeddings, so only the adapters are pushed to
rely on exact identity rather than on particular vectors.

Register-derived relation (``--register``): ``register_lives`` stores an item shown at byte 0 and later asks where its
owner lives (``LIVES !``): recall, then two retrievals whose second key takes the identity from the first record. The
composite-key path differs from the held-out register chains (single-key pointer chains after a recall), which are
still never sampled.

Lookahead (``--lookahead``): the keep decision of a multi-byte answer also sees whether payload would remain
(R20Config.lookahead; zero-initialized, so the warm start is unchanged). Evaluate with tools/r20_experiments.py
evaluate from this tree.

Keep stage (``--init CKPT``): continue a trained R20 candidate with the lookahead head through one rehearsal stage in
which ``spell`` is listed often (the R20 recipe is otherwise unchanged)."""
from __future__ import annotations

import argparse
import dataclasses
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
from elpis_unified.dispatch import r20                                        # noqa: E402
from elpis_unified.dispatch.banks import Bytes                                # noqa: E402
from elpis_unified.dispatch.r20.config import ARMS, R20Config                 # noqa: E402
from elpis_unified.dispatch.r20 import banks as banks20                       # noqa: E402
from elpis_unified.dispatch.r20 import tasks as tasks20                       # noqa: E402
from elpis_unified.dispatch.r20 import train as train20                       # noqa: E402
from elpis_unified.native import tasks as native_tasks                          # noqa: E402
from elpis_unified.recurrent import data as r15                                 # noqa: E402
from elpis_unified.relational import fixtures as fx                             # noqa: E402
from elpis_unified.relational import fixtures14 as f14                          # noqa: E402

TAG = 'act_r21'
REGISTER_STAGES = ('s3_composition', 's6_autonomous', 's7_joint', 's8_rehearsal')


def register_lives(seed: int, rows: int = 8, length: int = 32, *, ask_rate: float = 0.15):
    """An item at byte 0 (kept in register const0); each later ``LIVES !`` asks its owner's city."""
    g = fx._gen(seed)
    ep = r15.empty('register_lives', rows, length, r15.FILL_DIGITS, g)
    tables = []
    for r in range(rows):
        world = r15.world(g)
        item = r15._choice(g, list(r15.ITEMS))
        ep.x[r, 0] = item
        f14._write(ep.ops, r, 0, 'const0', 'cur')
        table = r15._Table(g, world.entries())
        tables.append(table)
        names, city = world.route('lives', item)
        for t in r15._positions(g, length, ask_rate, 3, 3, None):
            ep.x[r, t - 1], ep.x[r, t] = r15.QUESTIONS['lives'], r15.LIVE
            f14._read(ep.ops, r, t, 'const0')
            r15.ask(ep, r, t, city, 'lives', [table.index(n) for n in names], r15.RECALLED, horizon=t)
    return native_tasks.convert(r15._finish(ep, tables, False))


class RedrawTrainer(train20.R20Trainer):
    rate = 0.0

    def __init__(self, tower, seed: int, **options):
        super().__init__(tower, seed, **options)
        self.draw = torch.Generator().manual_seed(seed + 71)          # batches stay identical to the baseline's

    def batch(self, family: str, depth: int):
        if family != 'register_lives':
            return super().batch(family, depth)
        ep = register_lives(native_tasks.episode_seed(self.seed, 'train', self.step), self.rows)
        return tasks20.vary(ep, family, self.gen) if self.variation else ep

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


def build(seed: int, r13: Path, warm: Path, lookahead: bool) -> tuple:
    """The R20 development candidate (tools/r20_experiments.build), optionally with the lookahead input."""
    tower = r19.build(seed, 'base', r13)
    banks = r20.attach(tower, R20Config(**ARMS['act_compute'], lookahead=lookahead))
    state = torch.load(warm / f'base-{seed}.pt', map_location='cpu', weights_only=False)
    tower.relational.r19.load_state_dict(state['banks'])
    return tower, banks20.warm_start(banks, tower.relational.r19.state_dict())


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--cache', type=Path, required=True)
    p.add_argument('--r13', type=Path, required=True)
    p.add_argument('--warm', type=Path, required=True)
    p.add_argument('--redraw', type=float, default=0.5, help='fraction of batches with redrawn identity rows')
    p.add_argument('--register', action='store_true', help='add register_lives to composition and later stages')
    p.add_argument('--lookahead', action='store_true', help='the keep decision sees whether payload remains')
    p.add_argument('--init', type=Path, help='run only the keep stage, from this trained R20 checkpoint')
    p.add_argument('--tag', default=TAG)
    a = p.parse_args(argv)
    torch.set_num_threads(1)
    a.cache.mkdir(parents=True, exist_ok=True)
    tower, warm = build(a.seed, a.r13, a.warm, a.lookahead or a.init is not None)
    if a.init is not None:
        state = torch.load(a.init, map_location='cpu', weights_only=False)
        missing, unexpected = tower.relational.r20.load_state_dict(state['banks'], strict=False)
        assert missing == ['act.ahead.weight'] and not unexpected, (missing, unexpected)
    before = r20x.frozen_digest(tower)
    trainer = RedrawTrainer(tower, a.seed, rows=8, log=a.cache / f'train-{a.tag}-{a.seed}.jsonl')
    trainer.rate = a.redraw
    started = time.time()
    stages = [*train20.plan(1.0), *train20.rehearsal_plan(), *train20.counted_plan()]
    if a.init is not None:
        stages = [dataclasses.replace(train20.rehearsal_plan()[0], name='s9_keep',
                                      mix=train20.R19_ALL * 3 + tasks20.NEW20 + ('spell',) * 20)]
    if a.register:
        stages = [dataclasses.replace(s, mix=s.mix + ('register_lives',)) if s.name in REGISTER_STAGES else s
                  for s in stages]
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
    info = {'tag': a.tag, 'seed': a.seed, 'redraw': a.redraw, 'register': a.register, 'lookahead': a.lookahead,
            'init_sha256': None if a.init is None else hashlib.sha256(a.init.read_bytes()).hexdigest(),
            'steps': trainer.step,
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
