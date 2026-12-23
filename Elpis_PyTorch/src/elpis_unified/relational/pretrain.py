"""Frozen condition 2: faculties with independently established behavior before they are frozen.

A core tower is trained jointly, as R7 trained it, on the predecessor's own assays
(local, retrieval with 4 keys, retention, temporal) with seeds disjoint from the
relational fixtures, plus a HARP key-separation term (pages with distinct keys get
distinct keys), because training on a 4-key retrieval assay alone drew some keys
together. The relational tasks, keys and episodes are never seen here. The result
is a set of frozen weights only; nothing is published.
"""
from __future__ import annotations

import torch
from torch.nn import functional as F

from .. import assays
from ..config import TowerConfig
from ..tower import UnifiedTower
from ..training import Trainer, TrainingConfig, clip_gradients, deterministic_algorithms
from . import faculties as ops
from . import fixtures

TASKS = ('local', 'retrieval', 'retention', 'temporal')
STEPS = 2000
SEED_OFFSET = 9_000_000          # assay seeds used here; relational fixtures use seed * 1e6 + step
SEPARATION_WEIGHT = 0.5
SEPARATION_PAGES = 32


def separation_loss(tower, generator) -> torch.Tensor:
    """Pages that differ only in their key bytes should have distinguishable keys."""
    letters = torch.randperm(94, generator=generator)[:SEPARATION_PAGES] + 33
    values = torch.randint(33, 127, (SEPARATION_PAGES,), generator=generator)
    pages = torch.stack([fixtures.make_page(fixtures.NAMESPACE, int(k), int(v)) for k, v in zip(letters, values)])
    keys = ops.page_keys(tower, pages)
    return F.cross_entropy(keys @ keys.T / 0.1, torch.arange(len(pages)))


def key_statistics(tower) -> dict:
    pages = torch.stack([fixtures.make_page(fixtures.NAMESPACE, k, 97) for k in fixtures.KEYS])
    with torch.no_grad():
        keys = ops.page_keys(tower, pages)
    similarity = (keys @ keys.T).fill_diagonal_(float('nan'))
    off = similarity[~similarity.isnan()]
    return {'mean_off_diagonal_cosine': float(off.mean()), 'max_cosine': float(off.max())}


def pretrain(seed: int, steps: int = STEPS) -> tuple:
    """``(state_dict of a core tower, report)``; deterministic for a seed and a thread count."""
    tower = UnifiedTower(TowerConfig(seed=seed))
    trainer = Trainer(tower, TrainingConfig(tbptt=assays.TBPTT))
    generator = torch.Generator().manual_seed(seed + 1)
    for step in range(steps):
        task = TASKS[step % len(TASKS)]
        batch = assays.fixture(task)(seed * 100_000 + SEED_OFFSET + step, assays.ROWS)
        trainer.backward([batch])
        separation = SEPARATION_WEIGHT * separation_loss(tower, generator)
        separation.backward()
        clip_gradients(trainer.parameters, trainer.config.grad_clip)
        with deterministic_algorithms(True):
            trainer.dense.step()
        trainer.step_count += 1
    held = {t: assays.heldout(t, seed) for t in TASKS}
    accuracy = {t: assays.measure(trainer, t, held[t])['accuracy'] for t in TASKS}
    report = {'steps': steps, 'tasks': TASKS, 'held_out_accuracy': accuracy, 'keys': key_statistics(tower),
              'separation_weight': SEPARATION_WEIGHT, 'parameters': sum(p.numel() for p in tower.parameters())}
    trainer.close()
    return {k: v.detach().clone() for k, v in tower.state_dict().items()}, report
