"""Deterministic synthetic fixtures whose target information sits behind one interface.

=========  ===============================================  ==========================
task       where the answer is                              component it exercises
=========  ===============================================  ==========================
local      current and previous byte                        APRA on the byte path
retrieval  HARP candidate pages (key -> value, per row)     retrieval (Observe)
retention  a register byte seen only at position 0          recurrent state
temporal   the sign of the conditioning signal              temporal modulation
evidence   the archive page read by the evidence hops       APRA evidence recurrence
=========  ===============================================  ==========================

The main fixtures were sized so that the component can learn them at reduced
scale; the harder ``VARIANTS`` (16-way keyed retrieval, 2 and 8 archive pages)
are kept because they did not learn, and are measured and reported as such.
HARP scores are cosines, so its product-of-softmaxes readout puts at most about
half of its weight on one page; 4 keys spread over 4 page groups stay within
that selectivity.

Every batch is a pure function of ``(task, seed)``; training and held-out seeds
never overlap. These fixtures show whether a component is used; they say nothing
about generalization beyond them.
"""
from __future__ import annotations

import dataclasses
import functools

import torch

from .training import Batch, EvidenceTarget

ALPHABET = 16
LENGTH = 48
TBPTT = 16              # retention queries past this position need state carried without gradient
ROWS = 8
ARCHIVE_PAGES = 1
RETRIEVAL_KEYS = 4      # keys per row; each owns 16 / RETRIEVAL_KEYS identical pages
HELD_OFFSET = 50_000    # training step seeds stay below this

# Which ablation removes each task's information path.
COMPONENT = {'local': 'apra', 'retrieval': 'retrieval', 'retention': 'retention', 'temporal': 'temporal',
             'evidence': 'refinement'}
# Best expected accuracy without that component, where the fixture makes it impossible to do better.
BLIND_ACCURACY = {'retrieval': 1 / ALPHABET, 'retention': 1 / ALPHABET, 'temporal': 0.5, 'evidence': 1 / ALPHABET}


def _generator(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def local(seed: int, rows: int = ROWS, length: int = LENGTH) -> Batch:
    g = _generator(seed)
    x = torch.randint(32, 32 + ALPHABET, (rows, length), generator=g)
    previous = torch.cat((x[:, :1], x[:, :-1]), 1)
    return Batch(x, 32 + (x - 32 + previous - 32) % ALPHABET)


def retrieval(seed: int, rows: int = ROWS, length: int = LENGTH, keys: int = RETRIEVAL_KEYS) -> Batch:
    """Per row a fresh key -> value map; a page is [key]*24 + [value]*8 (HARP keys read 24 bytes)."""
    if keys not in (2, 4, 8, 16):
        raise ValueError('keys must divide the 16 candidate pages')
    g = _generator(seed)
    values = torch.randint(97, 97 + ALPHABET, (rows, keys), generator=g)
    pages = torch.empty((rows, 16, 32), dtype=torch.uint8)
    x = torch.empty((rows, length), dtype=torch.long)
    y = torch.empty_like(x)
    for r in range(rows):
        order = torch.randperm(keys, generator=g).repeat_interleave(16 // keys)    # page j holds order[j]
        pages[r, :, :24] = (65 + order)[:, None].to(torch.uint8)
        pages[r, :, 24:] = values[r, order][:, None].to(torch.uint8)
        asked = torch.randint(0, keys, (length,), generator=g)
        x[r], y[r] = 65 + asked, values[r, asked]
    return Batch(x, y, pages=pages)


def retention(seed: int, rows: int = ROWS, length: int = LENGTH) -> Batch:
    """A register byte at position 0, four '?' queries inside the first window and four beyond it."""
    g = _generator(seed)
    x = torch.randint(48, 58, (rows, length), generator=g)
    register = torch.randint(97, 97 + ALPHABET, (rows,), generator=g)
    x[:, 0] = register
    y = x.clone()
    mask = torch.zeros_like(x, dtype=torch.bool)
    for r in range(rows):
        for lo, hi in ((4, TBPTT), (TBPTT, length)):
            at = lo + torch.randperm(hi - lo, generator=g)[:4]
            x[r, at], y[r, at], mask[r, at] = ord('?'), register[r], True
    return Batch(x, y, mask=mask)


def temporal(seed: int, rows: int = ROWS, length: int = LENGTH) -> Batch:
    """y = x shifted by the sign of the signal inside a 16-symbol alphabet; signs are balanced."""
    g = _generator(seed)
    x = torch.randint(32, 32 + ALPHABET, (rows, length), generator=g)
    sign = torch.tensor([1, -1]).repeat((rows + 1) // 2)[:rows][torch.randperm(rows, generator=g)]
    return Batch(x, 32 + (x - 32 + sign[:, None]) % ALPHABET, signal=sign.float())


def evidence(seed: int, rows: int = ROWS, length: int = LENGTH, pages: int = ARCHIVE_PAGES) -> Batch:
    """The stream ends with ``key:abc=``; the value is only in one archive page."""
    g = _generator(seed)
    x = torch.full((rows, length), ord('.'), dtype=torch.long)
    y = x.clone()
    mask = torch.ones_like(x, dtype=torch.bool)
    position = length - 4
    targets = []
    for r in range(rows):
        key = torch.randint(97, 123, (3,), generator=g)
        value = int(torch.randint(65, 65 + ALPHABET, (1,), generator=g))
        probe = torch.tensor(list(b'key:') + key.tolist() + list(b'='))
        x[r, position + 1 - len(probe):position + 1] = probe
        y[r, position], mask[r, position] = value, False       # answered by evidence, not the byte loss
        archive = torch.randint(48, 58, (pages, 32), generator=g)
        gold = int(torch.randint(0, pages, (1,), generator=g))
        record = torch.cat((probe, torch.tensor([value])))
        at = int(torch.randint(0, 32 - len(record), (1,), generator=g))
        archive[gold, at:at + len(record)] = record
        targets.append(EvidenceTarget(r, position, archive.reshape(1, -1).long(), probe[None].long(), gold))
    return Batch(x, y, mask=mask, evidence=tuple(targets))


TASKS = {'local': local, 'retrieval': retrieval, 'retention': retention, 'temporal': temporal,
         'evidence': evidence}
VARIANTS = {'retrieval16': functools.partial(retrieval, keys=16), 'evidence2': functools.partial(evidence, pages=2),
            'evidence8': functools.partial(evidence, pages=8)}
FAMILY = {'retrieval16': 'retrieval', 'evidence2': 'evidence', 'evidence8': 'evidence'}


def fixture(task: str):
    return TASKS[task] if task in TASKS else VARIANTS[task]


def training_batch(task: str, seed: int, step: int, rows: int = ROWS) -> Batch:
    """``task='mixed'`` cycles through every main task, one per step."""
    if task == 'mixed':
        task = list(TASKS)[step % len(TASKS)]
    if not 0 <= step < HELD_OFFSET:
        raise ValueError('training step outside the training seed range')
    return fixture(task)(seed * 100_000 + step, rows)


def heldout(task: str, seed: int, count: int = 4, rows: int = ROWS) -> list:
    return [fixture(task)(seed * 100_000 + HELD_OFFSET + i, rows) for i in range(count)]


def measure(trainer, task: str, batches: list, disable=()) -> dict:
    """Held-out accuracy and cross-entropy of the quantity the task scores."""
    task = FAMILY.get(task, task)
    if task == 'retention':
        cut = trainer.config.tbptt
        late = [dataclasses.replace(b, mask=b.mask & (torch.arange(b.x.shape[1]) >= cut)) for b in batches]
        early = [dataclasses.replace(b, mask=b.mask & (torch.arange(b.x.shape[1]) < cut)) for b in batches]
        report = trainer.evaluate(late, disable)
        return {'accuracy': report['byte_accuracy'], 'ce': report['byte_ce'],
                'early_accuracy': trainer.evaluate(early, disable)['byte_accuracy']}
    report = trainer.evaluate(batches, disable)
    if task == 'evidence':
        return {'accuracy': report['evidence_accuracy'], 'ce': report['evidence_ce'],
                'path_recall': report.get('path_recall')}
    return {'accuracy': report['byte_accuracy'], 'ce': report['byte_ce']}
