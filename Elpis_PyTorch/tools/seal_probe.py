#!/usr/bin/env python3
"""Probe the predecessor carrier's ``seal()`` (conserved file, not modified).

    python -B tools/seal_probe.py          # -> evidence/R10/seal_defect.json

Every page is random, so each 8-byte cue names exactly one page and a read of a
page's own prefix must select that page. Checked: after admission plus appends,
after ``seal()``, and after admitting the same pages in one shot (which the
carrier documents sealed queries to equal bit for bit).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
SEED = 40001


def reads(tower, carrier, pages, pooled) -> dict:
    correct = wrong = absent = 0
    for k in range(len(pages)):
        try:
            selected, _ = carrier.read(tower.harp, pages[k, :24], pooled, generation=carrier.generation,
                                       requested=True, authority=tower.authority)
        except LookupError:
            absent += 1
            continue
        correct += selected == k
        wrong += selected != k
    return {'correct': correct, 'wrong_page': wrong, 'absent': absent}


def main() -> int:
    sys.path.insert(0, str(ROOT / 'qualification'))
    from harness import environment, git_head

    from elpis_unified import TowerConfig, UnifiedTower
    from ooda_dev.carrier import ResidentCarrier
    tower = UnifiedTower(TowerConfig()).eval().requires_grad_(False)
    tower.authority.capture()
    g = torch.Generator().manual_seed(SEED)
    pages = torch.randint(0, 256, (48, 32), dtype=torch.uint8, generator=g)
    pooled = torch.randn(1, 128, generator=g)
    carrier = ResidentCarrier()
    carrier.admit(tower.harp, pages[:40], authority=tower.authority)
    carrier.append(tower.harp, pages[40:])
    report = {'pages': 48, 'base': 40, 'appended': 8, 'before_seal': reads(tower, carrier, pages, pooled)}
    carrier.seal(tower.harp)
    report['after_seal'] = reads(tower, carrier, pages, pooled)
    report['cues_sorted_after_seal'] = bool((carrier.cues[1:] >= carrier.cues[:-1]).all())
    single = ResidentCarrier()
    single.admit(tower.harp, pages, authority=tower.authority)
    report['single_shot_admission'] = reads(tower, single, pages, pooled)
    report.update(environment=environment(), git=git_head(),
                  defect='seal() concatenates the sorted base cues with unsorted pending cues and argsorts that; '
                         'read() then binary-searches an unsorted array and reads argsort positions as page ids')
    out = ROOT / 'evidence' / 'R10' / 'seal_defect.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k not in ('environment', 'git', 'defect')}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
