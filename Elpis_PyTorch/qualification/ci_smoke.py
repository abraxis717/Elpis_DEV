#!/usr/bin/env python3
"""CI smoke checks that no suite states: the packages resolve to the tree under test, the selected reference keeps its
parameter counts, and the opt-in native control attaches. Run by run_ci.py; not part of run_all.py."""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from harness import ROOT, Suite, run_main  # noqa: E402

PACKAGES = ('elpis_unified', 'elpis_torch', 'elpis_tower', 'elpis_ooda', 'ooda_dev')
RELATIONAL_TRAINABLE, FROZEN_CORE, NATIVE_R16 = 250_185, 652_972, 475_169   # R13 selected; R16 c_all2


def main() -> int:
    suite = Suite('ci_smoke', 'ci')
    paths = {name: str(Path(importlib.import_module(name).__path__[0]).resolve()) for name in PACKAGES}
    suite.check(all(Path(p).is_relative_to(ROOT) for p in paths.values()),
                'every packaged module resolves inside the checkout under test', paths=paths)
    from elpis_unified import TowerConfig, UnifiedTower
    from elpis_unified.native import interfaces
    from elpis_unified.native.r17 import R17Config
    from elpis_unified.relational import RelationalConfig
    tower = UnifiedTower(TowerConfig(seed=1, relational=RelationalConfig(dense_hidden=64)))
    relational = sum(p.numel() for p in tower.relational.parameters())
    frozen = sum(p.numel() for p in tower.parameters()) - relational
    suite.check(relational == RELATIONAL_TRAINABLE, 'selected R13 reference: relational parameter count',
                expected=RELATIONAL_TRAINABLE, actual=relational)
    suite.check(frozen == FROZEN_CORE, 'selected R13 reference: frozen core parameter count', expected=FROZEN_CORE,
                actual=frozen)
    before = sum(p.numel() for p in tower.parameters())
    interfaces.attach(tower, interfaces.NativeConfig(), r17=R17Config())
    added = sum(p.numel() for p in tower.parameters()) - before
    suite.check(added == NATIVE_R16, 'opt-in native control with R17 options off adds the R16 interfaces only',
                expected=NATIVE_R16, actual=added)
    return suite.finish()


if __name__ == '__main__':
    sys.exit(run_main(main))
