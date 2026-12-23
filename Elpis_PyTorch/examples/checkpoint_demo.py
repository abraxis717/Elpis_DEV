#!/usr/bin/env python3
"""Save and strictly reload a tower, then resume a trainer checkpoint.

    python -B examples/checkpoint_demo.py

Files are written to a temporary directory and removed: never commit weights.
"""
from __future__ import annotations

import tempfile
from pathlib import Path


def main() -> int:
    import torch

    from elpis_unified import TowerConfig, UnifiedTower, assays, load_tower, save_tower
    from elpis_unified.checkpoint import cpu_state, state_digest
    from elpis_unified.training import Trainer, TrainingConfig

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        tower = UnifiedTower(TowerConfig.full())
        record = save_tower(tower, tmp / 'tower.pt', metadata={'note': 'fresh initialization'})
        loaded, metadata = load_tower(tmp / 'tower.pt')
        same = state_digest(cpu_state(loaded)) == record['state_sha256']
        print('tower round trip', 'identical' if same else 'DIFFERENT', metadata)

        torch.manual_seed(40001)
        trainer = Trainer(UnifiedTower(TowerConfig(seed=40001)), TrainingConfig(tbptt=assays.TBPTT))
        trainer.step([assays.training_batch('temporal', 40001, 0)])
        trainer.save(tmp / 'trainer.pt')
        resumed = Trainer.load(tmp / 'trainer.pt')
        a = trainer.step([assays.training_batch('temporal', 40001, 1)])
        b = resumed.step([assays.training_batch('temporal', 40001, 1)])
        identical = state_digest(cpu_state(trainer.tower)) == state_digest(cpu_state(resumed.tower))
        print('resumed step loss', round(b['loss'], 6), 'identical' if identical and a['loss'] == b['loss']
              else 'DIFFERENT')
        return 0 if same and identical else 1


if __name__ == '__main__':
    raise SystemExit(main())
