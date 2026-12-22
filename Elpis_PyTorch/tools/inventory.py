#!/usr/bin/env python3
"""Write the parameter ownership inventory of a tower configuration.

    python tools/inventory.py --full --out evidence/R2/parameter_inventory_full.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--full', action='store_true', help='enable every optional component')
    parser.add_argument('--out')
    args = parser.parse_args()
    from elpis_unified.config import TowerConfig
    from elpis_unified.inventory import parameter_inventory
    from elpis_unified.tower import UnifiedTower
    tower = UnifiedTower(TowerConfig.full() if args.full else TowerConfig())
    report = parameter_inventory(tower)
    text = json.dumps(report, indent=1) + '\n'
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text)
    summary = {k: report[k] for k in ('total_parameters', 'trainable_parameters', 'persistent_buffer_bytes',
                                      'non_persistent_buffer_bytes', 'state_dict_keys', 'components',
                                      'duplicate_parameter_names', 'shared_storage')}
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
