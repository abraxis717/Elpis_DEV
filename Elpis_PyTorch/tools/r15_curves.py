"""Collect every R15 training run's learning curve, spec and checkpoint digest from a run cache (reads JSON only).

python -B tools/r15_curves.py --cache DIR --out evidence/R15/learning_curves.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    runs = {}
    for path in sorted(args.cache.glob('*.train.json')):
        name = path.name.removesuffix('.train.json')
        report = json.loads(path.read_text())
        checkpoint = args.cache / f'{name}.pt'
        if checkpoint.exists():
            report['checkpoint_sha256'] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        runs[name] = {k: report[k] for k in ('checkpoint_sha256', 'seconds', 'spec', 'frozen', 'curve') if k in report}
    args.out.write_text(json.dumps(runs, sort_keys=True, separators=(',', ':')) + '\n')
    print('runs', len(runs), 'bytes', args.out.stat().st_size)


if __name__ == '__main__':
    main()
