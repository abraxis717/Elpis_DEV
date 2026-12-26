#!/usr/bin/env python3
"""R11I: divergent swarms over long contexts (a light version of tools/divergent_scaling.py).

Gates: the private cost of a 64-byte append does not grow with the admitted
prefix, every sampled drone retrieves exactly its own appended pages (and not
another's) before and after larger appends, forks see the parent's pages,
eviction does not affect forks, retirement reclaims everything.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))
from harness import Suite, run_main  # noqa: E402


def main() -> int:
    import divergent_scaling as D
    suite = Suite('q11_scaling', 'R11', seed=D.SEED)
    rows = {}
    for cfg in ({'pages': 128, 'n': 16}, {'pages': 4096, 'n': 16}, {'pages': 32768, 'n': 64},
                {'pages': 128, 'n': 16, 'distinct': True}):
        row = D.run(cfg)
        label = f"{cfg['pages']}p/{cfg['n']}{'/distinct' if cfg.get('distinct') else ''}"
        rows[label] = row
        suite.check('error' not in row, f'{label}: the cell completes', error=row.get('error'))
        if 'error' in row:
            continue
        suite.check(all(v is not False for v in row['integrity'].values()), f'{label}: integrity',
                    integrity=row['integrity'])
        pool = row['after_retirement']['pool']
        suite.check(all(pool[k] == 0 for k in ('blocks', 'directories', 'evidence_segments', 'posting_groups'))
                    and row['after_retirement']['materializations'] == 0,
                    f'{label}: everything reclaimed, no contiguous bank built', pool=pool)
        suite.metric(f'{label}/increment_64B', row['appended_64']['incremental_private_per_drone'])
    small = rows.get('128p/16', {}).get('appended_64', {}).get('incremental_private_per_drone')
    large = rows.get('32768p/64', {}).get('appended_64', {}).get('incremental_private_per_drone')
    suite.check(small is not None and large is not None and large <= small + 4096,
                'the 64-byte append costs the same private bytes at 128 and 32768 pages', small=small, large=large)
    return suite.finish()


if __name__ == '__main__':
    sys.exit(run_main(main))
