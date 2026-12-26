"""Aliasing and ordering of the explicit ERSA cells R15 uses unchanged from R14 (R15F).

Byte ``b`` is stored in column ``constants + b % addresses``. This reports which of the generators' key bytes share
a column, how often arbitrary keys would, what an aliasing write does to an earlier binding through the conserved
recurrence, and the order of a read and a write at one position.

python -B tools/r15_memory_addressing.py --out evidence/R15/memory_addressing.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from itertools import combinations
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from elpis_tower.components.ersa.kernel import serial_scan               # noqa: E402
from elpis_unified.relational import fixtures                           # noqa: E402
from elpis_unified.relational.memory import HEADS, VALUE, MemoryConfig, exact_key   # noqa: E402


def aliases(config: MemoryConfig, first: tuple, second: tuple | None = None) -> int:
    pairs = combinations(first, 2) if second is None else ((a, b) for a in first for b in second)
    return sum(a % config.addresses == b % config.addresses for a, b in pairs)


def random_alias_probability(config: MemoryConfig, load: int) -> float:
    """P(at least two of ``load`` distinct uniform bytes share a column)."""
    per_column = 256 // config.addresses
    if load > config.addresses:
        return 1.0
    return 1.0 - math.comb(config.addresses, load) * per_column ** load / math.comb(256, load)


def run(config: MemoryConfig, steps: list) -> torch.Tensor:
    """``steps``: (read byte or None, write byte or None, value row). Returns the read at every position."""
    T = len(steps)
    value = torch.zeros(1, T, HEADS, VALUE)
    query, key = (torch.zeros(1, T, HEADS, config.width()) for _ in range(2))
    write = torch.zeros(1, T, HEADS)
    for t, (read_byte, write_byte, row) in enumerate(steps):
        for byte, out in ((read_byte, query), (write_byte, key)):
            if byte is not None:
                out[0, t] = exact_key(config, torch.tensor(byte), torch.tensor(-1))
        if write_byte is not None:
            write[0, t] = 1.0
            value[0, t] = row.reshape(HEADS, VALUE)
    state = torch.zeros(1, HEADS, VALUE, config.width())
    reads, _ = serial_scan(state, query, key, value, torch.ones(1, T, HEADS), write, write)
    return reads.reshape(T, -1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    config = MemoryConfig()
    gen = torch.Generator().manual_seed(1)
    va, vb = (torch.randn(HEADS * VALUE, generator=gen) for _ in range(2))
    a, alias, other = 65, 65 + config.addresses, 66
    kept = run(config, [(None, a, va), (None, other, vb), (a, None, va)])[-1]
    destroyed = run(config, [(None, a, va), (None, alias, vb), (a, None, va)])[-1]
    same_step = run(config, [(None, a, va), (a, a, vb)])[-1]
    report = {
        'addressing': 'exact byte cells: column = constants + byte % addresses',
        'constants': config.constants, 'addresses': config.addresses, 'explicit_width': config.width(),
        'training_keys': {'bytes': [min(fixtures.KEYS), max(fixtures.KEYS)], 'count': len(fixtures.KEYS),
                          'aliasing_pairs': aliases(config, fixtures.KEYS)},
        'unseen_keys': {'bytes': [min(fixtures.UNSEEN_KEYS), max(fixtures.UNSEEN_KEYS)],
                        'aliasing_pairs_among_themselves': aliases(config, fixtures.UNSEEN_KEYS),
                        'aliasing_pairs_with_training_keys': aliases(config, fixtures.UNSEEN_KEYS, fixtures.KEYS)},
        'random_keys_probability_of_any_alias': {str(n): round(random_alias_probability(config, n), 4)
                                                 for n in (2, 4, 8, 16, 17)},
        'write_to_other_column_keeps_binding': bool(torch.allclose(kept, va)),
        'write_to_aliasing_column_replaces_binding': bool(torch.allclose(destroyed, vb)),
        'read_at_a_write_position_returns': 'new value' if torch.allclose(same_step, vb) else
        'old value' if torch.allclose(same_step, va) else 'neither',
    }
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + '\n')
    print(json.dumps(report, sort_keys=True))


if __name__ == '__main__':
    main()
