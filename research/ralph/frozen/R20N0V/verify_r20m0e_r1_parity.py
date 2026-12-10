"""Independently pinned R20M0E R1 source and test byte parity."""
from __future__ import annotations
import hashlib,json
from pathlib import Path
root=Path(__file__).resolve().parent
pins=json.loads((root/'docs/R20M0E_R1_FROZEN_SOURCE_PINS.json').read_text())['frozen_py_members']
for name,expected in pins.items():
    p=root/name
    if not p.is_file() or p.is_symlink() or hashlib.sha256(p.read_bytes()).hexdigest()!=expected:
        raise RuntimeError('R20M0E_R1_FROZEN_SOURCE_DRIFT: '+name)
print(f'FROZEN_R20M0E_R1_SOURCE_PARITY=PASS MEMBERS={len(pins)}')
