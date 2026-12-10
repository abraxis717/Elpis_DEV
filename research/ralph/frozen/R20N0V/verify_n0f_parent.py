"""Frozen N0E authority parity, read-only no production imports."""
from pathlib import Path
import hashlib
ROOT=Path(__file__).resolve().parent
lines=(ROOT/'docs/R20N0E_FROZEN_SOURCE_SHA256.txt').read_text().splitlines()
if len(lines)!=113:raise AssertionError(('unexpected N0E protected member count',len(lines)))
seen=set()
for line in lines:
    d,p=line.split('  ',1)
    path=Path(p)
    if p in seen or path.is_absolute() or '..' in path.parts or len(d)!=64:
        raise ValueError('invalid N0E authority entry')
    seen.add(p)
    f=ROOT/p
    if not f.is_file() or f.is_symlink() or hashlib.sha256(f.read_bytes()).hexdigest()!=d:
        raise AssertionError('N0E byte parity failure: '+p)
print('R20N0E_PROTECTED_MEMBER_PARITY=PASS 113/113')
