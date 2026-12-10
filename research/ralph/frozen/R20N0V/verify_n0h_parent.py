"""Fail closed for any byte drift in the complete inherited R20N0G archive."""
from pathlib import Path
import hashlib
ROOT=Path(__file__).resolve().parent
lines=(ROOT/'docs/R20N0G_FROZEN_SOURCE_SHA256.txt').read_text().splitlines()
if len(lines)!=131:raise AssertionError('R20N0G has unexpected member count')
seen=set()
for line in lines:
    digest,rel=line.split('  ',1)
    p=Path(rel)
    if rel in seen or p.is_absolute() or '..' in p.parts:
        raise ValueError('invalid protected source path')
    seen.add(rel)
    target=ROOT/rel
    if not target.is_file() or target.is_symlink() or hashlib.sha256(target.read_bytes()).hexdigest()!=digest:
        raise AssertionError('frozen R20N0G member drift: '+rel)
print('R20N0G_PROTECTED_SOURCE_PARITY=PASS_131_131')
