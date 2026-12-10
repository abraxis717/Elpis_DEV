"""Enforce byte-for-byte R20N0D authority without executing any parent code."""
from pathlib import Path
import hashlib
root=Path(__file__).resolve().parent
parent=(root/'docs/R20N0D_FROZEN_SOURCE_SHA256.txt').read_text().splitlines()
assert len(parent)==103,('unexpected protected source count',len(parent))
seen=set()
for line in parent:
    digest,rel=line.split('  ',1)
    path=Path(rel)
    assert rel not in seen and not path.is_absolute() and '..' not in path.parts
    seen.add(rel)
    file=root/rel
    assert file.is_file() and not file.is_symlink(),('frozen parent missing',rel)
    assert hashlib.sha256(file.read_bytes()).hexdigest()==digest,('frozen R20N0D source drift',rel)
print('R20N0D_PROTECTED_MEMBER_PARITY=PASS 103/103')
