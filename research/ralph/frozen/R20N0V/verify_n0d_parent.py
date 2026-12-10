"""Exact byte parity against every N0C sealed parent member, without imports."""
from pathlib import Path
import hashlib
root=Path(__file__).resolve().parent
lines=(root/'docs/R20N0C_SOURCE_SHA256_FROZEN.txt').read_text().splitlines()
assert len(lines)==93,('unexpected R20N0C source member count',len(lines))
seen=set()
for line in lines:
    digest,rel=line.split('  ',1)
    p=Path(rel)
    assert rel not in seen and not p.is_absolute() and '..' not in p.parts
    seen.add(rel)
    f=root/rel
    assert f.is_file() and not f.is_symlink(),('missing pinned frozen file',rel)
    assert hashlib.sha256(f.read_bytes()).hexdigest()==digest,('parent source drift',rel)
original=(root/'docs/R20N0C_ORIGINAL_SOURCE_SHA256.txt').read_bytes()
assert sorted(original.decode().splitlines())==sorted(lines), 'original parent manifest mismatch'
print('R20N0C_FROZEN_BYTE_PARITY=PASS 93/93 ORIGINAL_MANIFEST_PARITY=PASS')
