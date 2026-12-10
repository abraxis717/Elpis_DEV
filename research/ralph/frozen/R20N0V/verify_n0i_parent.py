"""Fail closed if any frozen R20N0H archive member is changed."""
from pathlib import Path
import hashlib
root=Path(__file__).resolve().parent
lines=(root/'docs/R20N0H_FROZEN_SOURCE_SHA256.txt').read_text().splitlines()
if len(lines)!=140:raise AssertionError('unexpected parent member count')
seen=set()
for ln in lines:
    digest,rel=ln.split('  ',1);p=Path(rel)
    if rel in seen or p.is_absolute() or '..' in p.parts:raise ValueError('unsafe source member')
    seen.add(rel)
    path=root/rel
    if not path.is_file() or path.is_symlink() or hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
        raise AssertionError('frozen R20N0H member drift: '+rel)
print('R20N0H_PROTECTED_SOURCE_PARITY=PASS_140_140')
