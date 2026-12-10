"""Immutable R20N0J member admission, including archived J source manifest."""
from __future__ import annotations
from pathlib import Path
import hashlib
root=Path(__file__).resolve().parent
lines=(root/'docs/R20N0J_FROZEN_SOURCE_SHA256.txt').read_text().splitlines()
if len(lines)!=158:raise AssertionError('R20N0J manifest length mismatch')
seen=set()
for ln in lines:
    digest,rel=ln.split('  ',1)
    p=Path(rel)
    if rel in seen or p.is_absolute() or '..' in p.parts:raise ValueError('unsafe J member')
    seen.add(rel)
    candidate=root/rel
    if not candidate.is_file() or candidate.is_symlink() or hashlib.sha256(candidate.read_bytes()).hexdigest()!=digest:
        raise AssertionError('frozen R20N0J parent drift: '+rel)
orig=(root/'docs/R20N0J_ORIGINAL_SOURCE_SHA256.txt').read_bytes()
manifest=(root/'docs/R20N0J_FROZEN_SOURCE_SHA256.txt').read_bytes()
if orig!=manifest:raise AssertionError('original J manifest drift')
print('R20N0J_FROZEN_SOURCE_PARITY=PASS_158_158_PLUS_ARCHIVED_PARENT_MANIFEST')
