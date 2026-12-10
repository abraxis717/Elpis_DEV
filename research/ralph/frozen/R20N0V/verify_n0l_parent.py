"""Read-only, SHA-pinned R20N0K membership audit (including archived manifest)."""
from __future__ import annotations
from pathlib import Path
import hashlib
root=Path(__file__).resolve().parent
original=(root/'docs/R20N0K_ORIGINAL_SOURCE_SHA256.txt').read_bytes()
frozen=(root/'docs/R20N0K_FROZEN_SOURCE_SHA256.txt').read_bytes()
if original!=frozen:raise AssertionError('original R20N0K manifest changed')
rows=frozen.decode().splitlines()
if len(rows)!=168:raise AssertionError('unexpected R20N0K source member count')
seen=set()
for row in rows:
    sha,rel=row.split('  ',1)
    path=Path(rel)
    if rel in seen or path.is_absolute() or '..' in path.parts:raise ValueError('bad member')
    seen.add(rel)
    p=root/rel
    if not p.is_file() or p.is_symlink() or hashlib.sha256(p.read_bytes()).hexdigest()!=sha:
        raise AssertionError('R20N0K frozen byte drift: '+rel)
print('R20N0K_FROZEN_SOURCE_PARITY=PASS_168_168_PLUS_ARCHIVED_PARENT_MANIFEST')
