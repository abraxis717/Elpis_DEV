"""Read-only SHA-pinned R20N0L membership audit and archived manifest."""
from pathlib import Path
import hashlib
root=Path(__file__).resolve().parent
original=(root/'docs/R20N0L_ORIGINAL_SOURCE_SHA256.txt').read_bytes()
frozen=(root/'docs/R20N0L_FROZEN_SOURCE_SHA256.txt').read_bytes()
if original!=frozen:raise AssertionError('R20N0L original manifest drift')
rows=frozen.decode().splitlines()
if len(rows)!=178:raise AssertionError('R20N0L unexpected member count: %d'%len(rows))
seen=set()
for row in rows:
    sha,rel=row.split('  ',1)
    p=Path(rel)
    if rel in seen or p.is_absolute() or '..' in p.parts:raise ValueError('unsafe parent member')
    seen.add(rel)
    file=root/rel
    if file.is_symlink() or not file.is_file() or hashlib.sha256(file.read_bytes()).hexdigest()!=sha:
        raise AssertionError('R20N0L frozen byte drift: '+rel)
print('R20N0L_FROZEN_SOURCE_PARITY=PASS_178_178_PLUS_ARCHIVED_PARENT_MANIFEST')
