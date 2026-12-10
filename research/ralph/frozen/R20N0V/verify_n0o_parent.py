"""R20N0N exact source authority, no predecessor ZIP needed."""
from pathlib import Path
import hashlib
root=Path(__file__).resolve().parent
frozen=(root/'docs/R20N0N_FROZEN_SOURCE_SHA256.txt').read_bytes()
original=(root/'docs/R20N0N_ORIGINAL_SOURCE_SHA256.txt').read_bytes()
if frozen!=original:raise AssertionError('R20N0N original/frozen manifests differ')
rows=frozen.decode('utf-8').splitlines()
if len(rows)!=198:raise AssertionError('unexpected parent member count %d'%len(rows))
seen=set()
for row in rows:
    digest,rel=row.split('  ',1)
    p=Path(rel)
    if rel in seen or p.is_absolute() or '..' in p.parts:raise ValueError('invalid parent path')
    seen.add(rel)
    f=root/rel
    if f.is_symlink() or not f.is_file() or hashlib.sha256(f.read_bytes()).hexdigest()!=digest:
        raise AssertionError('R20N0N member changed '+rel)
print('R20N0N_FROZEN_SOURCE_PARITY=PASS_198_198_PLUS_ARCHIVED_PARENT_MANIFEST')
