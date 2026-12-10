"""Verify all 208 R20N0O sealed members without needing the R20N0O ZIP."""
from pathlib import Path
import hashlib
root=Path(__file__).resolve().parent
frozen=(root/'docs/R20N0O_FROZEN_SOURCE_SHA256.txt').read_bytes()
original=(root/'docs/R20N0O_ORIGINAL_SOURCE_SHA256.txt').read_bytes()
if frozen!=original:raise AssertionError('R20N0O frozen and original manifest differ')
rows=frozen.decode().splitlines()
if len(rows)!=208:raise AssertionError('unexpected R20N0O file count '+str(len(rows)))
seen=set()
for row in rows:
    digest,rel=row.split('  ',1)
    p=Path(rel)
    if rel in seen or p.is_absolute() or '..' in p.parts:raise ValueError('unsafe or duplicate parent path')
    seen.add(rel)
    f=root/p
    if f.is_symlink() or not f.is_file() or hashlib.sha256(f.read_bytes()).hexdigest()!=digest:
        raise AssertionError('R20N0O frozen member drift: '+rel)
print('R20N0O_FROZEN_SOURCE_PARITY=PASS_208_208_PLUS_ARCHIVED_PARENT_MANIFEST')
