"""Protect every R20N0I archive member including its own manifest."""
from pathlib import Path
import hashlib
root=Path(__file__).resolve().parent
lines=(root/'docs/R20N0I_FROZEN_SOURCE_SHA256.txt').read_text().splitlines()
if len(lines)!=150:raise AssertionError('unexpected R20N0I member count')
seen=set()
for ln in lines:
    digest,rel=ln.split('  ',1)
    p=Path(rel)
    if rel in seen or p.is_absolute() or '..' in p.parts:raise ValueError('unsafe R20N0I member')
    seen.add(rel)
    f=(root/"docs/R20N0I_ORIGINAL_SOURCE_SHA256.txt" if rel=="SOURCE_SHA256.txt" else root/rel)
    if not f.is_file() or f.is_symlink() or hashlib.sha256(f.read_bytes()).hexdigest()!=digest:
        raise AssertionError('R20N0I frozen parent drift: '+rel)
print('R20N0I_FROZEN_SOURCE_PARITY=PASS_149_149_PLUS_ARCHIVED_PARENT_MANIFEST')
