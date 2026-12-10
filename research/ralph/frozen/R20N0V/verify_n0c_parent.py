"""Exact byte parity against the complete sealed R20N0B parent; no imports."""
from __future__ import annotations
import hashlib
from pathlib import Path
r=Path(__file__).resolve().parent
rows=(r/'docs/R20N0B_SOURCE_SHA256_FROZEN.txt').read_text().splitlines()
assert len(rows)==84,('parent manifest unexpected count',len(rows))
seen=set()
for row in rows:
    digest,relative=row.split('  ',1)
    assert relative not in seen and '..' not in Path(relative).parts and not Path(relative).is_absolute()
    seen.add(relative)
    path=r/relative
    assert path.is_file() and not path.is_symlink(),('frozen R20N0B source missing',relative)
    assert hashlib.sha256(path.read_bytes()).hexdigest()==digest,('frozen R20N0B source mutated',relative)
print('R20N0B_FROZEN_SOURCE_BYTE_PARITY=PASS 84/84')
