"""Fail closed on any byte drift from protected R20N0F ZIP members."""
from pathlib import Path
import hashlib
ROOT=Path(__file__).resolve().parent
rows=(ROOT/'docs/R20N0F_FROZEN_SOURCE_SHA256.txt').read_text().splitlines()
if len(rows)!=122:raise AssertionError('wrong protected parent file count')
seen=set()
for line in rows:
    d,name=line.split('  ',1)
    p=Path(name)
    if name in seen or p.is_absolute() or '..' in p.parts:
        raise ValueError('invalid parent manifest path')
    seen.add(name)
    f=ROOT/name
    if not f.is_file() or f.is_symlink() or hashlib.sha256(f.read_bytes()).hexdigest()!=d:
        raise AssertionError('R20N0F protected parent mismatch: '+name)
print('R20N0F_PROTECTED_SOURCE_PARITY=PASS 122/122')
