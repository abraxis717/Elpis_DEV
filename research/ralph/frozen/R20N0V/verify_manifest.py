"""Verify every sealed package member; zero executable imports from the source tree."""
from __future__ import annotations
import hashlib
from pathlib import Path
import sys

def main():
    root = Path(__file__).resolve().parent
    lines=(root/'SOURCE_SHA256.txt').read_text().splitlines()
    checked=set()
    for line in lines:
        parts=line.split('  ',1)
        if len(parts)!=2: raise ValueError('invalid manifest format')
        digest,name=parts
        if not (len(digest)==64 and all(x in '0123456789abcdef' for x in digest)):
            raise ValueError('bad SHA-256 value')
        if name in checked or name.startswith('/') or '..' in Path(name).parts:
            raise ValueError('invalid or duplicate member')
        p=root/name
        if not p.is_file() or p.is_symlink():raise ValueError('missing/unsafe manifest member: '+name)
        actual=hashlib.sha256(p.read_bytes()).hexdigest()
        if actual!=digest:raise ValueError('member digest mismatch: '+name)
        checked.add(name)
    actual=set(str(x.relative_to(root)) for x in root.rglob('*') if x.is_file() and x.name not in ('SOURCE_SHA256.txt',) and '__pycache__' not in x.parts)
    if actual!=checked: raise ValueError('untracked or missing files: '+repr(sorted(actual^checked)))
    print(f'SOURCE_PINS=PASS MEMBERS={len(checked)}')
if __name__=='__main__':main()
