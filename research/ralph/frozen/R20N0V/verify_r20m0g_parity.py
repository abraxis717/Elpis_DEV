"""Byte-for-byte protection of inherited R20M0G scientific source/tests."""
from __future__ import annotations
import json,hashlib
from pathlib import Path

def main():
    root=Path(__file__).resolve().parent
    spec=json.loads((root/'docs/R20M0G_FROZEN_SOURCE_PINS_R0.json').read_text())
    assert spec['parent_archive_sha256']=='8ac63e077102829c775fcb4d92132e7f6079df0f1ccd11fab16b4bf346887f2d'
    assert spec['protected_member_count']==55
    for rel,digest in spec['protected'].items():
        p=root/rel
        if not p.is_file() or p.is_symlink() or hashlib.sha256(p.read_bytes()).hexdigest()!=digest:
            raise AssertionError('frozen G source member drift: '+rel)
    assert len(spec['protected'])==55
    print('FROZEN_R20M0G_SOURCE_PARITY=PASS MEMBERS=55')

if __name__=='__main__':main()
