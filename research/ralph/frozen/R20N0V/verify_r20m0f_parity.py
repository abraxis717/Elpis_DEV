"""No re-writing of protected R20M0F mechanics or source/test authority."""
from __future__ import annotations
import hashlib,json
from pathlib import Path

def main():
    root=Path(__file__).resolve().parent
    spec=json.loads((root/'docs'/'R20M0F_SOURCE_PINS_R0.json').read_text())
    assert spec['parent_archive_sha256']=='ef6c9b7f619596e30538ba0fca089df822fa2f878e1d5e690d781cec2db6c21a'
    assert spec['protected_member_count']==49 and spec['parent_archive_member_count']==51
    for rel,sha in spec['inherited_member_sha256'].items():
        f=root/rel
        if not f.is_file() or f.is_symlink() or hashlib.sha256(f.read_bytes()).hexdigest()!=sha:
            raise AssertionError('F frozen source member changed: '+rel)
    print('FROZEN_R20M0F_SOURCE_PARITY=PASS MEMBERS=49')

if __name__=='__main__':main()
