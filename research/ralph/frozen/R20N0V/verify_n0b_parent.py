"""Byte-for-byte verify complete frozen R20N0A parent via its sealed manifest."""
import hashlib,pathlib
root=pathlib.Path(__file__).resolve().parent
lines=(root/'docs/R20N0A_SOURCE_SHA256_FROZEN.txt').read_text().splitlines()
assert len(lines)==75,('unexpected R20N0A parent member count',len(lines))
for line in lines:
    sha,name=line.split('  ',1)
    p=root/name
    assert p.is_file() and not p.is_symlink(),('parent member missing',name)
    assert hashlib.sha256(p.read_bytes()).hexdigest()==sha,('parent mutation',name)
print('R20N0A_FROZEN_PARENT_BYTE_PARITY=PASS 75/75')
