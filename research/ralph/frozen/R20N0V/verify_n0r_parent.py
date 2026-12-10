"""R20N0Q original sealed source verified byte-for-byte, no parent ZIP required."""
from pathlib import Path
import hashlib
root=Path(__file__).resolve().parent
frozen=(root/'docs/R20N0Q_FROZEN_SOURCE_SHA256.txt').read_bytes()
original=(root/'docs/R20N0Q_ORIGINAL_SOURCE_SHA256.txt').read_bytes()
if frozen!=original:
    raise AssertionError('R20N0Q archived source authority drift')
lines=frozen.decode().splitlines()
if len(lines)!=228:
    raise AssertionError('R20N0Q original source member count mismatch')
seen=set()
for line in lines:
    digest,rel=line.split('  ',1)
    p=Path(rel)
    if p.is_absolute() or '..' in p.parts or rel in seen or rel=='SOURCE_SHA256.txt':
        raise ValueError('unacceptable inherited authority path')
    seen.add(rel)
    target=root/p
    if target.is_symlink() or not target.is_file() or hashlib.sha256(target.read_bytes()).hexdigest()!=digest:
        raise AssertionError('R20N0Q source mismatch: '+rel)
print('R20N0Q_FROZEN_SOURCE_PARITY=PASS_228_228_PLUS_ARCHIVED_PARENT_MANIFEST')
