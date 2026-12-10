"""R20N0U: fail closed on each exact R20N0T source-authority byte."""
from pathlib import Path
import hashlib
root=Path(__file__).resolve().parent
original=(root/'docs/R20N0T_ORIGINAL_SOURCE_SHA256.txt').read_bytes()
frozen=(root/'docs/R20N0T_FROZEN_SOURCE_SHA256.txt').read_bytes()
if original!=frozen:raise AssertionError('R20N0T original frozen authority mismatch')
lines=frozen.decode().splitlines()
if len(lines)!=258:raise AssertionError('R20N0T parent source count mismatch')
seen=set()
for line in lines:
 parts=line.split('  ',1)
 if len(parts)!=2:raise ValueError('bad parent hash entry')
 sha,name=parts;p=Path(name)
 if name in seen or p.is_absolute() or '..' in p.parts or len(sha)!=64 or any(x not in '0123456789abcdef' for x in sha):
  raise ValueError('unsafe parent entry')
 seen.add(name)
 f=root/p
 if not f.is_file() or f.is_symlink() or hashlib.sha256(f.read_bytes()).hexdigest()!=sha:
  raise AssertionError('R20N0T frozen source drift '+name)
print('R20N0T_FROZEN_SOURCE_PARITY=PASS_258_258_PLUS_ARCHIVED_PARENT_MANIFEST')
