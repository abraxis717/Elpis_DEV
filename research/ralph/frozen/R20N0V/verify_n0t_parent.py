"""Fail closed if any member of the R20N0S source authority changed."""
from pathlib import Path
import hashlib
root=Path(__file__).resolve().parent
original=(root/'docs/R20N0S_ORIGINAL_SOURCE_SHA256.txt').read_bytes()
frozen=(root/'docs/R20N0S_FROZEN_SOURCE_SHA256.txt').read_bytes()
if original!=frozen:raise AssertionError('R20N0S manifest authority drift')
lines=frozen.decode().splitlines()
if len(lines)!=249:raise AssertionError('incorrect R20N0S parent source count')
seen=set()
for line in lines:
 parts=line.split('  ',1)
 if len(parts)!=2:raise ValueError('invalid parent manifest line')
 sha,name=parts;p=Path(name)
 if name in seen or p.is_absolute() or '..' in p.parts or len(sha)!=64 or any(c not in '0123456789abcdef' for c in sha):
  raise ValueError('unsafe predecessor member')
 seen.add(name)
 candidate=root/p
 if not candidate.is_file() or candidate.is_symlink() or hashlib.sha256(candidate.read_bytes()).hexdigest()!=sha:
  raise AssertionError('frozen R20N0S member changed: '+name)
print('R20N0S_FROZEN_SOURCE_PARITY=PASS_249_249_PLUS_ARCHIVED_PARENT_MANIFEST')
