"""Reject source/authority drift from frozen R20N0R, before any scientific work."""
from pathlib import Path
import hashlib
root=Path(__file__).resolve().parent
original=(root/'docs/R20N0R_ORIGINAL_SOURCE_SHA256.txt').read_bytes()
frozen=(root/'docs/R20N0R_FROZEN_SOURCE_SHA256.txt').read_bytes()
if original != frozen:raise AssertionError('R20N0R manifest authority drift')
lines=frozen.decode().splitlines()
if len(lines)!=239:raise AssertionError('incorrect R20N0R parent member count')
seen=set()
for item in lines:
 parts=item.split('  ',1)
 if len(parts)!=2:raise ValueError('malformed predecessor source line')
 sha,rel=parts
 p=Path(rel)
 if rel in seen or p.is_absolute() or '..' in p.parts or len(sha)!=64:
  raise ValueError('unsafe predecessor path/hash')
 seen.add(rel)
 candidate=root/p
 if candidate.is_symlink() or not candidate.is_file() or hashlib.sha256(candidate.read_bytes()).hexdigest()!=sha:
  raise AssertionError('inherited R20N0R source mismatch: '+rel)
print('R20N0R_FROZEN_SOURCE_PARITY=PASS_239_239_PLUS_ARCHIVED_PARENT_MANIFEST')
