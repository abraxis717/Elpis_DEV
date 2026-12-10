"""R20N0V: exact immutable authority of all 269 R20N0U source members."""
from pathlib import Path
import hashlib
ROOT=Path(__file__).resolve().parent
PINS='docs/R20N0U_FROZEN_SOURCE_SHA256.txt'
ORIGINAL='docs/R20N0U_ORIGINAL_SOURCE_SHA256.txt'
parent=ROOT/PINS
original=ROOT/ORIGINAL
if not parent.is_file() or not original.is_file():raise AssertionError('missing frozen ancestor manifests')
a=parent.read_bytes();b=original.read_bytes()
if a!=b:raise AssertionError('parent manifest copies disagree')
# Original parent SOURCE_SHA256 was captured before any new phase source edits.
ORIGINAL_MANIFEST_DIGEST='ec6e929eaa9416b1cf524195aba5378ea10ceb7a93058dc083bf8bd523d8a1fe'
if hashlib.sha256(a).hexdigest()!=ORIGINAL_MANIFEST_DIGEST:
 raise AssertionError('R20N0U parent authority manifest mutated')
lines=a.decode('utf-8').splitlines()
if len(lines)!=269:raise AssertionError('wrong parent manifest length')
seen=set()
for line in lines:
 parts=line.split('  ',1)
 if len(parts)!=2:raise ValueError('bad source SHA entry')
 digest,rel=parts
 pp=Path(rel)
 if rel in seen or pp.is_absolute() or '..' in pp.parts or len(digest)!=64 or any(c not in '0123456789abcdef' for c in digest):
  raise ValueError('unsafe frozen source entry')
 seen.add(rel)
 target=ROOT/pp
 if not target.is_file() or target.is_symlink():raise AssertionError('missing/unsafe frozen source '+rel)
 if hashlib.sha256(target.read_bytes()).hexdigest()!=digest:
  raise AssertionError('frozen parent source drift '+rel)
# Protect the parent manifest itself, which is excluded from its own entries.
assert (ROOT/'docs/R20N0U_PARENT_SOURCE_SHA256_DIGEST.txt').read_text().strip()==ORIGINAL_MANIFEST_DIGEST
print('R20N0U_FROZEN_SOURCE_PARITY=PASS_269_269_PLUS_ARCHIVED_PARENT_MANIFEST')
