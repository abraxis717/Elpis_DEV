"""R20N0M original byte membership audit, without predecessors in Downloads."""
from pathlib import Path
import hashlib
root=Path(__file__).resolve().parent
frozen=(root/'docs/R20N0M_FROZEN_SOURCE_SHA256.txt').read_bytes()
original=(root/'docs/R20N0M_ORIGINAL_SOURCE_SHA256.txt').read_bytes()
if frozen!=original:raise AssertionError('R20N0M authority manifest differs')
rows=frozen.decode('utf-8').splitlines()
if len(rows)!=188:raise AssertionError('unexpected frozen member count: %d'%len(rows))
seen=set()
for row in rows:
    sha,rel=row.split('  ',1)
    p=Path(rel)
    if rel in seen or p.is_absolute() or '..' in p.parts:raise ValueError('unsafe original member')
    seen.add(rel)
    file=root/rel
    if file.is_symlink() or not file.is_file() or hashlib.sha256(file.read_bytes()).hexdigest()!=sha:
        raise AssertionError('R20N0M source changed: '+rel)
print('R20N0M_FROZEN_SOURCE_PARITY=PASS_188_188_PLUS_ARCHIVED_PARENT_MANIFEST')
