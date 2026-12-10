"""Verify source-tree parity with all inherited R20M0H members, excluding only the extended seal.
The exact old seal is separately retained unchanged under docs/.
"""
import hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
spec=json.loads((ROOT/'docs/R20M0H_FROZEN_PINS.json').read_text())
assert spec['parent_sha256']=='d64614ccadf868dd0dab31b84ff8ef03297fb85e2813984b9112a34f9b2a49da'
assert len(spec['members'])==66
for member,expect in spec['members'].items():
    f=(ROOT/'docs/R20M0H_SOURCE_SHA256_FROZEN.txt') if member=='SOURCE_SHA256.txt' else (ROOT/member)
    if not f.is_file() or f.is_symlink() or hashlib.sha256(f.read_bytes()).hexdigest()!=expect:
        raise SystemExit('R20M0H_FROZEN_MEMBER_MISMATCH '+member)
print('FROZEN_R20M0H_BYTE_PARITY=PASS MEMBERS=66/66 (prior seal archived; new seal extended)')
