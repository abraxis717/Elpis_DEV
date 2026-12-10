"""Preserve all frozen R20M0A chronological-trace source/test declarations."""
from pathlib import Path
import hashlib
ROOT=Path(__file__).resolve().parent
PINS={
 'src/trace_bridge.py':'6a90cc40ec28f0fd3610c42a5f98cafe33a121cdbedd5952a6937ad066afe6cf',
 'tests/test_trace_bridge.py':'97385da1b33c2789954b21eaac4b7b212633fe392da9bbeda5a367910af782f6',
 'verify_parent_parity.py':'54ab6264a9f83100c0eb8b970f99d44920afa8edc45034b3367e41e9226b5e76',
 'docs/PROTOCOL_DRAFT_R20M0A.json':'8f3ddd3ae6a8f5d4e8219b0ad6b72a690f2b5540bb2cc221d68c93c791f98957',
}
for name,digest in PINS.items():
    if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=digest:
        raise SystemExit('FROZEN_R20M0A_MEMBER_MISMATCH '+name)
print('FROZEN_R20M0A_SOURCE_PARITY=PASS COUNT='+str(len(PINS)))
