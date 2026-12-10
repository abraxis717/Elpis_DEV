"""Ensure R20M0B frozen source and tests did not change in this extension."""
from __future__ import annotations
import hashlib
from pathlib import Path

ROOT=Path(__file__).resolve().parent
PINS={
 'README.md':None,  # R20M0C documents its own changed purpose
 'run.sh':None,  # R20M0C executes new bridge
 'SOURCE_SHA256.txt':None,
 'docs/PROTOCOL_DRAFT_R20M0B.json':None,
}
# R20M0B was independently sealed before R20M0C. We retain all inherited
# code, tests, verification scripts, and former protocol files byte-identical.
# Literal SHA values generated from the authenticated R20M0B directory below.
MEMBER_HASHES={
 'docs/PROTOCOL_DRAFT_R0.json':'18732120a533e58972c2345fc27677a1f929806043cf40d269239b4c04679151',
 'docs/PROTOCOL_DRAFT_R20M0A.json':'8f3ddd3ae6a8f5d4e8219b0ad6b72a690f2b5540bb2cc221d68c93c791f98957',
 'docs/PROTOCOL_DRAFT_R20M0B.json':'dd27fa0d4d75e79360ad2df68a40d8900c715271448889266ad5ed88378c328e',
 'src/__init__.py':'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855',
 'src/calibration.py':'dcb632d3e377175fecf5867f36b867a917ddff58a499197f901a31c863b3fc97',
 'src/conditional_demo.py':'fd4252f03bfd46758826883719e7f72f6d38853046bb8caa74e50f1016aae6d7',
 'src/conditional_outcomes.py':'458ed11597051b9772b0b787c041b11276654cc27bf6c7ba93b3067b23d3fb94',
 'src/native_seam_inventory.py':'308a65ddd031817b770057ebd8f320cff10233731884172c691453c40eade84f',
 'src/rollout_audit.py':'c0fe994a8c47702b8ef4a5280d05faeadd6f5be2fd99b7c48e2c6bff993b63a7',
 'src/source_probe.py':'9af543325f3de440540c379649dccc8318493edf0622491b104df23f94868240',
 'src/standalone_preflight.py':'28f5e693945c92fe0739bc30474c1397d37c3a40fb5781ae2c57db4406c131da',
 'src/trace_bridge.py':'6a90cc40ec28f0fd3610c42a5f98cafe33a121cdbedd5952a6937ad066afe6cf',
 'src/voi_reference.py':'5dad66d2da101eefdc9f7dc67c474ef9ca15f3e2821da0cf62457f78da67e1e9',
 'tests/test_conditional_outcomes.py':'72ec23f38b26a40023e0cf7e8f2a136accbc0ba72960aa78340f92fffea157b6',
 'tests/test_native_seam_inventory.py':'a06e9b99d1d910b073d5df9fbfcb46cb985469cdb8c9c70405c093d12341d7e3',
 'tests/test_reference.py':'7393c859f95cdc52a8a0b2e092b18cde3e63b339c5471296647456a7bf7e24fa',
 'tests/test_rollout.py':'2fa693c199b24b9d19c4f03157a39083f5daa061bc02e4384390e654eabeec75',
 'tests/test_source_probe.py':'27995e7efd9f96f1e1a6dee9d5119cb43092bc6639bc89ea136e82dca2ce2371',
 'tests/test_trace_bridge.py':'97385da1b33c2789954b21eaac4b7b212633fe392da9bbeda5a367910af782f6',
 'verify_manifest.py':'cfecfe5dc0e0ac32d9edf8956f584b838e8ee6031d9416b0fb0b83e708c464e5',
 'verify_parent_parity.py':'54ab6264a9f83100c0eb8b970f99d44920afa8edc45034b3367e41e9226b5e76',
 'verify_r20m0a_parity.py':'9011abeb1c4f9d564fefb2f00d99fe795b92cb9b58f9f63d6dbe589096e33d1a',
}

def main():
    for relative,digest in MEMBER_HASHES.items():
        observed=hashlib.sha256((ROOT/relative).read_bytes()).hexdigest()
        if observed!=digest:
            raise SystemExit('R20M0B_FROZEN_MEMBER_DRIFT '+relative)
    print('FROZEN_R20M0B_SOURCE_PARITY=PASS COUNT='+str(len(MEMBER_HASHES)))

if __name__=='__main__':main()
