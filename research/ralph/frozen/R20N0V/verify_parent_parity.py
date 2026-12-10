"""Confirm that the previous reference mechanics remain byte-identical."""
from pathlib import Path
import hashlib
ROOT=Path(__file__).resolve().parent
PINS={
'src/__init__.py':'e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855',
'src/calibration.py':'dcb632d3e377175fecf5867f36b867a917ddff58a499197f901a31c863b3fc97',
'src/rollout_audit.py':'c0fe994a8c47702b8ef4a5280d05faeadd6f5be2fd99b7c48e2c6bff993b63a7',
'src/source_probe.py':'9af543325f3de440540c379649dccc8318493edf0622491b104df23f94868240',
'src/standalone_preflight.py':'28f5e693945c92fe0739bc30474c1397d37c3a40fb5781ae2c57db4406c131da',
'src/voi_reference.py':'5dad66d2da101eefdc9f7dc67c474ef9ca15f3e2821da0cf62457f78da67e1e9',
'tests/test_reference.py':'7393c859f95cdc52a8a0b2e092b18cde3e63b339c5471296647456a7bf7e24fa',
'tests/test_rollout.py':'2fa693c199b24b9d19c4f03157a39083f5daa061bc02e4384390e654eabeec75',
'tests/test_source_probe.py':'27995e7efd9f96f1e1a6dee9d5119cb43092bc6639bc89ea136e82dca2ce2371',
'verify_manifest.py':'cfecfe5dc0e0ac32d9edf8956f584b838e8ee6031d9416b0fb0b83e708c464e5',
}
for name,sha in PINS.items():
    if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=sha:
        raise SystemExit('FROZEN_PARENT_MEMBER_MISMATCH '+name)
print(f'FROZEN_PARENT_SOURCE_PARITY=PASS COUNT={len(PINS)}')
