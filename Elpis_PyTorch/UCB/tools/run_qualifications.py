"""Working standalone launcher: run the full qualification suite.

Runs every qualification against the pinned runtime PY (torch 2.8.0+cu128). The
Chronos qualification runs under CPY (torch 2.9.1+cpu) because the native module
requires einops, which is absent from PY — the runtime difference is recorded
explicitly in reports/CHRONOS_QUAL_RECEIPT.json.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS))
import roots  # noqa: E402  relocation-safe authority resolution

# Runtimes are environment dependencies (multi-GB venvs, deliberately not
# duplicated). ELPIS_PY_RUNTIME / ELPIS_CPY_RUNTIME override the layout.
PY = str(roots.py_runtime())
CPY = str(roots.cpy_runtime())

# (test, runtime) — runtime differs only for Chronos (einops absent from PY)
SUITE = [
    ("tests/DEPENDENCY_CLOSURE_QUAL.py", PY),
    ("tests/SOPHONTIC_OPS_QUAL.py", PY),
    ("tests/TEMP_DIFF_QUAL.py", PY),
    ("tests/W5C4D4_R1.py", PY),
    ("tests/W5C4D4_R2.py", PY),
    ("tests/TYPED_STATE_QUAL.py", PY),
    ("tests/SOPHONTIC_RETENTION_QUAL.py", PY),
    ("tests/BACKBONE_QUAL.py", PY),
    ("tests/INTERFACE_QUAL.py", PY),
    ("tests/TEMP_EXT_DIFF_QUAL.py", PY),
    ("tests/EXPERT_BANK_QUAL.py", PY),
    ("tests/DEPENDENCE_QUAL.py", PY),
    ("tests/ARMS_QUAL.py", PY),
    ("tests/BOUNDED_TRAINING_QUAL.py", PY),
    ("tests/CHRONOS_QUAL.py", CPY),
]


def main() -> int:
    results = []
    for test, runtime in SUITE:
        p = WS / test
        if not p.exists():
            print(f"[SKIP] {test} (missing)")
            results.append((test, "SKIP"))
            continue
        r = subprocess.run([runtime, str(p)], capture_output=True, text=True)
        status = "PASS" if r.returncode == 0 else "FAIL"
        rt = "CPY" if runtime == CPY else "PY"
        print(f"[{status}] {test}  ({rt})")
        if r.returncode != 0:
            tail = (r.stdout + r.stderr).strip().splitlines()[-3:]
            for line in tail:
                print(f"        {line}")
        results.append((test, status))

    passed = sum(1 for _, s in results if s == "PASS")
    total = len([t for t, _ in SUITE])
    print(f"\nqualification suite: {passed}/{total} pass")
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())