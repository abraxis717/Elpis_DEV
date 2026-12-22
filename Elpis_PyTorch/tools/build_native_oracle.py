#!/usr/bin/env python3
"""Reproducible native TEMP differential oracle, built from pinned R10B sources.

The historical ``binding_fixture.so`` cannot be rebuilt: it also links
translation units and generated ``.inc`` files that are not in the repository.
The TEMP policy itself (``tp_*``, the only symbols the differential suites load)
is one self-contained translation unit, ``temporal_policy_simd.c``. This tool
verifies its SHA-256 pin, compiles it with the flags of the authority's
``run.sh``, and writes an ``ELPIS_ROOT`` overlay that the conserved UCB suites
can use unmodified:

    build/native_oracle/elpis_root/<R10B_REL>/binding_fixture.so   (policy only)
    build/native_oracle/elpis_root/<R10B_REL>/{reuse,admission_reuse}.py
    build/native_oracle/libtemp_scalar.so                          (temporal_policy.c, cross-check)

This is differential parity against the pinned policy source, not against the
historical binary (sha256 2339162894370682..., absent here).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R10B_REL = "Elpis_Experiments/TBCC/research/TBCC_R10B_20261214T135923Z.cqYPSR"
SOURCE = ROOT / "UCB" / "dependencies" / R10B_REL
# SHA-256 pins, identical to UCB/PORTABLE_DEPENDENCIES.json.
PINS = {
    "temporal_policy.h": "36a77913fe255023",
    "temporal_policy.c": "78b86993be03521f",
    "temporal_policy_simd.c": "b29539fabb620cc0",
    "reuse.py": "6893c7411bb1ebca",
    "admission_reuse.py": "1067e9f3c93c9ae6",
}
FLAGS = ["-std=c11", "-Wall", "-Wextra", "-Werror", "-pedantic", "-ffp-contract=off", "-fno-fast-math",
         "-pthread", "-DCOORD_MODE=3", "-mavx2", "-O3", "-march=native", "-shared", "-fPIC"]
SYMBOLS = ("tp_bytes", "tp_align", "tp_init", "tp_start", "tp_complete", "tp_predict", "tp_finalize", "tp_view")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_sources() -> dict:
    manifest = json.loads((ROOT / "UCB" / "PORTABLE_DEPENDENCIES.json").read_text())
    entries = manifest if isinstance(manifest, list) else next(v for v in manifest.values() if isinstance(v, list))
    full = {e["portable_relative_path"].rsplit("/", 1)[-1]: e["sha256"] for e in entries
            if e["portable_relative_path"].startswith(R10B_REL)}
    digests = {}
    for name, prefix in PINS.items():
        digest = sha(SOURCE / name)
        if digest != full.get(name) or not digest.startswith(prefix):
            raise SystemExit(f"pin mismatch for {name}: {digest}")
        digests[name] = digest
    return digests


def compile_so(source: str, out: Path, cc: str) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([cc, *FLAGS, str(SOURCE / source), "-lm", "-o", str(out)], check=True, cwd=str(out.parent))


def exported(path: Path) -> list[str]:
    out = subprocess.run(["nm", "-D", "--defined-only", str(path)], capture_output=True, text=True, check=True)
    return sorted(line.split()[-1] for line in out.stdout.splitlines() if " T " in line)


def build(out_dir: Path, cc: str = "cc") -> dict:
    if not SOURCE.is_dir():
        raise SystemExit(f"native source mirror not found: {SOURCE}")
    digests = verify_sources()
    overlay = out_dir / "elpis_root" / R10B_REL
    compile_so("temporal_policy_simd.c", overlay / "binding_fixture.so", cc)
    compile_so("temporal_policy.c", out_dir / "libtemp_scalar.so", cc)
    for name in ("reuse.py", "admission_reuse.py"):
        shutil.copyfile(SOURCE / name, overlay / name)
    for lib in (overlay / "binding_fixture.so", out_dir / "libtemp_scalar.so"):
        missing = [s for s in SYMBOLS if s not in exported(lib)]
        if missing:
            raise SystemExit(f"{lib.name} lacks symbols {missing}")
    receipt = {
        "sources": digests,
        "compiler": subprocess.run([cc, "--version"], capture_output=True, text=True).stdout.splitlines()[0],
        "flags": FLAGS,
        "binding_fixture.so": sha(overlay / "binding_fixture.so"),
        "libtemp_scalar.so": sha(out_dir / "libtemp_scalar.so"),
        "historical_binding_fixture_pin": "2339162894370682 (binary absent; not reproduced)",
        "scope": "TEMP policy translation unit only",
    }
    (out_dir / "BUILD_RECEIPT.json").write_text(json.dumps(receipt, indent=1) + "\n")
    return receipt


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default=str(ROOT / "build" / "native_oracle"))
    parser.add_argument("--cc", default="cc")
    args = parser.parse_args()
    receipt = build(Path(args.out).resolve(), args.cc)
    print(json.dumps(receipt, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
