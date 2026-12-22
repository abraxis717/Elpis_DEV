"""Relocated-root execution check (HOLIDAY_DEV_FREEZE section 5).

Builds a relocation sandbox from the current workspace, then executes a
representative qualification subset FROM THE RELOCATED COPY under two root
configurations:

  B (assembled tree): dependencies placed at the sandbox root; ELPIS_ROOT
    points at the sandbox root, so every authority resolves through the
    primary ELPIS_ROOT candidate — the layout a USB snapshot carries.
  C (mirror fallback): ELPIS_ROOT points at an empty directory carrying no
    authorities; every authority must resolve through the workspace
    dependencies/ mirror — the workspace-only transfer case.

Runtime interpreters are environment dependencies (multi-GB venvs are not
duplicated) supplied via ELPIS_PY_RUNTIME / ELPIS_CPY_RUNTIME.

Proves the successor sources operate without Downloads, /home/joe/, network
access, or the original Ouroboros filesystem layout.

NOT a full-suite relocation claim: the long-horizon TEMP differential and the
profiling harness run in place; this subset proves path resolution, pin
verification, native-binding load and offline discipline across every
dependency category.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS))
import roots  # noqa: E402

SANDBOX = Path(os.environ.get(
    "ELPIS_RELOC_SANDBOX",
    "/mnt/primesauce/Hermes/cache/scratch/elpis_relocation_check"))

# Representative subset: every dependency category, bounded runtimes.
SUBSET_B = [
    ("tests/DEPENDENCY_CLOSURE_QUAL.py", "PY"),
    ("tests/SOPHONTIC_OPS_QUAL.py", "PY"),
    ("tests/TYPED_STATE_QUAL.py", "PY"),
    ("tests/SOPHONTIC_RETENTION_QUAL.py", "PY"),
    ("tests/BACKBONE_QUAL.py", "PY"),
    ("tests/INTERFACE_QUAL.py", "PY"),
    ("tests/ARMS_QUAL.py", "PY"),
    ("tests/W5C4D4_R2.py", "PY"),
    ("tests/TEMP_DIFF_QUAL.py", "PY"),
    ("tests/EXPERT_BANK_QUAL.py", "PY"),
    ("tests/DEPENDENCE_QUAL.py", "PY"),
    ("tests/BOUNDED_TRAINING_QUAL.py", "PY"),
    ("tests/CHRONOS_QUAL.py", "CPY"),
]
# Mirror-fallback core: closure + OODA/checkpoint/prefix8 + scifact +
# native binding + Chronos checkpoint, all through the mirror.
SUBSET_C = [
    ("tests/DEPENDENCY_CLOSURE_QUAL.py", "PY"),
    ("tests/TYPED_STATE_QUAL.py", "PY"),
    ("tests/BACKBONE_QUAL.py", "PY"),
    ("tests/INTERFACE_QUAL.py", "PY"),
    ("tests/W5C4D4_R2.py", "PY"),
    ("tests/TEMP_DIFF_QUAL.py", "PY"),
    ("tests/CHRONOS_QUAL.py", "CPY"),
]

SPOT_CHECKS = [
    roots.PREFIX8_REL,
    "Elpis_PyTorch/OODA/checkpoints/r4a_unified.pt",
    roots.SCIFACT_REL,
    roots.CHRONOS_MODEL_REL + "/model.safetensors",
]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def copy_workspace(dst_root: Path) -> Path:
    ws_dst = dst_root / "Elpis_PyTorch" / "UCB_OVERNIGHT_20261220"
    if ws_dst.exists():
        shutil.rmtree(ws_dst)
    ws_dst.parent.mkdir(parents=True, exist_ok=True)

    ws_str = str(WS)

    def _ignore(src, names):
        # exclude caches everywhere and derived review archives under reports/,
        # but NEVER dependency zips (scifact.zip) inside the mirror
        rel = os.path.relpath(src, ws_str)
        ignored = []
        for name in names:
            if name == "__pycache__":
                ignored.append(name)
            elif rel == "reports" and name.endswith(".zip"):
                ignored.append(name)
        return ignored

    shutil.copytree(WS, ws_dst, ignore=_ignore)
    return ws_dst


def run_subset(ws_dst: Path, elpis_root: Path, runtimes: dict[str, str],
               subset: list[tuple[str, str]]) -> list[dict]:
    env = {
        **os.environ,
        "ELPIS_ROOT": str(elpis_root),
        "ELPIS_PY_RUNTIME": runtimes["PY"],
        "ELPIS_CPY_RUNTIME": runtimes["CPY"],
        "PYTHONDONTWRITEBYTECODE": "1",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
    }
    results = []
    for rel, rt in subset:
        interp = runtimes[rt]
        t0 = time.perf_counter()
        try:
            r = subprocess.run([interp, rel], cwd=ws_dst, env=env,
                               capture_output=True, text=True, timeout=300)
            code, out, err = r.returncode, r.stdout, r.stderr
        except subprocess.TimeoutExpired:
            code, out, err = -1, "", "TIMEOUT (300s)"
        dt = time.perf_counter() - t0
        ok = code == 0
        results.append(dict(test=rel, runtime=rt, exit=code, ok=ok,
                            seconds=round(dt, 1),
                            tail="" if ok else (out + err)[-800:]))
        print(f"[{'PASS' if ok else 'FAIL'}] {rel} ({rt}, {dt:.1f}s)")
        if not ok:
            print((out + err)[-800:])
    return results


def main() -> int:
    if SANDBOX.exists():
        shutil.rmtree(SANDBOX)
    SANDBOX.mkdir(parents=True)

    # runtime discovery (environment dependencies, supplied by env to children)
    py = sys.executable
    try:
        cpy = str(roots.cpy_runtime())
    except FileNotFoundError as e:
        print(f"CPY runtime unavailable: {e}")
        cpy = ""
    runtimes = {"PY": py, "CPY": cpy}

    # copy the workspace into the sandbox under the canonical nesting
    ws_dst = copy_workspace(SANDBOX)
    print(f"sandbox workspace: {ws_dst}")

    # integrity spot-checks: relocated copies must be byte-identical
    spot = []
    for rel in SPOT_CHECKS:
        src = roots.dep(rel)
        dst = ws_dst / "dependencies" / rel
        same = dst.is_file() and sha256(src) == sha256(dst)
        spot.append(dict(relative=rel, identical=same))
        print(f"[{'PASS' if same else 'FAIL'}] spot-check identical: {rel}")

    # configuration B: assembled tree (dependencies at the sandbox root)
    shutil.copytree(WS / "dependencies", SANDBOX, dirs_exist_ok=True)
    results_b = run_subset(ws_dst, SANDBOX, runtimes, SUBSET_B)

    # configuration C: mirror fallback (ELPIS_ROOT carries no authorities)
    empty_root = SANDBOX / "empty_root"
    empty_root.mkdir(exist_ok=True)
    results_c = run_subset(ws_dst, empty_root, runtimes, SUBSET_C)

    all_ok = (all(s["identical"] for s in spot)
              and all(r["ok"] for r in results_b)
              and all(r["ok"] for r in results_c)
              and bool(cpy))
    receipt = dict(
        objective="relocated-root execution check (HOLIDAY_DEV_FREEZE section 5)",
        scope="representative subset, two root configurations — NOT a full-suite "
              "relocation claim (TEMP_EXT differential + profiling run in place)",
        sandbox=str(SANDBOX),
        elpis_root_conventions=dict(
            B="ELPIS_ROOT=sandbox root, dependencies at root (assembled tree)",
            C="ELPIS_ROOT=empty dir, authorities via workspace dependencies/ mirror"),
        runtimes=runtimes,
        offline_enforcement="HF_HUB_OFFLINE=1, TRANSFORMERS_OFFLINE=1 for all children",
        spot_checks=spot,
        config_B=results_b,
        config_C=results_c,
        pass_=all_ok,
    )
    out = WS / "reports" / "RELOCATION_CHECK_RECEIPT.json"
    out.write_text(json.dumps(receipt, indent=2))
    nb = sum(r["ok"] for r in results_b)
    nc = sum(r["ok"] for r in results_c)
    print(f"\nRELOCATION CHECK: config B {nb}/{len(results_b)}, "
          f"config C {nc}/{len(results_c)}, spot-checks "
          f"{sum(s['identical'] for s in spot)}/{len(spot)}")
    print("receipt:", out)
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
