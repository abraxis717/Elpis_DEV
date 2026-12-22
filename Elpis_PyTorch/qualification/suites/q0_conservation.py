#!/usr/bin/env python3
"""R0: the imported baseline (PROVENANCE.json) is still byte-identical.

Files that this programme modifies on purpose are listed in ``ALLOWED_CHANGES``
with the reason; anything else that differs from its manifest digest fails.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from harness import ROOT, Suite, run_main, sha256_file  # noqa: E402

BASELINE = "742710fe02a3a03040fc244ae40f0ae6f576e4a4"
# destination path (manifest form) -> why it may differ from the baseline
ALLOWED_CHANGES: dict[str, str] = {
    "Elpis_PyTorch/pyproject.toml": "R1: unified installable distribution (ooda_dev had no packaging metadata)",
}


def main() -> int:
    suite = Suite("q0_conservation", "R0")
    manifest = json.loads((ROOT / "PROVENANCE.json").read_text())
    repo = ROOT.parent
    missing, changed, allowed = [], [], []
    for entry in manifest["files"]:
        path = repo / entry["destination"]
        if not path.is_file():
            missing.append(entry["destination"])
        elif sha256_file(path) != entry["sha256"]:
            (allowed if entry["destination"] in ALLOWED_CHANGES else changed).append(entry["destination"])
    suite.metric("manifest_files", len(manifest["files"]))
    suite.metric("modified_with_reason", {k: ALLOWED_CHANGES[k] for k in allowed})
    suite.check(not missing, "no baseline file removed", missing=missing[:10])
    suite.check(not changed, "no baseline file modified without a recorded reason", changed=changed[:10])
    try:
        out = subprocess.run(["git", "-C", str(repo), "diff", "--name-status", BASELINE, "--", "."],
                             capture_output=True, text=True, timeout=60, check=True).stdout.split("\n")
        rows = [r.split("\t") for r in out if r]
        outside = [r[-1] for r in rows if not r[-1].startswith("Elpis_PyTorch/")]
        suite.metric("git_status_counts", {k: sum(r[0][0] == k for r in rows) for k in "AMDR"})
        suite.check(not outside, "no change outside Elpis_PyTorch/", outside=outside[:10])
        removed = [r[-1] for r in rows if r[0][0] in "DR"]
        suite.check(not removed, "no baseline file deleted or renamed", removed=removed[:10])
    except (OSError, subprocess.SubprocessError) as exc:
        suite.block("git_diff_against_baseline", f"git unavailable: {exc}")
    return suite.finish()


if __name__ == "__main__":
    sys.exit(run_main(main))
