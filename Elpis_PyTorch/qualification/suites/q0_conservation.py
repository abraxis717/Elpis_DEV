#!/usr/bin/env python3
"""R0: the imported baseline (PROVENANCE.json) is still byte-identical.

Files that this programme modifies on purpose are listed in ``ALLOWED_CHANGES``
with the reason; anything else that differs from its manifest digest fails.
Nothing outside ``Elpis_PyTorch/`` may differ from the baseline, except the
files in ``APPROVED_OUTSIDE`` at exactly the approved content.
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
# repository path outside Elpis_PyTorch/ -> (sha256 of the approved content, why it was approved). The digest keeps
# the exception to what was approved: any further edit to one of these files fails the check again.
APPROVED_OUTSIDE: dict[str, tuple[str, str]] = {
    "ELPIS_SYSTEM.json": (
        "1f3d44b94eac7587667c172f1a60d94c11942d652b4e7c4a198a0f7bd4c1a292",
        "user-approved CI fix (6357967): registers Elpis_PyTorch as a repository surface and names its "
        "directory-name exemptions"),
    "tests/boundary/test_system_authority.py": (
        "4fffb3f7c182caec595136c5526f1c19efa69b24d521519c1ea192b05ede9fd3",
        "user-approved CI fix (6357967): the boundary test honors those exemptions and fails on stale ones"),
    # R17.1, the authorized CI infrastructure programme (Elpis_PyTorch/CI.md)
    ".github/workflows/ci.yml": (
        "40c3d060eabad83f5719c88e465b63586c9137e40cf8f02fdcf8e88eb22ff99a",
        "R17.1: routes Elpis_PyTorch-only changes away from the repository jobs; CI gate"),
    ".github/workflows/elpis-pytorch.yml": (
        "dbee6f5edf4fb7bdb80a6668c1e89becb794be026414b17f54e18773b5a5b23b",
        "R17.1: the Elpis PyTorch CI workflow"),
    ".github/scripts/ci_route.py": (
        "18ef061096cb9cdf6d2239b13f9a527617beefe18ed175cc6c13832f3e271ccf",
        "R17.1: the changed-path router both workflows use"),
    ".github/scripts/ci_gate.py": (
        "763437f58bc2e87197f2f720e83c2caf4b65f95d0e4e8732abf53dda2e2f8b40",
        "R17.1: the gate both workflows use"),
    ".github/scripts/test_ci_route.py": (
        "3e914e863c90395522067c48bf73049d8c6a43eb55739a71ae72f2af07807ea6",
        "R17.1: routing and gate tests"),
    "docs/CI_POLICY.md": (
        "a5b2d4fc0c52c568bf6e801c92ec0b0ec0863ba6f9484bb7cef891b13bdb7e42",
        "R17.1: the merge policy describes routing and the gate checks"),
    "docs/CI_INCIDENTS.md": (
        "c6227674dcdf3263f8c98689a39cdbcf1d4c1b208c39d5cb55187e25a952b7d3",
        "R17.1: two appended entries (Git abbreviation width; q17 CPU rounding)"),
}


def tree(suite) -> None:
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


def repository(suite) -> None:
    repo = ROOT.parent
    try:
        out = subprocess.run(["git", "-C", str(repo), "diff", "--name-status", BASELINE, "--", "."],
                             capture_output=True, text=True, timeout=60, check=True).stdout.split("\n")
        rows = [r.split("\t") for r in out if r]
        outside = [r[-1] for r in rows if not r[-1].startswith("Elpis_PyTorch/")]
        approved = [p for p in outside if p in APPROVED_OUTSIDE and (repo / p).is_file()
                    and sha256_file(repo / p) == APPROVED_OUTSIDE[p][0]]
        outside = [p for p in outside if p not in approved]
        suite.metric("git_status_counts", {k: sum(r[0][0] == k for r in rows) for k in "AMDR"})
        suite.metric("approved_outside_changes", {p: APPROVED_OUTSIDE[p][1] for p in approved})
        suite.check(not outside, "no change outside Elpis_PyTorch/ beyond the approved files", outside=outside[:10])
        removed = [r[-1] for r in rows if r[0][0] in "DR"]
        suite.check(not removed, "no baseline file deleted or renamed", removed=removed[:10])
    except (OSError, subprocess.SubprocessError) as exc:
        suite.block("git_diff_against_baseline", f"git unavailable: {exc}")


def main() -> int:
    suite = Suite("q0_conservation", "R0")
    suite.run_groups([("tree", tree), ("repository", repository)])
    return suite.finish()


if __name__ == "__main__":
    sys.exit(run_main(main))
