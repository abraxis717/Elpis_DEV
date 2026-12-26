#!/usr/bin/env python3
"""Predecessor regression: the 15 conserved UCB suites, run unmodified.

Each suite runs in its own interpreter. Outcomes:

    PASS     exit code 0
    BLOCKED  the failure carries a known missing-asset signature (the public
             tree excludes weights, corpora and native binaries)
    FAIL     anything else

TEMP differential suites are pointed at the reproducible native oracle built by
``tools/build_native_oracle.py`` when it exists (``ELPIS_ROOT`` override); the
oracle contains only the pinned policy translation unit, and the receipt says so.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from harness import ROOT, Suite, run_main  # noqa: E402

UCB = ROOT / "UCB"
ORACLE_ROOT = ROOT / "build" / "native_oracle" / "elpis_root"

SUITES = [
    "DEPENDENCY_CLOSURE_QUAL", "SOPHONTIC_OPS_QUAL", "TEMP_DIFF_QUAL", "W5C4D4_R1", "W5C4D4_R2",
    "TYPED_STATE_QUAL", "SOPHONTIC_RETENTION_QUAL", "BACKBONE_QUAL", "INTERFACE_QUAL",
    "TEMP_EXT_DIFF_QUAL", "EXPERT_BANK_QUAL", "DEPENDENCE_QUAL", "ARMS_QUAL",
    "BOUNDED_TRAINING_QUAL", "CHRONOS_QUAL",
]
ORACLE_SUITES = ("TEMP_DIFF_QUAL", "TEMP_EXT_DIFF_QUAL")

# (suite, pattern) -> reason. A pattern must match for BLOCKED; anything else is FAIL.
BLOCKED_SIGNATURES = [
    (None, re.compile(r"missing required dependency '([^']+)'"), "missing asset {0}"),
    (None, re.compile(r"(binding_fixture\.so): cannot open shared object file"),
     "native TEMP library absent: {0}"),
    ("W5C4D4_R1", re.compile(r"No module named '(ooda_dev)'"),
     "sealed runner with hardcoded /mnt/primesauce roots; {0} not at that path"),
    ("W5C4D4_R1", re.compile(r"No such file or directory: '(/mnt/primesauce/[^']+)'"),
     "sealed runner with hardcoded /mnt/primesauce roots; {0} absent"),
]


def classify(name: str, rc: int, output: str) -> tuple[str, str]:
    if rc == 0:
        return "PASS", ""
    for suite, pattern, reason in BLOCKED_SIGNATURES:
        if suite not in (None, name):
            continue
        found = pattern.search(output)
        if found:
            if name == "W5C4D4_R1" and "/mnt/primesauce" not in (UCB / "tests" / f"{name}.py").read_text():
                continue
            return "BLOCKED", reason.format(*found.groups())
    return "FAIL", "\n".join(output.strip().splitlines()[-4:])


def check_count(output: str) -> int | None:
    counts = [int(n) for n in re.findall(r"(\d+) checks", output)]
    return counts[-1] if counts else None


def run_one(name: str) -> dict:
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    oracle = False
    if name in ORACLE_SUITES and ORACLE_ROOT.is_dir():
        env["ELPIS_ROOT"] = str(ORACLE_ROOT)
        oracle = True
    try:
        proc = subprocess.run([sys.executable, str(UCB / "tests" / f"{name}.py")], capture_output=True,
                              text=True, env=env, timeout=1800, cwd=str(UCB))
        rc, output = proc.returncode, proc.stdout + proc.stderr
    except subprocess.TimeoutExpired:
        rc, output = 124, "timeout"
    status, reason = classify(name, rc, output)
    return {"suite": name, "status": status, "returncode": rc, "reason": reason,
            "checks": check_count(output) if status == "PASS" else None, "native_oracle": oracle}


def ensure_oracle(suite: Suite) -> None:
    if ORACLE_ROOT.is_dir():
        return
    if not shutil.which("cc"):
        suite.note("no C compiler: native TEMP oracle not built")
        return
    sys.path.insert(0, str(ROOT / "tools"))
    from build_native_oracle import build
    build(ROOT / "build" / "native_oracle")


def main() -> int:
    suite = Suite("predecessor_regression", "predecessor")
    ensure_oracle(suite)
    results = [run_one(name) for name in SUITES]
    for r in results:
        label = f"{r['suite']}: {r['status']}"
        if r["status"] == "BLOCKED":
            suite.block(r["suite"], r["reason"])
        else:
            suite.check(r["status"] == "PASS", label, returncode=r["returncode"], reason=r["reason"])
    suite.metric("suites", results)
    suite.metric("pass", sum(r["status"] == "PASS" for r in results))
    suite.metric("blocked", sum(r["status"] == "BLOCKED" for r in results))
    suite.metric("fail", sum(r["status"] == "FAIL" for r in results))
    suite.metric("assertions_in_passing_suites", sum(r["checks"] or 0 for r in results))
    suite.note("suites are the conserved UCB originals, unmodified")
    print(json.dumps({r["suite"]: r["status"] for r in results}))
    return suite.finish()


if __name__ == "__main__":
    sys.exit(run_main(main))
