"""Bounded qualification runner for the R9 active namespace (BunnyNet, controller, integration).

Runs each unittest suite in its own subprocess with an explicit environment (the package
itself never edits sys.path), checks the publication pins, and records SHA-256 digests of
the R9 sources. Prints one JSON document; with --out it is also written to a file.

    cd research/ralph && python -B qualification/run_bunnynet.py [--suites bunnynet,controller] [--out FILE]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import pathlib
import re
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]  # research/ralph
REPO = ROOT.parents[1]
SUITES = {"bunnynet": "tests/bunnynet", "controller": "tests/controller", "integration": "tests/integration"}
R9_SOURCES = ("src", "tests", "qualification", "BUNNYNET.md", "docs/MECHANISM_LEDGER.md", "docs/CONTROLLER.md",
              "docs/INTEGRATION.md", "docs/ACTIVE.md")


def sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_suite(name: str, rel: str) -> dict:
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    start = time.perf_counter()
    proc = subprocess.run([sys.executable, "-B", "-m", "unittest", "discover", "-s", rel, "-p", "test_*.py"],
                          cwd=ROOT, env=env, capture_output=True, text=True, timeout=3600)
    elapsed = time.perf_counter() - start
    ran = re.search(r"Ran (\d+) tests?", proc.stderr)
    failed = re.search(r"FAILED \(([^)]*)\)", proc.stderr)
    skipped = re.search(r"skipped=(\d+)", proc.stderr)
    return {"suite": name, "returncode": proc.returncode, "tests": int(ran.group(1)) if ran else 0,
            "status": "PASS" if proc.returncode == 0 else "FAIL", "failures": failed.group(1) if failed else "",
            "skipped": int(skipped.group(1)) if skipped else 0, "seconds": round(elapsed, 3),
            "tail": proc.stderr.strip().splitlines()[-12:] if proc.returncode else []}


def publication_pins() -> dict:
    manifest = REPO / "research" / "PYTORCH_RALPH_SHA256.txt"
    ok, bad = 0, []
    for line in manifest.read_text().splitlines():
        if not line.strip():
            continue
        digest, rel = line.split(None, 1)
        p = REPO / rel.strip().lstrip("*")
        if p.is_file() and sha256(p) == digest:
            ok += 1
        else:
            bad.append(rel.strip())
    return {"manifest": "research/PYTORCH_RALPH_SHA256.txt", "verified": ok, "mismatched": bad}


def r9_digests() -> dict:
    out = {}
    for entry in R9_SOURCES:
        p = ROOT / entry
        files = [p] if p.is_file() else sorted(q for q in p.rglob("*") if q.is_file() and "__pycache__" not in q.parts)
        for f in files:
            out[f.relative_to(REPO).as_posix()] = sha256(f)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suites", default=",".join(SUITES))
    ap.add_argument("--out")
    args = ap.parse_args()
    results = [run_suite(s, SUITES[s]) for s in args.suites.split(",") if s and (ROOT / SUITES[s]).is_dir()]
    report = {"runner": "research/ralph/qualification/run_bunnynet.py", "python": sys.version.split()[0],
              "suites": results, "tests_passed": sum(r["tests"] for r in results if r["status"] == "PASS"),
              "tests_failed_suites": [r["suite"] for r in results if r["status"] != "PASS"],
              "publication_pins": publication_pins(), "r9_source_sha256": r9_digests(),
              "full_repo_ci_waited_for": False}
    text = json.dumps(report, indent=2, sort_keys=True)
    print(text)
    if args.out:
        pathlib.Path(args.out).write_text(text + "\n")
    return 0 if not report["tests_failed_suites"] and not report["publication_pins"]["mismatched"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
