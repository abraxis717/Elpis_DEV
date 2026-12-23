#!/usr/bin/env python3
"""Unified qualification entry point.

    python qualification/run_all.py                 # every suite
    python qualification/run_all.py --phase R2      # suites of one phase
    python qualification/run_all.py --only q2_ownership predecessor

Each suite runs in its own interpreter and writes a receipt under
``evidence/<phase>/``; this runner writes ``evidence/summary.json``. The exit
code is 0 only when nothing FAILED. BLOCKED gates are reported, never passed.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from harness import DEFAULT_EVIDENCE, environment, git_head  # noqa: E402

# name -> (phase, script, extra args). Suites are listed in dependency order.
SUITES = {
    "predecessor": ("predecessor", "predecessor.py", []),
}


def discover() -> dict:
    found = dict(SUITES)
    for path in sorted((HERE / "suites").glob("q*.py"), key=lambda p: (int(p.stem.split("_")[0][1:]), p.stem)):
        phase = "R" + path.stem.split("_")[0][1:]
        found[path.stem] = (phase, f"suites/{path.name}", [])
    return found


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", help="run only this phase (R0..R10 or predecessor)")
    parser.add_argument("--only", nargs="+", help="run only these suites")
    parser.add_argument("--evidence", default=str(DEFAULT_EVIDENCE))
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()
    suites = discover()
    if args.list:
        for name, (phase, script, _) in suites.items():
            print(f"{phase:12s} {name:28s} {script}")
        return 0
    selected = {k: v for k, v in suites.items()
                if (not args.only or k in args.only) and (not args.phase or v[0] == args.phase)}
    if not selected:
        print("no suite selected", file=sys.stderr)
        return 2
    evidence = Path(args.evidence).resolve()
    env = dict(os.environ, ELPIS_EVIDENCE_DIR=str(evidence), PYTHONDONTWRITEBYTECODE="1")
    rows = []
    for name, (phase, script, extra) in selected.items():
        start = time.time()
        proc = subprocess.run([sys.executable, str(HERE / script), *extra], env=env, cwd=str(ROOT),
                              capture_output=True, text=True)
        receipt = evidence / phase / f"{name if name != 'predecessor' else 'predecessor_regression'}.json"
        data = json.loads(receipt.read_text()) if receipt.is_file() else {}
        status = data.get("result") or ("FAIL" if proc.returncode else "PASS")
        if proc.returncode not in (0, 3) and status.startswith("PASS"):
            status = "FAIL"
        rows.append({"suite": name, "phase": phase, "status": status, "returncode": proc.returncode,
                     "checks_total": data.get("checks_total"), "checks_passed": data.get("checks_passed"),
                     "blocked": len(data.get("blocked", [])), "seconds": round(time.time() - start, 1),
                     "receipt": str(receipt.relative_to(ROOT)) if receipt.is_file() and receipt.is_relative_to(ROOT)
                     else (str(receipt) if receipt.is_file() else None)})
        print(f"[{status:24s}] {name:28s} checks={data.get('checks_passed')}/{data.get('checks_total')} "
              f"blocked={len(data.get('blocked', []))} {rows[-1]['seconds']}s")
        if proc.returncode not in (0, 3):
            print("\n".join((proc.stdout + proc.stderr).strip().splitlines()[-15:]))
    summary = {"environment": environment(), "git": git_head(), "suites": rows,
               "failed": [r["suite"] for r in rows if r["status"] == "FAIL"],
               "checks_total": sum(r["checks_total"] or 0 for r in rows),
               "checks_passed": sum(r["checks_passed"] or 0 for r in rows),
               "blocked_gates": sum(r["blocked"] for r in rows)}
    out = evidence / "summary.json"
    if not args.only and not args.phase:
        out.write_text(json.dumps(summary, indent=1) + "\n")
    print(f"\nchecks {summary['checks_passed']}/{summary['checks_total']} passed; "
          f"{summary['blocked_gates']} blocked gates; failed suites: {summary['failed'] or 'none'}")
    return 1 if summary["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
