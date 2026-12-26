#!/usr/bin/env python3
"""Update DEV_STATE.json after a committed implementation increment.

    python tools/update_state.py --active R2 --completed R1=PASS \
        --component SOPHONTIC=PREDECESSOR_PASS --unexecuted "..." --numerical "..."

``latest_implementation_commit`` is always the current HEAD, so run this after
committing the implementation and commit the state file separately.
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--active")
    parser.add_argument("--completed", action="append", default=[], metavar="PHASE=STATUS")
    parser.add_argument("--component", action="append", default=[], metavar="NAME=STATUS")
    parser.add_argument("--unexecuted", action="append")
    parser.add_argument("--outstanding", action="append")
    parser.add_argument("--numerical", action="append", default=[])
    parser.add_argument("--performance", action="append", default=[])
    args = parser.parse_args()
    path = ROOT / "DEV_STATE.json"
    state = json.loads(path.read_text())
    head = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True,
                          check=True).stdout.strip()
    state["latest_implementation_commit"] = head
    if args.active:
        state["active_phase"] = args.active
        if state["phase_status"].get(args.active) in (None, "NOT_EXECUTED"):
            state["phase_status"][args.active] = "IN_PROGRESS"
    for item in args.completed:
        phase, status = item.split("=", 1)
        state["phase_status"][phase] = status
        if phase not in state["completed_phases"]:
            state["completed_phases"].append(phase)
    for item in args.component:
        name, status = item.split("=", 1)
        state["components"][name] = status
    if args.unexecuted is not None:
        state["unexecuted_tests"] = args.unexecuted
    if args.outstanding is not None:
        state["outstanding_dependencies"] = args.outstanding
    for key, items in (("numerical", args.numerical), ("performance", args.performance)):
        for item in items:
            if item not in state["limitations"][key]:
                state["limitations"][key].append(item)
    path.write_text(json.dumps(state, indent=1) + "\n")


if __name__ == "__main__":
    main()
