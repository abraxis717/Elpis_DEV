"""Standalone qualification harness (stdlib + torch only; no pytest required).

Every suite builds a ``Suite``, records explicit checks and measured metrics, and
calls ``finish()``. ``finish`` writes a compact JSON receipt into the evidence
directory and returns the process exit code:

    0  every executed check passed (blocked gates, if any, are listed as BLOCKED)
    1  at least one check failed
    3  the suite could not execute anything because a required asset is missing

A blocked gate is never counted as a pass.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import platform
import subprocess
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]          # Elpis_PyTorch/
DEFAULT_EVIDENCE = ROOT / "evidence"


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_head() -> dict:
    def run(*args):
        try:
            return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True,
                                  timeout=30).stdout.strip()
        except OSError:
            return ""
    # dirty = the sources differ from the commit; receipts written by the run itself do not count
    return {"commit": run("rev-parse", "HEAD"),
            "dirty": bool(run("status", "--porcelain", "--", ".", ":(exclude)evidence"))}


def environment() -> dict:
    info = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
    }
    try:
        import torch
        info["torch"] = torch.__version__
        info["torch_cuda_available"] = bool(torch.cuda.is_available())
        info["torch_threads"] = torch.get_num_threads()
    except ImportError:
        info["torch"] = None
    try:
        import numpy
        info["numpy"] = numpy.__version__
    except ImportError:
        info["numpy"] = None
    return info


class Suite:
    def __init__(self, name: str, phase: str, *, evidence_dir=None, seed: int | None = None):
        self.name, self.phase, self.seed = name, phase, seed
        self.evidence_dir = Path(evidence_dir or os.environ.get("ELPIS_EVIDENCE_DIR") or DEFAULT_EVIDENCE)
        self.checks: list[dict] = []
        self.metrics: dict = {}
        self.blocked: list[dict] = []
        self.notes: list[str] = []
        self.group: str | None = None
        self.groups_run: list[str] | None = None

    # ------------------------------------------------------------ recording
    def check(self, cond, message: str, **detail) -> bool:
        ok = bool(cond)
        entry = {"ok": ok, "check": message}
        if self.group:
            entry["group"] = self.group
        if detail:
            entry["detail"] = detail
        self.checks.append(entry)
        print(f"[{'PASS' if ok else 'FAIL'}] {message}" + (f"  {detail}" if detail and not ok else ""))
        return ok

    def expect_raise(self, fn, exc_type, message: str, match: str | None = None) -> bool:
        try:
            fn()
        except exc_type as exc:
            if match is not None and match not in str(exc):
                return self.check(False, message, raised=str(exc), expected_match=match)
            return self.check(True, message)
        except Exception as exc:  # wrong exception type is a failure
            return self.check(False, message, raised=f"{type(exc).__name__}: {exc}")
        return self.check(False, message, raised="nothing")

    def run_groups(self, groups: list, optional: list = ()) -> None:
        """Run the ``(name, function)`` check groups in order. ``ELPIS_CHECK_GROUPS`` (comma separated) selects a
        subset, which may include ``optional`` groups that never run by default. Unset runs every default group:
        the suite's behaviour under run_all.py."""
        wanted = os.environ.get("ELPIS_CHECK_GROUPS")
        known = [name for name, _ in [*groups, *optional]]
        selected = [name for name, _ in groups] if wanted is None else [w for w in wanted.split(",") if w]
        if not selected or set(selected) - set(known):
            raise ValueError(f"{self.name}: check groups {selected} requested; available {known}")
        self.groups_run = []
        for name, fn in [*groups, *optional]:
            if name in selected:
                self.group = name
                self.groups_run.append(name)
                fn(self)
                self.group = None

    def metric(self, name: str, value) -> None:
        self.metrics[name] = value

    def block(self, gate: str, reason: str) -> None:
        self.blocked.append({"gate": gate, "status": "BLOCKED", "reason": reason})
        print(f"[BLOCKED] {gate}: {reason}")

    def note(self, text: str) -> None:
        self.notes.append(text)
        print(f"note: {text}")

    # ------------------------------------------------------------ finishing
    def result(self) -> str:
        if any(not c["ok"] for c in self.checks):
            return "FAIL"
        if not self.checks:
            return "BLOCKED"
        return "PASS_WITH_BLOCKED_GATES" if self.blocked else "PASS"

    def finish(self) -> int:
        failed = [c for c in self.checks if not c["ok"]]
        receipt = {
            "suite": self.name,
            "phase": self.phase,
            "result": self.result(),
            "utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
            "seed": self.seed,
            "groups": self.groups_run,
            "checks_total": len(self.checks),
            "checks_passed": len(self.checks) - len(failed),
            "checks_failed": len(failed),
            "failed": [c["check"] for c in failed],
            "blocked": self.blocked,
            "metrics": self.metrics,
            "notes": self.notes,
            "environment": environment(),
            "git": git_head(),
            "checks": self.checks,
        }
        out = self.evidence_dir / self.phase / f"{self.name}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(receipt, indent=1, sort_keys=False, default=str) + "\n")
        print(f"\n{self.name}: {receipt['result']} "
              f"({receipt['checks_passed']}/{receipt['checks_total']} checks, {len(self.blocked)} blocked)")
        if not self.checks:
            return 3
        return 1 if failed else 0


def run_main(fn) -> int:
    """Run a suite body; an unexpected exception is a failure, never a silent skip."""
    try:
        return int(fn())
    except SystemExit:
        raise
    except BaseException:
        traceback.print_exc()
        return 2


def add_repo_paths() -> None:
    """Make the in-tree packages importable when the project is not installed."""
    for rel in ("src", "Tower/src", "OODA/src", "OODA/Hermes/src"):
        p = str(ROOT / rel)
        if p not in sys.path:
            sys.path.insert(0, p)
