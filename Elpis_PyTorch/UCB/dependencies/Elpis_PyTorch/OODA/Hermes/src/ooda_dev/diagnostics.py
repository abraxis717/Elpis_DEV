"""Qualification harness: gate ledger, timing statistics, receipts, resource tracking.

Historical-compatible output style: standalone runners emit a single
RECEIPT=<json> line. The ledger records PASS/FAIL per gate with fail-fast
semantics matching the authenticated suites (a failed gate raises).
"""
from __future__ import annotations

import json
import math
import resource
import time
from datetime import datetime, timezone


class GateFailure(RuntimeError):
    pass


class GateLedger:
    """Bounded gate ledger. Fail-fast by default (historical semantics)."""

    def __init__(self, *, fail_fast: bool = True):
        self.passed = 0
        self.fail_fast = fail_fast
        self.failed: list[str] = []
        self.groups: dict[str, list] = {}
        self.current_group = None

    def group(self, name):
        self.current_group = name
        self.groups.setdefault(name, [0, 0])
        return self

    def gate(self, name, ok):
        ok = bool(ok)
        key = f'{self.current_group}:{name}' if self.current_group else name
        if ok:
            self.passed += 1
            if self.current_group:
                self.groups[self.current_group][0] += 1
                self.groups[self.current_group][1] += 1
        else:
            self.failed.append(key)
            if self.current_group:
                self.groups[self.current_group][1] += 1
            if self.fail_fast:
                raise GateFailure(key)
        return ok

    def counts(self):
        total = self.passed + len(self.failed)
        grouped = sum(v[1] for v in self.groups.values())
        return {'groups': {k: v[1] for k, v in self.groups.items()},
                'ungrouped': total - grouped,
                'total': total, 'passed': self.passed, 'failed': self.failed}

    def receipt(self, **fields):
        return dict(fields, **self.counts(),
                    utc=datetime.now(timezone.utc).isoformat(timespec='seconds'))


def emit(receipt):
    print('RECEIPT=' + json.dumps(receipt), flush=True)


def stats(values):
    """Bounded-sample statistics: n, mean, p50, p95, p99, max. Retains the worst sample."""
    if not values:
        return None
    q = sorted(values)
    n = len(q)
    return {
        'n': n,
        'mean': sum(q) / n,
        'p50': q[math.ceil(0.5 * n) - 1],
        'p95': q[math.ceil(0.95 * n) - 1],
        'p99': q[math.ceil(0.99 * n) - 1],
        'max': q[-1],
    }


def peak_rss_kib():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def memavailable_mib():
    for line in open('/proc/meminfo'):
        if line.startswith('MemAvailable:'):
            return int(line.split()[1]) // 1024
    return None


def timer():
    """Monotonic microsecond timer pair helper."""
    return time.perf_counter_ns()


def us(ns):
    return ns / 1000.0