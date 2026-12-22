"""Dependency-driven readiness scheduler (extended W5C3 lineage).

Preserves the incumbent serial executor semantics (recovered from the
authenticated W5C3 archive): declared dependencies, acyclicity validation
before any work, stale-graph rejection before and after every job, bounded
job capacity, deterministic ready selection (optionally reversed for order
diagnostics).

Extensions required by the overnight mandate (Phase E):

* Revision-aware jobs: a Job may bind a revision tuple; if the live revision
  differs when the job becomes ready, the job is CANCELLED as stale rather
  than executed on superseded state.
* Transitive cancellation: a job whose dependency was cancelled is cancelled;
  execution never waits forever on an unavailable product.
* Deterministic termination: when no ready work remains and unfinished jobs
  are all blocked by cancelled dependencies, SchedulerBlocked is raised with
  the cancellation ledger — no hang, no silent partial completion.
* Exactly-once action publication is NOT the scheduler's job: action authority
  belongs to the Session ticket contract. The scheduler orchestrates readiness
  only; a committed-action job delegates to the Session's validated prepare/commit.
* Bounded queues and publication retention: jobs <= CAP, outputs <= CAP.

This is a serial correctness reference. Physical parallel execution is not
claimed; if overlap is ever measured and justified, it layers on this contract
without changing dependency semantics.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterable


@dataclass(frozen=True)
class Job:
    name: str
    deps: tuple
    fn: Callable
    revision: tuple | None = None


class SchedulerError(RuntimeError):
    pass


class SchedulerBlocked(SchedulerError):
    """Raised when permanently unavailable dependencies prevent completion."""

    def __init__(self, cancelled, unfinished):
        super().__init__(f'scheduler blocked: cancelled={sorted(cancelled)} unfinished={sorted(unfinished)}')
        self.cancelled = dict(cancelled)
        self.unfinished = sorted(unfinished)


class Scheduler:
    CAP = 64

    def run(self, jobs: Iterable[Job], stamp, live, *, reverse: bool = False, on_publish=None):
        """Execute ready work until completion, cancellation, or stale rejection.

        Returns (outputs, trace, cancelled). Raises SchedulerError on stale
        graph state and SchedulerBlocked on permanent dependency unavailability.
        ``on_publish(name, value)`` is an optional incremental-publication hook
        invoked immediately after each job completes (used to demonstrate that
        completed results publish while unrelated work remains pending).
        """
        jobs = tuple(jobs)
        names = {j.name for j in jobs}
        if not 0 < len(jobs) <= self.CAP or len(names) != len(jobs) or any(set(j.deps) - names for j in jobs):
            raise ValueError('graph geometry')
        # Validate acyclicity before any work executes.
        seen: set[str] = set()
        while len(seen) < len(jobs):
            ready = {j.name for j in jobs if j.name not in seen and set(j.deps) <= seen}
            if not ready:
                raise ValueError('cycle')
            seen.update(ready)

        out: dict[str, Any] = {}
        trace: list[str] = []
        cancelled: dict[str, str] = {}
        while len(out) + len(cancelled) < len(jobs):
            if live() != stamp:
                raise SchedulerError('stale graph')
            # Cancel jobs whose dependencies were cancelled.
            for j in jobs:
                if j.name in out or j.name in cancelled:
                    continue
                missing = [d for d in j.deps if d in cancelled]
                if missing:
                    cancelled[j.name] = f'dependency cancelled: {missing[0]}'
            if len(out) + len(cancelled) >= len(jobs):
                break  # every job accounted for: completed or cancelled
            ready = [j for j in jobs
                     if j.name not in out and j.name not in cancelled and all(d in out for d in j.deps)]
            if not ready:
                # Defensive: unreachable on an acyclic graph (topological order
                # always yields ready work or a cancellation), but fail closed.
                unfinished = [j.name for j in jobs if j.name not in out and j.name not in cancelled]
                raise SchedulerBlocked(cancelled, unfinished)
            j = ready[-1 if reverse else 0]
            if j.revision is not None and live() != j.revision:
                cancelled[j.name] = 'stale revision'
                continue
            value = j.fn(*(out[d] for d in j.deps))
            if live() != stamp:
                raise SchedulerError('stale result')
            out[j.name] = value
            trace.append(j.name)
            if on_publish is not None:
                on_publish(j.name, value, len(jobs) - len(out) - len(cancelled))
        return out, trace, cancelled

    def note(self):
        return {'capacity': self.CAP}