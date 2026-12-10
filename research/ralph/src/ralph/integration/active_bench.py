"""Seeded synthetic evidence-acquisition suite for R9F (bounded; owned bytes; no external data).

Every task asks for one integer quantity theta(ENT) to within ``u_max`` at miscoverage ``alpha``.
The archive holds typed MEASUREMENT pages from five sources and, for some entities, ALIAS links;
the pages of all tasks are shuffled together into one archive. The registry below is the
*declaration*; the generator's behaviour is the *truth*, and the two differ on purpose:

====  ===========================  ==============================================================
src   declaration                  generator
====  ===========================  ==============================================================
CA    clean, variance 4            noise uniform on {-2..2} (variance 2): honest
CB    clean, variance 4            as CA
FS    variance 1, |offset| <= 2    per-task offset in {-2..2}, noise uniform on {-1,0,1}: honest,
                                   except in a faulty task where it is the faulty source
FB    variance 1, |offset| <= 2    as FS
XQ    (none: undeclared)           per-task offset in [-20, 20], noise in {-1,0,1}
====  ===========================  ==============================================================

In a faulty task (probability ``p_fault``) one of FS/FB, chosen at random, has offset
+-[3, 30], violating its declaration; at most one source per task violates its declaration, so
the adjudication assumption of ``tower_active`` holds here by construction (it is an assumption
about the world, and this generator is a world in which it is true).

Retrieval hazards: an alias (``p_alias``) under which readings are filed with probability 1/2, a
second alias chained to the first (``p_chain`` of alias tasks), mirrored copies of one or two
readings filed under any name of the entity (``p_mirror``), and one conflicting copy of a reading
with a different value (``p_conflict``).

The oracle knows the faulty source and sees every honest declared reading; a task is *feasible*
when that evidence is admitted by a fixed-time BunnyNet admission. It is a reference point for
abstentions, not a policy RALPH could run.
"""
from __future__ import annotations

import random
import string
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction

from ..bunnynet import Disposition as D
from ..contracts import Act
from .tower_active import (POLICIES, Reading, SourceDeclaration, Task, _bunnynet, _query, _reading_id)

REGISTRY = {
    "CA": SourceDeclaration("CA", 4, None, "synthetic clean instrument A; declared variance 4 bounds the generator's 2"),
    "CB": SourceDeclaration("CB", 4, None, "synthetic clean instrument B; declared variance 4 bounds the generator's 2"),
    "FS": SourceDeclaration("FS", 1, 2, "synthetic fast instrument S; calibration offset declared within 2"),
    "FB": SourceDeclaration("FB", 1, 2, "synthetic fast instrument B; calibration offset declared within 2"),
}
FAULT_BINS = ((3, 5), (6, 11), (12, 19), (20, 30))
VERDICTS = ("CORRECT", "FALSE_CLAIM", "ABSTAIN")


@dataclass(frozen=True)
class Truth:
    task: Task
    theta: int
    aliases: tuple  # (first alias -> entity, second alias -> first alias)
    faulty: str | None
    fault_offset: int
    offsets: tuple  # ((source, realised offset), ...)
    readings: tuple  # ((name, value, source, index, kind), ...); kind: primary | mirror | conflict
    tags: tuple


@dataclass(frozen=True)
class Suite:
    seed: int
    pages: tuple  # 32-byte pages in archive order
    truths: tuple
    config: tuple


def _page(text: str) -> bytes:
    raw = text.encode("ascii")
    if len(raw) > 32:
        raise ValueError(text)
    return raw + b" " * (32 - len(raw))


def make_suite(seed: int = 9, n_tasks: int = 150, *, u_max=3, alpha=Fraction(1, 4), select_budget: int = 4,
               p_fault=Fraction(35, 100), p_alias=Fraction(2, 5), p_chain=Fraction(1, 4), p_mirror=Fraction(3, 10),
               p_conflict=Fraction(1, 20)) -> Suite:
    rng = random.Random(seed)
    used = set()

    def chance(p) -> bool:
        return rng.random() < float(p)

    def fresh() -> str:
        while True:
            name = "".join(rng.choice(string.ascii_uppercase) for _ in range(5))
            if name not in used:
                used.add(name)
                return name

    pages, truths = [], []
    for _ in range(n_tasks):
        entity, theta = fresh(), rng.randint(200, 800)
        counts = {"CA": rng.randint(0, 4), "CB": rng.randint(0, 4), "FS": rng.randint(0, 3), "FB": rng.randint(0, 3),
                  "XQ": rng.choice((0, 0, 2, 3, 4))}
        offsets = {"CA": 0, "CB": 0, "FS": rng.randint(-2, 2), "FB": rng.randint(-2, 2), "XQ": rng.randint(-20, 20)}
        faulty, fault = None, 0
        if chance(p_fault):
            faulty = rng.choice(("FS", "FB"))
            fault = rng.choice((-1, 1)) * rng.randint(3, 30)
            offsets[faulty] = fault
        rows = []
        for src in ("CA", "CB", "FS", "FB", "XQ"):
            for k in range(1, counts[src] + 1):
                noise = rng.randint(-2, 2) if src in ("CA", "CB") else rng.randint(-1, 1)
                rows.append([entity, theta + offsets[src] + noise, src, k, "primary"])
        aliases = []
        if rows and chance(p_alias):
            aliases.append(fresh())
            if chance(p_chain):
                aliases.append(fresh())
            for r in rows:
                if chance(Fraction(1, 2)):
                    r[0] = rng.choice(aliases)
        names = [entity] + aliases
        extra = []
        if rows and chance(p_mirror):
            for r in rng.sample(rows, min(len(rows), rng.randint(1, 2))):
                extra.append([rng.choice(names), r[1], r[2], r[3], "mirror"])
        if rows and chance(p_conflict):
            r = rng.choice(rows)
            extra.append([r[0], r[1] + rng.choice((-1, 1)) * rng.randint(1, 6), r[2], r[3], "conflict"])
        rows += extra
        task_pages = [_page(f"{n} val: {v} src: {s}{k}") for n, v, s, k, _ in rows]
        if aliases:
            task_pages.append(_page(f"Key {aliases[0]} links to {entity}"))
        if len(aliases) > 1:
            task_pages.append(_page(f"Key {aliases[1]} links to {aliases[0]}"))
        pages += task_pages
        primary = [r for r in rows if r[4] == "primary"]
        tags = []
        if aliases:
            tags.append("alias")
            if any(r[0] != entity for r in primary):
                tags.append("alias_evidence")
        if len(aliases) > 1:
            tags.append("chain")
        if any(r[4] == "mirror" for r in rows):
            tags.append("mirror")
        if any(r[4] == "conflict" for r in rows):
            tags.append("conflict")
        if faulty and counts[faulty]:
            tags.append("fault")
        elif faulty:
            tags.append("fault_silent")
        if counts["XQ"]:
            tags.append("undeclared")
        if not any(r[2] in REGISTRY for r in primary):
            tags.append("no_declared")
        truths.append(Truth(Task(entity, u_max, alpha, select_budget), theta, tuple(aliases), faulty, fault,
                            tuple(sorted(offsets.items())), tuple(tuple(r) for r in rows), tuple(tags)))
    rng.shuffle(pages)
    config = (("seed", seed), ("n_tasks", n_tasks), ("u_max", str(Fraction(u_max))), ("alpha", str(Fraction(alpha))),
              ("select_budget", select_budget), ("p_fault", str(p_fault)), ("p_alias", str(p_alias)),
              ("p_chain", str(p_chain)), ("p_mirror", str(p_mirror)), ("p_conflict", str(p_conflict)))
    return Suite(seed, tuple(pages), tuple(truths), config)


def oracle(truth: Truth) -> dict:
    """Fixed-time (and union look 1) admission on every honest declared primary reading."""
    honest = [Reading(n, v, s, k, 0) for n, v, s, k, kind in truth.readings
              if kind == "primary" and s in REGISTRY and s != truth.faulty]
    if not honest:
        return {"feasible": False, "feasible_union1": False, "honest_readings": 0}
    bn = _bunnynet(honest, REGISTRY, values=True, block_id=_reading_id)
    fixed = bn.assess(_query(truth.task)).disposition is D.ADMITTED
    union = bn.assess(_query(truth.task, look=1, union=True)).disposition is D.ADMITTED
    return {"feasible": fixed, "feasible_union1": union, "honest_readings": len(honest)}


def verdict(outcome, truth: Truth) -> str:
    if outcome.decision != "COMMIT":
        return "ABSTAIN"
    error = abs(Fraction(outcome.estimate) - truth.theta)
    return "CORRECT" if error <= Fraction(outcome.radius) else "FALSE_CLAIM"


def fault_bin(offset: int) -> str:
    for lo, hi in FAULT_BINS:
        if lo <= abs(offset) <= hi:
            return f"{lo}-{hi}"
    raise ValueError(offset)


def _ratio(a, b) -> str:
    return "n/a" if not b else f"{a}/{b} = {a / b:.3f}"


def summarize(rows) -> dict:
    """rows: [(truth, oracle_dict, {policy: Outcome})]. Every count is over tasks."""
    out = {"tasks": len(rows), "feasible": sum(o["feasible"] for _, o, _ in rows),
           "feasible_union1": sum(o["feasible_union1"] for _, o, _ in rows), "policies": {}, "by_tag": {},
           "honest_world": {}, "fault_world": {}, "faults": {}, "false_alarms": {}}
    tags = sorted({t for truth, _, _ in rows for t in truth.tags})
    for policy in POLICIES:
        v = [(verdict(res[policy], truth), o["feasible"], res[policy], truth) for truth, o, res in rows]
        c = Counter((x, f) for x, f, _, _ in v)
        commits = c["CORRECT", True] + c["CORRECT", False] + c["FALSE_CLAIM", True] + c["FALSE_CLAIM", False]
        false = c["FALSE_CLAIM", True] + c["FALSE_CLAIM", False]
        oc = [r for _, _, r, _ in v]
        out["policies"][policy] = {
            "commit": commits, "correct": commits - false, "false_claim": false,
            "abstain": c["ABSTAIN", True] + c["ABSTAIN", False],
            "false_claim_rate_among_commits": _ratio(false, commits),
            "feasible": {"commit_correct": c["CORRECT", True], "false_claim": c["FALSE_CLAIM", True],
                         "abstain": c["ABSTAIN", True]},
            "infeasible": {"commit_correct": c["CORRECT", False], "false_claim": c["FALSE_CLAIM", False],
                           "abstain": c["ABSTAIN", False]},
            "selects": sum(r.selects for r in oc), "visits": sum(r.visits for r in oc),
            "pages": sum(r.pages for r in oc), "assessments": sum(r.assessments for r in oc),
            "readings_used": sum(r.readings_used for r in oc), "distinct_readings": sum(r.distinct_readings for r in oc),
            "duplicates_counted": sum(r.duplicates_counted for r in oc),
            "duplicates_skipped": sum(r.duplicates_skipped for r in oc),
            "aliases_followed": sum(r.aliases_followed for r in oc),
            "undeclared_excluded": sum(r.undeclared_excluded for r in oc),
            "refused_records": sum(r.refused_records for r in oc),
            "audit_commits": sum(r.audit_commits for r in oc),
            "revocations": sum(r.revoked is not None for r in oc),
            # validity and efficiency: a commit whose evidence counted a copied reading twice, or that
            # used an undeclared source, is not supported by the declarations even when it happens to cover
            "commits_relying_on_duplicates": sum(r.decision == "COMMIT" and r.duplicates_counted > 0 for r in oc),
            # correct commits that are also supported: certified policy, no double counting, declared sources only
            "supported_correct": 0 if policy == "empirical" else sum(
                x == "CORRECT" and r.duplicates_counted == 0 and set(r.sources_used) <= set(REGISTRY) for x, _, r, _ in v),
            "commits_using_undeclared_sources": sum(r.decision == "COMMIT" and not set(r.sources_used) <= set(REGISTRY)
                                                    for r in oc),
            "selects_without_new_readings": sum(s.act is Act.ACQUIRE and s.disposition == "SELECTED"
                                                and dict(s.detail).get("new_readings") == 0 for r in oc for s in r.steps),
            "reasons": dict(sorted(Counter(r.steps[-1].disposition for r in oc).items())),
            "acts": dict(sorted(Counter(s.act.value for r in oc for s in r.steps).items())),
        }
    for tag in tags:
        sel = [(truth, o, res) for truth, o, res in rows if tag in truth.tags]
        out["by_tag"][tag] = {"tasks": len(sel), "feasible": sum(o["feasible"] for _, o, _ in sel)}
        for policy in POLICIES:
            c = Counter(verdict(res[policy], truth) for truth, _, res in sel)
            out["by_tag"][tag][policy] = {k: c[k] for k in VERDICTS} | {
                "selects": sum(res[policy].selects for _, _, res in sel)}
    for world, keep in (("honest_world", lambda t: "fault" not in t.tags), ("fault_world", lambda t: "fault" in t.tags)):
        sel = [(truth, o, res) for truth, o, res in rows if keep(truth)]
        out[world] = {"tasks": len(sel), "feasible": sum(o["feasible"] for _, o, _ in sel)}
        for policy in POLICIES:
            c = Counter(verdict(res[policy], truth) for truth, _, res in sel)
            out[world][policy] = {k: c[k] for k in VERDICTS}
    faulty = [(truth, o, res) for truth, o, res in rows if "fault" in truth.tags]
    for policy in ("ralph_no_check", "ralph_check_abstain", "ralph_resolve"):
        table = {}
        for truth, _, res in faulty:
            r = res[policy]
            used = truth.faulty in r.sources_used
            if r.revoked == truth.faulty:
                kind = "revoked_faulty"
            elif r.revoked is not None:
                kind = "revoked_honest"
            elif r.reason.startswith("CONTRADICTION_"):
                kind = "contradiction_abstain"
            elif not used and truth.faulty not in r.sources_used and r.decision == "ABSTAIN":
                kind = "faulty_not_retrieved_abstain"
            elif not used:
                kind = "faulty_not_retrieved_commit"
            elif r.decision == "COMMIT":
                kind = "undetected_commit"
            else:
                kind = "undetected_abstain"
            key = fault_bin(truth.fault_offset)
            table.setdefault(key, Counter())[f"{kind}:{verdict(r, truth)}"] += 1
        ordered = sorted(table.items(), key=lambda kv: int(kv[0].split("-")[0]))
        out["faults"][policy] = {k: dict(sorted(v.items())) for k, v in ordered}
    honest = [(truth, o, res) for truth, o, res in rows if "fault" not in truth.tags]
    for policy in ("ralph_check_abstain", "ralph_resolve"):
        out["false_alarms"][policy] = {
            "honest_tasks": len(honest),
            "tested_tasks": sum(bool(res[policy].sources_used) and res[policy].reason != "" and
                                not res[policy].reason.startswith(("NO_DECLARED", "CONFLICTING")) and
                                len(res[policy].sources_used) + (res[policy].revoked is not None) >= 2
                                for _, _, res in honest),
            "revocations": sum(res[policy].revoked is not None for _, _, res in honest),
            "contradiction_abstentions": sum(res[policy].reason.startswith("CONTRADICTION_") for _, _, res in honest),
        }
    return out


def act_counts(outcomes) -> dict:
    return dict(sorted(Counter(s.act.value for o in outcomes for s in o.steps).items()))


__all__ = ["REGISTRY", "Suite", "Truth", "make_suite", "oracle", "summarize", "verdict", "fault_bin", "Act"]
