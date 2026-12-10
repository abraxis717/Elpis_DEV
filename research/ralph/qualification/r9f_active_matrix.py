"""R9F qualification matrix: bounded opt-in active coupling on a real Elpis PyTorch Tower Session.

Run from research/ralph with an explicit PYTHONPATH (the script never changes sys.path):

    PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \\
    PYTHONPATH=src:../pytorch/src python -B qualification/r9f_active_matrix.py \\
        --out docs/receipts/r9f_active_matrix.json --markdown docs/receipts/r9f_active_matrix.md

What it does:

1. Builds the seeded synthetic suite (``ralph.integration.active_bench``) and checks every page
   with the Tower's own restricted record grammar (``elpis_tower.interfaces.role_contract.record``):
   each MEASUREMENT page must parse as TERMINAL with the page's name as identity and each ALIAS
   page as REFERENCE.
2. Builds one small random-weight Tower (the R9E probe geometry, seed 3) and two identical
   Sessions over the suite archive: A (used by RALPH) and B (never touched by RALPH). The active
   turn is the typed query ``Key <ENT> val: `` for the first task, so the Tower's own typed path is
   reported as context (the archive is far larger than LiveCommit's 512-position typed geometry).
3. Runs every policy on every task through ``run_policy`` against Session A, for each tolerance
   setting; RALPH's only Tower operation is ``Session.select`` through ``TowerRetriever``.
4. Footprint: A and B must agree on the clock, ERSA state, prediction, trace, token history, HARP
   index, address bank, query and every Session counter except ``revision_checks``, which must
   differ by exactly two per select (``Session.select`` calls ``check()`` twice). Then the same
   continuation (decode, tool ingest, a harness select) is applied to A and B and must produce
   identical logits, predictions, traces and records.
5. Reports outcomes against the oracle, by tag and by fault size, with wall-clock costs.

The weights are random and the suite is synthetic. The Tower contributes retrieval (HARP ranking
and owned page bytes) only; no neural score enters any statistical statement.
"""
import argparse
import hashlib
import json
import platform
import sys
import time
from collections import Counter
from fractions import Fraction

import torch
from elpis_tower.architectures.hybrid import Tower
from elpis_tower.config import Geometry
from elpis_tower.interfaces.role_contract import record
from elpis_tower.runtime.session import Session

from ralph.integration.active_bench import REGISTRY, make_suite, oracle, summarize, verdict
from ralph.integration.tower_active import ALIAS, MEASUREMENT, POLICIES, run_policy

GEOMETRY = Geometry(dim=16, layers=1, heads=2, key=4, value=4, conv=2, local_width=32, expert_width=16, chunk=8)
COUNTERS = ("revision_checks", "query_reads", "anchor_updates", "ingress_calls", "reasoning_refreshes",
            "reasoning_reuses", "scrolls")


def encode(query: bytes) -> torch.Tensor:
    return torch.tensor([list(query)], dtype=torch.long)


def tdig(t) -> str:
    t = t.detach().cpu().contiguous()
    raw = t.reshape(-1).view(torch.uint8).numpy().tobytes() if t.numel() else b""
    return f"{t.dtype}{tuple(t.shape)}:{hashlib.sha256(raw).hexdigest()[:16]}"


def canon(x):
    if isinstance(x, torch.Tensor):
        return tdig(x)
    if hasattr(x, "tobytes") and hasattr(x, "dtype"):  # numpy array
        return f"np{x.dtype}{x.shape}:{hashlib.sha256(x.tobytes()).hexdigest()[:16]}"
    if isinstance(x, dict):
        return tuple(sorted((str(k), canon(v)) for k, v in x.items()))
    if isinstance(x, (list, tuple)):
        return tuple(canon(v) for v in x)
    return x


def sha(obj) -> str:
    return hashlib.sha256(repr(obj).encode()).hexdigest()


def footprint(s) -> dict:
    """Everything a Session owns that RALPH must not change (read by the harness, not by RALPH)."""
    return {
        "clock": (s.raw.position, s.raw.oldest, s.s.position, s.evidence_end, tuple(s.roles)),
        "ersa": canon((s.s.position, s.s.cells, s.s.tails)),
        "prediction": (s.pred, canon(s.initial)),
        "trace": canon(s.trace),
        "history": (s.raw.position, tdig(s.raw.tokens)),
        "index": (s.index.end, canon(s.index.base), canon(s.index.runs), canon(s.index.last)),
        "address_bank": canon((s.address_provider.bank, s.address_provider.ids, s.address_provider.table)),
        "query": canon(s.query),
        "counters": {k: getattr(s, k) for k in COUNTERS},
    }


def grammar_check(pages) -> dict:
    kinds, mismatches = Counter(), []
    for i, p in enumerate(pages):
        r = record(p, 32 * i)
        kinds[r["kind"]] += 1
        m, a = MEASUREMENT.fullmatch(p), ALIAS.fullmatch(p)
        ok = (m is not None and r["kind"] == "TERMINAL" and r["identity"] == m[1].decode()) or (
            a is not None and r["kind"] == "REFERENCE" and (r["identity"], r["reference"]) == (a[1].decode(), a[2].decode()))
        if not ok:
            mismatches.append((32 * i, p.decode("ascii", "replace"), r["kind"]))
    return {"pages": len(pages), "kinds": dict(sorted(kinds.items())), "mismatches": mismatches[:5],
            "all_pages_typed_records": not mismatches}


def session_pair(m, archive, active):
    def make():
        return Session(m, archive, active, capacity=1048576, hops=3, instruction_positions=0)
    return make(), make()


def native_path(s) -> dict:
    t = s.trace or {}
    return {"termination": t.get("termination"), "proof_status": t.get("proof_status"),
            "commitment": (t.get("commitment") or {}).get("status"), "path": list(t.get("path", ()))}


def continuation(s) -> tuple:
    y1 = s.consume(torch.tensor([[s.pred]]), "GENERATED")
    r1 = (tdig(y1), s.pred, canon(s.trace))
    y2 = s.ingest(torch.full((1, 32), 77, dtype=torch.long), "TOOL")
    r2 = (tdig(y2), s.pred, canon(s.trace))
    ids, visits, records = s.select(encode(b"tool val"))
    return r1, r2, (canon(ids), int(visits), canon(records)), footprint(s)


def run_setting(session, suite) -> tuple:
    rows, seconds = [], Counter()
    for truth in suite.truths:
        res = {}
        for policy in POLICIES:
            t0 = time.perf_counter()
            res[policy] = run_policy(policy, session, encode, truth.task, REGISTRY)
            seconds[policy] += time.perf_counter() - t0
        rows.append((truth, oracle(truth), res))
    return rows, seconds


def select_microbench(session, suite, n=200) -> dict:
    queries = [t.task.entity.encode() + b" val" for t in suite.truths][:n]
    t0 = time.perf_counter()
    for q in queries:
        session.select(encode(q))
    dt = time.perf_counter() - t0
    return {"selects": len(queries), "seconds": round(dt, 4), "ms_per_select": round(1000 * dt / len(queries), 3)}


def compact(summary) -> dict:
    keep = ("commit", "correct", "supported_correct", "false_claim", "abstain", "selects", "assessments", "revocations",
            "commits_relying_on_duplicates", "commits_using_undeclared_sources")
    return {p: {k: v[k] for k in keep} | {"feasible": v["feasible"], "infeasible": v["infeasible"]}
            for p, v in summary["policies"].items()}


def markdown(report) -> str:
    lines = ["# R9F active-coupling matrix (generated)", "",
             f"Suite seed {report['config']['seed']}, {report['config']['n_tasks']} tasks, archive "
             f"{report['archive']['pages']} pages ({report['archive']['bytes']} bytes); Tower seed 3, random weights.", ""]
    for setting in report["settings"]:
        s = setting["summary"]
        lines += [f"## u_max = {setting['u_max']} (alpha = {report['config']['alpha']})", "",
                  f"Oracle-feasible tasks (fixed time, honest evidence): {s['feasible']} of {s['tasks']}; "
                  f"feasible at union look 1: {s['feasible_union1']}.", "",
                  "| policy | commit | correct | supported correct | false claim | abstain | abstain on feasible | selects | BunnyNet evals | revocations | ms/task |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
        for p, v in s["policies"].items():
            lines.append(f"| {p} | {v['commit']} | {v['correct']} | {v['supported_correct']} | {v['false_claim']} | "
                         f"{v['abstain']} | {v['feasible']['abstain']} | {v['selects']} | {v['assessments']} | "
                         f"{v['revocations']} | {setting['ms_per_task'][p]} |")
        lines += ["", "| policy | commits relying on double-counted copies | commits using undeclared sources | "
                  "selects with no new reading | aliases followed | refused records |", "|---|---|---|---|---|---|"]
        for p, v in s["policies"].items():
            lines.append(f"| {p} | {v['commits_relying_on_duplicates']} | {v['commits_using_undeclared_sources']} | "
                         f"{v['selects_without_new_readings']} | {v['aliases_followed']} | {v['refused_records']} |")
        lines += ["", "Honest world (no faulty source retrieved) and fault world, correct / false / abstain:", "",
                  "| world | tasks | " + " | ".join(POLICIES) + " |", "|---|---|" + "---|" * len(POLICIES)]
        for world in ("honest_world", "fault_world"):
            v = s[world]
            lines.append(f"| {world} | {v['tasks']} | " + " | ".join(
                f"{v[p]['CORRECT']}/{v[p]['FALSE_CLAIM']}/{v[p]['ABSTAIN']}" for p in POLICIES) + " |")
        lines += ["", "False claims and abstentions by tag (correct / false / abstain):", "",
                  "| tag | tasks | " + " | ".join(POLICIES) + " |", "|---|---|" + "---|" * len(POLICIES)]
        for tag, v in s["by_tag"].items():
            lines.append(f"| {tag} | {v['tasks']} | " + " | ".join(
                f"{v[p]['CORRECT']}/{v[p]['FALSE_CLAIM']}/{v[p]['ABSTAIN']}" for p in POLICIES) + " |")
        lines += ["", "Faulty tasks by |offset| (ralph_check_abstain | ralph_resolve):", ""]
        for b in s["faults"]["ralph_resolve"]:
            lines.append(f"* {b}: {s['faults']['ralph_check_abstain'].get(b)} | {s['faults']['ralph_resolve'][b]}")
        lines.append("")
    f = report["footprint"]
    lines += ["## Tower footprint", "",
              f"* Sections equal between the used Session A and the untouched twin B: {f['equal_sections']}",
              f"* revision_checks A - B = {f['revision_check_delta']} = 2 x {f['ralph_selects']} RALPH selects: "
              f"{f['revision_checks_explained']}",
              f"* Continuation (decode, tool ingest, harness select) identical on A and B: {f['continuation_equal']}",
              f"* Tower native typed path for the active query: {report['native_typed_path']}", ""]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=9)
    ap.add_argument("--tasks", type=int, default=150)
    ap.add_argument("--u-max", type=int, nargs="+", default=[3, 6])
    ap.add_argument("--out")
    ap.add_argument("--markdown")
    args = ap.parse_args()
    torch.manual_seed(7)
    suites = [make_suite(args.seed, args.tasks, u_max=u) for u in args.u_max]
    if any(s.pages != suites[0].pages for s in suites):
        raise SystemExit("the tolerance must not change the archive")
    pages = suites[0].pages
    archive = torch.tensor([list(b"".join(pages))], dtype=torch.long)
    active = encode(b"Key " + suites[0].truths[0].task.entity.encode() + b" val: ")
    report = {"config": dict(suites[0].config) | {"u_max_settings": args.u_max, "policies": list(POLICIES)},
              "environment": {"python": platform.python_version(), "torch": torch.__version__,
                              "threads": torch.get_num_threads()},
              "archive": {"pages": len(pages), "bytes": archive.numel(), "sha256": hashlib.sha256(b"".join(pages)).hexdigest()},
              "grammar": grammar_check(pages)}
    m = Tower(GEOMETRY, mode="DENSE_ACTIVE", target=300000, seed=3).eval()
    with torch.no_grad():
        t0 = time.perf_counter()
        a, b = session_pair(m, archive, active)
        report["session_build_seconds_for_two"] = round(time.perf_counter() - t0, 3)
        report["native_typed_path"] = native_path(a)
        if footprint(a) != footprint(b):
            raise SystemExit("twin sessions differ before RALPH acted")
        total_selects, settings = 0, []
        for u, suite in zip(args.u_max, suites):
            rows, seconds = run_setting(a, suite)
            summary = summarize(rows)
            selects = sum(r.selects for _, _, res in rows for r in res.values())
            total_selects += selects
            settings.append({"u_max": u, "summary": summary, "selects_all_policies": selects,
                             "ms_per_task": {p: round(1000 * seconds[p] / len(rows), 3) for p in POLICIES},
                             "seconds": {p: round(seconds[p], 3) for p in POLICIES},
                             "verdict_digest": sha([(t.task.entity, p, verdict(res[p], t)) for t, _, res in rows for p in POLICIES])})
        fa, fb = footprint(a), footprint(b)
        delta = fa["counters"]["revision_checks"] - fb["counters"]["revision_checks"]
        equal = sorted(k for k in fa if fa[k] == fb[k])
        counters_except = {k: v for k, v in fa["counters"].items() if k != "revision_checks"} == {
            k: v for k, v in fb["counters"].items() if k != "revision_checks"}
        ca, cb = continuation(a), continuation(b)
        report["footprint"] = {
            "equal_sections": equal, "differing_sections": sorted(k for k in fa if fa[k] != fb[k]),
            "counters_equal_except_revision_checks": counters_except, "revision_check_delta": delta,
            "ralph_selects": total_selects, "revision_checks_explained": delta == 2 * total_selects,
            "continuation_equal": ca[:3] == cb[:3],
            "post_continuation_equal_except_revision_checks": {k: ca[3][k] == cb[3][k] for k in ca[3]},
        }
        report["select_microbench"] = select_microbench(b, suites[0])
    report["settings"] = settings
    for s in settings:
        s["compact"] = compact(s["summary"])
    text = json.dumps(report, indent=1, sort_keys=False, default=str)
    if args.out:
        with open(args.out, "w") as fh:
            fh.write(text + "\n")
    if args.markdown:
        with open(args.markdown, "w") as fh:
            fh.write(markdown(report))
    print(json.dumps({"footprint": report["footprint"], "grammar": report["grammar"],
                      "native_typed_path": report["native_typed_path"],
                      "settings": [{"u_max": s["u_max"], "compact": s["compact"], "ms_per_task": s["ms_per_task"]}
                                   for s in settings], "select_microbench": report["select_microbench"]},
                     indent=1, default=str))
    ok = (report["grammar"]["all_pages_typed_records"] and report["footprint"]["revision_checks_explained"]
          and report["footprint"]["continuation_equal"] and report["footprint"]["counters_equal_except_revision_checks"]
          and report["footprint"]["differing_sections"] == ["counters"])
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
