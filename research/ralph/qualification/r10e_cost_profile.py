"""R10E measurement: where wall-clock time and transient memory go, measured before any optimization.

Run from research/ralph with an explicit PYTHONPATH (the script never changes sys.path):

    env PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python -B qualification/r10e_cost_profile.py \\
        --out docs/receipts/r10e_cost_profile.json --markdown docs/receipts/r10e_cost_profile.md
    # with Tower retrieval (Session.select on the R9F suite archive; needs torch):
    env PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \\
        PYTHONPATH=src:../pytorch/src python -B qualification/r10e_cost_profile.py --tower ...

Every number is measured in this run, on CPU, in one process. Times are medians of repeated calls
(``--repeats``), taken with the garbage collector paused inside the timed call. Transient memory is
the tracemalloc peak of Python allocations during one call, in a separate pass, because tracing
slows execution. Torch's C++ allocator is not traced. Numbers are machine-dependent: they are
reported, never asserted. Nothing here is an asymptotic statement.

Workloads. "scalar" is the Tower-shaped evidence of R9F and R10A: dictionary dimension 1, ``n``
sources with ``m`` readings each, built by ``tower_active._bunnynet``. Sources alternate between
variance 1 and 4, and between declared clean and a bias bound of 2. The controller workloads are
the R9D acquisition problem (``controller.PlanningOracle``) and the R10D calibration problem.

Components (the section 7 list):

* construction: ``_bunnynet`` in total, and split into ``propose`` and ``commit`` (each transition is
  evaluated twice: commit re-derives it), and the pure structural evaluation alone;
* hashing: canonical serialization and sha256 digest of a state (a fresh object, no cached value),
  and the provenance digest of a transition certificate;
* provenance: the bias terms of every partition at the BLUE estimator;
* solving: combined statistics, model projection, the exact solve, and ``EpistemicGovernor.assess``;
* certificates and re-verification: ``BunnyNet.admit`` and ``BunnyNet.commit_answer``;
* per-source reconstruction: R9F's ``consistency_edges`` (one BunnyNet rebuilt per source), R10C's
  ``single_partition_stats`` and ``derive_states`` for the leave-one-source-out family;
* revocation: ``RevokeSource`` through propose and commit on a live owner;
* robust family: ``robust_assess`` and its re-derivation ``verify_robust``;
* controller evaluation: ``decision.plan`` on the controller workloads;
* retrieval: ``Session.select`` on the R9F archive (``--tower`` only).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import platform
import statistics
import time
import tracemalloc
from dataclasses import replace
from fractions import Fraction as F

SIZES = ((4, 1), (8, 1), (16, 1), (32, 1), (4, 4), (8, 4), (16, 4), (32, 4))
ALPHA = F(1, 4)
U_MAX = F(6)


# --------------------------------------------------------------------------- measurement

def timed(fn, setup=None, repeats: int = 7) -> float:
    """Median milliseconds of fn(setup()) with the collector paused inside the timed call."""
    out = []
    for _ in range(repeats):
        arg = setup() if setup else None
        gc.collect()
        gc.disable()
        try:
            t = time.perf_counter_ns()
            fn(arg)
            out.append(time.perf_counter_ns() - t)
        finally:
            gc.enable()
    return round(statistics.median(out) / 1e6, 4)


def peak_kib(fn, setup=None) -> float:
    arg = setup() if setup else None
    gc.collect()
    tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        base, _ = tracemalloc.get_traced_memory()
        fn(arg)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return round((peak - base) / 1024, 1)


def bytes_by_component(state, family, audit, certificate, report) -> dict:
    """Canonical-text bytes of the section 7.4 components (the representation the digests bind; Python
    object overhead is in the transient peaks). Per partition: the statistical core (W, c, q, n_obs),
    the deduplication metadata (block ids), the revocation metadata (source sets and raw evidence kept
    for replay) and the provenance (per-block bias rows and declarations); then the rest of the state,
    the model family, the audit log, one admission certificate and one robust report."""
    from ralph.bunnynet.exact import canonical
    core = dedup = revocation = provenance = other = 0
    for p in state.partitions:
        sizes = (len(canonical(p.stream.stats)), len(canonical(p.stream.groups)),
                 len(canonical(p.sources)) + len(canonical(p.stream.retained)),
                 len(canonical(p.block_rows)) + len(canonical(p.provenance)))
        core, dedup, revocation, provenance = (core + sizes[0], dedup + sizes[1], revocation + sizes[2],
                                               provenance + sizes[3])
        other += len(p.canonical()) - sum(sizes)
    total = len(state.canonical())
    return {"state_total": total, "statistical_core": core, "deduplication": dedup, "revocation": revocation,
            "provenance": provenance, "partition_other": other,
            "state_other": total - core - dedup - revocation - provenance - other,
            "model_family": len(family.canonical()), "audit_log": sum(len(canonical(e)) for e in audit),
            "admission_certificate": len(certificate.payload()) + len(certificate.seal),
            "robust_report": len(report.canonical())}


# --------------------------------------------------------------------------- scalar workload

def scalar_inputs(n: int, m: int):
    from ralph.integration.tower_active import Reading, SourceDeclaration
    names = [chr(65 + i // 26) + chr(65 + i % 26) for i in range(n)]
    registry = {s: SourceDeclaration(s, 1 if i % 2 == 0 else 4, None if i % 4 < 2 else 2, "R10E cost fixture")
                for i, s in enumerate(names)}
    readings = [Reading("ENTAA", (7 * i + 3 * k) % 11 - 5, s, k, 1000 * i + k)
                for i, s in enumerate(names) for k in range(m)]
    return registry, readings


def family_f1(state):
    from ralph.bunnynet.governor import RevokeSource
    from ralph.bunnynet.robust import Hypothesis, ModelFamily
    from ralph.discriminative import present_sources
    hyps = (Hypothesis("ALL", (), "every declaration holds"),) + tuple(
        Hypothesis(f"LOO-{s}", (RevokeSource(s),), f"{s} may violate") for s in present_sources(state))
    return ModelFamily("F1", "AT_MOST_ONE_VIOLATOR", state.digest(), hyps, F(1, 20))


def scalar_rows(sizes, repeats: int) -> list:
    from ralph.bunnynet.exact import canonical, digest, solve
    from ralph.bunnynet.governor import (AddEvidence, AddPartition, AdmissionQuery, EpistemicGovernor, RevokeSource,
                                         StructuralGovernor)
    from ralph.bunnynet.provenance import partition_bias_terms
    from ralph.bunnynet.resources import Meter
    from ralph.bunnynet.robust import derive_states, robust_assess, single_partition_stats, verify_robust
    from ralph.bunnynet.sufficient_state import EvidenceBlock, model_projection
    from ralph.bunnynet.uncertainty import CoverageSpec
    from ralph.integration.tower_active import _bunnynet, _reading_id, consistency_edges

    rows = []
    for n, m in sizes:
        registry, readings = scalar_inputs(n, m)

        def build(_=None):
            return _bunnynet(readings, registry, values=True, block_id=_reading_id)

        bn = build()
        state = bn.state
        log_entries = len(bn.audit_log())  # before any timed call appends to it
        audit = bn.audit_log()
        query = AdmissionQuery("identity", (1,), U_MAX, CoverageSpec("CHEBYSHEV", ALPHA))
        L = state.model("identity")
        transitions = [AddPartition(s) for s in sorted({r.source for r in readings})] + [
            AddEvidence(r.source, EvidenceBlock(_reading_id(r), r.source, ((1,),), ((registry[r.source].variance,),),
                                                (r.value,)), registry[r.source].provenance()) for r in readings]

        def split(_=None):
            from ralph.integration.tower_active import ASSUMPTIONS
            from ralph.bunnynet.governor import BunnyNet
            own = BunnyNet(1, assumptions=ASSUMPTIONS)
            tp = tc = ts = 0
            for t in transitions:
                a = time.perf_counter_ns()
                StructuralGovernor().apply(own.state, t, Meter(own.state.policy))
                b = time.perf_counter_ns()
                prop = own.propose(t)
                c = time.perf_counter_ns()
                own.commit(prop)
                d = time.perf_counter_ns()
                ts, tp, tc = ts + b - a, tp + c - b, tc + d - c
            return ts, tp, tc

        parts = [split() for _ in range(3)]
        structural_ms, propose_ms, commit_ms = (round(statistics.median(p[i] for p in parts) / 1e6, 4) for i in range(3))
        combined = state.combined()
        G, h, _ = model_projection(combined, L)
        lam = solve(G, (1,))
        beta = tuple(x for x in lam)
        rep, cert = bn.admit(query)
        fam = family_f1(state)
        rob = robust_assess(state, fam, alpha=F(1, 5), u_max=U_MAX)

        def fresh(_=None):
            return replace(state)

        def owner_for_revoke():
            return build()

        first = sorted(registry)[0]
        comps = {
            "construct": (lambda _: build(), None),
            "hash.canonical": (lambda s: s.canonical(), fresh),
            "hash.digest": (lambda s: s.digest(), fresh),
            "provenance.digest": (lambda _: digest(tuple((p.pid, p.provenance) for p in state.partitions)), None),
            "provenance.bias_terms": (lambda _: [partition_bias_terms(p, beta) for p in state.partitions], None),
            "solve.combined": (lambda _: state.combined(), None),
            "solve.projection": (lambda _: model_projection(combined, L), None),
            "solve.solve": (lambda _: solve(G, (1,)), None),
            "solve.assess": (lambda _: EpistemicGovernor().assess(state, query, Meter(state.policy)), None),
            "cert.admit": (lambda _: bn.admit(query), None),
            "cert.commit_answer": (lambda _: bn.commit_answer(query, cert), None),
            "reconstruct.per_source_rebuild": (lambda _: consistency_edges(readings, registry), None),
            "reconstruct.single_partition": (lambda _: single_partition_stats(state, "identity", (1,)), None),
            "reconstruct.derive_loo": (lambda _: derive_states(state, fam), None),
            "revoke.live": (lambda o: o.apply(RevokeSource(first)), owner_for_revoke),
            "robust.assess": (lambda _: robust_assess(state, fam, alpha=F(1, 5), u_max=U_MAX), None),
            "robust.verify": (lambda _: verify_robust(rob, state, fam, alpha=F(1, 5), u_max=U_MAX), None),
        }
        times = {k: timed(fn, setup, repeats) for k, (fn, setup) in comps.items()}
        mem = {k: peak_kib(fn, setup) for k, (fn, setup) in comps.items()}
        rows.append({
            "n_sources": n, "readings_per_source": m, "transitions": len(transitions),
            "ms": times, "peak_kib": mem,
            "construct_split_ms": {"structural_only": structural_ms, "propose": propose_ms, "commit": commit_ms},
            "retained": {"representation_bytes": state.representation_bytes(), "retained_blocks": state.retained_blocks(),
                         "statistical_core_scalars": state.statistical_core_scalars(),
                         "audit_log_entries": log_entries,
                         "bytes_by_component": bytes_by_component(state, fam, audit, cert, rob)},
            "admission": rep.disposition.value, "robust": rob.disposition,
            "canonical_chars": len(canonical(state)),
        })
    return rows


# --------------------------------------------------------------------------- controller workloads

def controller_rows(repeats: int) -> list:
    from ralph.bunnynet.governor import AddEvidence, AddPartition, AdmissionQuery, BunnyNet
    from ralph.bunnynet.provenance import BlockProvenance
    from ralph.bunnynet.sufficient_state import EvidenceBlock
    from ralph.bunnynet.uncertainty import CoverageSpec
    from ralph.contracts import TerminalRewards
    from ralph.controller import AcquisitionProblem, Belief, PlanningOracle
    from ralph.decision import plan
    from ralph.discriminative import CalibrationProblem, DesignEvaluator
    from ralph.evidence import Candidate
    from ralph.integration.discriminative_bench import ANSWER_ALPHA, BUDGET, DELTA, INSTRUMENTS, KIND, REWARDS
    from ralph.integration.tower_active import ASSUMPTIONS

    def acquisition(k: int):
        bn = BunnyNet(1, assumptions=ASSUMPTIONS)
        bn.apply(AddPartition("lab"))
        bn.apply(AddEvidence("lab", EvidenceBlock("prior", "lab", ((1,),), ((4,),), (0,)), BlockProvenance(clean=True)))
        cands = tuple(Candidate(f"c{i}", f"src{i}", "lab", ((1,),), ((i + 2,),), F(1, 50), BlockProvenance(clean=True),
                                F(1) if i % 2 == 0 else F(3, 4)) for i in range(k))
        query = AdmissionQuery("identity", (1,), 2, CoverageSpec("CHEBYSHEV", ALPHA))
        return AcquisitionProblem(PlanningOracle(bn.state, cands, query), TerminalRewards(commit=1, abstain=0), k)

    rows = []
    for k in (2, 4, 6, 8):
        p = plan(acquisition(k), Belief())
        rows.append({"workload": f"r9d_acquisition_k{k}", "nodes": p.nodes,
                     "ms": timed(lambda _: plan(acquisition(k), Belief()), None, repeats),
                     "peak_kib": peak_kib(lambda _: plan(acquisition(k), Belief()))})
    canon = {"CA": 2, "CB": 2, "FS": 2, "FB": 2}
    for u in (3, 6):
        def calibration(_=None, u=u):
            pr = CalibrationProblem(DesignEvaluator(INSTRUMENTS, KIND, alpha=ANSWER_ALPHA, u_max=u, delta=DELTA),
                                    REWARDS, BUDGET)
            return plan(pr, pr.start(canon))
        p = calibration()
        rows.append({"workload": f"r10d_calibration_u{u}", "nodes": p.nodes, "ms": timed(calibration, None, repeats),
                     "peak_kib": peak_kib(calibration)})
    return rows


# --------------------------------------------------------------------------- retrieval (optional)

def retrieval_rows(n_selects: int = 100) -> dict:
    try:
        import torch
        from elpis_tower.architectures.hybrid import Tower
        from r9f_active_matrix import GEOMETRY, encode, session_pair
    except ImportError as exc:
        return {"status": "NOT_RUN", "reason": f"{type(exc).__name__}: {exc}"}
    from ralph.integration.active_bench import make_suite
    torch.set_num_threads(1)
    torch.manual_seed(7)
    suite = make_suite(1000, 150, u_max=3)  # a development seed: an archive to time select on, never evaluated
    archive = torch.tensor([list(b"".join(suite.pages))], dtype=torch.long)
    active = encode(b"Key " + suite.truths[0].task.entity.encode() + b" val: ")
    m = Tower(GEOMETRY, mode="DENSE_ACTIVE", target=300000, seed=3).eval()
    queries = [t.task.entity.encode() + b" val" for t in suite.truths][:n_selects]
    with torch.no_grad():
        session, _ = session_pair(m, archive, active)
        times = []
        for qy in queries:
            x = encode(qy)
            t = time.perf_counter_ns()
            session.select(x)
            times.append(time.perf_counter_ns() - t)
        peak = peak_kib(lambda _: session.select(encode(queries[0])))
    return {"status": "MEASURED", "selects": len(times), "ms_median": round(statistics.median(times) / 1e6, 4),
            "ms_p90": round(sorted(times)[int(0.9 * (len(times) - 1))] / 1e6, 4), "peak_kib_python": peak,
            "archive_bytes": archive.numel(), "torch": torch.__version__}


# --------------------------------------------------------------------------- report

def markdown(out: dict) -> str:
    rows = out["scalar"]
    comps = list(rows[0]["ms"])
    lines = ["# R10E cost profile (before optimization)", "",
             f"Medians of {out['repeats']} calls, milliseconds; one process, CPU, Python {out['environment']['python']}. "
             "Machine-dependent: reported, never asserted.", "",
             "## Scalar workload (Tower-shaped, d = 1)", "",
             "| component | " + " | ".join(f"n={r['n_sources']},m={r['readings_per_source']}" for r in rows) + " |",
             "|---|" + "---|" * len(rows)]
    for c in comps:
        lines.append(f"| {c} | " + " | ".join(f"{r['ms'][c]:.3f}" for r in rows) + " |")
    for c in ("structural_only", "propose", "commit"):
        lines.append(f"| construct ({c}) | " + " | ".join(f"{r['construct_split_ms'][c]:.3f}" for r in rows) + " |")
    lines += ["", "Transient memory (tracemalloc peak, KiB):", "",
              "| component | " + " | ".join(f"n={r['n_sources']},m={r['readings_per_source']}" for r in rows) + " |",
              "|---|" + "---|" * len(rows)]
    for c in comps:
        lines.append(f"| {c} | " + " | ".join(f"{r['peak_kib'][c]:.1f}" for r in rows) + " |")
    lines += ["", "Retained state:", "", "| n | m | transitions | representation bytes | core scalars | audit log |",
              "|---|---|---|---|---|---|"]
    for r in rows:
        ret = r["retained"]
        lines.append(f"| {r['n_sources']} | {r['readings_per_source']} | {r['transitions']} | "
                     f"{ret['representation_bytes']} | {ret['statistical_core_scalars']} | {ret['audit_log_entries']} |")
    keys = list(rows[0]["retained"]["bytes_by_component"])
    lines += ["", "Bytes by component (canonical text; section 7.4):", "",
              "| component | " + " | ".join(f"n={r['n_sources']},m={r['readings_per_source']}" for r in rows) + " |",
              "|---|" + "---|" * len(rows)]
    for k in keys:
        lines.append(f"| {k} | " + " | ".join(str(r["retained"]["bytes_by_component"][k]) for r in rows) + " |")
    lines += ["", "## Controller evaluation", "", "| workload | nodes | ms | peak KiB |", "|---|---|---|---|"]
    for r in out["controller"]:
        lines.append(f"| {r['workload']} | {r['nodes']} | {r['ms']:.3f} | {r['peak_kib']:.1f} |")
    lines += ["", "## Retrieval", "", f"`{json.dumps(out['retrieval'])}`", ""]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, default=7)
    ap.add_argument("--tower", action="store_true")
    ap.add_argument("--quick", action="store_true", help="the two smallest sizes only (development)")
    ap.add_argument("--out")
    ap.add_argument("--markdown")
    args = ap.parse_args()
    t0 = time.time()
    sizes = SIZES[:2] if args.quick else SIZES
    out = {"phase": "R10E", "part": "baseline profile before optimization", "repeats": args.repeats,
           "sizes": [list(s) for s in sizes], "scalar": scalar_rows(sizes, args.repeats),
           "controller": controller_rows(args.repeats),
           "retrieval": retrieval_rows() if args.tower else {"status": "NOT_RUN", "reason": "--tower not given"},
           "environment": {"python": platform.python_version(), "implementation": platform.python_implementation()}}
    out["wall_seconds"] = round(time.time() - t0, 3)
    text = markdown(out)
    if not args.out:
        print(text)
        return
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1, sort_keys=True)
    with open(args.markdown, "w") as f:
        f.write(text)
    for path in (args.out, args.markdown):
        print(path, hashlib.sha256(open(path, "rb").read()).hexdigest())


if __name__ == "__main__":
    main()
