"""R9E BN-C20: measured cost and scaling of BunnyNet, the controller and the shadow coupling.

Run from research/ralph:

    PYTHONPATH=src:../pytorch/src python -B qualification/r9e_cost_scaling.py [--out FILE] [--markdown]

Every number is measured in this run, on CPU, with one thread. Times are medians of repeated
calls and are machine-dependent; they are reported, never asserted. Transient memory is the
tracemalloc peak of Python allocations during one call (torch's C++ allocator is not traced).
Nothing here is an asymptotic statement. Without torch or the Tower on PYTHONPATH the observer
section reports NOT_RUN.

Sections
  exact_state  BunnyNet exact state versus dictionary size d and number of blocks n: canonical
               bytes, statistical core scalars, largest rational bit length, assessment cost.
  partitions   growth with the number of provenance partitions, and sequential merging.
  numerical    float64 square-root state versus d and n.
  controller   exact planning nodes, time and memory versus the number of candidates, up to the
               node bound (PlanningExhausted, reported by the controller as RESOURCE_EXHAUSTED).
  observer     shadow observation cost versus Tower cycle cost and hop count; retained memory.
"""
from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
import tracemalloc
from fractions import Fraction as F

from ralph.bunnynet import (BOUNDED_SYSTEMATIC_PERTURBATION, INDEPENDENT_BLOCKS, KNOWN_COVARIANCE, LINEAR_MODEL,
                            NO_SYSTEMATIC_PERTURBATION, ZERO_MEAN_NOISE, AddEvidence, AddPartition, AdmissionQuery,
                            BunnyNet, CoverageSpec, Disposition, EvidenceBlock, MergePartitions)
from ralph.bunnynet.contracts import BiasModel
from ralph.bunnynet.provenance import BlockProvenance
from ralph.contracts import TerminalRewards
from ralph.controller import AcquisitionProblem, Belief, PlanningOracle
from ralph.decision import MAX_NODES, PlanningExhausted, plan
from ralph.evidence import Candidate

ASSUMPTIONS = (LINEAR_MODEL, KNOWN_COVARIANCE, ZERO_MEAN_NOISE, INDEPENDENT_BLOCKS, NO_SYSTEMATIC_PERTURBATION,
               BOUNDED_SYSTEMATIC_PERTURBATION)
CLEAN = BlockProvenance(clean=True)
COVERAGE = CoverageSpec("CHEBYSHEV", F(1, 4))


def median_seconds(fn, repeats: int) -> float:
    times = []
    for _ in range(repeats):
        t = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t)
    return statistics.median(times)


def peak_kib(fn) -> float:
    tracemalloc.start()
    tracemalloc.reset_peak()
    fn()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return round(peak / 1024, 1)


def max_bits(stats) -> int:
    vals = [x for row in stats.W for x in row] + list(stats.c) + [stats.q]
    return max(max(abs(v.numerator).bit_length(), v.denominator.bit_length()) for v in vals)


def unit(d: int, k: int = 0) -> tuple:
    return tuple(1 if j == k else 0 for j in range(d))


def exact_state(dims=(1, 2, 4, 8), counts=(1, 8, 64)) -> list:
    rows = []
    for d in dims:
        for n in counts:
            bn = BunnyNet(d, assumptions=ASSUMPTIONS)
            bn.apply(AddPartition("p"))
            empty = bn.state.representation_bytes()
            add_times = []
            for i in range(n):
                row = tuple(((i + 1) * (j + 2)) % 7 - 3 + (1 if j == i % d else 0) for j in range(d))
                block = EvidenceBlock(f"b{i}", "s", (row,), ((1 + i % 3,),), (F(i, 3),))
                t = time.perf_counter()
                out = bn.apply(AddEvidence("p", block, CLEAN))
                add_times.append(time.perf_counter() - t)
                assert out.disposition is Disposition.COMMITTED, out
            query = AdmissionQuery("identity", unit(d), 10, COVERAGE)
            rep = bn.assess(query)
            res = dict(rep.resources)
            rows.append(dict(d=d, n=n, representation_bytes=bn.state.representation_bytes(), empty_bytes=empty,
                             core_scalars=bn.state.statistical_core_scalars(),
                             core_max_bits=max_bits(bn.state.combined()), disposition=rep.disposition.value,
                             assess_operations=res.get("operations"), assess_max_bits=res.get("max_rational_bits"),
                             assess_transient_bits=res.get("max_transient_bits"),
                             add_ms_median=round(1e3 * statistics.median(add_times), 3),
                             assess_ms_median=round(1e3 * median_seconds(lambda: bn.assess(query), 7), 3),
                             assess_peak_kib=peak_kib(lambda: bn.assess(query))))
    return rows


def partitions(counts=(1, 2, 4, 8, 16)) -> list:
    rows = []
    bias = BiasModel(((1,),), F(1, 10), "synthetic per-read offset bound (cost fixture)")
    for P in counts:
        bn = BunnyNet(2, assumptions=ASSUMPTIONS)
        for k in range(P):
            bn.apply(AddPartition(f"p{k}"))
            for i in range(2):
                block = EvidenceBlock(f"b{k}_{i}", f"s{k}", ((1, i),), ((2,),), (F(k + i, 2),))
                assert bn.apply(AddEvidence(f"p{k}", block, BlockProvenance(bias=bias))).disposition is Disposition.COMMITTED
        query = AdmissionQuery("identity", (1, 0), 10, COVERAGE)
        rep = bn.assess(query)
        res = dict(rep.resources)
        row = dict(partitions=P, blocks=2 * P, representation_bytes=bn.state.representation_bytes(),
                   core_scalars=bn.state.statistical_core_scalars(), partition_terms=len(rep.partition_terms),
                   disposition=rep.disposition.value, radius_upper=float(rep.radius_upper),
                   assess_operations=res.get("operations"),
                   assess_ms_median=round(1e3 * median_seconds(lambda: bn.assess(query), 7), 3),
                   assess_peak_kib=peak_kib(lambda: bn.assess(query)))
        # Merge everything into one partition, in order; report what revocability the merges give up.
        lost, merge_times, name = [], [], "p0"
        for k in range(1, P):
            new = f"m{k}"
            t = time.perf_counter()
            prop = bn.propose(MergePartitions(name, f"p{k}", new))
            out = bn.commit(prop)
            merge_times.append(time.perf_counter() - t)
            assert out.disposition is Disposition.COMMITTED, out
            lost.extend(dict(prop.outcome.details).get("revocation_lost", ()))
            name = new
        merged = bn.assess(query)
        row.update(merged_bytes=bn.state.representation_bytes(), merged_core_scalars=bn.state.statistical_core_scalars(),
                   merged_radius_upper=float(merged.radius_upper), revocation_lost=len(set(lost)),
                   merge_ms_median=round(1e3 * statistics.median(merge_times), 3) if merge_times else None)
        rows.append(row)
    return rows


def numerical(dims=(2, 8, 32), counts=(1, 64, 1024)) -> list:
    import numpy as np
    from ralph.bunnynet.numerical import SquareRootState
    rng = np.random.default_rng(5)
    rows = []
    for d in dims:
        for n in counts:
            st = SquareRootState(d)
            times = []
            for _ in range(n):
                row = rng.standard_normal((1, d + 1))  # one whitened row [x, z]
                t = time.perf_counter()
                st.add_whitened(row, 1)
                times.append(time.perf_counter() - t)
            target = [1.0] + [0.0] * (d - 1)
            rows.append(dict(d=d, n=n, nbytes=st.nbytes(), add_us_median=round(1e6 * statistics.median(times), 2),
                             estimate_us_median=round(1e6 * median_seconds(lambda: st.estimate(target), 15), 2)))
    return rows


def acquisition_problem(m: int):
    # One coordinate, a clean prior read of variance 4 and m candidate reads with variances 2, 3, ...;
    # odd-numbered reads fail with probability 1/4 (explicit outcome model). u_max = 2 needs V <= 1.
    bn = BunnyNet(1, assumptions=ASSUMPTIONS)
    bn.apply(AddPartition("lab"))
    bn.apply(AddEvidence("lab", EvidenceBlock("prior", "lab", ((1,),), ((4,),), (0,)), CLEAN))
    cands = tuple(Candidate(f"c{i}", f"src{i}", "lab", ((1,),), ((i + 2,),), F(1, 50), CLEAN,
                            F(1) if i % 2 == 0 else F(3, 4)) for i in range(m))
    query = AdmissionQuery("identity", (1,), 2, COVERAGE)
    return AcquisitionProblem(PlanningOracle(bn.state, cands, query), TerminalRewards(commit=1, abstain=0), m)


def controller(max_m: int = 12) -> list:
    rows = []
    for m in range(1, max_m + 1):
        row = dict(candidates=m)
        try:
            pr = acquisition_problem(m)
            t = time.perf_counter()
            p = plan(pr, Belief())
            row.update(status="PLANNED", value=str(p.value), nodes=p.nodes, plan_ms=round(1e3 * (time.perf_counter() - t), 2),
                       plan_peak_kib=peak_kib(lambda: plan(acquisition_problem(m), Belief())))
            greedy = plan(acquisition_problem(m), Belief(), depth=1)
            row.update(greedy_value=str(greedy.value), greedy_nodes=greedy.nodes)
        except PlanningExhausted as exc:
            row.update(status="RESOURCE_EXHAUSTED", node_limit=exc.limit, observed=exc.observed)
            rows.append(row)
            break
        rows.append(row)
    return rows


def observer(samples: int = 24) -> dict:
    try:
        import torch
        from elpis_tower.architectures.hybrid import Tower
        from elpis_tower.config import Geometry
        from elpis_tower.runtime.session import Session
    except ImportError as exc:
        return dict(status="NOT_RUN", reason=f"{type(exc).__name__}: {exc}")
    from ralph.integration.tower_contract import copy_trace
    from ralph.integration.tower_shadow import ShadowObserver
    torch.set_num_threads(1)
    torch.manual_seed(7)
    g = Geometry(dim=16, layers=1, heads=2, key=4, value=4, conv=2, local_width=32, expert_width=16, chunk=8)
    m = Tower(g, mode="DENSE_ACTIVE", target=300000, seed=3).eval()
    archive = (torch.arange(12 * 32).reshape(1, -1) * 7) % 89 + 33
    query = torch.tensor([[41, 42, 43, 44, 45, 46, 47, 48, 49]])
    rows = []
    for hops in (1, 3, 8):
        obs = ShadowObserver(limit=samples)
        cycle, observe, sizes, peaks = [], [], [], []
        with torch.no_grad():
            s = Session(m, archive, query, capacity=1048576, hops=hops, instruction_positions=32)
            for i in range(samples):
                t = time.perf_counter()
                s.consume(torch.tensor([[s.pred]]), "GENERATED")
                cycle.append(time.perf_counter() - t)
                t = time.perf_counter()
                rec = obs.observe(s, str(i))
                observe.append(time.perf_counter() - t)
                sizes.append(rec.nbytes())
                if i < 4:
                    peaks.append(peak_kib(lambda: copy_trace(s)))
            s.close()
        rows.append(dict(hops=hops, cycle_ms_median=round(1e3 * statistics.median(cycle), 3),
                         observe_ms_median=round(1e3 * statistics.median(observe), 3),
                         overhead_ratio=round(statistics.median(observe) / statistics.median(cycle), 4),
                         record_bytes_max=max(sizes), observe_peak_kib=max(peaks)))
    bounded = []
    for limit in (8, 64):
        obs = ShadowObserver(limit=limit)
        with torch.no_grad():
            s = Session(m, archive, query, capacity=1048576, hops=3, instruction_positions=32)
            for i in range(100):
                s.consume(torch.tensor([[s.pred]]), "GENERATED")
                obs.observe(s, str(i))
            s.close()
        sm = obs.summary()
        bounded.append(dict(limit=limit, observed=sm["observed"], retained=sm["retained"], dropped=sm["dropped"],
                            retained_bytes=sm["nbytes"]))
    return dict(status="RUN", per_hops=rows, retention=bounded, parameters_added=0)


def markdown(doc: dict) -> str:
    out = ["#### Exact state (one partition, clean scalar blocks)", "",
           "| d | blocks n | state bytes | core scalars | core max bits | assess ops | assess ms | assess peak KiB | add ms |",
           "|---|---|---|---|---|---|---|---|---|"]
    out += [f"| {r['d']} | {r['n']} | {r['representation_bytes']} | {r['core_scalars']} | {r['core_max_bits']} | "
            f"{r['assess_operations']} | {r['assess_ms_median']} | {r['assess_peak_kib']} | {r['add_ms_median']} |"
            for r in doc["exact_state"]]
    out += ["", "#### Partition growth and merging (d = 2, two bias-bounded blocks per partition)", "",
            "| partitions | state bytes | core scalars | assess ops | assess ms | radius | merged bytes | merged core | merged radius | sources no longer revocable |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    out += [f"| {r['partitions']} | {r['representation_bytes']} | {r['core_scalars']} | {r['assess_operations']} | "
            f"{r['assess_ms_median']} | {r['radius_upper']:.4f} | {r['merged_bytes']} | {r['merged_core_scalars']} | "
            f"{r['merged_radius_upper']:.4f} | {r['revocation_lost']} |" for r in doc["partitions"]]
    out += ["", "#### Float64 square-root state", "", "| d | rows n | bytes | add µs | estimate µs |", "|---|---|---|---|---|"]
    out += [f"| {r['d']} | {r['n']} | {r['nbytes']} | {r['add_us_median']} | {r['estimate_us_median']} |"
            for r in doc["numerical"]]
    out += ["", "#### Controller (exact plan versus one-step lookahead)", "",
            "| candidates | status | exact nodes | exact ms | exact peak KiB | value | one-step nodes | one-step value |",
            "|---|---|---|---|---|---|---|---|"]
    for r in doc["controller"]:
        if r["status"] == "PLANNED":
            out.append(f"| {r['candidates']} | PLANNED | {r['nodes']} | {r['plan_ms']} | {r['plan_peak_kib']} | {r['value']} | "
                       f"{r['greedy_nodes']} | {r['greedy_value']} |")
        else:
            out.append(f"| {r['candidates']} | RESOURCE_EXHAUSTED at {r['observed']} > {r['node_limit']} nodes | | | | | | |")
    ob = doc["observer"]
    if ob["status"] == "RUN":
        out += ["", "#### Shadow observer on the Tower (24 decode cycles per row)", "",
                "| hops | Tower cycle ms | observe ms | ratio | record bytes (max) | observe peak KiB |", "|---|---|---|---|---|---|"]
        out += [f"| {r['hops']} | {r['cycle_ms_median']} | {r['observe_ms_median']} | {r['overhead_ratio']} | "
                f"{r['record_bytes_max']} | {r['observe_peak_kib']} |" for r in ob["per_hops"]]
        out += ["", "| limit | observed | retained | dropped | retained bytes |", "|---|---|---|---|---|"]
        out += [f"| {r['limit']} | {r['observed']} | {r['retained']} | {r['dropped']} | {r['retained_bytes']} |"
                for r in ob["retention"]]
    else:
        out += ["", f"Observer section: {ob['status']} ({ob['reason']})."]
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    ap.add_argument("--markdown", action="store_true")
    args = ap.parse_args()
    doc = dict(phase="R9E", check="BN-C20", python=sys.version.split()[0], platform=platform.platform(),
               node_bound=MAX_NODES, exact_state=exact_state(), partitions=partitions(), numerical=numerical(),
               controller=controller(), observer=observer(),
               scope="single run, CPU, one thread; times are medians and machine-dependent; no timing is asserted")
    text = json.dumps(doc, indent=2, sort_keys=True)
    if args.out:
        with open(args.out, "w") as fh:
            fh.write(text + "\n")
    print(markdown(doc) if args.markdown else text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
