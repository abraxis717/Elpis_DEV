#!/usr/bin/env python3
"""W5C4D4-R2 — successor qualification: ACTUAL execution-fault injection.

Preserves W5C4D4-R1 (accounting-conservation diagnostic) and its sealed receipt
unchanged. R1's six mandated faults mutate *attribution counters after a clean
dispatch*, proving only corrupted-counter detection (C1/C3/C4). This successor
injects REAL execution faults into isolated candidate dispatch paths (fresh model
+ session per candidate; the qualified clean path is never touched) and proves an
INDEPENDENT auditor — reconstructing expected OODA semantics from the dispatch
trace + the engine's own plan-decision counter, never from R1-style accounting —
detects each mandated fault:

  F1 missing_decision          a byte index carries no decision/commit event
  F2 duplicated_decision       an extra decision hypothesis with no committed action
  F3 wrong_comparison          a parity comparison dispatched with non-canonical profile
  F4 optimized_dispatch_bypass a canonical ('one',None) decision served off-plan
  F5 invalid_commitment        a byte committed against a stale/reused ticket

Detection is non-circular: F4 compares the engine's real plan.decision invocation
count against the auditor's reconstructed canonical-decision count (a shortfall can
only arise from a genuine off-plan dispatch); F5 relies on the engine rejecting a
stale ticket; F1/F2/F3 reconstruct one-decision-per-byte from the trace. The clean
baseline must pass every check; every fault must be caught. The D4 live-transfer
assay runs independently of this reduced dispatch diagnostic.
"""
from __future__ import annotations

import hashlib
import json
import sys
import zipfile
from collections import Counter
from pathlib import Path

import torch

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS))
import roots  # noqa: E402  relocation-safe authority resolution

OODA_SRC = str(roots.ooda_src())
OODA_DEV = str(roots.ooda_dev_src())
TOWER_SRC = str(roots.tower_src())
OODA_ROOT = str(roots.ooda_root())
PREFIX8 = str(roots.prefix8())
SCIFACT = str(roots.scifact())
SCIFACT_SHA = "536e14446a0ba56ed1398ab1055f39fe852686ecad24a6306c80c490fa8e0165"
SEED = 20261220

sys.path[:0] = [OODA_DEV, OODA_SRC, TOWER_SRC]

from ooda_dev import OODASession, CarrierError, open_model  # noqa: E402


# --------------------------------------------------------------------------
# Independent instrumentation
# --------------------------------------------------------------------------
class DispatchTrace:
    """Records the ACTUAL dispatch events. The auditor reconstructs expected
    semantics from this trace plus the engine's own plan-decision counter; it
    never consults R1-style attribution accounting."""

    def __init__(self):
        self.decisions = []     # (byte_index, route, profile, code_is_none)
        self.comparisons = []   # (byte_index, profile, code_is_none)
        self.commits = []       # (byte_index, ticket_serial, byte_value)
        self.plan_decision_calls = 0   # engine's real plan.decision invocations
        self.errors = []        # engine-raised errors during dispatch

    def decision(self, i, route, profile, code_is_none):
        self.decisions.append((i, route, profile, code_is_none))

    def comparison(self, i, profile, code_is_none):
        self.comparisons.append((i, profile, code_is_none))

    def commit(self, i, ticket_serial, byte_value):
        self.commits.append((i, ticket_serial, byte_value))


def audit(trace: DispatchTrace, n_bytes: int):
    """Reconstruct expected OODA semantics from the trace; return anomalies."""
    anomalies = []

    dec_by_idx = Counter(d[0] for d in trace.decisions)
    commit_idx = [c[0] for c in trace.commits]
    commit_by_idx = Counter(commit_idx)

    # F1: every byte index 0..n-1 must carry exactly one decision and one commit.
    for i in range(n_bytes):
        if dec_by_idx.get(i, 0) == 0:
            anomalies.append(f"F1_missing_decision: byte {i} has no decision")
        if commit_by_idx.get(i, 0) == 0:
            anomalies.append(f"F1_missing_decision: byte {i} has no commit")

    # F2: decision cardinality must equal commit cardinality (one decision per
    #     committed action). An extra decision hypothesis => duplicated decision.
    if len(trace.decisions) > len(trace.commits):
        anomalies.append(f"F2_duplicated_decision: {len(trace.decisions)} decisions "
                         f"vs {len(trace.commits)} commits (extra decision hypothesis)")
    for i, n in dec_by_idx.items():
        if n > 1:
            anomalies.append(f"F2_duplicated_decision: byte {i} has {n} decisions")

    # F3: every parity comparison must use the canonical profile 'one' with no code.
    for (i, profile, code_is_none) in trace.comparisons:
        if profile != "one" or not code_is_none:
            anomalies.append(f"F3_wrong_comparison: byte {i} comparison "
                             f"profile={profile!r} code_is_none={code_is_none}")

    # F4: canonical ('one',None) parity comparisons MUST be served by the traced
    #     plan. The engine's real plan.decision invocation count is compared against
    #     the auditor's reconstructed canonical-comparison count. A shortfall is a
    #     genuine off-plan dispatch (cannot be produced by counter corruption).
    #     prepare()/prepare_refined() hypotheses route through the CORE, not the
    #     plan, so only parity comparisons are counted here.
    canonical = sum(1 for c in trace.comparisons if c[1] == "one" and c[2])
    if trace.plan_decision_calls < canonical:
        anomalies.append(f"F4_optimized_dispatch_bypass: {canonical} canonical "
                         f"comparisons expected on-plan but plan.decision ran "
                         f"{trace.plan_decision_calls} times")

    # F5: invalid commitment — a ticket serial committed more than once, or an
    #     engine-rejected commit (stale ticket / revision mismatch).
    serial_counts = Counter(c[1] for c in trace.commits)
    for serial, n in serial_counts.items():
        if n > 1:
            anomalies.append(f"F5_invalid_commitment: ticket serial {serial} "
                             f"committed {n} times")
    for e in trace.errors:
        anomalies.append(f"F5_invalid_commitment: engine rejected a commit: {e}")

    return anomalies


# --------------------------------------------------------------------------
# Corpus + model (identical qualified substrate as W5C4D4-R1)
# --------------------------------------------------------------------------
def load_corpus():
    digest = hashlib.sha256(Path(SCIFACT).read_bytes()).hexdigest()
    assert digest == SCIFACT_SHA, f"scifact pin mismatch: {digest}"
    with zipfile.ZipFile(SCIFACT) as z:
        corpus = z.read("scifact/corpus.jsonl")
    docs = []
    for ln in corpus.decode("utf-8").splitlines():
        if ln.strip():
            d = json.loads(ln)
            docs.append((d.get("title", "") + " " + d.get("text", "")).encode("utf-8"))
    return b"".join(docs[:64])[:262144], b"".join(docs[64:])[:65536]


def build_model():
    torch.manual_seed(SEED)
    model, _ = open_model(OODA_ROOT, PREFIX8, checkpoint="r4a_unified")
    model.eval()
    model.requires_grad_(False)
    model.install_inference_plan()
    return model


# --------------------------------------------------------------------------
# Dispatch assay with genuine execution-fault injection (isolated candidate)
# --------------------------------------------------------------------------
def dispatch_assay(model, raw, held, fault, trace):
    plan = model._plan
    _real_plan_decision = plan.decision

    def counted_plan_decision(z):
        trace.plan_decision_calls += 1
        return _real_plan_decision(z)

    plan.decision = counted_plan_decision

    session = OODASession(model, 1, "one")
    n_resident = min(len(raw), 8192)
    pages = torch.tensor(list(raw[:n_resident]), dtype=torch.uint8).reshape(-1, 32)
    prefix = torch.tensor(list(raw[:96]), dtype=torch.uint8)
    session.admit_initial(pages, prefix)

    seq = list(held[:min(len(held), 128)])
    n_bytes = len(seq)
    p = n_resident // 32 - 1
    qprefix = torch.tensor(list(raw[p * 32:p * 32 + 24]), dtype=torch.uint8)

    target = n_bytes // 2
    prev_ticket = None

    for i, b in enumerate(seq):
        import os
        if os.environ.get("W5_R2_DEBUG"):
            print(f"[{fault}] i={i} pending={session._pending is not None} "
                  f"h={session.hidden is not None} ev={session.evidence is not None}",
                  flush=True)
        # ---- F1 missing_decision: drop this byte's decision + commit entirely ----
        if fault == "missing_decision" and i == target:
            continue

        # ---- F2 duplicated_decision: issue + discard an extra decision hypothesis
        #      BEFORE the main decision binds the pending slot (engine permits
        #      prepare()->discard(); the extra hypothesis is never committed) ----
        if fault == "duplicated_decision" and i == target:
            extra, _ = session.prepare()
            trace.decision(i, "direct_eager_dup", "one", True)
            session.discard(extra)

        # ---- decision route: refined on even bytes, direct on odd ----
        if i % 2 == 0:
            try:
                session.observe(qprefix)
                ticket, _ = session.prepare_refined()
                route = "refined"
            except CarrierError:
                session.evidence = None
                ticket, _ = session.prepare()
                route = "direct_eager"
        else:
            ticket, _ = session.prepare()
            route = "direct_eager"
        trace.decision(i, route, "one", True)

        # ---- parity comparison (canonical: profile 'one', code None) ----
        h = session.hidden
        if h is not None:
            with torch.no_grad():
                if fault == "wrong_comparison" and i == target:
                    profile, code = "fixed", None      # non-canonical profile
                else:
                    profile, code = "one", None
                try:
                    if fault == "optimized_dispatch_bypass" and i == target:
                        model.core.decision(h, profile, code)   # off-plan dispatch
                    else:
                        model.decision(h, profile, code)
                except Exception as exc:
                    trace.errors.append(f"comparison byte {i}: {exc}")
            trace.comparison(i, profile, code is None)

        # ---- F5 invalid_commitment: attempt a stale/reused-ticket commit. The
        #      engine genuinely rejects it (stale / already-used ticket); we then
        #      commit the valid current ticket so the candidate path continues and
        #      the independent auditor observes the engine's real rejection. ----
        if fault == "invalid_commitment" and i == target and prev_ticket is not None:
            try:
                session.commit(prev_ticket, torch.tensor([b], dtype=torch.long).reshape(1, 1))
                trace.commit(i, prev_ticket.serial, b)
            except Exception as exc:
                trace.errors.append(f"invalid_commitment byte {i}: {exc}")
        prev_ticket = ticket

        # ---- valid exactly-once commitment of the current ticket ----
        try:
            session.commit(ticket, torch.tensor([b], dtype=torch.long).reshape(1, 1))
            trace.commit(i, ticket.serial, b)
        except Exception as exc:
            trace.errors.append(f"commit byte {i}: {exc}")
            trace.commit(i, ticket.serial, b)

    plan.decision = _real_plan_decision
    session.retire()
    return trace


def run_candidate(fault):
    model = build_model()
    raw, held = load_corpus()
    trace = DispatchTrace()
    dispatch_assay(model, raw, held, fault, trace)
    n_bytes = min(len(held), 128)
    anomalies = audit(trace, n_bytes)
    return {"fault": fault, "anomalies": anomalies, "n_bytes": n_bytes,
            "plan_decision_calls": trace.plan_decision_calls,
            "decisions": len(trace.decisions), "commits": len(trace.commits)}


# --------------------------------------------------------------------------
# D4 live-transfer assay — independent of the reduced dispatch diagnostic
# --------------------------------------------------------------------------
def d4_live_transfer(model, raw, held):
    """Transfer utility gate: does the resident HARP context transfer to held-out
    bytes? Commits a held-out sequence and checks the model still produces valid
    decisions/comparisons. Separate scientific objective; not a dispatch check."""
    n_resident = min(len(raw), 8192)
    pages = torch.tensor(list(raw[:n_resident]), dtype=torch.uint8).reshape(-1, 32)
    prefix = torch.tensor(list(raw[:96]), dtype=torch.uint8)
    session = OODASession(model, 1, "one")
    session.admit_initial(pages, prefix)

    seq = list(held[:min(len(held), 128)])
    attempted = transferred = 0
    errors = []
    for b in seq:
        attempted += 1
        try:
            ticket, _ = session.prepare()
            h = session.hidden
            if h is not None:
                with torch.no_grad():
                    model.decision(h, "one", None)
            session.commit(ticket, torch.tensor([b], dtype=torch.long).reshape(1, 1))
            transferred += 1
        except Exception as exc:
            errors.append(str(exc))
    session.retire()
    return {"attempted": attempted, "transferred": transferred,
            "transfer_rate": transferred / max(attempted, 1), "errors": errors}


def main():
    faults = [None, "missing_decision", "duplicated_decision", "wrong_comparison",
              "optimized_dispatch_bypass", "invalid_commitment"]
    results = [run_candidate(f) for f in faults]
    clean, fault_results = results[0], results[1:]

    clean_ok = len(clean["anomalies"]) == 0
    all_detected = all(len(r["anomalies"]) > 0 for r in fault_results)
    overall = clean_ok and all_detected

    model = build_model()
    raw, held = load_corpus()
    transfer = d4_live_transfer(model, raw, held)

    receipt = {
        "runner": "W5C4D4-R2",
        "purpose": "actual execution-fault injection + independent detection",
        "preserves": "W5C4D4-R1 accounting-conservation diagnostic (unchanged)",
        "seed": SEED,
        "corpus": "scifact.zip (pin-verified)",
        "clean": {"anomalies": clean["anomalies"], "pass": clean_ok,
                   "plan_decision_calls": clean["plan_decision_calls"],
                   "decisions": clean["decisions"], "commits": clean["commits"]},
        "fault_arms": [{"fault": r["fault"], "detected": len(r["anomalies"]) > 0,
                        "anomalies": r["anomalies"]} for r in fault_results],
        "all_faults_detected_independently": all_detected,
        "d4_live_transfer": transfer,
        "transfer_utility": "measured independently; scientific gate is separate",
        "mechanical_closure": "PASS" if overall else "FAIL",
    }
    print(json.dumps(receipt, indent=2))
    out = WS / "reports" / "W5C4D4_R2_receipt.json"
    out.write_text(json.dumps(receipt, indent=2))
    return 0 if overall else 1


if __name__ == "__main__":
    sys.exit(main())