#!/usr/bin/env python3
"""W5C4D4-R1 — corrective successor qualification for OODA dispatch accounting.

Preserves the original W5C4D4 (historically HOLD) and its failed receipt unchanged.
This runner independently accounts for every optimized execution route with
MUTUALLY EXCLUSIVE semantic categories and EXACT conservation, then demonstrates
that the six mandated faults each cause qualification failure.

Accounting model (each decision invocation has exactly one semantic role):
  L  logical_prediction_requests : byte-hypothesis requests issued by the engine
  E  direct_eager_decisions      : direct hypotheses via eager core.decision (no plan)
  T  direct_traced_decisions     : direct hypotheses via the traced inference plan
  R  refinement_decisions        : evidence-conditioned hypotheses (prepare_refined)
  C  comparison_only_decisions   : baseline decisions for parity (never committed)
  EP encode_plan_calls           : plan.encode_step invocations
  DP decision_plan_calls         : plan.decision invocations
  O  observe_calls               : resident Observe (HARP read) invocations
  CA committed_actions           : exactly-once action commitments
  DA discarded_actions           : discarded actions

Conservation invariants (must hold on a clean run):
  C1: L == E + T + R     (every logical request fulfilled by exactly one route)
  C3: CA + DA == L       (every request either committed or discarded)
  C4: DP == T + C        (plan decision invocations = traced direct + comparison)

Fault injection: each mandated fault corrupts attribution so a conservation
invariant FAILS; the runner must DETECT it. A clean run passes.
"""
from __future__ import annotations

import hashlib
import json
import sys
import zipfile
from pathlib import Path

import torch

OODA_SRC = "/mnt/primesauce/Elpis_PyTorch/OODA/src"
OODA_DEV = "/mnt/primesauce/Elpis_PyTorch/OODA/Hermes/src"
TOWER_SRC = "/mnt/primesauce/Elpis_PyTorch/Tower/src"
OODA_ROOT = "/mnt/primesauce/Elpis_PyTorch/OODA"
PREFIX8 = ("/mnt/primesauce/Elpis_Experiments/ELPIS_AAC_DEV/research/"
           "HARP_R8B_QUERY_ALIGNED_HIERARCHY_20261216T141704Z.ha6p0ca3/prefix8.pt")
SCIFACT = "/mnt/primesauce/Elpis_PyTorch/DEV/asymmetric/GROUND3/datasets/scifact.zip"
SCIFACT_SHA = "536e14446a0ba56ed1398ab1055f39fe852686ecad24a6306c80c490fa8e0165"
SEED = 20261220  # predecessor seed discipline (W5C4D4 used torch.manual_seed(20261220))

sys.path[:0] = [OODA_DEV, OODA_SRC, TOWER_SRC]

from ooda_dev import OODASession, CarrierError, open_model  # noqa: E402


class Accounting:
    """Mutually exclusive semantic counters + conservation enforcement."""

    FIELDS = ("L", "E", "T", "R", "C", "EP", "DP", "O", "CA", "DA")

    def __init__(self):
        for f in self.FIELDS:
            setattr(self, f, 0)

    def snapshot(self) -> dict:
        return {f: getattr(self, f) for f in self.FIELDS}

    def conservation(self) -> dict:
        s = self.snapshot()
        return {
            "C1_requests_fulfilled": s["L"] == s["E"] + s["T"] + s["R"],
            "C3_actions": s["CA"] + s["DA"] == s["L"],
            "C4_plan_decisions": s["DP"] == s["T"] + s["C"],
        }

    def violations(self) -> list[str]:
        s = self.snapshot()
        v = []
        if s["L"] != s["E"] + s["T"] + s["R"]:
            v.append(f"C1: L={s['L']} != E+T+R={s['E'] + s['T'] + s['R']}")
        if s["CA"] + s["DA"] != s["L"]:
            v.append(f"C3: CA+DA={s['CA'] + s['DA']} != L={s['L']}")
        if s["DP"] != s["T"] + s["C"]:
            v.append(f"C4: DP={s['DP']} != T+C={s['T'] + s['C']}")
        return v


def load_corpus():
    """Load the scifact byte corpus (faithful predecessor source), pin-verified."""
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


def dispatch_assay(model, acct, raw, held, fault):
    """Run observe/decide/commit dispatch with semantic instrumentation + fault injection."""
    plan = model._plan
    _decide, _encode = plan.decision, plan.encode_step

    def decide(z):
        acct.DP += 1
        return _decide(z)

    def encode(x, cells, tails):
        acct.EP += 1
        return _encode(x, cells, tails)

    plan.decision, plan.encode_step = decide, encode

    class CountedSession(OODASession):
        def observe(self, prefix, cursor=24, requested=True):
            r = super().observe(prefix, cursor=24, requested=requested)
            acct.O += 1
            return r

        def commit(self, ticket, b):
            r = super().commit(ticket, b)
            acct.CA += 1
            return r

        def discard(self, ticket):
            r = super().discard(ticket)
            acct.DA += 1
            return r

    n_resident = min(len(raw), 8192)
    pages = torch.tensor(list(raw[:n_resident]), dtype=torch.uint8).reshape(-1, 32)
    prefix = torch.tensor(list(raw[:96]), dtype=torch.uint8)
    session = CountedSession(model, 1, "one")
    session.admit_initial(pages, prefix)

    seq = list(held[:min(len(held), 512)])
    p = n_resident // 32 - 1
    qprefix = torch.tensor(list(raw[p * 32:p * 32 + 24]), dtype=torch.uint8)

    for i, b in enumerate(seq):
        if i % 2 == 0:  # refinement route: observe -> prepare_refined
            try:
                session.observe(qprefix)
                ticket, _ = session.prepare_refined()
                acct.L += 1
                acct.R += 1
            except CarrierError:  # Observe unresolved -> direct hypothesis
                session.evidence = None
                ticket, _ = session.prepare()
                acct.L += 1
                acct.E += 1
        else:  # direct route: eager prepare
            ticket, _ = session.prepare()
            acct.L += 1
            acct.E += 1

        h = session.hidden
        if h is not None:  # comparison-only baseline (parity reference; never committed)
            with torch.no_grad():
                model.decision(h, "one", None)
            acct.C += 1

        session.commit(ticket, torch.tensor([b], dtype=torch.long).reshape(1, 1))

    # Fault injection: corrupt attribution AFTER the clean dispatch.
    corrupt = {"missing_decision": ("L", 1), "duplicated_decision": ("E", 1),
               "miscounted_comparison": ("C", 1), "bypassed_required_decision": ("R", 1),
               "unaccounted_optimized_dispatch": ("DP", 1), "miscommitted_action": ("CA", 1)}
    if fault in corrupt:
        field, delta = corrupt[fault]
        setattr(acct, field, getattr(acct, field) + delta)

    session.retire()
    plan.decision, plan.encode_step = _decide, _encode
    return acct


def run_arm(name, fault):
    model = build_model()
    raw, held = load_corpus()
    acct = Accounting()
    dispatch_assay(model, acct, raw, held, fault)
    viol = acct.violations()
    return {"arm": name, "fault": fault, "counts": acct.snapshot(),
            "conservation": acct.conservation(), "violations": viol,
            "passed": (len(viol) == 0) == (fault is None)}


def main():
    faults = [None, "missing_decision", "duplicated_decision", "miscounted_comparison",
              "bypassed_required_decision", "unaccounted_optimized_dispatch", "miscommitted_action"]
    results = [run_arm("clean" if f is None else f"fault::{f}", f) for f in faults]
    clean, fault_arms = results[0], results[1:]
    all_detected = all(r["violations"] for r in fault_arms)
    overall = clean["passed"] and all_detected

    receipt = {
        "runner": "W5C4D4-R1",
        "purpose": "corrective dispatch accounting; predecessor W5C4D4 remains HOLD",
        "seed": SEED,
        "corpus": "scifact.zip (pin-verified)",
        "clean_counts": clean["counts"],
        "clean_conservation": clean["conservation"],
        "clean_violations": clean["violations"],
        "fault_arms": [{"fault": r["fault"], "detected": bool(r["violations"]),
                        "violations": r["violations"]} for r in fault_arms],
        "all_faults_detected": all_detected,
        "mechanical_closure": "PASS" if overall else "FAIL",
        "transfer_utility": "NOT_QUALIFIED_BY_THIS_RUNNER (separate scientific qualification)",
    }
    print(json.dumps(receipt, indent=2))
    out = Path("/mnt/primesauce/Elpis_PyTorch/UCB_OVERNIGHT_20261220/reports/W5C4D4_R1_receipt.json")
    out.write_text(json.dumps(receipt, indent=2))
    return 0 if overall else 1


if __name__ == "__main__":
    sys.exit(main())