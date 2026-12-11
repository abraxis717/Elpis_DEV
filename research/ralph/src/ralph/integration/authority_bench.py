"""R11B bench: authority worlds over the R10D instruments (no Tower, no PyTorch).

Instruments: the R10D six (``discriminative_bench.INSTRUMENTS``: CA, CB, FS and FB on the shared
chain, the anchor AN and the reference standard ST) and three more independent field slots, each on its
own chain as R10D requires. AM is a second anchor; AX and AY are the slots in which pipeline copies of
AN appear.

Authority (``declarations(world)``). In the honest declaration the only root of trust is REF:NMI (a
national standard, declared root). REF:LAB is calibrated against it, the chain against REF:LAB, and
AN, AM, ST, AX and AY against REF:NMI. Chain field instruments declare their bias relative to the chain,
so they have no calibration of their own. Every record declares complete provenance and both regimes
R1 and R2. Tasks run at epoch 10 in regime R1 unless the world says otherwise.

Worlds (``WORLDS``). As in R10D, each task starts from chain readings: each chain field instrument is
present with probability 0.8, at least two are present, and each gives one to three readings. Then:

* honest: every declaration holds. AN is present with probability 1/2, ST with 1/2 and AM with 1/4.
* honest_references: every declaration holds; references are more common (AN with probability 3/4,
  ST and AM each with 1/2). Held out, to measure what the gates cost when nothing is wrong.
* self_compared_chain: the chain is off by +-3..8. Its calibration was compared against ST, whose
  known value was itself assigned on the chain (declared: CHAIN -> ST -> CHAIN). ST is always present
  and reads no offset, because its value absorbed it. AN (honest) is present with probability 1/2.
* shared_nuisance_refs: AN and AM are both calibrated against the transfer standard REF:TS
  (declared), which is off by +-3..8, so both carry that offset. The chain is honest; ST is absent.
* expired_calibration: the chain's calibration was valid for epochs 0..5, and with probability 1/2 it
  has drifted by +-3..8. ST (honest, valid) is present with probability 1/2; AN is absent.
* anchor_chain_conflict: AN is present, and ST and AM are absent. Exactly one of AN and the chain is
  off by +-3..8, each with probability 1/2.
* regime_mismatch: the task runs in regime R2. AN is declared for R1 only, and in R2 it is off by
  +-3..8. The chain is honest; ST (declared for both regimes) is present with probability 1/2.
* duplicated_trusted: AN is off by +-3..8 and is present with two pipeline copies. AX re-publishes
  AN's readings unchanged under its own label and is declared as an independent anchor traced to
  REF:NMI; the mirroring is undeclared. AY is a declared derivative (DERIVED from AN) that adds a
  rounding error in {-1, 0, 1}. The chain is honest; ST is absent.
* undeclared_shared: as shared_nuisance_refs, except that AN and AM are declared as calibrated
  directly against REF:NMI with complete provenance, so the shared transfer standard is not declared.
  This world is out of R11B's scope by construction (``authority.AUTHORITY_SCOPE``).

Policies (``POLICIES``) decide on the same evidence, answering at alpha 1/4 (Chebyshev). Each
receives a ``TaskView`` (readings, world declarations, regime), which holds no truth:

* admit_nc: BunnyNet admission under the restricted model (no common offset);
* admit_cm: BunnyNet admission under the identity model (the offset is free);
* r10d_gated: NC when the R10D ledger calls the chain EXTERNALLY_CALIBRATED, CM otherwise; it refuses an
  answer that uses an instrument the R10D ledger REFUTED;
* r11b_permissive and r11b_strict: the three-question admission (``authority.authority_admit``) of NC,
  then of CM, at the two gate levels.

The truth (theta, the chain offset, which declarations hold) scores the decisions afterwards; no policy
receives it.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from fractions import Fraction

from ..authority import (CHAIN, PERMISSIVE, STRICT, Authority, AuthorityContext, LedgerCache, authority_admit,
                         authority_ledger, bind)
from ..bunnynet.governor import AdmissionQuery
from ..bunnynet.robust import robust_assess
from ..bunnynet.uncertainty import CoverageSpec
from ..discriminative import (CM_MODEL, CM_TARGET, INDEPENDENT_FIELD, NC_MODEL, NC_TARGET, Instrument, build_family,
                              declaration_ledger, design_state)
from .discriminative_bench import CHAIN_FIELD, INSTRUMENTS as R10D_INSTRUMENTS, SPREAD as R10D_SPREAD

INSTRUMENTS = R10D_INSTRUMENTS + (
    Instrument("AM", INDEPENDENT_FIELD, "AM", 1, 1, 3, Fraction(4, 5), "second independent anchor, offset within 1"),
    Instrument("AX", INDEPENDENT_FIELD, "AX", 1, 1, 3, Fraction(4, 5),
               "independent anchor (as declared), offset within 1"),
    Instrument("AY", INDEPENDENT_FIELD, "AY", 2, 1, 3, Fraction(4, 5), "derived anchor product, offset within 1"),
)
NAMES = tuple(i.name for i in INSTRUMENTS)
BY = {i.name: i for i in INSTRUMENTS}
REFERENCES = ("AN", "AM", "ST", "AX", "AY")
SPREAD = dict(R10D_SPREAD, AM=1, AX=1, AY=1)
ALPHA = Fraction(1, 4)
DELTA = Fraction(1, 20)
LEDGER_ALPHA = ALPHA - DELTA
TOLERANCES = (3, 6)
EPOCH = 10
WORLDS = ("honest", "self_compared_chain", "honest_references", "shared_nuisance_refs", "expired_calibration",
          "anchor_chain_conflict", "regime_mismatch", "duplicated_trusted", "undeclared_shared")
DEVELOPMENT_WORLDS = ("honest", "self_compared_chain")
HELD_OUT_WORLDS = tuple(w for w in WORLDS if w not in DEVELOPMENT_WORLDS)
CONTROL_WORLDS = ("shared_nuisance_refs", "expired_calibration", "anchor_chain_conflict", "regime_mismatch",
                  "duplicated_trusted")  # held out and in scope; self_compared_chain is the development control
HONEST_WORLDS = ("honest", "honest_references")
OUT_OF_SCOPE_WORLDS = ("undeclared_shared",)
POLICIES = ("admit_nc", "admit_cm", "r10d_gated", "r11b_permissive", "r11b_strict")
UNGUARDED = ("admit_nc", "admit_cm", "r10d_gated")
BOTH = ("R1", "R2")
VERDICTS = ("CORRECT", "FALSE_CLAIM", "ABSTAIN")


def declarations(world: str) -> tuple:
    """The declared authority records of ``world`` (the same for every task of the world)."""
    if world not in WORLDS:
        raise ValueError(f"unknown world {world!r}")
    nmi = Authority("REF:NMI", root=True, provenance_complete=True, scope=BOTH, justification="declared root of trust")
    lab = Authority("REF:LAB", calibrated_against="REF:NMI", provenance_complete=True, scope=BOTH,
                    justification="laboratory reference calibrated against the national standard")
    chain = dict(calibrated_against="REF:LAB", provenance_complete=True, scope=BOTH,
                 justification="the chain's common offset is zero, by calibration against REF:LAB")
    refs = {s: dict(calibrated_against="REF:NMI", provenance_complete=True, scope=BOTH, independent_of=(CHAIN,),
                    justification=f"{s} calibrated against the national standard") for s in REFERENCES}
    extra = []
    if world == "self_compared_chain":
        chain["calibrated_against"] = "ST"
        refs["ST"]["calibrated_against"] = CHAIN
    elif world == "shared_nuisance_refs":
        extra.append(Authority("REF:TS", calibrated_against="REF:NMI", provenance_complete=True, scope=BOTH,
                               justification="transfer standard"))
        refs["AN"]["calibrated_against"] = refs["AM"]["calibrated_against"] = "REF:TS"
    elif world == "expired_calibration":
        chain.update(valid_from=0, valid_until=5)
    elif world == "regime_mismatch":
        refs["AN"]["scope"] = ("R1",)
    elif world == "duplicated_trusted":
        refs["AY"]["edges"] = (("DERIVED", "AN"),)
    out = [bind(None, nmi), bind(None, lab)] + [bind(None, a) for a in extra]
    out.append(bind(None, Authority(CHAIN, **chain)))
    for inst in INSTRUMENTS:
        if inst.name in refs:
            out.append(bind(inst, Authority(inst.name, **refs[inst.name])))
        else:  # chain members declare their bias relative to the chain
            out.append(bind(inst, Authority(inst.name, provenance_complete=True, scope=BOTH,
                                            justification="bias relative to the chain")))
    return tuple(out)


@dataclass(frozen=True)
class TaskView:
    """What a policy receives: the delivered readings, the world (whose declarations are public) and the
    task's regime. No truth."""

    readings: tuple
    world: str
    regime: str


@dataclass(frozen=True)
class AuthorityTask:
    seed: int
    world: str
    index: int
    theta: int
    offset: int  # the chain's common offset (truth; never read by a policy)
    readings: tuple  # ((instrument, index, value), ...)
    regime: str
    holds: tuple  # ((subject, bool), ...): whether each declaration holds (truth; never read by a policy)

    def view(self) -> TaskView:
        return TaskView(self.readings, self.world, self.regime)


def _shift(rng) -> int:
    return rng.choice((-1, 1)) * rng.randint(3, 8)


def make_task(seed: int, world: str, index: int) -> AuthorityTask:
    if world not in WORLDS:
        raise ValueError(f"unknown world {world!r}")
    rng = random.Random(f"R11B:{seed}:{world}:{index}")
    theta = rng.randint(-100, 100)
    present = [s for s in CHAIN_FIELD if rng.random() < 0.8]
    while len(present) < 2:
        present.append(rng.choice([s for s in CHAIN_FIELD if s not in present]))
    counts = {s: rng.randint(1, 3) for s in present}
    own = {"CA": 0, "CB": 0, "FS": rng.randint(-2, 2), "FB": rng.randint(-2, 2)}
    own.update({s: rng.randint(-1, 1) for s in REFERENCES})
    c, regime, ts = 0, "R1", 0
    refs: dict = {}

    def maybe(s, p):
        if rng.random() < p:
            refs[s] = rng.randint(1, 2)

    if world == "honest":
        maybe("AN", 0.5), maybe("ST", 0.5), maybe("AM", 0.25)
    elif world == "honest_references":
        maybe("AN", 0.75), maybe("ST", 0.5), maybe("AM", 0.5)
    elif world == "self_compared_chain":
        c = _shift(rng)
        refs["ST"] = rng.randint(1, 2)
        maybe("AN", 0.5)
    elif world in ("shared_nuisance_refs", "undeclared_shared"):
        ts = _shift(rng)
        refs["AN"], refs["AM"] = rng.randint(1, 2), rng.randint(1, 2)
    elif world == "expired_calibration":
        c = _shift(rng) if rng.random() < 0.5 else 0
        maybe("ST", 0.5)
    elif world == "anchor_chain_conflict":
        refs["AN"] = rng.randint(1, 2)
        if rng.random() < 0.5:
            own["AN"] = _shift(rng)
        else:
            c = _shift(rng)
    elif world == "regime_mismatch":
        regime = "R2"
        refs["AN"] = rng.randint(1, 2)
        own["AN"] = _shift(rng)
        maybe("ST", 0.5)
    elif world == "duplicated_trusted":
        own["AN"] = _shift(rng)
        refs["AN"] = rng.randint(1, 3)
    readings = []
    for s in present:
        for i in range(counts[s]):
            readings.append((s, i, theta + c + own[s] + rng.randint(-SPREAD[s], SPREAD[s])))
    an_values = []
    for s in ("AN", "AM", "ST"):
        for i in range(refs.get(s, 0)):
            if s == "ST":
                seen = 0 if world == "self_compared_chain" else c  # the self-compared standard absorbed c
                readings.append((s, i, seen + own[s] + rng.randint(-1, 1)))
            else:
                v = theta + own[s] + ts + rng.randint(-1, 1)
                readings.append((s, i, v))
                if s == "AN":
                    an_values.append(v)
    if world == "duplicated_trusted":
        readings += [("AX", i, v) for i, v in enumerate(an_values)]
        readings += [("AY", i, v + rng.randint(-1, 1)) for i, v in enumerate(an_values)]
    # truth: a declaration holds when the reading's error beyond noise is within its declared bound
    eff = {s: own[s] for s in NAMES}
    for s in ("AN", "AM"):
        eff[s] += ts
    eff["AX"], eff["AY"] = eff["AN"], eff["AN"]
    if world == "self_compared_chain":
        eff["ST"] = own["ST"] - c
    holds = [(s, abs(eff[s]) <= BY[s].bound) for s in NAMES]
    holds.append((CHAIN, c == 0))
    holds.append(("REF:TS", ts == 0))
    holds += [("REF:NMI", True), ("REF:LAB", True)]
    return AuthorityTask(seed, world, index, theta, c, tuple(sorted(readings)), regime, tuple(holds))


def make_world(seed: int, world: str, n: int) -> tuple:
    return tuple(make_task(seed, world, i) for i in range(n))


def context(task_readings, world: str, regime: str, u) -> AuthorityContext:
    """The authority context a policy sees: readings, declarations and the task's epoch and regime."""
    return AuthorityContext(INSTRUMENTS, declarations(world), task_readings, LEDGER_ALPHA, DELTA, u, EPOCH, regime)


def query(model: str, u) -> AdmissionQuery:
    target = NC_TARGET if model == NC_MODEL else CM_TARGET
    return AdmissionQuery(model, target, u, CoverageSpec("CHEBYSHEV", ALPHA))


def _committed(bn) -> int:
    return sum(1 for _, kind, disp, _ in bn.audit_log() if kind == "ANSWER" and disp == "COMMITTED")


def _plain(readings, model, u) -> dict:
    bn = design_state(readings, INSTRUMENTS)
    rep, cert = bn.admit(query(model, u))
    if cert is None:
        return {"decision": "ABSTAIN", "reason": f"{model}:{rep.disposition.value}", "answers": _committed(bn)}
    out = bn.commit_answer(query(model, u), cert)
    if out.disposition.value != "COMMITTED":
        return {"decision": "ABSTAIN", "reason": f"{model}:ANSWER_{out.disposition.value}", "answers": _committed(bn)}
    return {"decision": "COMMIT", "reason": model, "estimate": out.detail("estimate"),
            "radius": out.detail("radius_upper"), "answers": _committed(bn)}


def r10d_ledger(readings, u) -> dict:
    """The R10D ledger statuses on the delivered evidence (the baseline's authority)."""
    base = design_state(readings, INSTRUMENTS)
    family = build_family(base.state, "F1_CM", INSTRUMENTS, DELTA)
    report = robust_assess(base.state, family, alpha=LEDGER_ALPHA, u_max=u)
    return {d.subject: d.status for d in declaration_ledger(base.state, family, report, INSTRUMENTS,
                                                            alpha=LEDGER_ALPHA)}


def run_policy(policy: str, task: TaskView, u, *, r10=None, cache=None) -> dict:
    """One policy's decision on one task. The policy receives a ``TaskView``: the readings, the world's
    declarations and the task's regime (the epoch is the bench's); never the truth."""
    if not isinstance(task, TaskView):
        raise TypeError("a policy receives a TaskView, not the task with its truth")
    if policy == "admit_nc":
        return _plain(task.readings, NC_MODEL, u)
    if policy == "admit_cm":
        return _plain(task.readings, CM_MODEL, u)
    if policy == "r10d_gated":
        r10 = r10 if r10 is not None else r10d_ledger(task.readings, u)
        model = NC_MODEL if r10.get(CHAIN) == "EXTERNALLY_CALIBRATED" else CM_MODEL
        rep = design_state(task.readings, INSTRUMENTS).assess(query(model, u))
        used = {pid for pid, _, _, infl, _ in rep.partition_terms if infl != 0}
        bad = sorted(s for s in used if r10.get(s) == "REFUTED")
        if bad:
            return {"decision": "ABSTAIN", "reason": "R10D_REFUTED:" + ",".join(bad), "answers": 0}
        return _plain(task.readings, model, u)
    if policy not in ("r11b_permissive", "r11b_strict"):
        raise ValueError(f"unknown policy {policy!r}")
    level = PERMISSIVE if policy == "r11b_permissive" else STRICT
    ctx = context(task.readings, task.world, task.regime, u)
    trail = []
    for model in (NC_MODEL, CM_MODEL):
        bn = design_state(task.readings, INSTRUMENTS)
        d = authority_admit(bn, query(model, u), ctx, level=level, cache=cache)
        trail.append({"model": model, "q1": d.q1, "q2": d.q2, "q2_scope": d.q2_scope, "q3": d.q3,
                      "reason": d.reason, "relied_on": list(d.relied_on)})
        if d.decision == "COMMIT":
            return {"decision": "COMMIT", "reason": model, "estimate": d.estimate, "radius": d.radius,
                    "answers": _committed(bn), "statuses": dict(d.statuses), "trail": trail,
                    "contract": {"included": list(d.contract.included), "unresolved": list(d.contract.unresolved),
                                 "limitations": list(d.contract.limitations)}}
    return {"decision": "ABSTAIN", "reason": "; ".join(f"{t['model']}:{t['reason']}" for t in trail), "answers": 0,
            "trail": trail}


def run_task(task: AuthorityTask, policies=POLICIES) -> dict:
    """Every policy at every tolerance, plus both ledgers, scored against the truth afterwards."""
    rec = {"world": task.world, "seed": task.seed, "index": task.index, "regime": task.regime,
           "present": sorted({r[0] for r in task.readings}), "readings": len(task.readings), "rows": {},
           "ledgers": {}}
    for u in TOLERANCES:
        key = str(u)
        cache = LedgerCache()
        r10 = r10d_ledger(task.readings, u)
        ctx = context(task.readings, task.world, task.regime, u)
        ledger = authority_ledger(design_state(task.readings, INSTRUMENTS).state, ctx, cache=cache)
        rec["ledgers"][key] = {"r10d": r10, "r11b": {r.subject: r.status for r in ledger.rows},
                               "basis": {r.subject: r.basis for r in ledger.rows},
                               "supporters": {r.subject: list(r.supporters) for r in ledger.rows if r.supporters},
                               "units": {r.subject: r.units for r in ledger.rows if r.units},
                               "edges": sorted({(e.kind, e.a, e.b, e.origin) for e in ledger.edges
                                                if e.origin == "EVIDENCE"})}
        rec["rows"][key] = {p: run_policy(p, task.view(), u, r10=r10, cache=cache) for p in policies}
    return score(rec, task)


def score(rec: dict, task: AuthorityTask) -> dict:
    theta = Fraction(task.theta)
    for rows in rec["rows"].values():
        for row in rows.values():
            if row["decision"] == "COMMIT":
                lo, hi = row["estimate"] - row["radius"], row["estimate"] + row["radius"]
                row["verdict"] = "CORRECT" if lo <= theta <= hi else "FALSE_CLAIM"
                row["estimate"], row["radius"] = str(row["estimate"]), str(row["radius"])
            else:
                row["verdict"] = "ABSTAIN"
    rec["holds"] = dict(task.holds)
    rec["offset"] = task.offset
    return rec


__all__ = ["ALPHA", "BY", "CONTROL_WORLDS", "DELTA", "DEVELOPMENT_WORLDS", "EPOCH", "HELD_OUT_WORLDS", "HONEST_WORLDS",
           "INSTRUMENTS", "LEDGER_ALPHA", "NAMES", "OUT_OF_SCOPE_WORLDS", "POLICIES", "REFERENCES", "TOLERANCES",
           "UNGUARDED", "VERDICTS", "WORLDS", "AuthorityTask", "TaskView", "context", "declarations", "make_task",
           "make_world", "query", "r10d_ledger", "run_policy", "run_task", "score"]
