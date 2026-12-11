"""R10C bench: model-family robustness on evidence-level worlds (no Tower, no PyTorch).

A task is one measurement problem. It has a true integer theta and readings delivered by declared
instruments, generated directly at the evidence level. The registry extends the R9F instruments
with an independent calibration anchor:

* CA and CB: declared variance 4 and no bias. The generator's noise is U{-2..2}.
* FS and FB: declared variance 1 and an offset within 2. The generator gives noise U{-1,0,1} and an
  offset U{-2..2}.
* AN: declared variance 1 and an offset within 1, on its own calibration chain. The generator gives
  noise U{-1,0,1} and an offset U{-1,0,1}.

CA, CB, FS and FB share one calibration chain, the common-mode GROUP.

A *world* says which declarations fail. ``WorldTask.violators`` records the sources whose
declarations do not hold for the correctly ingested evidence, and the procedures never read it. A
violation is either realised (an offset outside its declared bound) or distributional (noise that is
correlated, misdeclared or selectively missing).

All procedures share one intake:

* Exact mirrors are merged.
* A conflicting duplicate reading blocks the task.
* Readings from undeclared sources are excluded.
* A reading whose provenance is ambiguous among declared candidates enters as its own source QQ,
  under the envelope of the candidates' declarations. The envelope is the largest variance and the
  largest bias bound, which is valid under every candidate attribution.

The negative control ``naive_intake`` counts every delivered copy as an independent reading.

Every procedure runs at total error budget ``ALPHA`` = 1/4 (``ERROR_BUDGET``):

* ``no_check``: all evidence, fixed-time alpha.
* ``check_abstain``: the R9F pairwise consistency check (Bonferroni, 1/20); it abstains on any
  contradiction and answers at alpha otherwise.
* ``resolve_geometry``: the R10B finite-family procedure. Adjudication under "at most one
  violator" revokes a star's centre, and the GEOMETRY allocation of alpha - 1/20 is used.
* ``robust_F1``, ``robust_F2`` and ``robust_F1_cm``: the R10C hull (``bunnynet.robust``) at answer
  level alpha - 1/20, with elimination budget 1/20.
  * F1: "at most one source violates": all, plus every leave-one-out.
  * F2: "at most two": F1, plus every leave-two-out.
  * F1_cm: F1, plus "the shared calibration group may be off by a common unknown amount". Under
    that hypothesis the group's evidence carries no information about theta, so it is the base
    state with the group revoked. The anchor alone can then identify theta, and without an anchor
    the family is UNIDENTIFIABLE.
* ``robust_F1_nodelta``: F1 at alpha with no elimination (an ablation).
* ``oracle_model`` (an evaluator reference, never a procedure): the base state with the true
  violators revoked, at alpha.
"""
from __future__ import annotations

import random
from dataclasses import dataclass, field
from fractions import Fraction
from itertools import combinations

from ..bunnynet import AdmissionQuery, BunnyNet, CoverageSpec, Disposition as D, RevokeSource
from ..bunnynet.family import build_family, family_query
from ..bunnynet.robust import Hypothesis, ModelFamily, robust_assess, verify_robust
from .active_bench import FAULT_BINS, REGISTRY as R9F_REGISTRY
from .family_bench import family_members
from .tower_active import (ALPHA_TEST, Reading, SourceDeclaration, _bunnynet, _reading_id, adjudicate,
                           consistency_edges)

GROUP = ("CA", "CB", "FS", "FB")  # one shared calibration chain: the common-mode group
REGISTRY = {**R9F_REGISTRY, "AN": SourceDeclaration(
    "AN", 1, 1, "synthetic calibration anchor on an independent calibration chain; offset declared within 1")}
AMBIGUOUS = ("CA", "FS")  # candidate attributions of the ambiguous reading
ENVELOPE = "QQ"
UNDECLARED = "XQ"
ALPHA = Fraction(1, 4)
DELTA = ALPHA_TEST  # elimination budget, the same share R10B spent on its consistency test
ANSWER_ALPHA = ALPHA - DELTA
TOLERANCES = (3, 6)
WORLDS = ("honest", "one_violator", "two_independent", "two_colluding", "common_mode", "faulty_anchor",
          "correlated_sources", "misdeclared_variance", "bias_limit_exceeded", "identity_collision",
          "conflicting_mirror", "informative_missingness", "ambiguous_provenance")
FORCED = {"correlated_sources": ("CA", "CB"), "misdeclared_variance": ("CA",), "bias_limit_exceeded": ("FS", "FB")}
ROBUST = {  # procedure: (family sets, scope, answer alpha, elimination delta)
    "robust_F1_nodelta": ("F1", "AT_MOST_ONE_SOURCE_VIOLATES_ITS_DECLARATION", ALPHA, Fraction(0)),
    "robust_F1": ("F1", "AT_MOST_ONE_SOURCE_VIOLATES_ITS_DECLARATION", ANSWER_ALPHA, DELTA),
    "robust_F2": ("F2", "AT_MOST_TWO_SOURCES_VIOLATE_THEIR_DECLARATIONS", ANSWER_ALPHA, DELTA),
    "robust_F1_cm": ("F1_cm", "AT_MOST_ONE_SOURCE_VIOLATES_OR_ONLY_THE_SHARED_CALIBRATION_GROUP_DOES",
                     ANSWER_ALPHA, DELTA),
}
PROCEDURES = ("no_check", "check_abstain", "naive_intake", "resolve_geometry") + tuple(ROBUST)
REFERENCES = ("oracle_model",)
ERROR_BUDGET = {  # procedure: (answer level, elimination or test level); each sums to at most ALPHA
    "no_check": (ALPHA, Fraction(0)), "check_abstain": (ALPHA, Fraction(0)), "naive_intake": (ALPHA, Fraction(0)),
    "resolve_geometry": (ANSWER_ALPHA, ALPHA_TEST)} | {p: (a, d) for p, (_, _, a, d) in ROBUST.items()}
VERDICTS = ("CORRECT", "FALSE_CLAIM", "ABSTAIN")


@dataclass(frozen=True)
class WorldTask:
    seed: int
    world: str
    index: int
    theta: int
    delivered: tuple  # ((label, index, value), ...) in delivery order
    violators: tuple  # sources whose declarations fail for the correctly ingested evidence (truth; never read)
    anchor: bool
    tags: tuple = ()


@dataclass(frozen=True)
class Intake:
    readings: tuple
    registry: dict = field(compare=False)
    blocked: str = ""
    excluded: tuple = ()
    mirrors_merged: int = 0

    @property
    def sources(self) -> tuple:
        return tuple(sorted({r.source for r in self.readings}))


# --------------------------------------------------------------------------- worlds

def _fault(rng: random.Random) -> int:
    lo, hi = rng.choice(FAULT_BINS)
    return rng.choice((-1, 1)) * rng.randint(lo, hi)


def _bound(source: str) -> Fraction:
    b = REGISTRY[source].bias_bound
    return Fraction(0) if b is None else b


def make_task(seed: int, world: str, index: int) -> WorldTask:
    """One task of ``world``; deterministic in (seed, world, index)."""
    if world not in WORLDS:
        raise ValueError(f"unknown world {world!r}")
    rng = random.Random(f"R10C:{seed}:{world}:{index}")
    theta = rng.randint(-100, 100)
    present = [s for s in GROUP if rng.random() < 0.8]
    while len(present) < 2:
        present.append(rng.choice([s for s in GROUP if s not in present]))
    anchor = rng.random() < 0.5 or world == "faulty_anchor"
    for s in FORCED.get(world, ()):
        if s not in present:
            present.append(s)
    present = sorted(present) + (["AN"] if anchor else [])
    counts = {s: rng.randint(1, 2 if s == "AN" else 3) for s in present}
    offset = {s: rng.randint(-2, 2) if s in ("FS", "FB") else rng.randint(-1, 1) if s == "AN" else 0 for s in present}
    spread = {s: 2 if s in ("CA", "CB") else 1 for s in present}  # each reading's noise is U{-spread..spread}
    tags, structural, shared, extra = [], set(), 0, []
    if world == "one_violator":
        s = rng.choice(present)
        offset[s] = _fault(rng)
        tags.append(("violator", s))
    elif world in ("two_independent", "two_colluding"):
        s, t = rng.sample(present, 2)
        offset[s] = _fault(rng)
        offset[t] = offset[s] if world == "two_colluding" else _fault(rng)
        tags.append(("violators", (s, t)))
    elif world == "common_mode":
        c = rng.choice((-1, 1)) * rng.randint(3, 8)
        for s in present:
            if s in GROUP:
                offset[s] += c
        tags.append(("common_offset", c))
    elif world == "faulty_anchor":
        offset["AN"] = rng.choice((-1, 1)) * rng.randint(3, 8)
    elif world == "correlated_sources":
        shared = rng.randint(-3, 3)  # one draw per task, shared by every CA and CB reading
        spread["CA"] = spread["CB"] = 1
        structural |= {"CA", "CB"}
    elif world == "misdeclared_variance":
        spread["CA"] = 6
        structural.add("CA")
    elif world == "bias_limit_exceeded":
        for s in ("FS", "FB"):
            offset[s] = rng.choice((-1, 1)) * rng.choice((3, 4))
    elif world == "identity_collision":
        s = rng.choice(present)  # a second instrument reporting another entity under s's label
        other = theta + _fault(rng)
        for i in range(rng.randint(1, 2)):
            extra.append((s, counts[s] + i, other + offset[s] + rng.randint(-spread[s], spread[s])))
        structural.add(s)
        tags.append(("collision", s))
    delivered = []
    for s in present:
        for i in range(counts[s]):
            e = rng.randint(-spread[s], spread[s])
            if world == "informative_missingness" and s in ("CA", "CB") and e > 0:
                continue  # readings with positive error are never delivered
            delivered.append((s, i, theta + offset[s] + e + (shared if s in ("CA", "CB") else 0)))
    delivered += extra
    if world == "informative_missingness":
        structural |= {r[0] for r in delivered if r[0] in ("CA", "CB")}
    if world == "ambiguous_provenance":
        a = rng.choice(AMBIGUOUS)
        o = offset[a] if a in offset else (rng.randint(-2, 2) if a == "FS" else 0)
        sp = 2 if a == "CA" else 1
        delivered.append(("|".join(AMBIGUOUS), 0, theta + o + rng.randint(-sp, sp)))
        tags.append(("ambiguous_true_source", a))
    if world == "conflicting_mirror":
        r1 = rng.choice(delivered)
        mirrors = [r1]
        if rng.random() < 0.5:
            r2 = rng.choice(delivered)
            mirrors.append((r2[0], r2[1], r2[2] + rng.choice((-1, 1)) * rng.randint(3, 10)))
            tags.append(("conflict", r2[0]))
        for m in mirrors:
            delivered.insert(rng.randint(0, len(delivered)), m)
    if rng.random() < 0.25:
        delivered.append((UNDECLARED, 0, theta + rng.randint(-30, 30)))
    rng.shuffle(delivered)
    sources = {r[0] for r in delivered if r[0] in REGISTRY}
    realised = {s for s in sources if abs(offset.get(s, 0)) > _bound(s)}
    violators = tuple(sorted((realised | structural) & sources))
    return WorldTask(seed, world, index, theta, tuple(delivered), violators, anchor, tuple(tags))


def make_world(seed: int, world: str, n_tasks: int) -> tuple:
    return tuple(make_task(seed, world, i) for i in range(n_tasks))


# --------------------------------------------------------------------------- intake

def envelope(candidates, registry: dict) -> SourceDeclaration:
    """The declaration valid under every candidate attribution: largest variance and bias bound."""
    v = max(registry[c].variance for c in candidates)
    bounds = [registry[c].bias_bound for c in candidates if registry[c].bias_bound is not None]
    return SourceDeclaration(ENVELOPE, v, max(bounds) if bounds else None,
                             "ENVELOPE_OF_CANDIDATE_ATTRIBUTIONS(" + ",".join(candidates) + "): largest declared "
                             "variance and bias bound; valid whichever candidate delivered the reading")


def intake(delivered, registry: dict = REGISTRY, *, dedup: bool = True) -> Intake:
    """Declared readings from the delivered evidence. ``dedup=False`` is the naive negative control."""
    reg, out, keys, excluded, mirrors, naive_index = dict(registry), [], {}, [], 0, {}
    for label, idx, value in delivered:
        if "|" in label:
            cands = tuple(label.split("|"))
            if not all(c in registry for c in cands):
                excluded.append((label, "UNDECLARED_CANDIDATE"))
                continue
            env = envelope(cands, registry)
            if ENVELOPE in reg and reg[ENVELOPE] != env:
                excluded.append((label, "SECOND_AMBIGUITY_CLASS"))
                continue
            reg[ENVELOPE], src = env, ENVELOPE
        elif label in registry:
            src = label
        else:
            excluded.append((label, "UNDECLARED_SOURCE"))
            continue
        if dedup:
            if (src, idx) in keys:
                if keys[(src, idx)] != value:
                    return Intake((), reg, "CONFLICTING_DUPLICATE_READING", tuple(excluded), mirrors)
                mirrors += 1
                continue
            keys[(src, idx)] = value
            out.append(Reading("e", value, src, idx, 0))
        else:
            i = naive_index.get(src, 0)
            naive_index[src] = i + 1
            out.append(Reading("e", value, src, i, 0))
    if not out:
        return Intake((), reg, "NO_DECLARED_EVIDENCE", tuple(excluded), mirrors)
    return Intake(tuple(sorted(out, key=lambda r: (r.source, r.index))), reg, "", tuple(excluded), mirrors)


# --------------------------------------------------------------------------- procedures

def _row(decision: str, reason: str, lower=None, upper=None, **extra) -> dict:
    return {"decision": decision, "reason": reason, "lower": lower, "upper": upper, **extra}


def _answer(bn: BunnyNet, query: AdmissionQuery) -> dict:
    rep, cert = bn.admit(query)
    if cert is None:
        return _row("ABSTAIN", rep.disposition.value)
    result = bn.commit_answer(query, cert)  # re-verifies the admission on the live state
    if result.disposition is not D.COMMITTED:
        return _row("ABSTAIN", "COMMIT_REFUSED:" + result.disposition.value)
    return _row("COMMIT", "ADMITTED", rep.estimate - rep.radius_upper, rep.estimate + rep.radius_upper)


def _fixed(u, alpha) -> AdmissionQuery:
    return AdmissionQuery("identity", (1,), u, CoverageSpec("CHEBYSHEV", alpha))


def family_sets(kind: str, sources) -> tuple:
    """Leave-out sets of a declared family kind; a function of the delivered design only."""
    sources = tuple(sorted(sources))
    sets = [()] + [(s,) for s in sources]
    if kind == "F2":
        sets += list(combinations(sources, 2))
    elif kind == "F1_cm":
        group = tuple(s for s in sources if s in GROUP or s == ENVELOPE)  # QQ is a group instrument either way
        if len(group) >= 2:
            sets.append(group)
    elif kind != "F1":
        raise ValueError(f"unknown family kind {kind!r}")
    return tuple(sets)


def set_name(S: tuple, kind: str = "") -> str:
    if not S:
        return "all"
    if kind == "F1_cm" and len(S) >= 2:
        return "-GROUP[" + ",".join(S) + "]"
    return "-" + "-".join(S)


def build_robust_family(base_state, procedure: str, sources) -> ModelFamily:
    kind, scope, _, delta = ROBUST[procedure]
    hyps = []
    for S in family_sets(kind, sources):
        if not S:
            statement = "every declaration holds"
        elif len(S) >= 2 and kind == "F1_cm":
            statement = "the shared calibration group is off by one unknown common amount; the rest hold"
        else:
            statement = " and ".join(S) + " may violate their declarations arbitrarily; the rest hold"
        hyps.append(Hypothesis(set_name(S, kind), tuple(RevokeSource(s) for s in S), statement))
    return ModelFamily(f"{kind}:{','.join(sorted(sources))}", scope, base_state.digest(), hyps, delta)


def valid_sets(kind: str, sources, violators) -> tuple:
    """Hypotheses of the family that are valid in the task's world (evaluator side only)."""
    v = set(violators)
    return tuple(set_name(S, kind) for S in family_sets(kind, sources) if v <= set(S))


def run_task(task: WorldTask) -> dict:
    """Every procedure and the reference on one task, at every tolerance. Procedures see only the
    delivered evidence; the truth is used afterwards to score them."""
    take = intake(task.delivered)
    rec = {"world": task.world, "seed": task.seed, "index": task.index, "violators": list(task.violators),
           "anchor": task.anchor, "blocked": take.blocked, "excluded": len(take.excluded),
           "mirrors_merged": take.mirrors_merged, "sources": list(take.sources), "rows": {}}
    naive = intake(task.delivered, dedup=False)
    if take.blocked:
        for p in PROCEDURES + REFERENCES:
            rec["rows"][p] = {str(u): _row("ABSTAIN", "BLOCKED:" + take.blocked) for u in TOLERANCES}
        if not naive.blocked:
            rec["rows"]["naive_intake"] = {str(u): _check_abstain(naive, u) for u in TOLERANCES}
        return _score(rec, task)
    readings, registry, sources = take.readings, take.registry, take.sources
    edges, _ = consistency_edges(readings, registry)
    rec["edges"] = [list(e) for e in edges]
    revoked, resolved = adjudicate(edges, sources)
    rec["adjudication"] = {"revoked": revoked, "resolved": resolved}
    base = _bunnynet(readings, registry, values=True, block_id=_reading_id)
    families = {p: build_robust_family(base.state, p, sources) for p in ROBUST}
    rows = {p: {} for p in PROCEDURES + REFERENCES}
    cache: dict = {}
    for u in TOLERANCES:
        key = str(u)
        rows["no_check"][key] = _answer(_bunnynet(readings, registry, values=True, block_id=_reading_id),
                                        _fixed(u, ALPHA))
        rows["check_abstain"][key] = (_row("ABSTAIN", "CONTRADICTION_DETECTED") if edges else
                                      _answer(_bunnynet(readings, registry, values=True, block_id=_reading_id),
                                              _fixed(u, ALPHA)))
        rows["naive_intake"][key] = _check_abstain(naive, u)
        rows["resolve_geometry"][key] = _resolve_geometry(readings, registry, sources, u, revoked, resolved)
        for p, fam in families.items():
            alpha = ROBUST[p][2]
            rep = robust_assess(base.state, fam, alpha=alpha, u_max=u, cache=cache)
            extra = {"consistency": rep.consistency, "hypotheses": len(rep.results),
                     "eliminated": list(rep.eliminated()), "family_digest": rep.family_digest,
                     "tested": [r.name for r in rep.results if r.tested_pairs > 0]}
            if rep.certified:
                bad = verify_robust(rep, base.state, fam, alpha=alpha, u_max=u)
                rows[p][key] = (_row("COMMIT", rep.disposition, rep.lower, rep.upper, verified=True, **extra) if not bad
                                else _row("ABSTAIN", "VERIFY_FAILED", verified=False, **extra))
            else:
                rows[p][key] = _row("ABSTAIN", rep.disposition, rep.lower, rep.upper, **extra)
        oracle = _bunnynet(readings, registry, values=True, block_id=_reading_id)
        ok = all(oracle.apply(RevokeSource(s)).disposition is D.COMMITTED for s in task.violators)
        rows["oracle_model"][key] = _answer(oracle, _fixed(u, ALPHA)) if ok else _row("ABSTAIN", "REVOCATION_REFUSED")
    rec["rows"] = rows
    return _score(rec, task)


def _check_abstain(take: Intake, u) -> dict:
    if take.blocked:
        return _row("ABSTAIN", "BLOCKED:" + take.blocked)
    edges, _ = consistency_edges(take.readings, take.registry)
    if edges:
        return _row("ABSTAIN", "CONTRADICTION_DETECTED")
    return _answer(_bunnynet(take.readings, take.registry, values=True, block_id=_reading_id), _fixed(u, ALPHA))


def _resolve_geometry(readings, registry, sources, u, revoked, resolved) -> dict:
    live = _bunnynet(readings, registry, values=True, block_id=_reading_id)
    members = family_members(sources, registry)
    names = [n for n, _ in members]
    contract, _ = build_family(live.state, members, u_max=u, alpha_total=ANSWER_ALPHA, rule="GEOMETRY",
                               priority=names)
    if not resolved:
        return _row("ABSTAIN", "CONTRADICTION_UNRESOLVED", revoked=None)
    if revoked is not None and live.apply(RevokeSource(revoked)).disposition is not D.COMMITTED:
        return _row("ABSTAIN", "REVOCATION_REFUSED", revoked=revoked)
    row = _answer(live, family_query(contract, "all" if revoked is None else f"-{revoked}"))
    row["revoked"] = revoked
    return row


def _score(rec: dict, task: WorldTask) -> dict:
    theta = Fraction(task.theta)
    sources = rec["sources"]
    for p, by_u in rec["rows"].items():
        for row in by_u.values():
            if row["decision"] == "COMMIT":
                row["verdict"] = "CORRECT" if row["lower"] <= theta <= row["upper"] else "FALSE_CLAIM"
            else:
                row["verdict"] = "ABSTAIN"
            if p in ROBUST and not rec["blocked"]:
                kind = ROBUST[p][0]
                valid = valid_sets(kind, sources, task.violators)
                row["truth_in_family"] = bool(valid)
                row["valid_eliminated"] = sum(1 for n in valid if n in row.get("eliminated", ()))
                row["valid_tested"] = sum(1 for n in valid if n in row.get("tested", ()))
                row["valid_hypotheses"] = len(valid)
            if p == "resolve_geometry" and row.get("revoked") is not None:
                row["incorrect_revocation"] = row["revoked"] not in task.violators
    return rec


__all__ = ["ALPHA", "AMBIGUOUS", "ANSWER_ALPHA", "DELTA", "ENVELOPE", "ERROR_BUDGET", "GROUP", "Intake", "PROCEDURES",
           "REFERENCES", "REGISTRY", "ROBUST", "TOLERANCES", "UNDECLARED", "VERDICTS", "WORLDS", "WorldTask",
           "build_robust_family", "envelope", "family_sets", "intake", "make_task", "make_world", "run_task",
           "set_name", "valid_sets"]
