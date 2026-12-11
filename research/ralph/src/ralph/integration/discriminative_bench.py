"""R10D bench: discriminative acquisition in evidence-level calibration worlds (no Tower, no PyTorch).

Instruments (``INSTRUMENTS``), in coordinates (theta, c):

* CA and CB are on the shared calibration chain (GROUP). Declared variance 4, declared clean. The
  generator's noise is U{-2..2}.
* FS and FB are on GROUP. Declared variance 1, own offset within 2. The generator gives noise
  U{-1,0,1} and an offset U{-2..2}.
* AN is an independent calibration reference on its own chain. Declared variance 1, offset within 1,
  declared available on 4 attempts in 5. The generator gives noise U{-1,0,1} and an offset U{-1,0,1}.
* ST is a reference standard of known value, read on GROUP. The known value is subtracted at intake,
  so a reading measures the chain offset c. Declared variance 1, own offset within 1. The generator
  gives noise U{-1,0,1} and an offset U{-1,0,1}.

Each attempt costs 1 for a chain reading, 2 for the standard and 3 for the anchor. Every policy gets
the same budget of 10 per task and tolerance. Declared rewards: commit 12, abstain 0.

A task starts with readings from the chain only. Each chain field instrument is present with
probability 0.8 (at least two are), with one to three readings each. The CM explanation is therefore
unidentifiable at the start. Every acquisition attempt draws the next entry of the instrument's
pre-generated pool (availability and value), so every policy faces the same draws.

Worlds:

* honest: every declaration holds.
* common_mode: the chain is off by +-3..8.
* one_violator: one field instrument is off by a fault from the R9F bins.
* two_colluding: two chain field instruments are off by one shared fault.
* faulty_anchor: AN is off by +-3..8.
* faulty_standard: ST is off by +-3..8.
* anchor_outage: AN never delivers, although it is declared available 4 times in 5. Here the
  declared outcome model is wrong.
* false_independence: the chain is off by +-3..8, and AN, declared independent, shares that offset.
  The anchor agrees with the chain, and the agreement is false. Out of the family's scope: no
  declaration can reveal it.

Policies (``POLICIES``) share the budget and the final decision:

* no_acquisition and round_robin;
* entropy_nc and entropy_joint (``EntropyPolicy`` with prior precision 1/10000);
* task_value_greedy (the myopic J rule);
* exact_dp (the R9D exact recursion).

After the episode, BunnyNet assesses the final evidence under the declared family F1_cm
(``bunnynet.robust``) at answer level 1/5 with elimination budget 1/20, a total of 1/4. A certified
hull is re-verified before it is committed. The declaration ledger is computed from the same report.
The availability ledger audits the declared success probabilities against the episode's attempts at
level 1/20 (a diagnostic; no policy reads it).

Evaluator-only truth (theta, the chain offset, and the instruments whose own declarations fail)
scores the decisions afterwards. Policies receive designs only.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from fractions import Fraction

from ..bunnynet.robust import robust_assess, verify_robust
from ..contracts import TerminalRewards
from ..controller import ExactPolicy, LookaheadPolicy, NoAcquisitionPolicy
from ..decision import one_step_values, plan
from ..discriminative import (INDEPENDENT_FIELD, SHARED_CHAIN, SHARED_FIELD, STANDARD, CalibrationProblem,
                              DesignEvaluator, EntropyPolicy, Instrument, RoundRobinPolicy, availability_ledger,
                              build_family, bundle_value, declaration_ledger, design_state, information,
                              run_design_episode)
from .active_bench import FAULT_BINS

INSTRUMENTS = (
    Instrument("CA", SHARED_FIELD, SHARED_CHAIN, 4, None, 1, 1, "synthetic chain instrument, declared clean"),
    Instrument("CB", SHARED_FIELD, SHARED_CHAIN, 4, None, 1, 1, "synthetic chain instrument, declared clean"),
    Instrument("FS", SHARED_FIELD, SHARED_CHAIN, 1, 2, 1, 1, "synthetic chain instrument, own offset within 2"),
    Instrument("FB", SHARED_FIELD, SHARED_CHAIN, 1, 2, 1, 1, "synthetic chain instrument, own offset within 2"),
    Instrument("AN", INDEPENDENT_FIELD, "AN", 1, 1, 3, Fraction(4, 5),
               "independent calibration reference, offset within 1, available on 4 attempts in 5"),
    Instrument("ST", STANDARD, SHARED_CHAIN, 1, 1, 2, 1,
               "reference standard of known value read on the chain, own offset within 1"),
)
NAMES = tuple(i.name for i in INSTRUMENTS)
BY = {i.name: i for i in INSTRUMENTS}
CHAIN_FIELD = ("CA", "CB", "FS", "FB")
KIND = "F1_CM"
ALPHA = Fraction(1, 4)
DELTA = Fraction(1, 20)
ANSWER_ALPHA = ALPHA - DELTA
TOLERANCES = (3, 6)
REWARDS = TerminalRewards(12, 0)
BUDGET = Fraction(10)
PRIOR = Fraction(1, 10000)
POOL = 12  # attempts pre-generated per instrument; a budget of 10 allows at most 10 attempts
WORLDS = ("honest", "common_mode", "one_violator", "two_colluding", "faulty_anchor", "faulty_standard",
          "anchor_outage", "false_independence")
POLICIES = ("no_acquisition", "round_robin", "entropy_nc", "entropy_joint", "task_value_greedy", "exact_dp")
CORRELATED_BUNDLE = ("FS",) * 10  # ten readings that share the chain offset
CALIBRATION_BUNDLE = ("AN",)  # one independent calibration observation
VERDICTS = ("CORRECT", "FALSE_CLAIM", "ABSTAIN")
SPREAD = {"CA": 2, "CB": 2, "FS": 1, "FB": 1, "AN": 1, "ST": 1}  # each reading's noise is U{-spread..spread}


def make_policy(name: str):
    if name == "no_acquisition":
        return NoAcquisitionPolicy()
    if name == "round_robin":
        return RoundRobinPolicy()
    if name == "entropy_nc":
        return EntropyPolicy("NC", PRIOR)
    if name == "entropy_joint":
        return EntropyPolicy("JOINT", PRIOR)
    if name == "task_value_greedy":
        return LookaheadPolicy(1)
    if name == "exact_dp":
        return ExactPolicy()
    raise ValueError(f"unknown policy {name!r}")


@dataclass(frozen=True)
class WorldTask:
    seed: int
    world: str
    index: int
    theta: int
    offset: int  # the chain's common offset c (truth; never read by a policy)
    initial: tuple  # ((instrument, index, value), ...) delivered at the start
    pools: tuple  # ((instrument, ((delivered, index, value), ...)), ...): the attempt sequence per instrument
    violators: tuple  # instruments whose own declarations fail (truth; never read by a policy)
    tags: tuple = ()

    def initial_counts(self) -> dict:
        out: dict = {}
        for s, _, _ in self.initial:
            out[s] = out.get(s, 0) + 1
        return out


def _fault(rng: random.Random) -> int:
    lo, hi = rng.choice(FAULT_BINS)
    return rng.choice((-1, 1)) * rng.randint(lo, hi)


def make_task(seed: int, world: str, index: int) -> WorldTask:
    """One task of ``world``; deterministic in (seed, world, index)."""
    if world not in WORLDS:
        raise ValueError(f"unknown world {world!r}")
    rng = random.Random(f"R10D:{seed}:{world}:{index}")
    theta = rng.randint(-100, 100)
    present = [s for s in CHAIN_FIELD if rng.random() < 0.8]
    while len(present) < 2:
        present.append(rng.choice([s for s in CHAIN_FIELD if s not in present]))
    present.sort(key=NAMES.index)
    counts = {s: rng.randint(1, 3) for s in present}
    offset = {"CA": 0, "CB": 0, "FS": rng.randint(-2, 2), "FB": rng.randint(-2, 2), "AN": rng.randint(-1, 1),
              "ST": rng.randint(-1, 1)}
    availability = {i.name: float(i.success) for i in INSTRUMENTS}
    c, tags = 0, []
    if world == "common_mode":
        c = rng.choice((-1, 1)) * rng.randint(3, 8)
        tags.append(("common_offset", c))
    elif world == "one_violator":
        s = rng.choice(CHAIN_FIELD + ("AN",))
        offset[s] = _fault(rng)
        tags.append(("violator", s))
    elif world == "two_colluding":
        s, t = rng.sample(CHAIN_FIELD, 2)
        offset[s] = offset[t] = _fault(rng)
        tags.append(("violators", (s, t)))
    elif world == "faulty_anchor":
        offset["AN"] = rng.choice((-1, 1)) * rng.randint(3, 8)
    elif world == "faulty_standard":
        offset["ST"] = rng.choice((-1, 1)) * rng.randint(3, 8)
    elif world == "anchor_outage":
        availability["AN"] = 0.0
    shared = {s for s in NAMES if BY[s].row[1] == 1}  # readings that actually carry the chain offset
    if world == "false_independence":
        c = rng.choice((-1, 1)) * rng.randint(3, 8)
        tags.append(("common_offset", c))
        shared.add("AN")

    def reading(s: str) -> int:
        return BY[s].row[0] * theta + (c if s in shared else 0) + offset[s] + rng.randint(-SPREAD[s], SPREAD[s])

    initial = tuple((s, i, reading(s)) for s in present for i in range(counts[s]))
    pools = []
    for s in NAMES:
        first = counts.get(s, 0)
        pools.append((s, tuple((rng.random() < availability[s], first + k, reading(s)) for k in range(POOL))))
    # an instrument violates its declaration when its offset relative to its declared row exceeds the bound
    effective = {s: offset[s] + (c if s in shared and BY[s].row[1] == 0 else 0) for s in NAMES}
    violators = tuple(s for s in NAMES if abs(effective[s]) > BY[s].bound)
    return WorldTask(seed, world, index, theta, c, initial, tuple(pools), violators, tuple(tags))


def make_world(seed: int, world: str, n_tasks: int) -> tuple:
    return tuple(make_task(seed, world, i) for i in range(n_tasks))


# --------------------------------------------------------------------------- episodes and decisions

def run_episode(task: WorldTask, problem: CalibrationProblem, policy) -> tuple:
    """(episode, acquired readings). The policy sees designs; the pool's values stay here."""
    pools = dict(task.pools)
    used = {s: 0 for s in NAMES}
    acquired = []

    def acquire(s: str) -> bool:
        if used[s] >= len(pools[s]):
            raise RuntimeError(f"acquisition pool of {s} exhausted")
        delivered, idx, value = pools[s][used[s]]
        used[s] += 1
        if delivered:
            acquired.append((s, idx, value))
        return delivered

    start = problem.start(task.initial_counts())
    episode = run_design_episode(problem, policy, start, acquire)
    return episode, tuple(acquired)


def decide(readings, u) -> tuple:
    """BunnyNet's robust decision on the final evidence: (row, state, family, report)."""
    bn = design_state(readings, INSTRUMENTS)
    family = build_family(bn.state, KIND, INSTRUMENTS, DELTA)
    rep = robust_assess(bn.state, family, alpha=ANSWER_ALPHA, u_max=u)
    row = {"disposition": rep.disposition, "consistency": rep.consistency, "eliminated": list(rep.eliminated()),
           "lower": rep.lower, "upper": rep.upper, "verified": None}
    if rep.certified:
        bad = verify_robust(rep, bn.state, family, alpha=ANSWER_ALPHA, u_max=u)
        row["verified"] = not bad
        row["decision"], row["reason"] = ("COMMIT", rep.disposition) if not bad else ("ABSTAIN", "VERIFY_FAILED")
    else:
        row["decision"], row["reason"] = "ABSTAIN", rep.disposition
    return row, bn.state, family, rep


def valid_explanations(task: WorldTask, evaluator: DesignEvaluator, counts) -> tuple:
    """Explanations whose interval covers at the declared level in the task's world (evaluator side). An
    explanation is valid when the instruments its estimator uses keep their own declarations and, for
    the no-common-offset explanations, when the chain readings it uses are not shifted by a common offset."""
    out = []
    for v in evaluator.explain(counts):
        used = {s for s, _ in v.weights}
        if used & set(task.violators):
            continue
        if v.offset == "ZERO" and task.offset != 0 and used & set(CHAIN_FIELD):
            continue
        out.append(v.name)
    return tuple(out)


def ledger_checks(ledger, present) -> dict:
    """Structural properties of the ledger (D5), evaluated on every row."""
    st = {d.subject: d for d in ledger}
    chain = st["CHAIN:" + SHARED_CHAIN]
    refs = bool({i.name for i in INSTRUMENTS if i.row in (INDEPENDENT_FIELD, STANDARD)} & set(present))
    sources = [d for d in ledger if not d.subject.startswith("CHAIN:")]
    return {
        "chain_validated_only_with_reference": not (chain.status in ("EXTERNALLY_CALIBRATED", "REFUTED") and not refs),
        "chain_unverified_with_witness_without_reference": refs or (chain.status == "UNVERIFIED"
                                                                    and bool(chain.witness)),
        "external_only_with_other_chain_partner": all(any(BY[p].chain != BY[d.subject].chain for p in d.partners)
                                                      for d in sources if d.status == "EXTERNALLY_CALIBRATED"),
        "backed_only_within_chain": all(d.partners and all(BY[p].chain == BY[d.subject].chain for p in d.partners)
                                        for d in sources if d.status == "EVIDENCE_BACKED"),
    }


def start_diagnostics(task: WorldTask, problem: CalibrationProblem) -> dict:
    """Exact values at the start belief: the plan, the myopic J, and the correlated-versus-calibration bundles."""
    ev = problem.evaluator
    b = problem.start(task.initial_counts())
    p = plan(problem, b)
    myopic = one_step_values(problem, b)
    best_j = max((j for _, j in myopic), default=None)
    corr, cal = bundle_value(problem, b, CORRELATED_BUNDLE), bundle_value(problem, b, CALIBRATION_BUNDLE)

    def gain(bundle, view):
        x = b
        for s in bundle:
            x = problem.advance(x, s, True)
        return information(INSTRUMENTS, x.counts, view, PRIOR) / information(INSTRUMENTS, b.counts, view, PRIOR)

    return {"unpinned": list(ev.unpinned(b.counts)), "terminal": str(problem.terminal(b)[0]), "exact_value": str(p.value),
            "exact_action": p.action, "nodes": p.nodes, "myopic_best_j": None if best_j is None else str(best_j),
            "complementarity": bool(best_j is not None and best_j <= 0 and p.value > problem.terminal(b)[0]),
            "voi_correlated": str(corr[0]), "j_correlated": str(corr[1]), "voi_calibration": str(cal[0]),
            "j_calibration": str(cal[1]), "info_nc_correlated": str(gain(CORRELATED_BUNDLE, "NC")),
            "info_nc_calibration": str(gain(CALIBRATION_BUNDLE, "NC")),
            "info_joint_correlated": str(gain(CORRELATED_BUNDLE, "JOINT")),
            "info_joint_calibration": str(gain(CALIBRATION_BUNDLE, "JOINT"))}


def run_task(task: WorldTask, policies=POLICIES) -> dict:
    """Every policy at every tolerance. Policies see designs only; the truth scores them afterwards."""
    rec = {"world": task.world, "seed": task.seed, "index": task.index, "violators": list(task.violators),
           "offset": task.offset, "initial": task.initial_counts(), "start": {}, "rows": {p: {} for p in policies}}
    decided: dict = {}
    for u in TOLERANCES:
        key = str(u)
        ev = DesignEvaluator(INSTRUMENTS, KIND, alpha=ANSWER_ALPHA, u_max=u, delta=DELTA)
        problem = CalibrationProblem(ev, REWARDS, BUDGET)
        rec["start"][key] = start_diagnostics(task, problem)
        for name in policies:
            episode, acquired = run_episode(task, problem, make_policy(name))
            readings = task.initial + acquired
            cache_key = (tuple(sorted(readings)), u)
            if cache_key not in decided:
                decided[cache_key] = decide(readings, u)
            row, state, family, rep = decided[cache_key]
            row = dict(row)
            counts = episode.final.counts
            present = [s for s, n in zip(NAMES, counts) if n > 0]
            ledger = declaration_ledger(state, family, rep, INSTRUMENTS, alpha=ANSWER_ALPHA)
            row.update({
                "cost": str(episode.final.spent), "attempts": episode.final.attempts,
                "acquired": {s: n - task.initial_counts().get(s, 0) for s, n in zip(NAMES, counts)
                             if n - task.initial_counts().get(s, 0)},
                "failed_attempts": sum(1 for _, ok in episode.steps if not ok), "stop": episode.stop,
                "nodes": episode.planning_nodes, "pinned": ev.pinned(counts), "unpinned": list(ev.unpinned(counts)),
                "indistinguishable": ["|".join(pair) for pair in ev.indistinguishable(counts)],
                "ledger": {d.subject: d.status for d in ledger},
                "availability": {d.subject: d.status
                                 for d in availability_ledger(episode.steps, INSTRUMENTS, level=DELTA)},
                "chain_interval": None if ledger[-1].interval is None else [str(x) for x in ledger[-1].interval],
                "ledger_checks": ledger_checks(ledger, present),
                "valid": list(valid_explanations(task, ev, counts)),
            })
            row["lower"] = None if row["lower"] is None else str(row["lower"])
            row["upper"] = None if row["upper"] is None else str(row["upper"])
            rec["rows"][name][key] = row
    return _score(rec, task)


def _score(rec: dict, task: WorldTask) -> dict:
    theta = Fraction(task.theta)
    for by_u in rec["rows"].values():
        for row in by_u.values():
            if row["decision"] == "COMMIT":
                ok = Fraction(row["lower"]) <= theta <= Fraction(row["upper"])
                row["verdict"] = "CORRECT" if ok else "FALSE_CLAIM"
            else:
                row["verdict"] = "ABSTAIN"
            row["truth_in_family"] = bool(row["valid"])
            gain = {"CORRECT": REWARDS.commit, "FALSE_CLAIM": -REWARDS.commit, "ABSTAIN": REWARDS.abstain}[row["verdict"]]
            row["scored_net"] = str(gain - Fraction(row["cost"]))
    return rec


__all__ = ["ALPHA", "ANSWER_ALPHA", "BUDGET", "BY", "CALIBRATION_BUNDLE", "CHAIN_FIELD", "CORRELATED_BUNDLE", "DELTA",
           "INSTRUMENTS", "KIND", "NAMES", "POLICIES", "POOL", "PRIOR", "REWARDS", "TOLERANCES", "VERDICTS", "WORLDS",
           "WorldTask", "decide", "ledger_checks", "make_policy", "make_task", "make_world", "run_episode", "run_task",
           "start_diagnostics", "valid_explanations"]
