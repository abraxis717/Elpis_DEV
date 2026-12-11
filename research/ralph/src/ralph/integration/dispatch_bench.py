"""R11A dispatch bench: control fixtures, a synthetic hosted-problem bank and the Tower trace comparison.

Nothing here is a mechanism. The dispatcher is ``ralph.dispatch``, the direct path is
``ralph.hosted.run_direct_episode`` and its Tower variants are ``tower_host.run_direct``. This module
builds the problems they are qualified on and the evaluator-side comparisons. Every value is exact
(a Fraction) under the declared model of the problem it names, and nothing reads a generator truth.

Controls (``controls()``) name the expected mode and the expected certificate or diagnostic:

* positive: ADMITTED_NOW, ONE_STEP_SUFFICIENT (S1), STOPPING_RULE (a one-kind hosted problem),
  NO_ACTION, NO_ROUTE, UNPROFITABLE;
* negative, where DIRECT must not be chosen:
  * a diagnostic that changes the value of future actions (hosted: a survey that may reveal a cheap
    reference);
  * complementary actions (S3);
  * a cheapest acquisition that cannot resolve identifiability (S2, and a hosted nuisance problem);
  * a source failure that changes the next action (S5, in both declared orders);
  * an irreversible commitment, with and without a declared verification procedure;
  * a stopping value above the tolerance (a high select cost);
  * a declared stopping protocol that the probe refutes.

Synthetic bank (``synthetic_spec``). One generator of hosted problems
(``ralph.hosted.RetrievalProblem`` over BunnyNet design views) with four designed strata. They are
strata of one generator, not independent problem classes:

* ``single_kind``: one offer kind, so D1 holds by construction;
* ``two_kinds``: two offer kinds with different costs and yields;
* ``reveal``: a cheap survey that may reveal a cheap reference, or an expensive laboratory read;
* ``nuisance``: a two-coordinate model (theta, common offset), with field reads that carry the offset,
  reference reads of the offset, and independent reads.

The Tower comparison (``trace_record``, ``compare_traces``) checks the stopping-rule theorem on real
runs: the controller's selects are a prefix of the direct path's, and a controller commitment is a
direct commitment on the same evidence.
"""
from __future__ import annotations

import hashlib
import random
import time
from dataclasses import dataclass
from fractions import Fraction as F

from ..bunnynet import (BOUNDED_SYSTEMATIC_PERTURBATION, INDEPENDENT_BLOCKS, KNOWN_COVARIANCE, LINEAR_MODEL,
                        NO_SYSTEMATIC_PERTURBATION, ZERO_MEAN_NOISE, AdmissionQuery, BiasModel, BlockProvenance,
                        CoverageSpec)
from ..contracts import TerminalRewards
from ..controller import AcquisitionProblem, Belief, LookaheadPolicy, PlanningOracle
from ..decision import PlanningExhausted, evaluate_policy, plan
from ..dispatch import DirectPolicy, Mode, ProbeBounds, TaskStructure, dispatch
from ..hosted import DesignBank, EvidenceClass, RetrievalBelief, RetrievalProblem, YieldModel, YieldOutcome
from ..scenarios import s1_informative_vs_relevant, s2_calibration_vs_correlated, s3_complementarity, \
    s5_stochastic_outcomes

REWARDS = TerminalRewards(1, 0)
COVERAGE = CoverageSpec("CHEBYSHEV", F(1, 4))
CLEAN = BlockProvenance(clean=True)
BASE = (LINEAR_MODEL, KNOWN_COVARIANCE, ZERO_MEAN_NOISE, INDEPENDENT_BLOCKS, NO_SYSTEMATIC_PERTURBATION)
TOLERANCE = F(1, 2)  # epsilon of every control and bank instance (declared, in commit-reward units)
STRATA = ("single_kind", "two_kinds", "reveal", "nuisance")
COSTS = (F(1, 20), F(1, 10), F(1, 5), F(2, 5), F(3, 5))
PLAN_NODES = 20000


def _biased(bound) -> BlockProvenance:
    return BlockProvenance(bias=BiasModel(((1,),), bound, "declared drift bound (synthetic R11A fixture)"))


@dataclass(frozen=True)
class HostedSpec:
    """A declared hosted acquisition problem. ``kinds``: ((kind, cost, ((p, units, reveals), ...)), ...);
    ``offers``: ((kind, n), ...) at the root; ``counts``: evidence units already held at the root.
    ``build()`` returns a fresh problem with its own design bank, so no two consumers share a view cache."""

    name: str
    d: int
    classes: tuple
    kinds: tuple
    offers: tuple
    budget: int
    target: tuple
    u_max: F
    counts: tuple = ()

    def query(self) -> AdmissionQuery:
        return AdmissionQuery("identity", self.target, self.u_max, COVERAGE)

    def model(self) -> YieldModel:
        return YieldModel({k: (c, tuple(YieldOutcome(p, u, r) for p, u, r in outs)) for k, c, outs in self.kinds},
                          provenance=f"declared yield model of the R11A fixture {self.name}")

    def assumptions(self) -> tuple:
        biased = any(c.provenance.bias is not None for c in self.classes)
        return BASE + ((BOUNDED_SYSTEMATIC_PERTURBATION,) if biased else ())

    def build(self):
        bank = DesignBank(self.classes, self.query(), assumptions=self.assumptions())
        problem = RetrievalProblem(bank, self.model(), REWARDS, self.budget)
        order = tuple(c.name for c in self.classes)
        counts = tuple(sorted(((k, n) for k, n in self.counts if n), key=lambda x: order.index(x[0])))
        return problem, RetrievalBelief(counts, tuple(sorted((k, n) for k, n in self.offers if n)), 0, False)

    def max_cost(self) -> F:
        return max(c for _, c, _ in self.kinds)

    def structure(self, **kw) -> TaskStructure:
        return TaskStructure(REWARDS, self.budget, self.max_cost(), TOLERANCE, **kw)


def _scenario(s, candidates=None):
    """A ``build`` for an R9D scenario (``AcquisitionProblem``), optionally with re-ordered candidates."""
    def build():
        bn = s.fresh()
        return AcquisitionProblem(PlanningOracle(bn.state, candidates or s.candidates, s.query()), s.rewards,
                                  s.max_acquisitions), Belief()
    return build


def _scenario_structure(s, **kw) -> TaskStructure:
    return TaskStructure(s.rewards, s.max_acquisitions, max(c.cost for c in s.candidates), TOLERANCE, **kw)


@dataclass(frozen=True)
class Control:
    name: str
    kind: str  # positive or negative
    lesson: str
    build: object  # () -> (problem, root), fresh each call
    structure: TaskStructure
    expect_mode: Mode
    expect: str  # positive: the certificate; negative: a reason prefix that must appear


# --------------------------------------------------------------------------- hosted fixtures

def _one_kind(name, cost, budget=4, u_max=F(3, 2), counts=()) -> HostedSpec:
    # One read kind: with probability 1/2 one unit of variance 1, else nothing. Admission at u_max 3/2
    # needs two units (radius 2/sqrt(n) <= 3/2 iff n >= 16/9).
    precise = EvidenceClass("precise", "lab", (1,), 1, CLEAN)
    return HostedSpec(name, 1, (precise,), (("read", cost, ((F(1, 2), (("precise", 1),), ()), (F(1, 2), (), ()))),),
                      (("read", budget),), budget, (1,), u_max, counts)


def diagnostic_spec() -> HostedSpec:
    # survey (1/20) reveals a cheap reference offer with probability 1/2; ref (1/20) and lab (2/5) each
    # deliver one unit of variance 1/4, which admits at u_max 1 (radius 2 * 1/2 = 1). V* = 29/40 (survey,
    # then ref or lab); the direct policy takes lab first (kinds in name order): 3/5.
    precise = EvidenceClass("precise", "ref", (1,), F(1, 4), CLEAN)
    unit = ((F(1), (("precise", 1),), ()),)
    return HostedSpec("N_diagnostic", 1, (precise,),
                      (("lab", F(2, 5), unit), ("ref", F(1, 20), unit),
                       ("survey", F(1, 20), ((F(1, 2), (), (("ref", 1),)), (F(1, 2), (), ())))),
                      (("lab", 1), ("survey", 1)), 2, (1,), F(1))


def nuisance_spec() -> HostedSpec:
    # theta = (mu, c): field reads mu + c (cheap), reference reads c. Field reads alone never identify mu;
    # one field and one reference read give V(mu) = 2, radius 2*sqrt(2) <= 3. The direct policy and the
    # cheapest-first policy take field reads only. V* = 1 - 1/20 - 1/5 = 3/4.
    field = EvidenceClass("field", "field", (1, 1), 1, CLEAN)
    ref = EvidenceClass("reference", "standard", (0, 1), 1, CLEAN)
    return HostedSpec("N_nuisance_cheapest_insufficient", 2, (field, ref),
                      (("field", F(1, 20), ((F(1), (("field", 1),), ()),)),
                       ("reference", F(1, 5), ((F(1), (("reference", 1),), ()),))),
                      (("field", 3), ("reference", 1)), 3, (1, 0), F(3))


def controls() -> tuple:
    s1, s2, s3, s5 = s1_informative_vs_relevant(), s2_calibration_vs_correlated(), s3_complementarity(), \
        s5_stochastic_outcomes()
    stop = _one_kind("P_stopping_rule", F(1, 20))
    admitted = _one_kind("P_admitted_now", F(1, 20), counts=(("precise", 2),))
    no_action = _one_kind("P_no_action", F(1, 20), budget=0)
    drift = EvidenceClass("drift", "drift", (1,), F(1, 4), _biased(2))
    no_route = HostedSpec("P_no_route", 1, (drift,), (("read", F(1, 20), ((F(1), (("drift", 1),), ()),)),),
                          (("read", 3),), 3, (1,), F(1))
    unprofitable = _one_kind("P_unprofitable", F(1))
    high = _one_kind("N_stopping_value", F(3, 5))
    diag, nuis = diagnostic_spec(), nuisance_spec()
    swapped = tuple(reversed(s5.candidates))
    return (
        Control("P_admitted_now", "positive", "a direct verified solution exists", admitted.build,
                admitted.structure(), Mode.DIRECT, "ADMITTED_NOW"),
        Control("P_one_step_sufficient", "positive", "S1: the cheapest relevant read admits with certainty",
                _scenario(s1), _scenario_structure(s1), Mode.DIRECT, "ONE_STEP_SUFFICIENT"),
        Control("P_stopping_rule", "positive", "one evidence kind: only when to stop is decided", stop.build,
                stop.structure(), Mode.DIRECT, "STOPPING_RULE"),
        Control("P_no_action", "positive", "nothing can be acquired and nothing is admitted", no_action.build,
                no_action.structure(), Mode.UNRESOLVED, "NO_ACTION"),
        Control("P_no_route", "positive", "S4-like: bias bound 2 > u_max 1, no amount of evidence admits",
                no_route.build, no_route.structure(), Mode.UNRESOLVED, "NO_ROUTE"),
        Control("P_unprofitable", "positive", "every acquisition costs as much as a commitment is worth",
                unprofitable.build, unprofitable.structure(), Mode.UNRESOLVED, "UNPROFITABLE"),
        Control("N_diagnostic", "negative", "a survey's outcome changes which later read is available",
                diag.build, diag.structure(), Mode.DELIBERATE, "OUTCOME_CHANGES_ACTION_SET"),
        Control("N_complementary", "negative", "S3: two reads useless alone, admissible together", _scenario(s3),
                _scenario_structure(s3), Mode.DELIBERATE, "COMPLEMENTARY"),
        Control("N_cheapest_insufficient", "negative", "S2: the cheap correlated read never identifies the target",
                _scenario(s2), _scenario_structure(s2), Mode.DELIBERATE, "CHEAPEST_FIRST_NEVER_ADMITS"),
        Control("N_nuisance_cheapest_insufficient", "negative", "hosted: field reads alone never identify mu",
                nuis.build, nuis.structure(), Mode.DELIBERATE, "CHEAPEST_FIRST_NEVER_ADMITS"),
        Control("N_failure_risky_first", "negative", "S5: a failed fast read changes the next action",
                _scenario(s5), _scenario_structure(s5), Mode.DELIBERATE, "OUTCOME_CHANGES_NEXT_STEP"),
        Control("N_failure_safe_first", "negative", "S5 with the declared order reversed",
                _scenario(s5, swapped), _scenario_structure(s5), Mode.DELIBERATE, "OUTCOME_CHANGES_NEXT_STEP"),
        Control("N_irreversible_unverifiable", "negative", "an irreversible commitment with no verification procedure",
                stop.build, stop.structure(irreversible=True), Mode.UNRESOLVED, "IRREVERSIBLE_WITHOUT_VERIFICATION"),
        Control("N_irreversible_verified", "negative", "an irreversible commitment with a declared verification",
                stop.build, stop.structure(irreversible=True, verification="INDEPENDENT_REFERENCE_CHECK"),
                Mode.VERIFY, "VERIFY_BEFORE_COMMIT"),
        Control("N_stopping_value", "negative", "one kind, but a select costs 3/5: planning may save more than epsilon",
                high.build, high.structure(), Mode.DELIBERATE, "STOPPING_VALUE"),
        Control("N_protocol_refuted", "negative", "a declared stopping protocol on a problem with two kinds",
                diag.build, diag.structure(stopping_protocol="claimed single-kind protocol"), Mode.DELIBERATE,
                "DECLARED_PROTOCOL_REFUTED"),
    )


def evaluate_control(c: Control, bounds: ProbeBounds = ProbeBounds()) -> dict:
    """Dispatch with diagnostics, then exact values under the declared model: the planner's V*, the
    dispatched policy's value and the always-DIRECT value (first available action)."""
    problem, root = c.build()
    d = dispatch(c.structure, problem, root, bounds=bounds, explain=True)
    problem, root = c.build()
    p = plan(problem, root, max_nodes=PLAN_NODES)
    problem, root = c.build()
    v_always, _ = evaluate_policy(problem, root, DirectPolicy())
    if d.mode in (Mode.DIRECT, Mode.VERIFY):
        problem, root = c.build()
        v_disp, _ = evaluate_policy(problem, root, DirectPolicy(d.direct_action))
    elif d.mode is Mode.DELIBERATE:
        v_disp = p.value
    else:
        v_disp = c.structure.rewards.abstain
    expected = d.mode is c.expect_mode and (d.certificate == c.expect or any(r.startswith(c.expect)
                                                                              for r in d.reasons))
    return {"name": c.name, "kind": c.kind, "lesson": c.lesson, "mode": d.mode.value, "certificate": d.certificate,
            "expected_mode": c.expect_mode.value, "expected": c.expect, "as_expected": bool(expected),
            "regret_bound": None if d.regret_bound is None else str(d.regret_bound),
            "v_star": str(p.value), "v_dispatched": str(v_disp), "v_always_direct": str(v_always),
            "regret_dispatched": str(p.value - v_disp), "regret_always_direct": str(p.value - v_always),
            "within_bound": d.regret_bound is None or p.value - v_disp <= d.regret_bound,
            "reasons": list(d.reasons), "probe_nodes": d.probe_nodes, "planner_nodes": p.nodes,
            "verification": d.verification}


# --------------------------------------------------------------------------- synthetic bank

def instance_seed(bank_seed: int, stratum: str, index: int) -> int:
    return int.from_bytes(hashlib.sha256(f"R11A:{stratum}:{bank_seed}:{index}".encode()).digest()[:6], "big")


def _probs(rng, k: int) -> tuple:
    return {1: ((F(1),),), 2: ((F(1, 2), F(1, 2)), (F(1, 4), F(3, 4))), 3: ((F(1, 4), F(1, 4), F(1, 2)),)}[k][
        rng.randrange({1: 1, 2: 2, 3: 1}[k])]


def _outcomes(rng, names, *, reveal=None, max_units=2) -> tuple:
    out = []
    for p in _probs(rng, rng.choice((1, 2, 2, 3))):
        units = tuple((n, rng.randint(1, max_units)) for n in names if rng.random() < 0.5)
        rev = ((reveal, 1),) if reveal and rng.random() < 0.5 else ()
        out.append((p, units, rev))
    return tuple(out)


def _scalar_classes(rng) -> tuple:
    out = [EvidenceClass("precise", "s_precise", (1,), rng.choice((F(1, 4), F(1, 2), F(1))), CLEAN)]
    if rng.random() < 0.5:
        out.append(EvidenceClass("noisy", "s_noisy", (1,), rng.choice((F(2), F(4))), CLEAN))
    if rng.random() < 1 / 3:
        out.append(EvidenceClass("drift", "s_drift", (1,), F(1, 4), _biased(rng.choice((F(1, 4), F(1, 2), F(1))))))
    return tuple(out)


def synthetic_spec(bank_seed: int, stratum: str, index: int) -> HostedSpec:
    if stratum not in STRATA:
        raise ValueError(f"stratum must be one of {STRATA}")
    rng = random.Random(instance_seed(bank_seed, stratum, index))
    name = f"{stratum}:{bank_seed}:{index}"
    budget = rng.randint(2, 5)
    u_max = rng.choice((F(1), F(3, 2), F(2), F(3)))
    if stratum == "single_kind":
        classes = _scalar_classes(rng)
        kinds = (("read", rng.choice(COSTS), _outcomes(rng, [c.name for c in classes])),)
        return HostedSpec(name, 1, classes, kinds, (("read", budget),), budget, (1,), u_max)
    if stratum == "two_kinds":
        classes = _scalar_classes(rng)
        names = [c.name for c in classes]
        kinds = tuple((k, rng.choice(COSTS), _outcomes(rng, names)) for k in ("a", "b"))
        return HostedSpec(name, 1, classes, kinds, (("a", budget), ("b", rng.randint(1, budget))), budget, (1,),
                          u_max)
    if stratum == "reveal":
        precise = EvidenceClass("precise", "s_precise", (1,), rng.choice((F(1, 4), F(1, 2), F(1))), CLEAN)
        noisy = EvidenceClass("noisy", "s_noisy", (1,), rng.choice((F(2), F(4))), CLEAN)
        p = rng.choice((F(1, 4), F(1, 2), F(3, 4)))
        survey_units = (("noisy", 1),) if rng.random() < 0.5 else ()
        kinds = (("lab", rng.choice((F(1, 5), F(2, 5), F(3, 5))), ((F(1), (("precise", rng.randint(1, 2)),), ()),)),
                 ("ref", rng.choice((F(1, 20), F(1, 10))), ((F(1), (("precise", 1),), ()),)),
                 ("survey", rng.choice((F(1, 20), F(1, 10))), ((p, survey_units, (("ref", 1),)),
                                                               (1 - p, survey_units, ()))))
        return HostedSpec(name, 1, (precise, noisy), kinds, (("lab", rng.randint(1, 2)), ("survey", rng.randint(1, 2))),
                          budget, (1,), u_max)
    field = EvidenceClass("field", "field", (1, 1), rng.choice((F(1, 4), F(1))), CLEAN)
    ref = EvidenceClass("reference", "standard", (0, 1), rng.choice((F(1, 4), F(1))), CLEAN)
    indep = EvidenceClass("independent", "independent", (1, 0), rng.choice((F(1), F(2))), CLEAN)
    kinds = (("field", rng.choice((F(1, 20), F(1, 10))), _outcomes(rng, ["field"])),
             ("indep", rng.choice((F(2, 5), F(3, 5))), _outcomes(rng, ["independent"])),
             ("ref", rng.choice((F(1, 10), F(1, 5))), _outcomes(rng, ["reference"])))
    offers = (("field", budget), ("indep", rng.randint(0, 1)), ("ref", rng.randint(0, 2)))
    return HostedSpec(name, 2, (field, ref, indep), kinds, offers, budget, (1, 0), rng.choice((F(2), F(3), F(4))))


class _Counting:
    """A problem wrapper that counts terminal evaluations (the design-view calls)."""

    def __init__(self, problem):
        self.problem, self.terminals = problem, 0

    def terminal(self, b):
        self.terminals += 1
        return self.problem.terminal(b)

    def __getattr__(self, name):
        return getattr(self.problem, name)


class CheapestFirstPolicy(DirectPolicy):
    name = "cheapest_first"

    def choose(self, problem, b):
        self.nodes += 1
        if problem.terminal(b)[1] == "COMMIT":
            return None
        acts = tuple(problem.actions(b))
        return min(acts, key=lambda a: (problem.cost(b, a), acts.index(a))) if acts else None


def evaluate_spec(spec: HostedSpec, bounds: ProbeBounds = ProbeBounds()) -> dict:
    """One bank instance: the dispatch decision (no diagnostics) and its cost, exact values of the planner,
    the dispatched policy and the baselines, and the planner's cost at the root. Wall-clock times are
    machine-dependent and reported, never asserted."""
    problem, root = spec.build()
    counted = _Counting(problem)
    t0 = time.perf_counter()
    d = dispatch(spec.structure(), counted, root, bounds=bounds)
    t_dispatch = time.perf_counter() - t0
    problem, root = spec.build()
    planner = _Counting(problem)
    t0 = time.perf_counter()
    try:
        p = plan(planner, root, max_nodes=PLAN_NODES)
        v_star, p_nodes = p.value, p.nodes
    except PlanningExhausted:
        v_star, p_nodes = None, PLAN_NODES
    t_plan = time.perf_counter() - t0
    values = {}
    for label, policy in (("always_direct", DirectPolicy()), ("greedy", LookaheadPolicy(1, PLAN_NODES)),
                          ("cheapest_first", CheapestFirstPolicy())):
        problem, root = spec.build()
        values[label], _ = evaluate_policy(problem, root, policy, max_nodes=PLAN_NODES)
    if d.mode in (Mode.DIRECT, Mode.VERIFY):
        problem, root = spec.build()
        v_disp, _ = evaluate_policy(problem, root, DirectPolicy(d.direct_action), max_nodes=PLAN_NODES)
    elif d.mode is Mode.DELIBERATE:
        v_disp = v_star
    else:
        v_disp = REWARDS.abstain
    rec = {"name": spec.name, "stratum": spec.name.split(":")[0], "mode": d.mode.value, "certificate": d.certificate,
           "regret_bound": None if d.regret_bound is None else str(d.regret_bound),
           "dispatch_terminals": counted.terminals, "dispatch_ms": round(1000 * t_dispatch, 4),
           "planner_terminals": planner.terminals, "planner_nodes": p_nodes, "planner_ms": round(1000 * t_plan, 4),
           "planner_exhausted": v_star is None, "v_star": None if v_star is None else str(v_star),
           "v_dispatched": None if v_disp is None else str(v_disp),
           **{f"v_{k}": str(v) for k, v in values.items()}, "reasons": list(d.reasons)}
    if v_star is not None:
        rec["regret_dispatched"] = str(v_star - v_disp)
        rec["regret_always_direct"] = str(v_star - values["always_direct"])
        rec["regret_greedy"] = str(v_star - values["greedy"])
        rec["regret_cheapest_first"] = str(v_star - values["cheapest_first"])
        rec["within_bound"] = d.regret_bound is None or v_star - v_disp <= d.regret_bound
    return rec


# --------------------------------------------------------------------------- Tower traces

def trace_record(out, meta: dict, cost) -> dict:
    """The evaluator-side trace of one Tower run (controller, direct or legacy)."""
    commit = out.decision == "COMMIT"
    return {"commit": commit, "reason": out.reason, "selects": out.selects, "offers": list(meta.get("offers", ())),
            "evidence": list(meta.get("evidence", ())), "state": meta.get("state"),
            "estimate": None if out.estimate is None else str(out.estimate),
            "radius": None if out.radius is None else str(out.radius), "audit_commits": out.audit_commits,
            "assessments": out.assessments, "planning_nodes": meta.get("planning_nodes", 0),
            "bank_views_new": meta.get("bank_views_new", 0), "ms": round(1000 * meta.get("seconds", 0.0), 4),
            "net_declared": str((1 if commit else 0) - F(cost) * out.selects)}


def compare_traces(direct: dict, controller: dict, cost) -> dict:
    """Identity checks of a direct run against its controller counterpart on one task, and the
    stopping-rule theorem's pathwise statements: (a) the controller's selects are a prefix of the direct
    path's; (b) a controller commitment is a direct commitment on the same evidence, estimate and radius;
    (c) the controller's declared net reward exceeds the direct path's by at most cost x extra selects."""
    od, oc = direct["offers"], controller["offers"]
    prefix = oc == od[:len(oc)]
    same_answer = direct["estimate"] == controller["estimate"] and direct["radius"] == controller["radius"]
    extra = direct["selects"] - controller["selects"]
    gain = F(controller["net_declared"]) - F(direct["net_declared"])
    return {"same_commit": direct["commit"] == controller["commit"], "same_offers": od == oc, "prefix": prefix,
            "same_selects": direct["selects"] == controller["selects"],
            "same_evidence": direct["evidence"] == controller["evidence"], "same_state": direct["state"] == controller["state"],
            "same_reason": direct["reason"] == controller["reason"], "same_answer": same_answer,
            "commit_on_same_evidence": (not controller["commit"]) or (direct["commit"] and same_answer and
                                                                      direct["evidence"] == controller["evidence"]),
            "verified_both": direct["audit_commits"] == (1 if direct["commit"] else 0) and
            controller["audit_commits"] == (1 if controller["commit"] else 0),
            "extra_selects": extra, "controller_net_gain": str(gain), "regret_within": gain <= F(cost) * max(extra, 0)}


__all__ = ["COSTS", "CheapestFirstPolicy", "Control", "HostedSpec", "PLAN_NODES", "STRATA", "TOLERANCE",
           "compare_traces", "controls", "diagnostic_spec", "evaluate_control", "evaluate_spec", "instance_seed",
           "nuisance_spec", "synthetic_spec", "trace_record"]
