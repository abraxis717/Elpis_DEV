"""R11A: explicit execution dispatch: DIRECT, VERIFY, DELIBERATE or UNRESOLVED.

R10 found that the exact planner reproduced the design threshold on 15,600 of 15,600 retrieval
commit decisions, at several times its latency. The planner stays as a bounded reference; this module
decides, from declared task structure and verified state, when it is needed. It is not a learned
classifier, and it does not claim that planning is unnecessary in general. It certifies DIRECT only
under the sufficient conditions below; everything else goes to DELIBERATE or, where no route exists,
to UNRESOLVED.

Modes
-----
DIRECT      The direct policy. While the live state is not admitted, take the first available action
            (the host's declared order); then admit and commit through BunnyNet. No planner is
            constructed or searched.
VERIFY      DIRECT plus a declared verification procedure discharged before the commit (in the
            retrieval integration: the consistency check, or the finite-family revision).
DELIBERATE  The bounded exact planner (``ralph.decision.plan``, through the R9D/R10A controller). A
            resource bound ends it with an explicit RESOURCE_EXHAUSTED abstention.
UNRESOLVED  Abstain without acquiring. Either no route to an admitted commitment exists or none is
            worth its cost, or a declared obligation cannot be discharged.

Setting
-------
A problem in the ``ralph.decision`` protocol whose terminal(b) is (R_c, "COMMIT") when b is admitted
and (R_a, "ABSTAIN") otherwise, with R_c > R_a (``TerminalRewards``) and nonnegative action costs. The
planner replaces its incumbent only on a strict improvement (q > best + tie_eps, tie_eps >= 0), so it
stops on ties. Two actions are *interchangeable* at a belief when they have equal cost and the same
outcome distribution over successor keys.

Sufficient conditions
---------------------
D1 STOPPING_ONLY. At every non-admitted belief the direct policy reaches, the available actions are
   pairwise interchangeable (in particular: at most one action). A host may declare D1 as a property
   of its offer protocol; the direct runner then enforces it at every step and abstains with
   DIRECT_PRECONDITION_VIOLATED if it fails. Otherwise a complete bounded probe of the direct policy's
   reachable set must establish it.
D2 COMMIT_IFF_ADMITTED. The terminal structure above, with nonnegative costs.
D3 BOUNDED_REGRET. c_max * H <= epsilon. c_max is the largest action cost; H bounds the number of
   actions the direct policy takes (the declared budget, or the probe's exact depth); epsilon is the
   declared regret tolerance in units of the terminal rewards. One reading of epsilon: the declared
   price, in reward units, of the computation the planner would spend.

Theorem (STOPPING_RULE). Under D1 and D2, on every outcome sequence:

 (a) the exact planner's trajectory is a prefix of the direct policy's;
 (b) every planner commitment is a direct commitment on the same evidence;
 (c) where they differ, the planner stopped (abstained) at a non-admitted belief, and the direct
     policy continued and ended with a terminal value >= R_a after at most H more actions.

Hence U_direct >= U_planner - c_max * (extra actions) on every path, and under the declared outcome
model 0 <= V* - V_direct <= c_max * E[extra actions] <= c_max * H <= epsilon.

Proof. By induction over steps, at a belief both have reached:

* If it is admitted, the direct policy stops. The planner stops too: every continuation is worth at
  most R_c minus nonnegative costs, at most the terminal value R_c, and ties stop.
* If it is not admitted, the direct policy takes its first action. The planner either stops and
  abstains (R_a), or takes an action that D1 makes interchangeable with the direct one, which has the
  same successor distribution (and, on a deterministic host, the same successor).

So the planner stops no later than the direct policy, on the same path. The direct policy ends in R_c
or R_a, both >= R_a. A planner that ends with RESOURCE_EXHAUSTED abstains, and (c) applies to it.
Statements (a) to (c) never use the outcome probabilities, so on a deterministic host they hold for the
realized outcomes even when the declared outcome model is wrong; only the expectation bound is relative
to the declared model. With zero costs the direct policy is optimal. Monotone admission is not
assumed: BunnyNet admission is not monotone in evidence once bias-declared sources are present, and the
argument does not use it.

Exact special cases (zero regret under the declared model)
-----------------------------------------------------------
ADMITTED_NOW         The root is admitted. Committing now attains R_c, and nothing attains more. DIRECT.
NO_ACTION            The root is not admitted and has no action, so abstaining is the only policy.
                     UNRESOLVED.
UNPROFITABLE         R_c - c_min <= R_a, where c_min is the cheapest root action. Every committing path
                     pays at least its first action, so no policy beats abstaining now. UNRESOLVED.
ONE_STEP_SUFFICIENT  A cheapest root action reaches an admitted belief with probability 1, and
                     UNPROFITABLE fails. Every committing path pays at least c_min; this path pays
                     exactly c_min and commits. DIRECT, with that action.
NO_ROUTE             D1 holds on the complete probe, and no admitted belief is reachable. Every policy
                     ends in abstention, so abstaining now is optimal. UNRESOLVED.

Nothing else is DIRECT: the dispatcher has no heuristic route to DIRECT. A problem that meets none of
these conditions goes to DELIBERATE. There the dispatched policy is the planner itself (zero regret
against it), and the cost is the probe plus the planner. The probe's features (outcome-dependent
action sets, contingent next steps, complementary pairs, cheapest-first insufficiency, stochastic
outcomes) explain a DELIBERATE route. They are bounded diagnostics, not a classifier, and none of them
can produce DIRECT.

Declared obligations
--------------------
irreversible         A wrong commitment cannot be revoked. Such a task is never DIRECT: it is VERIFY when a
                     verification procedure is declared, else UNRESOLVED
                     (IRREVERSIBLE_WITHOUT_VERIFICATION).
authority_supported  The declarations that admission relies on are independently supported (R11B
                     supplies ledger statuses). Unsupported authority, with a declared verification
                     procedure, gives VERIFY.

Probe cost
----------
For a problem that satisfies D1, the probe visits the direct policy's reachable set, which is about
as large as the planner's search. It saves only by not expanding past admitted beliefs. Dispatch saves
computation in two cases: where D1 is a declared protocol property enforced at every step (the
retrieval hot path, an O(1) dispatch), and where the probe exits early because D1 fails.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from fractions import Fraction

from .bunnynet.exact import ZERO, SpecificationError, q
from .contracts import TerminalRewards
from .controller import Policy
from .decision import PlanningExhausted, _check_outcomes, one_step_values

HOLDS, FAILS, UNKNOWN = "HOLDS", "FAILS", "UNKNOWN"
CERTIFICATES = ("ADMITTED_NOW", "NO_ACTION", "UNPROFITABLE", "ONE_STEP_SUFFICIENT", "STOPPING_RULE", "NO_ROUTE",
                "PLANNER_REFERENCE", "IRREVERSIBLE_WITHOUT_VERIFICATION")
DISPATCH_SCOPE = ("DISPATCH_UNDER_DECLARED_STRUCTURE: DIRECT is certified only by the named sufficient condition; "
                  "the regret bound is against the exact planner under the declared rewards, costs and outcome "
                  "model, with the same verification procedure; it says nothing about a misdeclared structure")


class Mode(str, Enum):
    DIRECT = "DIRECT"
    VERIFY = "VERIFY"
    DELIBERATE = "DELIBERATE"
    UNRESOLVED = "UNRESOLVED"


@dataclass(frozen=True)
class TaskStructure:
    """What the caller declares about a task. The dispatcher never treats an absent declaration as true.

    ``stopping_protocol`` names a host protocol that guarantees D1 (for example the Tower host's offer
    protocol); the direct runner enforces it at every step. ``budget`` and ``max_cost`` bound the
    direct policy's actions and their costs; ``tolerance`` is epsilon (D3)."""

    rewards: TerminalRewards
    budget: int
    max_cost: Fraction
    tolerance: Fraction
    stopping_protocol: str = ""
    irreversible: bool = False
    authority_supported: bool = False
    verification: str = ""

    def __post_init__(self):
        if not isinstance(self.rewards, TerminalRewards):
            raise SpecificationError("structure.rewards", "TerminalRewards required")
        if type(self.budget) is not int or self.budget < 0:
            raise SpecificationError("structure.budget", "nonnegative int")
        for name in ("max_cost", "tolerance"):
            v = q(getattr(self, name), f"structure.{name}")
            if v < 0:
                raise SpecificationError(f"structure.{name}", "nonnegative")
            object.__setattr__(self, name, v)
        for name in ("stopping_protocol", "verification"):
            if not isinstance(getattr(self, name), str):
                raise SpecificationError(f"structure.{name}", "str")
        for name in ("irreversible", "authority_supported"):
            if type(getattr(self, name)) is not bool:
                raise SpecificationError(f"structure.{name}", "bool")


@dataclass(frozen=True)
class ProbeBounds:
    """Hard bounds on the structural probe. ``max_nodes`` counts terminal evaluations (the expensive call:
    a design view), ``max_pairs`` the root action pairs examined for complementarity. Reaching a bound
    makes the affected condition UNKNOWN, which never yields DIRECT."""

    max_nodes: int = 4096
    max_pairs: int = 64

    def __post_init__(self):
        for name in ("max_nodes", "max_pairs"):
            v = getattr(self, name)
            if type(v) is not int or v < 1:
                raise SpecificationError(f"bounds.{name}", "positive int")


@dataclass(frozen=True)
class Condition:
    name: str
    status: str  # HOLDS, FAILS or UNKNOWN
    basis: str


@dataclass(frozen=True)
class Features:
    """What the probe established. Labels are ``problem.label(action)``."""

    root_actions: int = 0
    root_classes: int = 0
    root_admitted: bool = False
    cheapest_cost: Fraction | None = None
    stopping_only: str = UNKNOWN  # D1 over the direct policy's reachable set
    stopping_witness: tuple = ()  # labels of the non-interchangeable actions where D1 failed
    reachable_admission: str = UNKNOWN  # within the direct policy's reachable set
    direct_depth: int | None = None  # the most actions the direct policy takes (complete probe)
    direct_expected_actions: Fraction | None = None  # under the declared outcome model
    direct_value: Fraction | None = None  # the direct policy's exact declared value
    direct_max_cost: Fraction | None = None
    one_step_sufficient: tuple = ()  # cheapest root actions that admit with probability 1
    stochastic: tuple = ()  # root actions with two or more distinct successors
    outcome_changes_actions: tuple = ()  # root actions whose outcomes leave different action sets
    outcome_contingent: tuple = ()  # root actions whose outcomes change the myopic next step
    complementary: tuple = ()  # ((a, b), ...): J(a) <= 0, J(b) <= 0, two-step value of a then b > 0
    cheapest_first_admits: str = UNKNOWN  # the cheapest-first policy reaches an admitted belief
    exhausted: tuple = ()  # probe parts cut by a bound
    nodes: int = 0  # terminal evaluations made by the probe

    def diagnostics(self) -> tuple:
        out = []
        if self.stopping_only == FAILS:
            out.append("CHOICE_BETWEEN_DISTINGUISHABLE_ACTIONS: " + ",".join(self.stopping_witness))
        if self.outcome_changes_actions:
            out.append("OUTCOME_CHANGES_ACTION_SET: " + ",".join(self.outcome_changes_actions))
        if self.outcome_contingent:
            out.append("OUTCOME_CHANGES_NEXT_STEP: " + ",".join(self.outcome_contingent))
        if self.complementary:
            out.append("COMPLEMENTARY: " + ",".join(f"{a}+{b}" for a, b in self.complementary))
        if self.cheapest_first_admits == "NO":
            out.append("CHEAPEST_FIRST_NEVER_ADMITS")
        if self.stochastic:
            out.append("STOCHASTIC_OUTCOMES: " + ",".join(self.stochastic))
        if self.exhausted:
            out.append("PROBE_BOUND_REACHED: " + ",".join(self.exhausted))
        return tuple(out)


@dataclass(frozen=True)
class DispatchDecision:
    mode: Mode
    certificate: str
    regret_bound: Fraction | None  # bound on V* - V(dispatched); None for an obligation refusal
    direct_action: object = None  # ONE_STEP_SUFFICIENT's action; None: the first available action
    verification: str = ""  # the procedure discharged before any commitment
    conditions: tuple = ()
    reasons: tuple = ()
    features: Features | None = None
    probe_nodes: int = 0
    scope: str = DISPATCH_SCOPE

    @property
    def uses_planner(self) -> bool:
        return self.mode is Mode.DELIBERATE

    def summary(self) -> dict:
        return {"mode": self.mode.value, "certificate": self.certificate,
                "regret_bound": None if self.regret_bound is None else str(self.regret_bound),
                "verification": self.verification, "reasons": list(self.reasons),
                "conditions": [[c.name, c.status] for c in self.conditions], "probe_nodes": self.probe_nodes}


# --------------------------------------------------------------------------- probe

class _Exhausted(Exception):
    pass


class _D1Fails(Exception):
    def __init__(self, witness):
        super().__init__("D1")
        self.witness = witness


class _Meter:
    def __init__(self, limit: int):
        self.limit, self.n = limit, 0

    def terminal(self, problem, b):
        self.n += 1
        if self.n > self.limit:
            raise _Exhausted()
        return problem.terminal(b)


def _label(problem, a) -> str:
    try:
        return str(problem.label(a))
    except Exception:  # a label is cosmetic; a problem without one is still dispatched
        return repr(a)


def _distribution(problem, b, a) -> frozenset:
    merged = {}
    for p, nb in _check_outcomes(problem.outcomes(b, a)):
        k = problem.key(nb)
        merged[k] = merged.get(k, 0) + p
    return frozenset(merged.items())


def _classes(problem, b, actions) -> tuple:
    """Interchangeability classes at ``b`` in declared order: ((representative, members), ...)."""
    out, index = [], {}
    for a in actions:
        cost = problem.cost(b, a)
        if cost < 0:
            raise SpecificationError("problem.cost", f"negative cost {cost} for {_label(problem, a)}")
        sig = (cost, _distribution(problem, b, a))
        if sig in index:
            out[index[sig]][1].append(a)
        else:
            index[sig] = len(out)
            out.append((a, [a]))
    return tuple((rep, tuple(m)) for rep, m in out)


def _terminal_checked(meter, problem, b, rewards):
    v, label = meter.terminal(problem, b)
    expected = {"COMMIT": rewards.commit, "ABSTAIN": rewards.abstain}
    if label not in expected or v != expected[label]:
        raise SpecificationError("problem.terminal", f"D2 needs (R_c, COMMIT) or (R_a, ABSTAIN); got ({v}, {label})")
    return v, label


def _direct_tree(problem, root, rewards, meter):
    """Exact (value, expected actions, depth, reaches admission, max cost) of the direct policy, or
    _D1Fails at the first belief with two distinguishable actions, or _Exhausted."""
    memo = {}

    def walk(b):
        k = problem.key(b)
        if k in memo:
            return memo[k]
        v, label = _terminal_checked(meter, problem, b, rewards)
        acts = () if label == "COMMIT" else tuple(problem.actions(b))
        if not acts:
            res = (v, ZERO, 0, label == "COMMIT", ZERO)
        else:
            cls = _classes(problem, b, acts)
            if len(cls) > 1:
                raise _D1Fails(tuple(_label(problem, rep) for rep, _ in cls))
            a = cls[0][0]
            c = problem.cost(b, a)
            val, exp, depth, reach, cmax = -c, Fraction(1), 0, False, c
            for p, nb in _check_outcomes(problem.outcomes(b, a)):
                v2, e2, d2, r2, c2 = walk(nb)
                val += p * v2
                exp += p * e2
                depth, reach, cmax = max(depth, d2), reach or r2, max(cmax, c2)
            res = (val, exp, depth + 1, reach, cmax)
        memo[k] = res
        return res

    return walk(root)


def _one_step(meter, problem, b) -> tuple:
    """``one_step_values`` with its terminal evaluations (the belief and one per successor) charged."""
    vals = one_step_values(problem, b)
    meter.n += 1 + sum(len(problem.outcomes(b, a)) for a, _ in vals)
    if meter.n > meter.limit:
        raise _Exhausted()
    return vals


def _myopic_next(meter, problem, b) -> str:
    if meter.terminal(problem, b)[1] == "COMMIT":
        return "COMMIT"
    best, label = ZERO, "STOP"
    for a, j in _one_step(meter, problem, b):
        if j > best:
            best, label = j, _label(problem, a)
    return label


def _diagnostics(problem, root, rewards, classes, bounds, meter) -> dict:
    out = {"stochastic": [], "outcome_changes_actions": [], "outcome_contingent": [], "complementary": [],
           "cheapest_first_admits": UNKNOWN, "exhausted": []}
    reps = [rep for rep, _ in classes]
    try:
        for a in reps:
            succ = [nb for _, nb in _check_outcomes(problem.outcomes(root, a))]
            if len({problem.key(nb) for nb in succ}) < 2:
                continue
            out["stochastic"].append(_label(problem, a))
            if len({frozenset(problem.actions(nb)) for nb in succ}) > 1:
                out["outcome_changes_actions"].append(_label(problem, a))
            if len({_myopic_next(meter, problem, nb) for nb in succ}) > 1:
                out["outcome_contingent"].append(_label(problem, a))
    except (_Exhausted, PlanningExhausted):
        out["exhausted"].append("contingency")
    try:
        j1 = dict(_one_step(meter, problem, root))
        base = problem.terminal(root)[0]  # charged by _one_step
        pairs = 0
        for a in reps:
            for b in reps:
                if a == b or j1.get(a, 1) > 0 or j1.get(b, 1) > 0:
                    continue
                pairs += 1
                if pairs > bounds.max_pairs:
                    raise _Exhausted()
                val = -problem.cost(root, a)
                for p, nb in _check_outcomes(problem.outcomes(root, a)):
                    tv, label = meter.terminal(problem, nb)
                    w = tv
                    if label != "COMMIT" and b in tuple(problem.actions(nb)):
                        cont = -problem.cost(nb, b)
                        for p2, nb2 in _check_outcomes(problem.outcomes(nb, b)):
                            cont += p2 * meter.terminal(problem, nb2)[0]
                        w = max(w, cont)
                    val += p * w
                if val - base > 0:
                    out["complementary"].append((_label(problem, a), _label(problem, b)))
    except (_Exhausted, PlanningExhausted):
        out["exhausted"].append("complementarity")
    try:
        seen, stack, reached = set(), [root], False
        while stack and not reached:
            b = stack.pop()
            k = problem.key(b)
            if k in seen:
                continue
            seen.add(k)
            if meter.terminal(problem, b)[1] == "COMMIT":
                reached = True
                break
            acts = tuple(problem.actions(b))
            if acts:
                a = min(acts, key=lambda x: (problem.cost(b, x), acts.index(x)))
                stack.extend(nb for _, nb in _check_outcomes(problem.outcomes(b, a)))
        out["cheapest_first_admits"] = "YES" if reached else "NO"
    except (_Exhausted, PlanningExhausted):
        out["exhausted"].append("cheapest_first")
    return out


def probe(problem, root, rewards: TerminalRewards, bounds: ProbeBounds = ProbeBounds(), *,
          explain: bool = False) -> Features:
    """Bounded structural probe of a ``ralph.decision`` problem at ``root``. It never plans.

    The decision needs only the root, the cheapest actions' successors and, when the root's actions are
    interchangeable, the direct policy's reachable set; it stops at the first belief where D1 fails.
    ``explain`` adds the diagnostics of a DELIBERATE route (contingency, complementarity,
    cheapest-first), which cost more evaluations than the decision and do not change it."""
    if not isinstance(rewards, TerminalRewards):
        raise SpecificationError("rewards", "TerminalRewards required")
    meter = _Meter(bounds.max_nodes)
    f = {}
    try:
        _, label = _terminal_checked(meter, problem, root, rewards)
    except (_Exhausted, PlanningExhausted):
        return Features(exhausted=("root",), nodes=meter.n)
    f["root_admitted"] = label == "COMMIT"
    acts = tuple(problem.actions(root))
    classes = _classes(problem, root, acts) if acts else ()
    f["root_actions"], f["root_classes"] = len(acts), len(classes)
    if acts:
        f["cheapest_cost"] = min(problem.cost(root, a) for a in acts)
    if f["root_admitted"] or not acts:
        return Features(**f, stopping_only=HOLDS if not acts else UNKNOWN,
                        reachable_admission="YES" if f["root_admitted"] else "NO", nodes=meter.n)
    if rewards.commit - f["cheapest_cost"] <= rewards.abstain and not explain:
        return Features(**f, nodes=meter.n)  # UNPROFITABLE needs nothing more
    sufficient = []
    try:
        for a in acts:
            if problem.cost(root, a) != f["cheapest_cost"]:
                continue
            if all(_terminal_checked(meter, problem, nb, rewards)[1] == "COMMIT"
                   for _, nb in _check_outcomes(problem.outcomes(root, a))):
                sufficient.append(a)
    except (_Exhausted, PlanningExhausted):
        pass  # ONE_STEP_SUFFICIENT is not certified; the remaining checks decide
    f["one_step_sufficient"] = tuple(sufficient)
    if sufficient and not explain:
        return Features(**f, nodes=meter.n)  # ONE_STEP_SUFFICIENT needs nothing more
    exhausted = []
    try:
        val, exp, depth, reach, cmax = _direct_tree(problem, root, rewards, meter)
        f.update(stopping_only=HOLDS, reachable_admission="YES" if reach else "NO", direct_depth=depth,
                 direct_expected_actions=exp, direct_value=val, direct_max_cost=cmax)
        return Features(**f, nodes=meter.n)
    except _D1Fails as e:
        f.update(stopping_only=FAILS, stopping_witness=e.witness)
    except (_Exhausted, PlanningExhausted):
        f.update(stopping_only=UNKNOWN)
        exhausted.append("stopping_only")
    if not explain:
        return Features(**f, exhausted=tuple(exhausted), nodes=meter.n)
    d = _diagnostics(problem, root, rewards, classes, bounds, meter)
    exhausted.extend(d.pop("exhausted"))
    return Features(**f, stochastic=tuple(d["stochastic"]), outcome_changes_actions=tuple(d["outcome_changes_actions"]),
                    outcome_contingent=tuple(d["outcome_contingent"]), complementary=tuple(d["complementary"]),
                    cheapest_first_admits=d["cheapest_first_admits"], exhausted=tuple(exhausted), nodes=meter.n)


# --------------------------------------------------------------------------- dispatch

def _verification(structure: TaskStructure) -> bool:
    return structure.irreversible or bool(structure.verification and not structure.authority_supported)


def _finish(structure, route: Mode, certificate: str, bound, conditions, reasons, features=None, action=None,
            nodes: int = 0) -> DispatchDecision:
    """Apply the declared obligations to a route (DIRECT-eligible, DELIBERATE or UNRESOLVED)."""
    reasons = tuple(reasons)
    if route is not Mode.UNRESOLVED and structure.irreversible and not structure.verification:
        return DispatchDecision(Mode.UNRESOLVED, "IRREVERSIBLE_WITHOUT_VERIFICATION", None, None, "", tuple(conditions),
                                reasons + ("an irreversible commitment needs a declared verification procedure",),
                                features, nodes)
    verify = route is not Mode.UNRESOLVED and _verification(structure)
    mode = Mode.VERIFY if route is Mode.DIRECT and verify else route
    if verify:
        why = "irreversible commitment" if structure.irreversible else "authority not independently supported"
        reasons = reasons + (f"VERIFY_BEFORE_COMMIT ({why}): {structure.verification}",)
    return DispatchDecision(mode, certificate, bound, action, structure.verification if verify else "",
                            tuple(conditions), reasons, features, nodes)


def _d2(rewards: TerminalRewards) -> Condition:
    return Condition("D2_COMMIT_IFF_ADMITTED", HOLDS, f"terminal values commit={rewards.commit} > "
                                                       f"abstain={rewards.abstain}; costs nonnegative")


def dispatch(structure: TaskStructure, problem=None, root=None, *, bounds: ProbeBounds = ProbeBounds(),
             explain: bool = False) -> DispatchDecision:
    """Decide the execution mode of one task.

    Without ``problem`` the decision uses the declared structure only (O(1)): DIRECT needs a declared
    stopping protocol. With ``problem`` and ``root`` it runs the bounded probe and checks the declared
    budget and cost against what the probe saw. ``explain`` adds the probe's diagnostics to the reasons
    of a DELIBERATE route; ``probe_nodes`` then includes their cost."""
    if not isinstance(structure, TaskStructure):
        raise SpecificationError("structure", "TaskStructure required")
    rewards = structure.rewards
    if problem is None:
        return _declared(structure, rewards)
    return _probed(structure, problem, root, rewards, bounds, explain)


def _declared(structure: TaskStructure, rewards: TerminalRewards) -> DispatchDecision:
    bound = structure.max_cost * structure.budget
    if not structure.stopping_protocol:
        return _finish(structure, Mode.DELIBERATE, "PLANNER_REFERENCE", ZERO,
                       (Condition("D1_STOPPING_ONLY", UNKNOWN, "no stopping protocol declared and no problem to probe"),),
                       ("STRUCTURE_UNDECLARED",))
    d1 = Condition("D1_STOPPING_ONLY", HOLDS, f"DECLARED_PROTOCOL: {structure.stopping_protocol}; enforced at every "
                                              "step by the direct runner")
    ok = bound <= structure.tolerance
    d3 = Condition("D3_BOUNDED_REGRET", HOLDS if ok else FAILS,
                   f"c_max*B = {structure.max_cost}*{structure.budget} = {bound} "
                   f"{'<=' if ok else '>'} epsilon = {structure.tolerance}")
    conditions = (d1, _d2(rewards), d3)
    if ok:
        return _finish(structure, Mode.DIRECT, "STOPPING_RULE", bound, conditions, ())
    return _finish(structure, Mode.DELIBERATE, "PLANNER_REFERENCE", ZERO, conditions,
                   (f"STOPPING_VALUE: planning may save up to {bound} > epsilon = {structure.tolerance}",))


def _probed(structure, problem, root, rewards, bounds, explain) -> DispatchDecision:
    f = probe(problem, root, rewards, bounds, explain=explain)
    d2 = _d2(rewards)
    if "root" in f.exhausted:
        return _finish(structure, Mode.DELIBERATE, "PLANNER_REFERENCE", ZERO, (d2,), ("PROBE_BOUND_REACHED: root",),
                       f, nodes=f.nodes)
    if f.root_admitted:
        return _finish(structure, Mode.DIRECT, "ADMITTED_NOW", ZERO, (d2,), ("the root is admitted",), f, nodes=f.nodes)
    if not f.root_actions:
        return _finish(structure, Mode.UNRESOLVED, "NO_ACTION", ZERO, (d2,), ("no action at a non-admitted root",), f,
                       nodes=f.nodes)
    if rewards.commit - f.cheapest_cost <= rewards.abstain:
        return _finish(structure, Mode.UNRESOLVED, "UNPROFITABLE", ZERO, (d2,),
                       (f"R_c - c_min = {rewards.commit - f.cheapest_cost} <= R_a = {rewards.abstain}",), f,
                       nodes=f.nodes)
    if f.one_step_sufficient:
        a = f.one_step_sufficient[0]
        return _finish(structure, Mode.DIRECT, "ONE_STEP_SUFFICIENT", ZERO, (d2,),
                       (f"{_label(problem, a)} is a cheapest action (cost {f.cheapest_cost}) and admits with "
                        "probability 1",), f, a, f.nodes)
    if f.stopping_only == HOLDS:
        d1 = Condition("D1_STOPPING_ONLY", HOLDS, f"PROBED_COMPLETE: {f.nodes} terminal evaluations; depth "
                                                  f"{f.direct_depth}")
        if f.reachable_admission == "NO":
            return _finish(structure, Mode.UNRESOLVED, "NO_ROUTE", ZERO, (d1, d2),
                           ("no admitted belief is reachable within the budget",), f, nodes=f.nodes)
        bound = f.direct_max_cost * f.direct_depth
        refuted = []
        if f.direct_depth > structure.budget:
            refuted.append(f"declared budget {structure.budget} < probed depth {f.direct_depth}")
        if f.direct_max_cost > structure.max_cost:
            refuted.append(f"declared max cost {structure.max_cost} < probed cost {f.direct_max_cost}")
        ok = bound <= structure.tolerance and not refuted
        d3 = Condition("D3_BOUNDED_REGRET", HOLDS if ok else FAILS,
                       "; ".join(refuted) if refuted else
                       f"c_max*H = {f.direct_max_cost}*{f.direct_depth} = {bound} {'<=' if ok else '>'} epsilon = "
                       f"{structure.tolerance}")
        if ok:
            return _finish(structure, Mode.DIRECT, "STOPPING_RULE", bound, (d1, d2, d3), (), f, nodes=f.nodes)
        return _finish(structure, Mode.DELIBERATE, "PLANNER_REFERENCE", ZERO, (d1, d2, d3),
                       ("DECLARATION_REFUTED: " + "; ".join(refuted),) if refuted else
                       (f"STOPPING_VALUE: planning may save up to {bound} > epsilon = {structure.tolerance}",),
                       f, nodes=f.nodes)
    basis = ("PROBED: distinguishable actions " + ",".join(f.stopping_witness)) if f.stopping_only == FAILS else \
        "PROBE_BOUND_REACHED"
    reasons = f.diagnostics()
    if structure.stopping_protocol and f.stopping_only == FAILS:
        reasons = (f"DECLARED_PROTOCOL_REFUTED: {structure.stopping_protocol}",) + reasons
    return _finish(structure, Mode.DELIBERATE, "PLANNER_REFERENCE", ZERO,
                   (Condition("D1_STOPPING_ONLY", f.stopping_only, basis), d2), reasons, f, nodes=f.nodes)


# --------------------------------------------------------------------------- the direct policy

class DirectPolicy(Policy):
    """The direct policy in the R9D policy protocol: stop at an admitted belief; otherwise take the
    first available action, or, when ``action`` is given (ONE_STEP_SUFFICIENT), that action, stopping if
    it is no longer available. It never plans; ``nodes`` counts its terminal evaluations."""

    name = "direct"

    def __init__(self, action=None):
        super().__init__()
        self.action = action

    def choose(self, problem, b):
        self.nodes += 1
        if problem.terminal(b)[1] == "COMMIT":
            return None
        acts = tuple(problem.actions(b))
        if not acts:
            return None
        if self.action is not None:
            return self.action if self.action in acts else None
        return acts[0]


__all__ = ["CERTIFICATES", "Condition", "DISPATCH_SCOPE", "DirectPolicy", "DispatchDecision", "FAILS", "Features",
           "HOLDS", "Mode", "ProbeBounds", "TaskStructure", "UNKNOWN", "dispatch", "probe"]
