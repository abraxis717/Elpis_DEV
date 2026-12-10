"""Deterministic reference controller over BunnyNet (R9D).

Planning. Under BunnyNet's declared linear model with known covariances, identifiability,
the estimator weights, V, every bias term and the exact admission decision depend only on
designs, covariances and provenance, never on observed values; only the estimate does.
``PlanningOracle`` applies hypothetical acquisitions (placeholder observations) through
BunnyNet's own structural governor and assesses them with its own epistemic governor, both
pure. It returns a ``DesignView``, which has no estimate field, so planning cannot look at
data. The plan, the stopping time and the committed design therefore depend only on the
declared candidates and on which acquisitions succeeded; data are read once, when BunnyNet
admits and commits the answer. A fixed-time coverage statement at that single look is
consistent with this provided acquisition failures are independent of the observation noise
(an outcome-model assumption the controller does not check). A controller whose stopping
depends on observed values must use the union schedule (``run_sequential_sign``).

Decision problem. Beliefs are (acquired, attempted) candidate sets relative to the live state.
The action-outcome model is each candidate's declared success probability. Terminal values
are the declared COMMIT reward when BunnyNet would admit the query, else the ABSTAIN reward.
The shared operator in ``ralph.decision`` gives the optimal plan, k-step lookahead (depth 1 is
the task-value greedy rule J(a|b) = E[L(b) - L(b')] - C(a)) and exact policy evaluation.

Baselines: no acquisition; fixed order (a fixed number of reads in declared order);
uncertainty-only (largest information gain under a declared Gaussian prior, which is not
task value); task-value greedy; calibration-aware (identifiability first, then smallest
radius, cost-blind); exact dynamic programming.

Hard epistemic constraint. ``run_episode`` commits only through ``BunnyNet.admit`` and
``BunnyNet.commit_answer`` on the live state. It has no other path to COMMIT.
Resource exhaustion during planning is reported as such, never as infeasibility.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from math import ceil
from statistics import NormalDist

from .bunnynet.contracts import Disposition
from .bunnynet.exact import ZERO, SpecificationError, det, mat_add, rank
from .bunnynet.governor import (AddEvidence, AdmissionQuery, AdmissionReport, BunnyNet, BunnyNetState,
                                EpistemicGovernor, Rejection, StructuralGovernor)
from .bunnynet.resources import Meter, ResourceExhausted
from .bunnynet.sufficient_state import UnsupportedCorrelation, model_projection
from .bunnynet.uncertainty import CoverageSpec, scheduled_alpha
from .contracts import DESIGN_DETERMINED_SCOPE, Act, Episode, Step, TerminalRewards
from .decision import MAX_NODES, PlanningExhausted, plan
from .evidence import Candidate

D = Disposition


# --------------------------------------------------------------------------- design-only planning view

@dataclass(frozen=True)
class DesignView:
    """The design-determined part of an admission assessment. Deliberately has no estimate."""

    disposition: Disposition
    obligation: str
    identifiability: Disposition | None = None
    variance: Fraction | None = None
    bias_rational: Fraction | None = None
    bias_sqrt_terms: tuple = ()
    k_squared: Fraction | None = None
    radius_lower: Fraction | None = None
    radius_upper: Fraction | None = None
    method: str = ""
    coverage_claim: str = ""
    information: tuple | None = None  # G = L^T W L of the hypothetical state
    information_rank: int | None = None

    @classmethod
    def of(cls, rep: AdmissionReport, G, r) -> "DesignView":
        return cls(rep.disposition, rep.obligation, rep.identifiability, rep.variance, rep.bias_rational,
                   rep.bias_sqrt_terms, rep.k_squared, rep.radius_lower, rep.radius_upper, rep.method,
                   rep.coverage_claim, G, r)


class PlanningOracle:
    """Pure evaluation of hypothetical acquisition sets against one base state and one query."""

    def __init__(self, state: BunnyNetState, candidates, query: AdmissionQuery):
        if not isinstance(state, BunnyNetState) or not isinstance(query, AdmissionQuery):
            raise SpecificationError("oracle", "BunnyNetState and AdmissionQuery required")
        candidates = tuple(candidates)
        if any(not isinstance(c, Candidate) for c in candidates):
            raise SpecificationError("oracle.candidates", "Candidate objects required")
        self.order = tuple(c.cid for c in candidates)
        if len(set(self.order)) != len(self.order):
            raise SpecificationError("oracle.candidates", "duplicate candidate id")
        self.candidates = {c.cid: c for c in candidates}
        self.base, self.query = state, query
        self._rank = {cid: i for i, cid in enumerate(self.order)}
        self._states: dict = {(): state}
        self._views: dict = {}
        self._structural, self._epistemic = StructuralGovernor(), EpistemicGovernor()
        self.resource_limited = False

    def key(self, acquired) -> tuple:
        return tuple(sorted(acquired, key=self._rank.__getitem__))

    def _state(self, key: tuple):
        if key in self._states:
            return self._states[key]
        prev = self._state(key[:-1])
        if not isinstance(prev, BunnyNetState):
            result = prev
        else:
            c = self.candidates[key[-1]]
            try:
                result = self._structural.apply(prev, AddEvidence(c.partition, c.placeholder(), c.provenance),
                                                Meter(prev.policy))[0]
            except Rejection as r:
                result = (r.disposition, r.obligation)
            except UnsupportedCorrelation as e:
                result = (D.UNSUPPORTED_CORRELATION, str(e))
            except ResourceExhausted as e:
                self.resource_limited = True
                result = (D.RESOURCE_EXHAUSTED, f"{e.resource} bound {e.limit} (observed {e.observed})")
            except SpecificationError as e:
                result = (D.INVALID_SPECIFICATION, str(e))
        self._states[key] = result
        return result

    def feasible(self, acquired) -> bool:
        return isinstance(self._state(self.key(acquired)), BunnyNetState)

    def view(self, acquired) -> DesignView:
        key = self.key(acquired)
        if key in self._views:
            return self._views[key]
        st = self._state(key)
        if not isinstance(st, BunnyNetState):
            view = DesignView(st[0], st[1])
        else:
            meter = Meter(st.policy)
            rep = self._epistemic.assess(st, self.query, meter)
            G = r = None
            try:
                L = st.model(self.query.model)
                if L is not None:
                    G = model_projection(st.combined(), L, meter)[0]
                    r = rank(G, meter)
            except ResourceExhausted:
                self.resource_limited = True
            if rep.disposition is D.RESOURCE_EXHAUSTED:
                self.resource_limited = True
            view = DesignView.of(rep, G, r)
        self._views[key] = view
        return view


# --------------------------------------------------------------------------- decision problem

@dataclass(frozen=True)
class Belief:
    acquired: frozenset = frozenset()  # candidates whose evidence is in the state
    attempted: frozenset = frozenset()  # candidates already tried; none is retried


class AcquisitionProblem:
    """``ralph.decision`` protocol over BunnyNet design states."""

    def __init__(self, oracle: PlanningOracle, rewards: TerminalRewards, max_acquisitions: int):
        if not isinstance(rewards, TerminalRewards):
            raise SpecificationError("rewards", "TerminalRewards required")
        if type(max_acquisitions) is not int or max_acquisitions < 0:
            raise SpecificationError("max_acquisitions", "nonnegative int")
        self.oracle, self.rewards, self.max_acquisitions = oracle, rewards, max_acquisitions

    def key(self, b: Belief):
        return (self.oracle.key(b.acquired), self.oracle.key(b.attempted))

    def terminal(self, b: Belief):
        if self.oracle.view(b.acquired).disposition is D.ADMITTED:
            return self.rewards.commit, "COMMIT"
        return self.rewards.abstain, "ABSTAIN"

    def actions(self, b: Belief) -> tuple:
        if len(b.attempted) >= self.max_acquisitions:
            return ()
        return tuple(c for c in self.oracle.order
                     if c not in b.attempted and self.oracle.feasible(b.acquired | {c}))

    def cost(self, b: Belief, cid: str) -> Fraction:
        return self.oracle.candidates[cid].cost

    def outcomes(self, b: Belief, cid: str) -> tuple:
        p = self.oracle.candidates[cid].success
        out = [(p, Belief(b.acquired | {cid}, b.attempted | {cid}))]
        if p < 1:
            out.append((1 - p, Belief(b.acquired, b.attempted | {cid})))
        return tuple(out)

    @staticmethod
    def label(cid: str) -> str:
        return f"ACQUIRE({cid})"


# --------------------------------------------------------------------------- policies

class Policy:
    name = "policy"

    def __init__(self):
        self.nodes = 0

    def choose(self, problem: AcquisitionProblem, b: Belief):
        raise NotImplementedError

    def __call__(self, problem: AcquisitionProblem, b: Belief):  # the decision.evaluate_policy protocol
        return self.choose(problem, b)


class ExactPolicy(Policy):
    """Full recursion: optimal under the declared rewards, costs and outcome model."""
    name = "exact_dp"

    def __init__(self, max_nodes: int = MAX_NODES):
        super().__init__()
        self.max_nodes = max_nodes

    def choose(self, problem, b):
        p = plan(problem, b, max_nodes=self.max_nodes)
        self.nodes += p.nodes
        return p.choice


class LookaheadPolicy(Policy):
    """k-step lookahead. depth=1 is the task-value greedy rule (argmax J, stop if no J > 0)."""

    def __init__(self, depth: int, max_nodes: int = MAX_NODES):
        super().__init__()
        if type(depth) is not int or depth < 1:
            raise SpecificationError("depth", "positive int")
        self.depth, self.max_nodes = depth, max_nodes
        self.name = "task_value_greedy" if depth == 1 else f"lookahead_{depth}"

    def choose(self, problem, b):
        p = plan(problem, b, max_nodes=self.max_nodes, depth=self.depth)
        self.nodes += p.nodes
        return p.choice


class NoAcquisitionPolicy(Policy):
    name = "no_acquisition"

    def choose(self, problem, b):
        return None


class FixedOrderPolicy(Policy):
    """Fixed-depth baseline: the first ``reads`` feasible candidates in declared order, then stop."""

    def __init__(self, reads: int):
        super().__init__()
        self.reads = reads
        self.name = f"fixed_order_{reads}"

    def choose(self, problem, b):
        if len(b.attempted) >= self.reads:
            return None
        acts = problem.actions(b)
        return acts[0] if acts else None


class InformationPolicy(Policy):
    """Uncertainty-only baseline: largest det(P0 + G')/det(P0 + G) under a declared Gaussian prior
    precision P0 (Gaussian information gain about all model coordinates if the read succeeds).
    Ignores the task target, costs and success probabilities, and acquires up to ``reads`` times.
    Entropy reduction is not task value; no optimality claim is made for this criterion."""

    def __init__(self, prior_precision, reads: int):
        super().__init__()
        self.prior, self.reads = prior_precision, reads
        self.name = f"uncertainty_only_{reads}"

    def gain_ratio(self, problem, acquired, cid) -> Fraction:
        o = problem.oracle
        G0, G1 = o.view(acquired).information, o.view(acquired | {cid}).information
        base = det(mat_add(self.prior, G0))
        if base <= 0:
            raise SpecificationError("prior_precision", "P0 + G must be positive definite")
        return det(mat_add(self.prior, G1)) / base

    def choose(self, problem, b):
        if len(b.attempted) >= self.reads:
            return None
        best, best_ratio = None, None
        for c in problem.actions(b):
            r = self.gain_ratio(problem, b.acquired, c)
            if best_ratio is None or r > best_ratio:
                best, best_ratio = c, r
        return best


class IdentifiabilityFirstPolicy(Policy):
    """Calibration-aware heuristic: while the target is not identifiable, take the cheapest read that
    makes it identifiable, else the one that raises rank(G) most; once identifiable, the read with
    the smallest resulting radius. Stops when admitted or after ``reads``. Cost-blind."""

    def __init__(self, reads: int):
        super().__init__()
        self.reads = reads
        self.name = f"calibration_aware_{reads}"

    def choose(self, problem, b):
        o = problem.oracle
        if len(b.attempted) >= self.reads or o.view(b.acquired).disposition is D.ADMITTED:
            return None
        acts = problem.actions(b)
        if not acts:
            return None
        order = {c: i for i, c in enumerate(acts)}
        views = {c: o.view(b.acquired | {c}) for c in acts}
        cost = {c: o.candidates[c].cost for c in acts}
        if o.view(b.acquired).identifiability is not D.IDENTIFIABLE_CERTIFIED:
            making = [c for c in acts if views[c].identifiability is D.IDENTIFIABLE_CERTIFIED]
            if making:
                return min(making, key=lambda c: (cost[c], order[c]))
            return max(acts, key=lambda c: ((views[c].information_rank or 0), -cost[c], -order[c]))
        big = Fraction(10) ** 30
        return min(acts, key=lambda c: (views[c].disposition is not D.ADMITTED,
                                        views[c].radius_upper if views[c].radius_upper is not None else big,
                                        views[c].variance if views[c].variance is not None else big,
                                        cost[c], order[c]))


def baseline_policies(prior_precision, reads: int, max_nodes: int = MAX_NODES) -> tuple:
    return (NoAcquisitionPolicy(), FixedOrderPolicy(reads), InformationPolicy(prior_precision, reads),
            LookaheadPolicy(1, max_nodes), IdentifiabilityFirstPolicy(reads), ExactPolicy(max_nodes))


# --------------------------------------------------------------------------- episodes

def _final(policy, steps, act, reason, cost, rewards, looks, nodes, limited, estimate=None, radius=None, claim=""):
    reward = rewards.commit if act is Act.COMMIT else rewards.abstain
    return Episode(policy, tuple(steps), act, reason, cost, reward, estimate, radius, looks, claim, nodes, limited)


def run_episode(bn: BunnyNet, world, candidates, query: AdmissionQuery, rewards: TerminalRewards,
                policy: Policy, *, max_acquisitions: int, revisions=()) -> Episode:
    """Run one controller episode against a live BunnyNet and an evidence source.

    ``revisions`` is ((after_acquisition_count, transition), ...): external revisions (for
    example a source revoked by an audit) applied transactionally; planning then restarts from
    the live state with the candidates not yet attempted.
    """
    candidates = tuple(candidates)
    pending = sorted(revisions, key=lambda r: r[0])
    steps, cost, nodes0 = [], ZERO, policy.nodes
    attempted: set = set()
    oracle = PlanningOracle(bn.state, candidates, query)
    problem = AcquisitionProblem(oracle, rewards, max_acquisitions)
    belief = Belief()
    limited = False

    def replan():
        nonlocal oracle, problem, belief, limited
        limited = limited or oracle.resource_limited
        rest = tuple(c for c in candidates if c.cid not in attempted)
        oracle = PlanningOracle(bn.state, rest, query)
        problem = AcquisitionProblem(oracle, rewards, max_acquisitions - len(attempted))
        belief = Belief()

    while True:
        while pending and pending[0][0] <= len(attempted):
            _, transition = pending.pop(0)
            out = bn.apply(transition)
            steps.append(Step(Act.REVISE, None, ZERO, out.disposition.value, (("transition", type(transition).__name__),
                                                                              ("obligation", out.obligation))))
            replan()
        try:
            choice = policy.choose(problem, belief)
        except PlanningExhausted as e:
            return _final(policy.name, steps, Act.ABSTAIN, f"RESOURCE_EXHAUSTED: {e}", cost, rewards, 0,
                          policy.nodes - nodes0, True)
        if choice is None:
            break
        if choice not in problem.actions(belief):
            raise SpecificationError("policy", f"{policy.name} chose infeasible action {choice!r}")
        c = oracle.candidates[choice]
        attempted.add(choice)
        cost += c.cost
        z = world.acquire(c)
        if z is None:
            steps.append(Step(Act.ACQUIRE, choice, c.cost, "ACQUISITION_FAILED"))
            belief = Belief(belief.acquired, belief.attempted | {choice})
            continue
        out = bn.apply(AddEvidence(c.partition, c.block(z), c.provenance))
        steps.append(Step(Act.ACQUIRE, choice, c.cost, out.disposition.value, out.details))
        if out.disposition is D.COMMITTED:
            belief = Belief(belief.acquired | {choice}, belief.attempted | {choice})
        else:
            belief = Belief(belief.acquired, belief.attempted | {choice})
    limited = limited or oracle.resource_limited
    nodes = policy.nodes - nodes0
    view = oracle.view(belief.acquired)
    if view.disposition is not D.ADMITTED:
        reason = view.disposition.value + (f": {view.obligation}" if view.obligation else "")
        return _final(policy.name, steps, Act.ABSTAIN, reason, cost, rewards, 0, nodes, limited)
    rep, cert = bn.admit(query)  # the single look at observed values
    if cert is None:
        return _final(policy.name, steps, Act.ABSTAIN, f"LIVE_{rep.disposition.value}", cost, rewards, 1, nodes, limited)
    out = bn.commit_answer(query, cert)
    if out.disposition is not D.COMMITTED:
        return _final(policy.name, steps, Act.ABSTAIN, f"ANSWER_{out.disposition.value}", cost, rewards, 1, nodes,
                      limited)
    steps.append(Step(Act.COMMIT, None, ZERO, out.disposition.value, out.details))
    return _final(policy.name, steps, Act.COMMIT, D.ADMITTED.value, cost, rewards, 1, nodes, limited,
                  out.detail("estimate"), out.detail("radius_upper"), rep.coverage_claim + "; " + DESIGN_DETERMINED_SCOPE)


# --------------------------------------------------------------------------- data-dependent stopping (BN-C15)

@dataclass(frozen=True)
class SignEpisode:
    final: Act
    reason: str
    sign: int | None
    looks: int
    radii: tuple  # radius_upper at each look (None where not admitted)
    claims: tuple  # coverage claim at each look
    cost: Fraction


def gaussian_k_for_look(alpha, look: int, digits: int = 4) -> Fraction:
    """A declared rational k above the union-schedule Gaussian quantile at this look (float-derived;
    BunnyNet re-verifies it in floating point with a margin and labels the claim accordingly)."""
    a_t = float(scheduled_alpha(Fraction(alpha), look))
    quantile = NormalDist().inv_cdf(1.0 - a_t / 2.0)
    scale = 10 ** digits
    return Fraction(ceil(quantile * scale) + 1, scale)


def run_sequential_sign(bn: BunnyNet, world, candidates, *, model: str, target, u_max, alpha,
                        kind: str = "CHEBYSHEV", monitoring: str = "UNION_SCHEDULE") -> SignEpisode:
    """Decide sign(tau) with data-dependent stopping: after each read, look at the admitted interval
    and stop when it excludes zero. Every look reads observed values, so each is declared adaptive
    with its look index. FIXED_TIME is refused by BunnyNet for such looks; UNION_SCHEDULE is the
    supported scope (conditional on per-look validity)."""
    radii, claims, cost = [], [], ZERO
    for t, c in enumerate(candidates, start=1):
        z = world.acquire(c)
        cost += c.cost
        if z is None or bn.apply(AddEvidence(c.partition, c.block(z), c.provenance)).disposition is not D.COMMITTED:
            radii.append(None)
            claims.append("NO_EVIDENCE")
            continue
        k = gaussian_k_for_look(alpha, t) if kind == "GAUSSIAN" else None
        query = AdmissionQuery(model, target, u_max, CoverageSpec(kind, alpha, monitoring, t, True, k))
        rep = bn.assess(query)
        radii.append(rep.radius_upper if rep.disposition is D.ADMITTED else None)
        claims.append(rep.coverage_claim or rep.disposition.value)
        if rep.disposition is D.UNSUPPORTED_ASSUMPTION:
            return SignEpisode(Act.ABSTAIN, f"{rep.disposition.value}: {rep.obligation}", None, t, tuple(radii),
                               tuple(claims), cost)
        if rep.disposition is D.ADMITTED and abs(rep.estimate) > rep.radius_upper:
            rep2, cert = bn.admit(query)
            out = bn.commit_answer(query, cert) if cert is not None else None
            if out is not None and out.disposition is D.COMMITTED:
                sign = 1 if out.detail("estimate") > 0 else -1
                return SignEpisode(Act.COMMIT, D.ADMITTED.value, sign, t, tuple(radii), tuple(claims), cost)
    return SignEpisode(Act.ABSTAIN, "INTERVAL_NEVER_EXCLUDED_ZERO", None, len(radii), tuple(radii), tuple(claims), cost)
