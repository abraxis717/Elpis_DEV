"""R11F: latent controller foundations: state sufficiency and a trainless reference prototype (brief section 8).

A hand-designed representation is not a learned latent reasoning model. Everything in this module is fixed,
deterministic and hand-specified: the encodings are explicit functions of the exact reasoning state, the
controllers are hand rules or exact planners, and nothing is trained or fitted. The module states the contract
that a later learned recurrent RALPH controller would have to meet, and it measures how much decision-relevant
information compact encodings of the reasoning state lose. It does not touch the Tower, adds no neural parameter
and imports no evaluation generator.

Specialized functions (brief 8.1) and where each one lives in R11
-----------------------------------------------------------------
* Represent unresolved task state: ``deliberation.ReasoningState`` and its ``StateContract`` (R11D); the encoders
  here map that state to candidate compact representations.
* Maintain candidate hypotheses: ``ReasoningState.possible_violators`` and ``family_members`` (the declared
  family, narrowed by reports); BunnyNet eliminates members on the evidence.
* Evaluate evidence sufficiency: BunnyNet's robust admission (``Admission.assess``, ``Admission.certify``).
* Evaluate prospective operations: a planner's action values (``Reference.q``) or a controller's rule.
* Select an internal reasoning action: ``Controller.decide``, inside the action mask.
* Revise the state after the result: ``deliberation.transition`` (checked), then re-encoding and BunnyNet's
  re-assessment.
* Decide whether further computation has value: the stop value against the action values, under the action
  and compute budgets.
* Stop or abstain: a commitment exists only through BunnyNet's certificate and its verification.
Token generation stays with the Tower. BunnyNet stays the independent epistemic admission authority.

The cycle (brief 8.2), as ``run_latent_episode`` implements it
----------------------------------------------------------------
exact reasoning state S_t (observable, truth-free) -> observation: the encoding E(S_t) with the action mask ->
controller: a decision (an action, STOP or ABSTAIN) -> host: the operation and its observed consequence o_t ->
``transition(S_t, a_t, o_t)`` (a refused transition keeps S_t) -> BunnyNet's assessment of S_{t+1} -> E(S_{t+1}).
The loop runs under a bounded resource policy. Its output is an action, a stopping disposition or a contribution
to the reasoning state, never a vocabulary distribution. This is a proposal for an interface, not a qualified
neural implementation: the exact state is kept beside the compact one, and the compact one is recomputed from it,
never updated on its own.

Contracts (brief 8.4)
---------------------
* Observation: a controller receives a ``LatentInput``: the encoder's name and vector, the mask (every declared
  action with allowed or the reason it is masked) and the remaining compute. Nothing from the host or the
  evaluator reaches it. A privileged controller (an exact planner) also receives the exact reasoning state, which
  is observable and truth-free.
* State update: the state changes only through ``deliberation.transition``. A refused transition ends the episode
  as an abstention and keeps the last state.
* Action mask: a decision naming a masked or undeclared action is refused (MASK_REFUSED); the episode ends without
  a commitment, whatever BunnyNet would certify.
* Budget: action costs are charged against the task's budget (the mask excludes what the budget cannot pay).
  Compute is charged per decision (``DECISION_UNITS``) and per planner node. Past ``max_steps`` or
  ``compute_limit`` the episode ends RESOURCE_EXHAUSTED, with no commitment.
* Termination: STOP asks BunnyNet for a commitment; ABSTAIN ends without one. A STOP commits (COMMITTED) only if
  BunnyNet certifies the actual evidence at the controller's level K, ``verify_robust`` finds no problem, a
  privileged controller's own commit rule agrees and the adaptivity rule holds; otherwise the episode is ABSTAINED
  with the reason. The adaptivity rule (R11D): a controller whose decisions can depend on reading values commits
  only at a (design, family) pair it declared before reading any value, with at most K pairs. A non-privileged
  controller is value-blind only if its encoder is (``VALUE_BLIND_ENCODERS``); otherwise it must declare its pairs.
* Independent verification: no compact component can certify. Whatever a controller claims (``Decision.claims``)
  is recorded and ignored; only ``Admission.certify`` on the exact state commits.
* Deterministic replay: ``replay`` re-runs a controller on a recorded episode's observations and must reproduce
  the episode digest (every input, decision, observation and disposition).

State sufficiency (brief 8.3)
-----------------------------
``sufficiency`` enumerates every canonical reasoning state reachable from a task's initial support (all actions
and all outcomes under the declared model) and solves the exact Bayes problem at K = 1 there (``Reference``): V*,
every action value and the optimal decision set (STOP or an action). The reference is the exact decision problem
over the exact state; it ignores R11D's adaptivity allocation, so it measures the information a controller needs
before any restriction of where it may commit. A controller observes an encoding together with the mask, so
states are grouped by (encoding, mask). For each encoder the analysis reports
* decision collisions: groups whose states have no common optimal decision (no rule that sees only the
  observation is optimal on the whole group), over all reachable states and over the states the reference policy
  reaches;
* value aliasing: groups whose states have different V*;
* predictive violations: groups whose states differ in their stop value or in the distribution of the next
  observation under some action (the observation is not a Markov state for its own future);
* the observation value V_obs (``observation_value``): the best expected utility of any controller that sees only
  the observations, remembers all of them and its own actions (a recurrent controller fed by the encoder), by an
  exact recursion over beliefs. V* - V_obs is the decision-relevant information the encoding loses for such a
  controller; it is reported as None when the belief recursion exceeds its budget.
The exact key (``EXACT``) is the reference: equal keys have equal futures by construction (R11D), so every count
is zero for it. A small vector that reconstructs the current estimate is not thereby sufficient.

Constructed decision pairs (``aspect_pairs``, ``target_pairs``): for each aspect the brief lists (task identity and
target, remaining uncertainty, unresolved model alternatives, identifiability status, outstanding verification
obligations, evidence provenance, remaining resources, available actions, recent action outcomes, termination
conditions), every pair of reachable histories that differ in that aspect only and whose exact optimal next
decisions are disjoint; an encoder that maps such a pair to one encoding and one mask is insufficient for that
aspect. The pairs are built from the reachable set by grouping on the other components of the exact key (see
``_aspect_blocks``); TASK_TARGET compares each history with itself under a variant of the task.

Reference traces (brief 8.5)
----------------------------
``trace_record`` writes one episode as a trace: the truth-free controller input, the admissible actions, the
decision, the outcome, its cost and the resulting state at every step, with two label sets: the exact K = 1 Bayes
action values (which ignore the adaptivity allocation) and the generating planner's own route values. A trace is
POLICY_OPTIMAL_DECLARED_MODEL only if its generator is R11D's ``oc_exact`` with a certificate that its plan is
optimal over R11D's admissible class (``class_optimality``) and the world is the declared one; MODEL_RELATIVE if the
world violates the declared model; HEURISTIC otherwise. The world, the truth and the realized utility are recorded
in an evaluator-only section and never enter an input (``validate_trace``). The traces are a small specimen of the
format, not a training corpus.
"""
from __future__ import annotations

import hashlib
import heapq
from dataclasses import dataclass, field
from fractions import Fraction
from functools import lru_cache

from .bunnynet.exact import ONE, ZERO, SpecificationError, canonical
from .decision import PlanningExhausted
from .deliberation import (MAX_NODES, Action, Admission, Context, Objective, Observation, OutcomeProblem,
                           ReasoningState, RestrictedObjective, Search, TaskSpec, TransitionRejected,
                           canonical_state, commit_pair, committing_pairs, design_belief, initial_state,
                           initial_support, make_policy, pinned, transition)

REPRESENTATION = "HAND_DESIGNED"
LEARNED = False
LABEL = "A hand-designed representation is not a learned latent reasoning model."
ENCODERS = ("ESTIMATE", "ESTIMATE_INTERVAL", "ESTIMATE_INTERVAL_BUDGET", "SUFFICIENT_STATISTICS",
            "CONTRACT_SUMMARY", "DESIGN_FEATURES", "FIXED_FEATURES", "EXACT")
COMPACT = ENCODERS[:-1]
VALUE_BLIND_ENCODERS = ("DESIGN_FEATURES",)  # functions of the design, reports, availability and budget only
STOP = "STOP"
DECISION_UNITS = 1  # compute units charged per controller decision
SOURCE_SLOTS, DIAGNOSTIC_SLOTS = 4, 2
AVAILABILITY_CODES = {"UNKNOWN": 0, "AVAILABLE": 1, "KNOWN_UNAVAILABLE": 2, "FAILED_TRANSIENT": 3, "EXHAUSTED": 4}
CONSISTENCY_CODES = {"NOT_TESTED": 0, "CONSISTENT": 1, "INCONSISTENT": 2, "FAMILY_REFUTED": 3}
DISPOSITIONS = ("COMMITTED", "ABSTAINED", "RESOURCE_EXHAUSTED", "MASK_REFUSED")
# DESIGN_FEATURES layout: counts (4 source slots), availability codes (4), report codes (2), remaining budget,
# plausible family members, pinned (R10's design criterion). FIXED_FEATURES prepends certified, interval width,
# estimate and the consistency code.
DESIGN_LAYOUT = ("count",) * SOURCE_SLOTS + ("availability",) * SOURCE_SLOTS + ("report",) * DIAGNOSTIC_SLOTS + \
    ("remaining_budget", "members", "pinned")
FIXED_LAYOUT = ("certified", "width", "estimate", "consistency") + DESIGN_LAYOUT
ASPECTS = ("TASK_TARGET", "REMAINING_UNCERTAINTY", "MODEL_ALTERNATIVES", "IDENTIFIABILITY",
           "VERIFICATION_OBLIGATIONS", "EVIDENCE_PROVENANCE", "REMAINING_RESOURCES", "AVAILABLE_ACTIONS",
           "RECENT_OUTCOMES", "TERMINATION")
BASE_ASPECTS = ("REMAINING_UNCERTAINTY", "MODEL_ALTERNATIVES", "VERIFICATION_OBLIGATIONS", "EVIDENCE_PROVENANCE",
                "REMAINING_RESOURCES", "AVAILABLE_ACTIONS", "RECENT_OUTCOMES")
DERIVED_ASPECTS = ("IDENTIFIABILITY", "TERMINATION")  # filters over the pairs of every base construction
# TASK_TARGET variants: the same histories under the task with the loss of a false commitment doubled (the utility
# target) and with u_max halved (the precision target).
TARGET_VARIANTS = (("loss", Fraction(2)), ("u_max", Fraction(1, 2)))
STOP_ONLY = frozenset((STOP,))


# --------------------------------------------------------------------------- encoders

def estimate(state: ReasoningState) -> Fraction | None:
    """The precision-weighted mean of the canonical readings (the state's own frame); None without readings."""
    var = {s.name: s.variance for s in state.task.sources}
    stats = state.stats()
    lam = sum((Fraction(n) / var[s] for s, n, _ in stats), ZERO)
    if lam == 0:
        return None
    return sum((Fraction(t) / var[s] for s, _, t in stats), ZERO) / lam


def _slots(task: TaskSpec) -> None:
    if len(task.sources) > SOURCE_SLOTS or len(task.diagnostics) > DIAGNOSTIC_SLOTS:
        raise SpecificationError("features", f"at most {SOURCE_SLOTS} sources and {DIAGNOSTIC_SLOTS} diagnostics")


def design_features(state: ReasoningState) -> tuple:
    """The value-blind fixed-width vector (13 exact numbers, ``DESIGN_LAYOUT``): readings per source slot,
    availability code per source slot, report code per diagnostic slot (0 not run, 1 NONE, 2 + the subject's
    index), remaining budget, plausible family members and R10's pinned criterion (1 or 0). Absent slots are -1.
    No entry depends on a reading value."""
    task = state.task
    _slots(task)
    pad = [Fraction(-1)] * (SOURCE_SLOTS - len(task.sources))
    counts = state.counts()
    srcs = [Fraction(counts.get(s.name, 0)) for s in task.sources] + pad
    avail = [Fraction(AVAILABILITY_CODES[state.availability(s.name)]) for s in task.sources] + pad
    reports = dict(state.reports)
    reps = []
    for d in task.diagnostics:
        r = reports.get(d.name)
        reps.append(Fraction(0 if r is None else 1 if r == "NONE" else 2 + d.subjects.index(r)))
    reps += [Fraction(-1)] * (DIAGNOSTIC_SLOTS - len(task.diagnostics))
    return tuple(srcs + avail + reps + [task.budget - state.spent, Fraction(len(state.family_members())),
                                        Fraction(int(pinned(state)))])


def fixed_features(state: ReasoningState, view) -> tuple:
    """The fixed-width vector (17 exact numbers, ``FIXED_LAYOUT``): BunnyNet's certified flag at K = 1, the interval
    width (-1 if none), the estimate (0 if none) and the consistency code, then ``design_features``."""
    est = estimate(state)
    width = (view.upper - view.lower) if view.lower is not None else Fraction(-1)
    return (Fraction(int(view.certified)), width, est if est is not None else ZERO,
            Fraction(CONSISTENCY_CODES.get(view.consistency, -1))) + design_features(state)


@lru_cache(maxsize=256)
def task_digest(task: TaskSpec) -> str:
    return task.digest()


def encode(name: str, state: ReasoningState, admission: Admission) -> tuple:
    """The encoding ``name`` of ``state``. ``admission`` supplies BunnyNet's view at K = 1 (cached)."""
    if name not in ENCODERS:
        raise SpecificationError("encoder", f"one of {ENCODERS}")
    if name == "EXACT":
        return (task_digest(state.task), state.key())
    if name == "SUFFICIENT_STATISTICS":
        return (state.stats(), tuple(sorted(state.reports)),
                tuple(state.availability(s.name) for s in state.task.sources), state.spent)
    if name == "DESIGN_FEATURES":
        return design_features(state)
    view = admission.assess(state, 1)
    if name == "ESTIMATE":
        return (estimate(state),)
    if name == "ESTIMATE_INTERVAL":
        return (estimate(state), view.disposition, view.lower, view.upper)
    if name == "ESTIMATE_INTERVAL_BUDGET":
        return (estimate(state), view.disposition, view.lower, view.upper, state.task.budget - state.spent)
    if name == "FIXED_FEATURES":
        return fixed_features(state, view)
    c = state.contract(admission)  # CONTRACT_SUMMARY: the eight components without the raw evidence values
    return (c.task, state.design(), c.plausible_models, c.authority_state, c.uncertainty, c.outstanding_obligations,
            c.available_actions, c.remaining_budget)


def mask_of(state: ReasoningState) -> tuple:
    """((action label, allowed, reason), ...) for every declared action, in declared order."""
    return tuple((a.label, ok, reason) for a, ok, reason in state.masked())


def observe(name: str, state: ReasoningState, admission: Admission) -> tuple:
    """What a controller sees of ``state`` through encoder ``name``: (encoding, mask)."""
    return encode(name, state, admission), mask_of(state)


def digest_of(value) -> str:
    return hashlib.sha256(canonical(value).encode()).hexdigest()


# --------------------------------------------------------------------------- the exact reference (K = 1, Bayes)

class Reference:
    """The exact Bayes problem at K = 1 under the declared model, solved by R11D's ``Search``: V*, action values,
    optimal decision sets and the reference policy (``Search``'s choice: stop first, then declared order)."""

    def __init__(self, task: TaskSpec, *, max_nodes: int = MAX_NODES):
        self.task = task
        self.ctx = Context(task)
        self.problem = OutcomeProblem(Objective(task, self.ctx.model, self.ctx.admission, 1, "BAYES"))
        self.search = Search(self.problem, max_nodes=max_nodes)
        self.starts = self._starts()

    def _starts(self) -> tuple:
        """((probability, canonical start state), ...): the initial support under the declared prior, merged by key
        (one empty state if the task has no initial readings)."""
        if not self.task.initial:
            return ((ONE, ReasoningState(self.task)),)
        prior = self.task.scenario_prior()
        mass: dict = {}
        for z, outs in initial_support(self.task, self.ctx.model).items():
            for p, st in outs:
                cs = canonical_state(st)
                prev = mass.get(cs.key())
                mass[cs.key()] = (prev[0] if prev else cs, (prev[1] if prev else ZERO) + prior[z] * p)
        return tuple((p, st) for st, p in mass.values() if p > 0)

    def value(self, b: ReasoningState) -> Fraction:
        return self.search.value(b)

    def q(self, b: ReasoningState) -> dict:
        """{decision label: value}: STOP (the terminal utility) and every admissible action."""
        out = {STOP: self.problem.terminal(b)[0]}
        for a in self.problem.actions(b):
            out[a.label] = self.search.q(b, a, None)
        return out

    def optimal(self, b: ReasoningState) -> frozenset:
        qs = self.q(b)
        best = max(qs.values())
        return frozenset(k for k, v in qs.items() if v == best)

    def policy(self, b: ReasoningState):
        """The reference decision at ``b``: an Action, or None to stop."""
        return self.search.choice(b)

    def start_value(self) -> Fraction:
        return sum((p * self.value(st) for p, st in self.starts), ZERO)

    def commit_pairs(self, *, max_nodes: int = MAX_NODES) -> frozenset:
        """The (design, family) pairs at which the reference policy commits over the declared support. The
        reference is a valid value-adaptive controller at K = 1 only if there is at most one."""
        return committing_pairs(self.problem, self.policy, [st for _, st in self.starts], max_nodes=max_nodes)


def reachable(ref: Reference, *, max_states: int = MAX_NODES) -> dict:
    """{key: canonical state} for every state reachable from the start support under any admissible actions."""
    out, stack = {}, [st for _, st in ref.starts]
    while stack:
        b = stack.pop()
        k = b.key()
        if k in out:
            continue
        out[k] = b
        if len(out) > max_states:
            raise PlanningExhausted(max_states, len(out))
        for a in ref.problem.actions(b):
            for _, nb in ref.problem.outcomes(b, a):
                if nb.key() not in out:
                    stack.append(nb)
    return out


def occupancy(ref: Reference, policy, *, max_states: int = MAX_NODES) -> dict:
    """{key: probability that ``policy`` (state -> Action or None) visits the state} from the start support. Every
    action has a positive cost, so ordering states by spending processes each one after all of its parents."""
    mass, states, heap, n = {}, {}, [], 0
    for p, st in ref.starts:
        k = st.key()
        if k not in mass:
            states[k], mass[k] = st, ZERO
            heapq.heappush(heap, (st.spent, n, k))
            n += 1
        mass[k] += p
    while heap:
        _, _, k = heapq.heappop(heap)
        b = states[k]
        if len(states) > max_states:
            raise PlanningExhausted(max_states, len(states))
        a = policy(b)
        if a is None:
            continue
        for p, nb in ref.problem.outcomes(b, a):
            nk = nb.key()
            if nk not in mass:
                states[nk], mass[nk] = nb, ZERO
                heapq.heappush(heap, (nb.spent, n, nk))
                n += 1
            mass[nk] += mass[k] * p
    return mass


def policy_value(ref: Reference, policy) -> Fraction:
    """Exact Bayes value of ``policy`` (state -> Action or None) from the start support."""
    memo: dict = {}

    def v(b):
        k = b.key()
        hit = memo.get(k)
        if hit is not None:
            return hit
        a = policy(b)
        if a is None:
            out = ref.problem.terminal(b)[0]
        else:
            out = -ref.problem.cost(b, a)
            for p, nb in ref.problem.outcomes(b, a):
                out += p * v(nb)
        memo[k] = out
        return out

    return sum((p * v(st) for p, st in ref.starts), ZERO)


@dataclass
class EncoderReport:
    encoder: str
    states: int = 0
    groups: int = 0  # distinct observations (encoding, mask)
    decision_collisions: int = 0  # groups with no common optimal decision (all reachable states)
    colliding_states: int = 0  # states in such groups
    on_policy_collisions: int = 0  # the same, among the states the reference policy reaches
    value_aliased: int = 0  # groups with more than one V*
    predictive_violations: int = 0  # groups that are not Markov for the observation's own future
    v_obs: Fraction | None = None  # the best value of any controller that sees only the observations (None: over budget)
    belief_nodes: int = 0
    examples: list = field(default_factory=list)  # up to 2 colliding pairs: (state, optimal, state, optimal)

    def summary(self, v_star: Fraction | None = None) -> dict:
        out = {"encoder": self.encoder, "states": self.states, "groups": self.groups,
               "decision_collisions": self.decision_collisions, "colliding_states": self.colliding_states,
               "on_policy_collisions": self.on_policy_collisions, "value_aliased": self.value_aliased,
               "predictive_violations": self.predictive_violations, "v_obs": self.v_obs,
               "belief_nodes": self.belief_nodes}
        if v_star is not None:
            out["information_loss"] = None if self.v_obs is None else v_star - self.v_obs
        return out


def describe(state: ReasoningState) -> tuple:
    """A readable, truth-free description of a state: (readings, reports, attempts, spent)."""
    return (tuple(state.readings), tuple(state.reports), tuple(state.attempts), state.spent)


def commit_utility(ref: Reference, state: ReasoningState) -> Fraction | None:
    """The Bayes value of committing at ``state`` if BunnyNet certifies it at K = 1 (None if it does not): the
    reference objective's commit value before its comparison with abstention."""
    obj = ref.problem.objective
    view = obj.admission.assess(state, 1)
    if not view.certified:
        return None
    cs = canonical_state(state)
    post = obj.model.posterior(cs.readings, cs.reports)
    if not post:
        return obj.nominal()
    return sum((pz * obj.commit_value(obj.model.p_in(cs.readings, z, view.lower, view.upper)) for z, pz in post.items()),
               ZERO)


def observation_value(ref: Reference, states: dict, obs: dict, *, max_nodes: int = MAX_NODES) -> tuple:
    """(V_obs, belief nodes): the optimal expected utility of a controller that sees only the observations
    ``obs[key]`` (encoding and mask) at every step and remembers all of them and its own actions (any recurrent
    controller fed by the encoder). Exact recursion over beliefs: the distribution over exact states given the
    observation history. At a belief the controller may abstain, stop (BunnyNet commits wherever it certifies) or
    take an action of the shared mask. Raises PlanningExhausted past ``max_nodes`` beliefs."""
    task = ref.task
    rank = {k: i for i, k in enumerate(states)}
    keys = list(states)
    stop_u = {}
    for k, b in states.items():
        u = commit_utility(ref, b)
        stop_u[k] = task.abstain if u is None else u
    memo: dict = {}

    def value(belief: tuple) -> Fraction:
        hit = memo.get(belief)
        if hit is not None:
            return hit
        if len(memo) >= max_nodes:
            raise PlanningExhausted(max_nodes, len(memo) + 1)
        best = max(task.abstain, sum((p * stop_u[keys[i]] for i, p in belief), ZERO))
        first = states[keys[belief[0][0]]]
        for a in ref.problem.actions(first):
            succ: dict = {}
            for i, p in belief:
                for q, nb in ref.problem.outcomes(states[keys[i]], a):
                    nk = nb.key()
                    d = succ.setdefault(obs[nk], {})
                    d[rank[nk]] = d.get(rank[nk], ZERO) + p * q
            v = -ref.problem.cost(first, a)
            for d in succ.values():
                tot = sum(d.values(), ZERO)
                v += tot * value(tuple(sorted((i, w / tot) for i, w in d.items())))
            if v > best:
                best = v
        memo[belief] = best
        return best

    groups: dict = {}
    for p, st in ref.starts:
        d = groups.setdefault(obs[st.key()], {})
        d[rank[st.key()]] = d.get(rank[st.key()], ZERO) + p
    total = ZERO
    for d in groups.values():
        tot = sum(d.values(), ZERO)
        total += tot * value(tuple(sorted((i, w / tot) for i, w in d.items())))
    return total, len(memo)


def sufficiency(task: TaskSpec, encoders=ENCODERS, *, max_nodes: int = MAX_NODES,
                belief_nodes: int | None = None, aspects: bool = True, targets=TARGET_VARIANTS,
                ref: Reference | None = None) -> dict:
    """The state-sufficiency analysis of ``task`` (see the module docstring). Raises PlanningExhausted past the
    node budget (the reference search, the reachable set or the occupancy walk); an observation value past
    ``belief_nodes`` (default ``max_nodes``) is reported as None. With ``aspects``, also the constructed decision
    pairs of every aspect (``aspect_pairs``; ``targets``: the task variants of TASK_TARGET). ``ref``: a Reference
    of ``task`` to reuse (its search must not be frozen yet)."""
    if ref is not None and ref.task != task:
        raise SpecificationError("sufficiency.ref", "a Reference of the same task")
    ref = ref or Reference(task, max_nodes=max_nodes)
    v_star = ref.start_value()  # solves the tree below every start state
    states = reachable(ref, max_states=max_nodes)
    occ = occupancy(ref, ref.policy, max_states=max_nodes)
    on_policy = {k for k, m in occ.items() if m > 0}
    qs = {k: ref.q(b) for k, b in states.items()}
    vals = {k: max(q.values()) for k, q in qs.items()}
    opt = {k: frozenset(d for d, v in qs[k].items() if v == vals[k]) for k in states}
    order = list(states)
    out = {"task": task.name, "family": task.family, "states": len(states), "on_policy_states": len(on_policy),
           "v_star": v_star, "reference_nodes": ref.search.nodes, "encoders": {}}
    adm = ref.ctx.admission
    observations = {}
    for name in encoders:
        rep = EncoderReport(name, states=len(states))
        obs = observations[name] = {k: observe(name, states[k], adm) for k in order}
        groups: dict = {}
        for k in order:
            groups.setdefault(obs[k], []).append(k)
        rep.groups = len(groups)
        for g, keys in groups.items():
            if not frozenset.intersection(*(opt[k] for k in keys)):
                rep.decision_collisions += 1
                rep.colliding_states += len(keys)
                if len(rep.examples) < 2:
                    a, b = _disjoint_pair(keys, opt)
                    rep.examples.append((describe(states[a]), sorted(opt[a]), describe(states[b]), sorted(opt[b])))
            pol = [k for k in keys if k in on_policy]
            if len(pol) > 1 and not frozenset.intersection(*(opt[k] for k in pol)):
                rep.on_policy_collisions += 1
            if len({vals[k] for k in keys}) > 1:
                rep.value_aliased += 1
            if len(keys) > 1 and not _markov(ref, [states[k] for k in keys], obs):
                rep.predictive_violations += 1
        try:
            rep.v_obs, rep.belief_nodes = observation_value(ref, states, obs,
                                                            max_nodes=belief_nodes if belief_nodes else max_nodes)
        except PlanningExhausted as e:
            rep.v_obs, rep.belief_nodes = None, e.observed
        out["encoders"][name] = rep
    if aspects:
        out["aspects"] = aspect_pairs(ref, states, opt, observations)
        if targets:
            out["aspects"]["TASK_TARGET"] = target_pairs(ref, states, opt, observations, targets,
                                                         max_nodes=max_nodes)
    return out


def _disjoint_pair(keys, opt):
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            if not opt[a] & opt[b]:
                return a, b
    return keys[0], keys[1]


def _markov(ref: Reference, members: list, obs: dict) -> bool:
    """True if every member has the stop value and, under each admissible action, the distribution of the next
    observation of the first member. Every child of a reachable state is reachable, so ``obs`` covers it."""

    def signature(b):
        nxt = []
        for a in ref.problem.actions(b):
            dist: dict = {}
            for p, nb in ref.problem.outcomes(b, a):
                o = obs[nb.key()]
                dist[o] = dist.get(o, ZERO) + p
            nxt.append((a, frozenset(dist.items())))
        return ref.problem.terminal(b)[0], tuple(nxt)

    first = signature(members[0])
    return all(signature(b) == first for b in members[1:])


def pair_report(a: ReasoningState, b: ReasoningState, encoders=ENCODERS, *, max_nodes: int = MAX_NODES,
                refs: dict | None = None) -> dict:
    """A constructed pair of histories (brief 8.3): each history's optimal decision set under its own task's exact
    reference, whether the sets are disjoint (the pair requires different next actions), and per encoder whether
    the pair is SEPARATED by the encoding, separated only by the mask (MASK_SEPARATES) or COLLIDES (same encoding
    and same mask: no observation-measurable rule is optimal on both)."""
    refs = refs if refs is not None else {}
    out = {}
    for tag, st in (("a", a), ("b", b)):
        ref = refs.get(st.task.digest())
        if ref is None:
            ref = refs[st.task.digest()] = Reference(st.task, max_nodes=max_nodes)
        cs = canonical_state(st)
        if ref.problem.refuted(cs) or not ref.problem.model.posterior(cs.readings, cs.reports):
            raise SpecificationError("pair", f"history {tag} is inconsistent with its declared model")
        out[tag] = {"optimal": sorted(ref.optimal(cs)), "q": ref.q(cs), "value": ref.value(cs), "ref": ref}
    disjoint = not set(out["a"]["optimal"]) & set(out["b"]["optimal"])
    verdict = {}
    for name in encoders:
        ea = encode(name, a, out["a"]["ref"].ctx.admission)
        eb = encode(name, b, out["b"]["ref"].ctx.admission)
        if ea != eb:
            verdict[name] = "SEPARATED"
        elif mask_of(a) != mask_of(b):
            verdict[name] = "MASK_SEPARATES"
        else:
            verdict[name] = "COLLIDES"
    return {"optimal_a": out["a"]["optimal"], "optimal_b": out["b"]["optimal"], "value_a": out["a"]["value"],
            "value_b": out["b"]["value"], "q_a": out["a"]["q"], "q_b": out["b"]["q"], "disjoint": disjoint,
            "encoders": verdict}


# --------------------------------------------------------------------------- constructed decision pairs (8.3)

def _aspect_blocks(ref: Reference, states: dict) -> dict:
    """{base aspect: [(A, B), ...]}: the candidate pairs of each construction, as blocks of state keys (B None:
    every pair inside A; otherwise every pair across A and B). A key is (canonical readings R, reports P,
    availability Av, spent); D is the design (the sources of R) and V the multiset of the canonical values.
    * REMAINING_UNCERTAINTY: equal D, P, Av and spent; different values.
    * MODEL_ALTERNATIVES: equal R, Av, spent and diagnostics run; different reports.
    * VERIFICATION_OBLIGATIONS: equal R and Av; one history has run one more diagnostic (its report and cost added):
      the obligation is outstanding in one and discharged in the other.
    * EVIDENCE_PROVENANCE: equal V, P and spent; different sources (availability may follow from the source used).
    * REMAINING_RESOURCES: equal R, P and Av; different spent.
    * AVAILABLE_ACTIONS: equal R, P and spent; different availability.
    * RECENT_OUTCOMES: two outcomes of one action from one history."""
    out = {a: [] for a in BASE_ASPECTS}
    cost = {d.name: d.cost for d in ref.task.diagnostics}
    unc, prov, mod, res, av = {}, {}, {}, {}, {}
    for k in states:
        R, P, Av, sp = k
        D = tuple(s for s, _ in R)
        V = tuple(sorted(v for _, v in R))
        unc.setdefault((D, P, Av, sp), []).append(k)
        prov.setdefault((V, P, sp), {}).setdefault(D, []).append(k)
        mod.setdefault((R, Av, sp, tuple(d for d, _ in P)), []).append(k)
        res.setdefault((R, P, Av), []).append(k)
        av.setdefault((R, P, sp), []).append(k)
        for i, (d, _) in enumerate(P):
            k0 = (R, P[:i] + P[i + 1:], Av, sp - cost[d])
            if k0 in states:
                out["VERIFICATION_OBLIGATIONS"].append(([k0], [k]))
    for name, groups in (("REMAINING_UNCERTAINTY", unc), ("MODEL_ALTERNATIVES", mod),
                         ("REMAINING_RESOURCES", res), ("AVAILABLE_ACTIONS", av)):
        out[name] = [(g, None) for g in groups.values() if len(g) > 1]
    for sub in prov.values():
        parts = list(sub.values())
        out["EVIDENCE_PROVENANCE"] += [(parts[i], parts[j]) for i in range(len(parts))
                                       for j in range(i + 1, len(parts))]
    for b in states.values():
        for a in ref.problem.actions(b):
            kids = list(dict.fromkeys(nb.key() for _, nb in ref.problem.outcomes(b, a)))
            if len(kids) > 1:
                out["RECENT_OUTCOMES"].append((kids, None))
    return out


def _disjoint(ta, tb) -> bool:
    return not ta[0] & tb[0]


def _identifiability(ta, tb) -> bool:
    return ta[1] != tb[1] and not ta[0] & tb[0]


def _termination(ta, tb) -> bool:
    return (ta[0] == STOP_ONLY and STOP not in tb[0]) or (tb[0] == STOP_ONLY and STOP not in ta[0])


def _block_count(A, B, h, typ, pred) -> tuple:
    """(number of pairs of the block that satisfy ``pred`` on their types and have equal ``h``, the first one)."""

    def bucket(keys):
        out: dict = {}
        for k in keys:
            t = out.setdefault(h(k), {})
            e = t.get(typ[k])
            if e is None:
                t[typ[k]] = [1, k]
            else:
                e[0] += 1
        return out

    n, first = 0, None
    if B is None:
        for t in bucket(A).values():
            items = list(t.items())
            for i, (ta, (na, ka)) in enumerate(items):
                for tb, (nb, kb) in items[i + 1:]:
                    if pred(ta, tb):
                        n += na * nb
                        first = first or (ka, kb)
        return n, first
    bb = bucket(B)
    for hv, ta_map in bucket(A).items():
        tb_map = bb.get(hv)
        if tb_map:
            for ta, (na, ka) in ta_map.items():
                for tb, (nb, kb) in tb_map.items():
                    if pred(ta, tb):
                        n += na * nb
                        first = first or (ka, kb)
    return n, first


def aspect_pairs(ref: Reference, states: dict, opt: dict, observations: dict) -> dict:
    """The constructed decision pairs of brief 8.3. For every aspect: ``pairs``, the number of pairs of reachable
    histories that differ in that aspect only (``_aspect_blocks``) and require different next decisions (disjoint
    exact optimal sets); ``example``, the first one; and per encoder of ``observations`` ({encoder: {key:
    (encoding, mask)}}), ``collides`` (the pairs it maps to one encoding and one mask: the encoding is insufficient)
    and ``mask_only`` (one encoding, separated only by the mask). The derived aspects filter the pairs of every
    base construction: IDENTIFIABILITY keeps the pairs whose BunnyNet identifiability status at K = 1 differs,
    TERMINATION those where one history's only optimal decision is STOP and the other's exclude STOP; their counts
    add the constructions' counts, so a pair two constructions produce counts twice."""
    adm = ref.ctx.admission
    ident = {k: adm.assess(b, 1).disposition == "UNIDENTIFIABLE" for k, b in states.items()}
    typ = {k: (opt[k], ident[k]) for k in states}
    blocks = _aspect_blocks(ref, states)
    plan = [(a, (a,), _disjoint) for a in BASE_ASPECTS] + [
        ("IDENTIFIABILITY", BASE_ASPECTS, _identifiability), ("TERMINATION", BASE_ASPECTS, _termination)]
    out = {}
    for aspect, sources, pred in plan:
        total, first = 0, None
        per = {name: {"collides": 0, "mask_only": 0} for name in observations}
        for src in sources:
            for A, B in blocks[src]:
                n, f = _block_count(A, B, lambda k: None, typ, pred)
                if not n:
                    continue
                total += n
                first = first or f
                for name, obs in observations.items():
                    same, _ = _block_count(A, B, lambda k, o=obs: o[k][0], typ, pred)
                    if same:
                        both, _ = _block_count(A, B, lambda k, o=obs: o[k], typ, pred)
                        per[name]["collides"] += both
                        per[name]["mask_only"] += same - both
        example = None
        if first:
            a, b = first
            example = (describe(states[a]), sorted(opt[a]), describe(states[b]), sorted(opt[b]))
        out[aspect] = {"pairs": total, "example": example, "encoders": per}
    return out


def target_pairs(ref: Reference, states: dict, opt: dict, observations: dict, variants=TARGET_VARIANTS, *,
                 max_nodes: int = MAX_NODES) -> dict:
    """TASK_TARGET: the same history under the task and under a variant that differs in its target only
    (``variants``: (field, factor), the field multiplied). A pair requires different decisions if the optimal
    sets under the two tasks are disjoint; an encoder collides if it gives both the same encoding and mask."""
    import dataclasses
    task = ref.task
    total, first, per = 0, None, {name: {"collides": 0, "mask_only": 0} for name in observations}
    for field_name, factor in variants:
        t2 = dataclasses.replace(task, name=f"{task.name}:{field_name}*{factor}",
                                 **{field_name: getattr(task, field_name) * factor})
        ref2 = Reference(t2, max_nodes=max_nodes)
        ref2.start_value()
        states2 = reachable(ref2, max_states=max_nodes)
        adm2 = ref2.ctx.admission
        for k, b in states.items():
            b2 = states2.get(k)
            if b2 is None:
                continue
            o2 = ref2.optimal(b2)
            if opt[k] & o2:
                continue
            total += 1
            first = first or (describe(b), sorted(opt[k]), f"{field_name}*{factor}", sorted(o2))
            for name, obs in observations.items():
                e2 = observe(name, b2, adm2)
                if obs[k][0] == e2[0]:
                    per[name]["collides" if obs[k][1] == e2[1] else "mask_only"] += 1
    return {"pairs": total, "example": first, "encoders": per}


# --------------------------------------------------------------------------- the prototype loop

@dataclass(frozen=True)
class LatentInput:
    """What a controller sees at a step. ``mask``: ((action label, allowed, reason), ...)."""

    encoder: str
    vector: tuple
    mask: tuple
    remaining_compute: int

    def digest(self) -> str:
        return digest_of((self.encoder, self.vector, self.mask, self.remaining_compute))


@dataclass(frozen=True)
class Decision:
    """ACT (``action`` is a label), STOP (ask BunnyNet for a commitment) or ABSTAIN. ``claims`` is anything else the
    controller asserts (for example a certificate of its own); it is recorded and has no effect."""

    kind: str
    action: str | None = None
    claims: tuple = ()

    def __post_init__(self):
        if self.kind not in ("ACT", "STOP", "ABSTAIN"):
            raise SpecificationError("decision.kind", "ACT, STOP or ABSTAIN")
        if (self.kind == "ACT") != isinstance(self.action, str):
            raise SpecificationError("decision.action", "a label exactly when kind is ACT")


class Controller:
    """A controller maps a LatentInput to a Decision. A ``privileged`` controller (an exact planner) also receives
    the exact reasoning state and may refuse a certified commitment through ``wants_commit``. An ``adaptive``
    controller (one whose decisions can depend on reading values) commits only at its declared ``pairs``, at most K
    of them, declared before the episode reads any value."""

    name = "controller"
    kind = "HEURISTIC"
    privileged = False
    adaptive = False

    def start(self, state: ReasoningState) -> None:
        """Episode start (planning may happen here; its nodes are charged)."""

    @property
    def K(self) -> int:
        return 1

    @property
    def pairs(self):
        return None

    @property
    def nodes(self) -> int:
        return 0

    def decide(self, inp: LatentInput, exact: ReasoningState | None = None) -> Decision:
        raise NotImplementedError

    def wants_commit(self, state: ReasoningState, view) -> bool:
        """Consulted for privileged controllers only."""
        return True


class PlannerController(Controller):
    """A privileged wrapper of an R11D policy (``deliberation.POLICIES``), with R11D's commit and adaptivity rules
    (a value-blind route declares no pairs)."""

    privileged = True

    def __init__(self, task: TaskSpec, policy: str, *, ctx: Context | None = None, max_nodes: int = MAX_NODES):
        self.ctx = ctx or Context(task)
        self.policy = make_policy(policy, self.ctx, max_nodes=max_nodes)
        self.name = policy
        self.kind = "R11D_PLANNER"
        self.adaptive = self.policy.adaptive

    def start(self, state):
        self.policy.prepare(state)

    @property
    def K(self):
        return self.policy.K

    @property
    def pairs(self):
        return self.policy.pairs

    @property
    def nodes(self):
        return self.policy.nodes + self.policy.plan_nodes

    def decide(self, inp, exact=None):
        if exact is None:
            raise SpecificationError("planner", "a privileged controller needs the exact state")
        a = self.policy.choose(exact)
        return Decision("STOP") if a is None else Decision("ACT", a.label)

    def wants_commit(self, state, view) -> bool:
        return self.policy.wants_commit(state, view)


class ReferenceController(Controller):
    """Privileged: the exact K = 1 Bayes reference policy (``Reference.policy``) with the reference's commit rule.
    It declares the reference's committing pairs; it is a valid value-adaptive controller (``valid``) only where
    there is at most one, and its commitments are refused otherwise (INVALID_ADAPTIVITY_ALLOCATION)."""

    name = "reference_k1"
    kind = "EXACT_DECLARED_MODEL"
    privileged = True
    adaptive = True

    def __init__(self, ref: Reference, *, max_nodes: int = MAX_NODES):
        self.ref = ref
        ref.start_value()  # the plan: the whole tree below the start support
        self._pairs = ref.commit_pairs(max_nodes=max_nodes)
        self.valid = len(self._pairs) <= 1
        self.plan_nodes = len(ref.search.memo)  # one memo entry per expansion, whatever was frozen before
        ref.search.freeze()  # later work goes to a per-episode overlay, so every episode is charged alike

    def start(self, state):
        self.ref.search.episode()

    @property
    def pairs(self):
        return self._pairs

    @property
    def nodes(self):
        return self.plan_nodes + self.ref.search.nodes

    def decide(self, inp, exact=None):
        if exact is None:
            raise SpecificationError("reference", "a privileged controller needs the exact state")
        a = self.ref.policy(canonical_state(exact))
        return Decision("STOP") if a is None else Decision("ACT", a.label)

    def wants_commit(self, state, view) -> bool:
        return view.certified and self.ref.problem.terminal(canonical_state(state))[1] == "COMMIT"


class FeatureController(Controller):
    """A value-blind hand rule over DESIGN_FEATURES and the mask (HEURISTIC_HAND_DESIGNED): stop once R10's pinned
    criterion holds; while more than one family member is plausible, run the first admissible diagnostic; otherwise
    acquire from the admissible source with the fewest readings, then the cheapest; stop when nothing is admissible.
    It never sees a reading value, so it commits wherever BunnyNet certifies at K = 1 (R11D's value-blind rule)."""

    name = "feature_rule"
    kind = "HEURISTIC_HAND_DESIGNED"
    encoder = "DESIGN_FEATURES"

    def __init__(self, task: TaskSpec):
        _slots(task)
        self.task = task
        self.diagnostics = tuple(f"{d.op}({d.name})" for d in task.diagnostics)
        self.sources = tuple((f"{s.op}({s.name})", s.cost, i) for i, s in enumerate(task.sources))

    def decide(self, inp, exact=None):
        if inp.encoder != self.encoder:
            raise SpecificationError("feature_rule", f"needs {self.encoder}")
        v = inp.vector
        members, is_pinned = v[DESIGN_LAYOUT.index("members")], v[DESIGN_LAYOUT.index("pinned")]
        allowed = {label for label, ok, _ in inp.mask if ok}
        if is_pinned == 1:
            return Decision("STOP")
        if members > 1:
            for label in self.diagnostics:
                if label in allowed:
                    return Decision("ACT", label)
        acq = [(v[i], cost, i, label) for label, cost, i in self.sources if label in allowed]
        if not acq:
            return Decision("STOP")
        return Decision("ACT", min(acq)[3])


@dataclass(frozen=True)
class StepRecord:
    """One decision of a latent episode: the input digest, the decision, the observation and the costs."""

    step: int
    input_digest: str
    decision: tuple  # (kind, action, claims)
    observation: tuple  # (kind, value), or () for STOP and ABSTAIN
    action_cost: Fraction
    compute_units: int
    state_key_digest: str  # of the resulting exact state's key


@dataclass(frozen=True)
class LatentEpisode:
    task: str
    controller: str
    controller_kind: str
    encoder: str
    value_blind: bool
    disposition: str
    reason: str
    lower: Fraction | None
    upper: Fraction | None
    K: int
    initial: tuple  # the initial readings' values
    steps: tuple
    states: tuple  # S_0 ... S_T (exact, truth-free)
    spent: Fraction
    compute_units: int
    refusals: tuple  # contract refusals: (step, what)
    inputs: tuple  # the LatentInput of every decision, in order
    mask_empty: bool  # no admissible action was left at the end

    @property
    def final(self) -> ReasoningState:
        return self.states[-1]

    def digest(self) -> str:
        return digest_of((self.task, self.controller, self.encoder, self.disposition, self.reason, self.lower,
                          self.upper, self.K, self.initial,
                          tuple((s.step, s.input_digest, s.decision, s.observation, s.action_cost, s.compute_units,
                                 s.state_key_digest) for s in self.steps)))


def _value_blind(controller: Controller, encoder: str) -> bool:
    if controller.privileged:
        return not controller.adaptive
    return encoder in VALUE_BLIND_ENCODERS


def run_latent_episode(task: TaskSpec, controller: Controller, host, *, encoder: str = "FIXED_FEATURES",
                       max_steps: int = 32, compute_limit: int = 10 ** 7,
                       admission: Admission | None = None) -> LatentEpisode:
    """One episode of the latent cycle. ``host`` supplies ``initial_values()`` and ``execute(action) ->
    Observation`` and is never shown to the controller. See the module docstring for every contract."""
    if encoder not in ENCODERS:
        raise SpecificationError("encoder", f"one of {ENCODERS}")
    admission = admission or Admission(task)
    initial = tuple(host.initial_values())
    state = initial_state(task, initial)
    states, steps, refusals, inputs = [state], [], [], []
    ended, reason, compute = None, "", 0
    try:
        controller.start(state)
    except PlanningExhausted as e:
        ended, reason = "RESOURCE_EXHAUSTED", f"PLAN:{e}"
    step = 0
    while ended is None:
        if step >= max_steps or compute + controller.nodes >= compute_limit:
            ended, reason = "RESOURCE_EXHAUSTED", "STEP_OR_COMPUTE_LIMIT"
            break
        inp = LatentInput(encoder, encode(encoder, state, admission), mask_of(state),
                          compute_limit - compute - controller.nodes)
        inputs.append(inp)
        compute += DECISION_UNITS
        try:
            dec = controller.decide(inp, state if controller.privileged else None)
        except PlanningExhausted as e:
            ended, reason = "RESOURCE_EXHAUSTED", f"DECISION:{e}"
            break
        if not isinstance(dec, Decision):
            refusals.append((step, "NOT_A_DECISION"))
            ended, reason = "ABSTAINED", "NOT_A_DECISION"
            break
        if dec.kind != "ACT":
            steps.append(StepRecord(step, inp.digest(), (dec.kind, dec.action, dec.claims), (), ZERO, DECISION_UNITS,
                                    digest_of(state.key())))
            ended = dec.kind
            break
        masked = {a.label: (a, ok, why) for a, ok, why in state.masked()}
        entry = masked.get(dec.action)
        if entry is None or not entry[1]:
            why = "UNDECLARED" if entry is None else entry[2]
            refusals.append((step, f"MASK_REFUSED:{why}"))
            ended, reason = "MASK_REFUSED", why
            break
        action = entry[0]
        obs = host.execute(action)
        try:
            new = transition(state, action, obs)
        except TransitionRejected as e:  # recorded (so that it replays); the state is kept
            refusals.append((step, f"TRANSITION_REJECTED:{e}"))
            steps.append(StepRecord(step, inp.digest(), (dec.kind, dec.action, dec.claims),
                                    (getattr(obs, "kind", None), getattr(obs, "value", None)), ZERO, DECISION_UNITS,
                                    digest_of(state.key())))
            ended, reason = "ABSTAINED", "TRANSITION_REJECTED"
            break
        steps.append(StepRecord(step, inp.digest(), (dec.kind, dec.action, dec.claims), (obs.kind, obs.value),
                                new.spent - state.spent, DECISION_UNITS, digest_of(new.key())))
        state = new
        states.append(state)
        step += 1
    disposition, lower, upper, K = ended, None, None, controller.K
    blind = _value_blind(controller, encoder)
    if ended == "ABSTAIN":
        disposition, reason = "ABSTAINED", "CONTROLLER_ABSTAINED"
    elif ended == "STOP":
        disposition = "ABSTAINED"
        view, _, problems = admission.certify(state, K)
        pairs = controller.pairs
        if not view.certified:
            reason = f"NOT_CERTIFIED:{view.disposition}"
        elif problems:
            reason = "VERIFY_FAILED:" + ";".join(problems)
        elif controller.privileged and not controller.wants_commit(state, view):
            reason = "RISK_EXCEEDS_REWARD"
        elif not controller.privileged and not blind and pairs is None:
            reason = "ADAPTIVITY_UNDECLARED"
        elif pairs is not None and len(pairs) > K:
            reason = "INVALID_ADAPTIVITY_ALLOCATION"
        elif (controller.adaptive or not blind) and pairs is not None and commit_pair(state) not in pairs:
            reason = "ADAPTIVITY_SET_EXCEEDED"
        else:
            disposition, lower, upper, reason = "COMMITTED", view.lower, view.upper, "CERTIFIED"
    return LatentEpisode(task.name, controller.name, controller.kind, encoder, blind, disposition, reason, lower,
                         upper, K, initial, tuple(steps), tuple(states), state.spent, compute + controller.nodes,
                         tuple(refusals), tuple(inputs), not state.actions())


class ReplayHost:
    """Returns a recorded episode's initial values and observations in order; refuses any other action."""

    def __init__(self, initial: tuple, steps: tuple):
        self.initial = tuple(initial)
        self.queue = [s for s in steps if s.decision[0] == "ACT" and s.observation]
        self.i = 0

    def initial_values(self):
        return self.initial

    def execute(self, action: Action) -> Observation:
        if self.i >= len(self.queue) or self.queue[self.i].decision[1] != action.label:
            raise SpecificationError("replay", f"unrecorded action {action.label} at step {self.i}")
        kind, value = self.queue[self.i].observation
        self.i += 1
        return Observation(kind, value)


def replay(task: TaskSpec, episode: LatentEpisode, controller: Controller, **kw) -> bool:
    """C23: run ``controller`` (a fresh instance) on the recorded observations; True if the replay reproduces the
    episode digest."""
    again = run_latent_episode(task, controller, ReplayHost(episode.initial, episode.steps), encoder=episode.encoder,
                               **kw)
    return again.digest() == episode.digest()


# --------------------------------------------------------------------------- reference traces (brief 8.5)

TRACE_SCHEMA = "R11F_REFERENCE_TRACE_V1"
TRACE_KINDS = ("POLICY_OPTIMAL_DECLARED_MODEL", "MODEL_RELATIVE", "HEURISTIC")
INPUT_FIELDS = ("history", "mask", "remaining_budget", "design_features", "fixed_features")
EVALUATOR_FIELDS = ("world", "theta", "scenario", "correct", "utility", "actual_cost", "scope_valid")
LABEL_BASIS = "EXACT_BAYES_K1_UNRESTRICTED_DECLARED_MODEL"


def class_optimality(controller: Controller) -> dict:
    """Whether a prepared ``oc_exact`` PlannerController's plan is certified optimal (Bayes, declared model) over
    R11D's admissible class: the value-blind plans at K = 1 and, at each K of the ladder, the value-adaptive plans
    that commit at no more than K pairs declared in advance. The planned value is compared with the exact value-blind
    optimum and, at each K, with the exact unrestricted optimum: exact where the unrestricted plan is itself a valid
    allocation, an upper bound on the constrained optimum where it is not. Certified only if the plan reaches every
    bound; otherwise the plan is the best of R11D's candidates without a proof that it is the class optimum."""
    pol = getattr(controller, "policy", None)
    if pol is None or getattr(pol, "name", None) != "oc_exact" or not getattr(pol, "ready", False):
        return {"certified": False, "reason": "NOT_A_PREPARED_EXACT_PLANNER"}
    if pol.route[0] == "NONE":
        return {"certified": False, "reason": "NO_VALID_ALLOCATION", "route": "NONE"}
    support = pol.initial_support()
    bounds = []
    for K, value, _, valid, kind in pol.notes.get("ladder", ()):
        if valid and kind == "UNRESTRICTED":
            bounds.append((K, value, "EXACT"))
        else:
            search = Search(OutcomeProblem(Objective(pol.task, pol.ctx.model, pol.ctx.admission, K, pol.mode)),
                            max_nodes=pol.max_nodes)
            bounds.append((K, pol.pre_value(search, support), "UNRESTRICTED_UPPER_BOUND"))
    blind = pol.notes.get("blind_value")
    certified = all(pol.planned >= b for _, b, _ in bounds) and (blind is None or pol.planned >= blind)
    return {"certified": certified, "reason": "CLASS_OPTIMAL" if certified else "AN_UPPER_BOUND_EXCEEDS_THE_PLAN",
            "route": pol.route[0], "K": pol.K, "restricted": isinstance(pol.route[1], RestrictedObjective),
            "planned": pol.planned, "blind": blind, "bounds": tuple(bounds)}


def route_labels(controller: Controller, state: ReasoningState) -> dict | None:
    """The action values of a PlannerController's own route at ``state`` (STOP and every action of the route's
    problem): the value-blind problem at the design belief, or the value-adaptive problem at level K at the
    canonical state. Computed after the episode (the policy's per-episode overlay absorbs the work)."""
    pol = getattr(controller, "policy", None)
    route = getattr(pol, "route", None)
    if route is None or route[0] == "NONE":
        return None
    depth = getattr(pol, "depth", None)
    if route[0] == "BLIND":
        search = route[2]
        problem, b = search.problem, design_belief(state)
    else:
        problem, search, b = route[2], route[3], canonical_state(state)
    q = {STOP: problem.terminal(b)[0]}
    for a in problem.actions(b):
        q[a.label] = search.q(b, a, None if depth is None else depth - 1)
    best = max(q.values())
    basis = f"R11D_{pol.name.upper()}_{route[0]}_K{pol.K}"
    if isinstance(route[1], RestrictedObjective):
        basis += "_RESTRICTED"
    return {"basis": basis, "q": q, "value": best, "optimal": sorted(k for k, v in q.items() if v == best)}


def trace_kind(controller: Controller, world: str, optimality: dict | None = None) -> str:
    """POLICY_OPTIMAL_DECLARED_MODEL: a planner certified optimal over the admissible class (``class_optimality``),
    in the world its model declares. MODEL_RELATIVE: a planner in a world that violates its declared model (its
    values are relative to a model the world does not satisfy). HEURISTIC: every other generator (hand rules,
    planners without the certificate)."""
    planner = isinstance(controller, PlannerController)
    if planner and world != "well_specified":
        return "MODEL_RELATIVE"
    if planner and optimality and optimality.get("certified"):
        return "POLICY_OPTIMAL_DECLARED_MODEL"
    return "HEURISTIC"


def _jsonable(x):
    if isinstance(x, Fraction):
        return f"{x.numerator}/{x.denominator}" if x.denominator != 1 else str(x.numerator)
    if isinstance(x, (tuple, list, frozenset)):
        return [_jsonable(y) for y in (sorted(x) if isinstance(x, frozenset) else x)]
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    return x


def _labels(lab: dict | None) -> dict | None:
    if lab is None:
        return None
    return {"basis": lab["basis"], "q": _jsonable(lab["q"]), "value": _jsonable(lab["value"]),
            "optimal": list(lab["optimal"])}


def trace_record(trace_id: str, task: TaskSpec, episode: LatentEpisode, kind: str, evaluation: dict, *,
                 reference: Reference | None = None, generator: Controller | None = None,
                 optimality: dict | None = None) -> dict:
    """One reference trace (brief 8.5): per step the controller's input (truth-free), the admissible actions, the
    decision, the outcome and its cost, the resulting state, and labels: ``reference`` (the exact K = 1 Bayes action
    values under the declared model, which ignore the adaptivity allocation) and ``generator`` (the generating
    planner's own route values, where it has them); then the verification disposition, and the evaluator's record
    (the world, the truth and the realized utility), which is never a controller input."""
    adm = reference.ctx.admission if reference is not None else Admission(task)
    steps = []
    for t, rec in enumerate(episode.steps):
        st = episode.states[t]
        moved = rec.decision[0] == "ACT" and t + 1 < len(episode.states)
        ref_lab = None
        if reference is not None:
            q = reference.q(canonical_state(st))
            best = max(q.values())
            ref_lab = {"basis": LABEL_BASIS, "q": q, "value": best,
                       "optimal": sorted(d for d, v in q.items() if v == best)}
        steps.append({
            "t": t,
            "input": {"history": _jsonable(describe(st)), "mask": _jsonable(mask_of(st)),
                      "remaining_budget": _jsonable(task.budget - st.spent),
                      "design_features": _jsonable(design_features(st)),
                      "fixed_features": _jsonable(fixed_features(st, adm.assess(st, 1)))},
            "decision": {"kind": rec.decision[0], "action": rec.decision[1]},
            "outcome": _jsonable(list(rec.observation)) if rec.observation else None,
            "cost": _jsonable(rec.action_cost),
            "resulting_state": _jsonable(describe(episode.states[t + 1] if moved else st)),
            "resulting_state_digest": rec.state_key_digest,
            "labels": {"reference": _labels(ref_lab),
                       "generator": _labels(route_labels(generator, st)) if generator is not None else None},
        })
    gen = {"controller": episode.controller, "controller_kind": episode.controller_kind, "encoder": episode.encoder,
           "value_blind": episode.value_blind, "K": episode.K, "representation": REPRESENTATION, "learned": LEARNED,
           "class_optimality": _jsonable(optimality) if optimality is not None else None}
    return {"schema": TRACE_SCHEMA, "trace_id": trace_id, "kind": kind, "generator": gen,
            "task": {"name": task.name, "family": task.family, "digest": task.digest(), "budget": _jsonable(task.budget),
                     "reward": _jsonable(task.reward), "loss": _jsonable(task.loss), "abstain": _jsonable(task.abstain),
                     "alpha": _jsonable(task.alpha), "delta": _jsonable(task.delta), "u_max": _jsonable(task.u_max),
                     "scope": task.scope, "sources": [s.name for s in task.sources],
                     "diagnostics": [d.name for d in task.diagnostics]},
            "steps": steps,
            "termination": {"disposition": episode.disposition, "reason": episode.reason,
                            "interval": _jsonable([episode.lower, episode.upper]) if episode.lower is not None else None,
                            "spent": _jsonable(episode.spent), "compute_units": episode.compute_units},
            "evaluation": {"EVALUATOR_ONLY": True, **{k: _jsonable(evaluation[k]) for k in EVALUATOR_FIELDS}}}


def validate_trace(rec: dict) -> tuple:
    """Structural checks of a trace record (empty = valid): schema and kind; the inputs are exactly
    ``INPUT_FIELDS`` and hold no evaluator field at any depth; every label set names its basis and has values and
    an optimal set; a POLICY_OPTIMAL trace comes from a planner certified class-optimal, in the well-specified world,
    and every decision is optimal under its generator labels; a MODEL_RELATIVE trace is not from the well-specified
    world; the evaluation is marked evaluator-only and complete."""
    out = []
    if rec.get("schema") != TRACE_SCHEMA:
        out.append("SCHEMA")
    kind = rec.get("kind")
    if kind not in TRACE_KINDS:
        out.append("KIND")
    ev = rec.get("evaluation", {})
    if ev.get("EVALUATOR_ONLY") is not True or any(k not in ev for k in EVALUATOR_FIELDS):
        out.append("EVALUATION_FIELDS")
    forbidden = set(EVALUATOR_FIELDS)
    for s in rec.get("steps", ()):
        t = s.get("t")
        inp = s.get("input", {})
        if set(inp) != set(INPUT_FIELDS):
            out.append(f"INPUT_FIELDS:{t}")
        if forbidden & _keys(inp):
            out.append(f"EVALUATOR_FIELD_IN_INPUT:{t}")
        labels = s.get("labels", {})
        ref_lab, gen_lab = labels.get("reference"), labels.get("generator")
        if ref_lab is not None and (ref_lab.get("basis") != LABEL_BASIS or not ref_lab.get("q")
                                    or not ref_lab.get("optimal")):
            out.append(f"REFERENCE_LABELS:{t}")
        if gen_lab is not None and (not str(gen_lab.get("basis", "")).startswith("R11D_") or not gen_lab.get("q")
                                    or not gen_lab.get("optimal")):
            out.append(f"GENERATOR_LABELS:{t}")
        if kind == "POLICY_OPTIMAL_DECLARED_MODEL":
            d = s.get("decision", {})
            chosen = STOP if d.get("kind") == "STOP" else d.get("action")
            if gen_lab is None or chosen not in gen_lab.get("optimal", ()):
                out.append(f"NOT_OPTIMAL:{t}")
    gen = rec.get("generator", {})
    if kind == "POLICY_OPTIMAL_DECLARED_MODEL":
        if gen.get("controller_kind") != "R11D_PLANNER" or not (gen.get("class_optimality") or {}).get("certified"):
            out.append("POLICY_OPTIMAL_GENERATOR")
        if ev.get("world") != "well_specified":
            out.append("POLICY_OPTIMAL_WORLD")
    if kind == "MODEL_RELATIVE" and ev.get("world") == "well_specified":
        out.append("MODEL_RELATIVE_WORLD")
    if gen.get("learned") is not False or gen.get("representation") != REPRESENTATION:
        out.append("GENERATOR_LABEL")
    return tuple(out)


def _keys(x) -> set:
    if isinstance(x, dict):
        out = set(x)
        for v in x.values():
            out |= _keys(v)
        return out
    if isinstance(x, list):
        out = set()
        for v in x:
            out |= _keys(v)
        return out
    return set()


__all__ = ["ASPECTS", "BASE_ASPECTS", "COMPACT", "Controller", "DECISION_UNITS", "DERIVED_ASPECTS", "DESIGN_LAYOUT",
           "DISPOSITIONS", "Decision", "ENCODERS", "EVALUATOR_FIELDS", "EncoderReport", "FIXED_LAYOUT",
           "FeatureController", "INPUT_FIELDS", "LABEL", "LABEL_BASIS", "LEARNED", "LatentEpisode", "LatentInput",
           "PlannerController", "REPRESENTATION", "Reference", "ReferenceController", "ReplayHost", "STOP",
           "StepRecord", "TARGET_VARIANTS", "TRACE_KINDS", "TRACE_SCHEMA", "VALUE_BLIND_ENCODERS", "aspect_pairs",
           "class_optimality", "commit_utility", "describe", "design_features", "digest_of", "encode", "estimate",
           "fixed_features", "mask_of", "observation_value", "observe", "occupancy", "pair_report", "policy_value",
           "reachable", "replay", "route_labels", "run_latent_episode", "sufficiency", "target_pairs", "task_digest",
           "trace_kind", "trace_record", "validate_trace"]
