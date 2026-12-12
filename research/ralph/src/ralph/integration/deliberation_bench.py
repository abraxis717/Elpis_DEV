"""R11D bench: declared task families, evaluation worlds and scoring for outcome-conditioned deliberation.

Roles
-----
``ralph.deliberation`` holds the planners' declared outcome model and the policies, which see reasoning states
only. This module is the evaluation generator. An ``Episode`` holds theta, the world's scenario, the noise and
delivery streams, the unmodeled offsets, the actual action costs and the actual loss of a wrong commitment. A
``Host`` gives a policy nothing but observations. The generator is a separate implementation (seeded
pseudo-random streams, inverse-CDF sampling), not the planners' exact distributions. In the well-specified world
it samples the declared distributions; every other world changes one declared element (brief section 6.6).

Families (brief section 6.5)
----------------------------
Each family is one generator. A seed draws the declared parameters from the family's grid; the episodes are
further draws. Twenty seeds of one family are twenty tasks of one problem class, not twenty problem classes.

* A_diagnostic: exactly one of two expensive suspects E1, E2 violates its declaration; a diagnostic DG reports
  which. After a report the clean suspect is the useful one, so the diagnostic's outcome changes the best next
  action. Small faults let the two readings agree, which makes "acquire both, diagnose only on disagreement" a
  candidate when DG is dear.
* B_complementary: a coarse source CN certifies only with two readings, a precise source PM with one. One CN
  reading has no value on its own; two do (complementarity). CN may be persistently unavailable.
* C_competing: two cheap suspects PA, QB start with one reading each. When they disagree, the explanations "PA
  violates" and "QB violates" compete, and only the dearer reference RF discriminates. Further PA or QB readings
  do not.
* D_failure_aware: a persistent source XP (up or down for the episode), a transient source WT and a reliable,
  dearer source YR. A known-unavailable XP is masked and never retried.
* E_irreversible: one reading of ST, whose declaration BunnyNet accepts (scope DECLARATIONS_ACCEPTED), while the
  declared generative model says ST may be stale. Committing is irreversible and a wrong commitment is costly. A
  calibration request RC or a fresh reference FR can verify first.
* F_computational: computational operators instead of measurements: RETRIEVE loads an archived record (one per
  record: capacity 1) and REQUEST_CALIBRATION asks an authority about records. The live source LV has delivered
  its one reading at the start (capacity 1).
  Reconciliation (the robust elimination) and candidate evaluation (the admission) run at every assessment;
  the operators are deterministic and do not touch the Tower. LV is coarse: alone it does not certify.

Worlds (brief section 6.6)
--------------------------
well_specified; wrong_noise (wider noise than declared, which also breaks BunnyNet's declared variance);
wrong_availability (every delivery probability lower than declared, and reliable sources fail 1 in 4);
costlier_actions (every action costs 3/2 of its declared cost); unmodeled_dependence (the first two declared
sources share a common offset); family_omits_truth (a violation outside the declared family: the first non-suspect
source is off, or, with no non-suspect, two suspects are off); different_consequences (a wrong commitment loses 3
times the declared loss); prior_shift (the scenario distribution differs from the declared one; not applicable
without scenario uncertainty).

Scoring
-------
Per episode: the decision; correct = a commitment whose hull holds theta; the world's utility (reward, minus the
world's loss, or the abstain reward); the actual action cost; compute units (plan plus online, charged in full
to the task); net utility at a declared price per compute unit. ``model_value`` computes a policy's exact
expected utility under the declared model with the runner's own stopping and commit rules. It is the planners'
objective, evaluated for every policy alike; the Monte Carlo episodes of the well-specified world check it
against the separate generator.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from fractions import Fraction

from ..bunnynet.exact import ONE, ZERO
from ..decision import PlanningExhausted
from ..deliberation import (ACQUISITION_OPS, PRECISE, COARSE, NONE, Action, Admission, Context, DeclaredModel,
                            Diagnostic, Noise, Observation, ReasoningState, Scenario, Source, TaskSpec,
                            canonical_state, commit_pair, make_policy, run_episode, transition)

F = Fraction
FAMILIES = ("A_diagnostic", "B_complementary", "C_competing", "D_failure_aware", "E_irreversible", "F_computational")
WORLDS = ("well_specified", "wrong_noise", "wrong_availability", "costlier_actions", "unmodeled_dependence",
          "family_omits_truth", "different_consequences", "prior_shift")
HEURISTICS = ("no_acquisition", "direct_threshold", "fixed_sequence", "cheapest_first", "entropy", "greedy")
PLANNERS = ("r10d_design_necessary", "design_exact", "oc_exact", "robust", "bounded")
PRICES = (F(0), F(1, 10 ** 7), F(1, 10 ** 6), F(1, 10 ** 5))
PRICE = F(1, 10 ** 6)  # primary price per compute unit: one million units cost one utility unit
WIDE = {PRECISE: Noise(((-2, F(1, 8)), (-1, F(1, 8)), (0, F(1, 2)), (1, F(1, 8)), (2, F(1, 8)))),  # variance 5/4
        COARSE: Noise(((-4, F(1, 8)), (-2, F(1, 8)), (0, F(1, 2)), (2, F(1, 8)), (4, F(1, 8))))}  # variance 5
SHARED = ((-2, F(1, 4)), (0, F(1, 2)), (2, F(1, 4)))  # the unmodeled common offset
THETA_RANGE = 10 ** 6
LEVELS = dict(alpha=F(1, 5), delta=F(1, 20), u_max=F(3), ladder=(1, 2))  # at u_max 3 no single reading certifies at alpha/4


# --------------------------------------------------------------------------- families

def _a(rng: random.Random, name: str) -> TaskSpec:
    cE, cD = rng.choice((1, 2, 3)), rng.choice((1, 2, 4))
    faults = rng.choice(((-6, 6), (-5, 5), (-2, 2, -6, 6), (-2, 6)))
    p1 = rng.choice((F(1, 2), F(2, 3)))
    return TaskSpec(name, "A_diagnostic",
                    (Source("E1", cE, F(1, 2), PRECISE, suspect=True), Source("E2", cE, F(1, 2), PRECISE, suspect=True)),
                    (Diagnostic("DG", cD, ("E1", "E2")),), "EXACTLY_ONE", tuple(sorted(faults)),
                    (("E1", p1), ("E2", ONE - p1)), reward=10, loss=10, abstain=0, budget=8, **LEVELS)


def _b(rng: random.Random, name: str) -> TaskSpec:
    cM = rng.choice((F(5, 2), F(3), F(7, 2)))
    pN = rng.choice((ONE, F(3, 4), F(1, 2)))
    persistent = pN < 1
    return TaskSpec(name, "B_complementary",
                    (Source("CN", 1, F(2), COARSE, success=pN, persistent=persistent), Source("PM", cM, F(1, 2), PRECISE)),
                    (), "AT_MOST_ONE", (), ((NONE, ONE),), reward=10, loss=10, abstain=0, budget=6, **LEVELS)


def _c(rng: random.Random, name: str) -> TaskSpec:
    cR = rng.choice((3, 4, 5, 6, 7))
    f = rng.choice((4, 5, 6))
    pn = rng.choice((F(1, 2), F(2, 3), F(3, 4)))
    return TaskSpec(name, "C_competing",
                    (Source("PA", 1, F(1, 2), PRECISE, suspect=True), Source("QB", 1, F(1, 2), PRECISE, suspect=True),
                     Source("RF", cR, F(1, 2), PRECISE)),
                    (), "AT_MOST_ONE", (-f, f), ((NONE, pn), ("PA", (ONE - pn) / 2), ("QB", (ONE - pn) / 2)),
                    reward=12, loss=12, abstain=0, budget=cR + 2, initial=("PA", "QB"), **LEVELS)


def _d(rng: random.Random, name: str) -> TaskSpec:
    pX = rng.choice((F(1, 4), F(1, 3), F(1, 2), F(2, 3)))
    pW = rng.choice((F(1, 4), F(1, 3), F(1, 2)))
    cY = rng.choice((2, 3, 4))
    return TaskSpec(name, "D_failure_aware",
                    (Source("XP", 1, F(1, 2), PRECISE, success=pX, persistent=True),
                     Source("WT", 1, F(1, 2), PRECISE, success=pW), Source("YR", cY, F(1, 2), PRECISE)),
                    (), "AT_MOST_ONE", (), ((NONE, ONE),), reward=10, loss=10, abstain=0, budget=6, **LEVELS)


def _e(rng: random.Random, name: str) -> TaskSpec:
    stale = rng.choice((F(1, 10), F(1, 6), F(1, 4)))
    f = rng.choice((4, 6))
    loss = rng.choice((20, 40, 80))
    cF, cC = rng.choice((3, 4, 5)), rng.choice((1, 2))
    return TaskSpec(name, "E_irreversible",
                    (Source("ST", 1, F(1, 2), PRECISE, suspect=True), Source("FR", cF, F(1, 2), PRECISE)),
                    (Diagnostic("RC", cC, ("ST",), op="REQUEST_CALIBRATION"),), "DECLARATIONS_ACCEPTED", (-f, f),
                    ((NONE, ONE - stale), ("ST", stale)), reward=10, loss=loss, abstain=0, budget=6, initial=("ST",),
                    **LEVELS)


def _f(rng: random.Random, name: str) -> TaskSpec:
    cR = rng.choice((F(1, 2), F(1, 1)))
    cC = rng.choice((F(1, 2), F(1, 1), F(2)))
    f = rng.choice((4, 5))
    pn = rng.choice((F(1, 2), F(2, 3)))
    noise3 = rng.choice((PRECISE, COARSE))
    return TaskSpec(name, "F_computational",
                    (Source("LV", 1, F(2), COARSE, capacity=1),
                     Source("R1", cR, F(1, 2), PRECISE, suspect=True, capacity=1, op="RETRIEVE"),
                     Source("R2", cR, F(1, 2), PRECISE, suspect=True, capacity=1, op="RETRIEVE"),
                     Source("R3", cR, noise3.variance, noise3, suspect=True, capacity=1, op="RETRIEVE")),
                    (Diagnostic("CA", cC, ("R1", "R2"), op="REQUEST_CALIBRATION"),), "AT_MOST_ONE", (-f, f),
                    ((NONE, pn), ("R1", (ONE - pn) / 3), ("R2", (ONE - pn) / 3), ("R3", (ONE - pn) / 3)),
                    reward=10, loss=10, abstain=0, budget=4, initial=("LV",), **LEVELS)


_GENERATORS = {"A_diagnostic": _a, "B_complementary": _b, "C_competing": _c, "D_failure_aware": _d,
               "E_irreversible": _e, "F_computational": _f}


def make_task(family: str, seed: int) -> TaskSpec:
    """The declared task of ``family`` for ``seed`` (a draw from the family's parameter grid)."""
    return _GENERATORS[family](random.Random(f"R11D|{family}|{seed}|task"), f"{family[0]}{seed}")


# --------------------------------------------------------------------------- worlds and episodes

def applicable(world: str, task: TaskSpec) -> bool:
    if world == "prior_shift":
        return len(task.possible_violators()) > 1
    return world in WORLDS


def world_prior(task: TaskSpec, world: str) -> dict:
    """{Scenario: probability} of the world's scenario component (the declared prior except under prior_shift)."""
    prior = task.scenario_prior()
    if world != "prior_shift":
        return prior
    viol = dict(task.prior)
    if task.scope == "EXACTLY_ONE":  # the least likely declared suspect (the last on ties) gets 3/4
        least = min(reversed(task.suspects), key=lambda s: viol[s])
        new = {s: (F(3, 4) if s == least else F(1, 4) / (len(task.suspects) - 1)) for s in task.suspects}
    else:  # the probability of no violation is halved
        keep = viol[NONE] / 2
        scale = (ONE - keep) / (ONE - viol[NONE])
        new = {v: (keep if v == NONE else p * scale) for v, p in viol.items()}
    out = {}
    for z in task.scenarios():
        out[z] = new[NONE] if z.violator is None else new[z.violator] / len(task.faults)
    return out


def _pick(u: float, pmf) -> object:
    acc = 0.0
    for v, p in pmf:
        acc += float(p)
        if u < acc:
            return v
    return pmf[-1][0]


class _Stream:
    """A lazily extended stream of uniforms from its own seeded generator."""

    def __init__(self, key: str):
        self._rng, self._u = random.Random(key), []

    def __getitem__(self, k: int) -> float:
        while len(self._u) <= k:
            self._u.append(self._rng.random())
        return self._u[k]


class Episode:
    """One draw of the world. Holds the truth; a policy never sees it."""

    def __init__(self, task: TaskSpec, world: str, key: str):
        if world not in WORLDS:
            raise ValueError(world)
        self.task, self.world, self.key = task, world, key
        rng = random.Random(f"{key}|episode")
        self.theta = rng.randint(-THETA_RANGE, THETA_RANGE)
        prior = world_prior(task, world)
        self.scenario = _pick(rng.random(), tuple(prior.items()))
        u_shared, u_omit = rng.random(), rng.random()
        self.offsets = {s.name: self.scenario.offset(s.name) for s in task.sources}
        self.shared = 0
        self.omitted: tuple = ()
        if world == "unmodeled_dependence":
            self.shared = _pick(u_shared, SHARED)
            for s in task.sources[:2]:
                self.offsets[s.name] += self.shared
        if world == "family_omits_truth":
            faults = task.faults or (-5, 5)
            f = faults[min(int(u_omit * len(faults)), len(faults) - 1)]
            outsiders = [s.name for s in task.sources if not s.suspect]
            if outsiders:
                self.omitted = ((outsiders[0], f),)
            else:  # every source is a suspect: a second suspect violates as well
                other = [s for s in task.suspects if s != self.scenario.violator]
                self.omitted = ((other[0], f),)
            for s, f2 in self.omitted:
                self.offsets[s] += f2
        self.noise = {s.name: _Stream(f"{key}|{s.name}|noise") for s in task.sources}
        self.avail = {s.name: _Stream(f"{key}|{s.name}|avail") for s in task.sources}
        self.cost_factor = F(3, 2) if world == "costlier_actions" else ONE
        self.loss = task.loss * 3 if world == "different_consequences" else task.loss
        self.reward, self.abstain = task.reward, task.abstain

    def pmf(self, src: Source) -> tuple:
        return WIDE[src.noise].pmf if self.world == "wrong_noise" and src.noise in WIDE else src.noise.pmf

    def success(self, src: Source) -> Fraction:
        p = src.success if src.success is not None else ZERO
        if self.world == "wrong_availability":
            return p / 2 if p < 1 else F(3, 4)
        return p

    def delivers(self, src: Source, attempt: int) -> bool:
        p = float(self.success(src))
        return self.avail[src.name][0 if src.persistent else attempt] < p

    def reading(self, src: Source, k: int) -> int:
        return self.theta + self.offsets[src.name] + _pick(self.noise[src.name][k], self.pmf(src))

    def report(self, d: Diagnostic) -> str:
        return self.scenario.report(d)

    def scope_valid(self) -> bool:
        """Does the certificate's declared scope hold in this episode? (declared noise variance bound, no unmodeled
        offset, the violator inside BunnyNet's family)."""
        if self.world == "wrong_noise" or self.shared or self.omitted:
            return False
        if self.task.scope == "DECLARATIONS_ACCEPTED":
            return self.scenario.violator is None
        return True


class Host:
    """The only channel between an episode and a policy: initial readings and observations."""

    def __init__(self, episode: Episode):
        self._ep = episode
        self._delivered = {s.name: 0 for s in episode.task.sources}
        self._attempts = {s.name: 0 for s in episode.task.sources}
        self.actual_cost = ZERO
        self.actions = 0

    def initial_values(self) -> tuple:
        out = []
        for name in self._ep.task.initial:
            src = self._ep.task.source(name)
            out.append(self._ep.reading(src, self._delivered[name]))
            self._delivered[name] += 1
        return tuple(out)

    def execute(self, action: Action) -> Observation:
        task = self._ep.task
        self.actions += 1
        if action.op in ACQUISITION_OPS:
            src = task.source(action.target)
            self.actual_cost += src.cost * self._ep.cost_factor
            k = self._attempts[src.name]
            self._attempts[src.name] += 1
            if not self._ep.delivers(src, k):
                return Observation("FAILED")
            y = self._ep.reading(src, self._delivered[src.name])
            self._delivered[src.name] += 1
            return Observation("DELIVERED", y)
        d = task.diagnostic(action.target)
        self.actual_cost += d.cost * self._ep.cost_factor
        return Observation("REPORT", self._ep.report(d))


# --------------------------------------------------------------------------- scoring

def score(episode: Episode, host: Host, result) -> dict:
    commit = result.decision == "COMMIT"
    correct = commit and result.lower <= episode.theta <= result.upper
    utility = (episode.reward if correct else -episode.loss) if commit else episode.abstain
    row = {
        "decision": result.decision, "reason": result.reason.split(":")[0], "correct": correct,
        "incorrect": commit and not correct, "utility": utility, "cost": host.actual_cost,
        "declared_cost": result.spent, "actions": len(result.steps), "K": result.K,
        "point_error": (abs((result.lower + result.upper) / 2 - episode.theta) if commit else None),
        "scope_valid": episode.scope_valid(), "nodes": result.nodes, "requests": result.requests,
        "plan_nodes": result.plan_nodes, "plan_requests": result.plan_requests,
        "online_units": result.online_units, "plan_units": result.plan_units, "units": result.compute_units,
        "seconds": result.seconds, "plan_seconds": result.plan_seconds,
        "retained_bytes": result.final.retained_bytes(), "scenario": episode.scenario.label,
        "revoked": _revoked(result), "violator": episode.scenario.violator,
        "steps": tuple(label for label, _, _ in result.steps), "bounds": result.bounds,
        "over_budget": result.spent > episode.task.budget,
    }
    return row


def _revoked(result) -> str | None:
    """The source a commitment excludes: every surviving hypothesis revokes it (None otherwise)."""
    if result.decision != "COMMIT":
        return None
    members = dict(result.final.family_members())
    revs = {members[n] for n in result.survivors}
    if len(revs) == 1:
        r = next(iter(revs))
        return r[0] if r else None
    return None


def net(row: dict, price: Fraction) -> Fraction:
    return row["utility"] - row["cost"] - price * row["units"]


def model_value(task: TaskSpec, policy, *, max_states: int = 200000) -> Fraction:
    """Exact expected utility minus declared action costs under the declared model, for ``policy``'s actual rules:
    its choices, the runner's mask refusal (stop and decide), certification at its level K, its commit rule and,
    for a value-adaptive policy, its declared pairs. Uses its own model and admission instances (fresh caches).
    The policy must have been prepared (planned) already."""
    model, adm = DeclaredModel(task), Admission(task)
    memo: dict = {}

    def stop(b: ReasoningState) -> Fraction:
        view = adm.assess(b, policy.K)
        if not view.certified or not policy.wants_commit(b, view):
            return task.abstain
        if policy.adaptive and policy.pairs is not None and commit_pair(b) not in policy.pairs:
            return task.abstain
        post = model.posterior(b.readings, tuple(sorted(b.reports)))
        out = ZERO
        for z, pz in post.items():
            p = model.p_in(b.readings, z, view.lower, view.upper)
            out += pz * (task.reward * p - task.loss * (ONE - p))
        return out

    def v(b: ReasoningState) -> Fraction:
        k = b.key()
        if k in memo:
            return memo[k]
        if len(memo) > max_states:
            raise RuntimeError("model_value: state budget exhausted")
        try:
            a = policy.choose(b)
        except PlanningExhausted:  # the runner abstains at once
            memo[k] = task.abstain
            return task.abstain
        if a is None or a not in b.actions():
            out = stop(b)
        else:
            out = -(task.source(a.target).cost if a.op in ACQUISITION_OPS else task.diagnostic(a.target).cost)
            for p, o in model.outcomes(b, a):
                out += p * v(canonical_state(transition(b, a, o)))
        memo[k] = out
        return out

    counts = ReasoningState(task, tuple((s, 0) for s in task.initial)).design()
    total = ZERO
    for z, pz in task.scenario_prior().items():
        for cfg, p in model.configurations(counts, z).items():
            total += pz * p * v(ReasoningState(task, cfg))
    return total


@dataclass
class TaskRun:
    family: str
    seed: int
    task: TaskSpec
    values: dict  # policy -> exact model value (well-specified, declared model)
    planned: dict  # policy -> the planner's own planned value (None for heuristics)
    rows: dict  # (world, policy) -> [score rows]
    notes: dict  # policy -> notes of the first episode
    plan_cache: dict  # policy -> memo entries retained by the plan


def run_task(family: str, seed: int, *, episodes: int, worlds=WORLDS, policies=None, max_nodes: int | None = None) -> TaskRun:
    """Plan every policy once on the declared task, compute its exact model value, then run ``episodes`` paired
    episodes (common random numbers across policies) in every applicable world."""
    from ..deliberation import MAX_NODES, POLICIES
    task = make_task(family, seed)
    policies = tuple(policies or POLICIES)
    values, planned, rows, notes, cache = {}, {}, {}, {}, {}
    for name in policies:
        policy = make_policy(name, Context(task), max_nodes=max_nodes or MAX_NODES)
        first = True
        for world in worlds:
            if not applicable(world, task):
                continue
            out = rows.setdefault((world, name), [])
            for i in range(episodes):
                ep = Episode(task, world, f"R11D|{family}|{seed}|{i}")
                host = Host(ep)
                res = run_episode(task, policy, host)
                out.append(score(ep, host, res))
                if first:
                    notes[name] = dict(res.notes)
                    planned[name] = res.planned
                    cache[name] = sum(len(getattr(s, "base", {})) for s in policy.searches)
                    values[name] = (model_value(task, policy) if not res.reason.startswith("RESOURCE_EXHAUSTED")
                                    else None)
                    first = False
    return TaskRun(family, seed, task, values, planned, rows, notes, cache)


__all__ = ["Episode", "FAMILIES", "HEURISTICS", "Host", "PLANNERS", "PRICE", "PRICES", "TaskRun", "WORLDS",
           "applicable", "make_task", "model_value", "net", "run_task", "score", "world_prior"]
