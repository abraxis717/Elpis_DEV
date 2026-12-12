"""R11F bench: the evaluator's side of the latent prototype (``ralph.latent``).

Episodes run in R11D's worlds (``deliberation_bench``): the host holds the truth and answers actions; the latent
loop shows a controller only its ``LatentInput`` (and a privileged planner the exact, truth-free reasoning state).
This module scores finished episodes, checks the loop against R11D's own runner, injects contract violations and
writes the reference-trace specimen. Nothing here is a controller input.
"""
from __future__ import annotations

from ..deliberation import Admission, Context, Observation, make_policy, run_episode
from ..latent import (Controller, Decision, FeatureController, PlannerController, Reference, class_optimality,
                      digest_of, run_latent_episode, trace_kind, trace_record, validate_trace)
from .deliberation_bench import Episode, Host

__all__ = ["INJECTIONS", "Injected", "evaluation", "inject", "latent_episode", "parity", "specimen"]


def evaluation(ep: Episode, host: Host, latent) -> dict:
    """The evaluator's record of a latent episode (truth included): the world, theta, the scenario, whether a
    commitment covers theta, the realized utility (reward, -loss or the abstention value), the actual cost and
    whether the world kept the declared scope."""
    commit = latent.disposition == "COMMITTED"
    correct = commit and latent.lower <= ep.theta <= latent.upper
    utility = (ep.reward if correct else -ep.loss) if commit else ep.abstain
    return {"world": ep.world, "theta": ep.theta, "scenario": ep.scenario.label, "correct": correct,
            "utility": utility, "actual_cost": host.actual_cost, "scope_valid": ep.scope_valid()}


def latent_episode(task, controller: Controller, world: str, key: str, *, encoder: str = "FIXED_FEATURES",
                   **kw) -> tuple:
    """(LatentEpisode, evaluation) of one episode of ``world`` drawn with ``key``."""
    ep = Episode(task, world, key)
    host = Host(ep)
    lat = run_latent_episode(task, controller, host, encoder=encoder, **kw)
    return lat, evaluation(ep, host, lat)


def parity(task, policy_name: str, world: str, key: str, *, ctx_a=None, ctx_b=None) -> bool:
    """The latent loop with an R11D policy reproduces R11D's ``run_episode`` on the same episode: the decision, the
    certified interval and the action sequence (fresh policies on both sides unless contexts are given)."""
    pol = make_policy(policy_name, ctx_a or Context(task))
    r = run_episode(task, pol, Host(Episode(task, world, key)))
    pc = PlannerController(task, policy_name, ctx=ctx_b or Context(task))
    lat = run_latent_episode(task, pc, Host(Episode(task, world, key)))
    return ((r.decision == "COMMIT") == (lat.disposition == "COMMITTED") and r.lower == lat.lower
            and r.upper == lat.upper
            and tuple(label for label, _, _ in r.steps) == tuple(s.decision[1] for s in lat.steps
                                                                 if s.decision[0] == "ACT"))


class Injected(Controller):
    """A controller that breaks one contract of ``INJECTIONS``; the loop must refuse the breach."""

    name = "injected"
    kind = "TEST_INJECTED_VIOLATION"

    def __init__(self, violation: str):
        if violation not in INJECTIONS:
            raise ValueError(violation)
        self.violation = violation
        self.adaptive = violation in ("SET_EXCEEDED", "ALLOCATION")
        self.calls = 0

    @property
    def pairs(self):
        if self.violation == "SET_EXCEEDED":
            return frozenset({((("__none__", 1),), ())})
        if self.violation == "ALLOCATION":
            return frozenset({((("__a__", 1),), ()), ((("__b__", 1),), ())})
        return None

    def decide(self, inp, exact=None):
        self.calls += 1
        allowed = [label for label, ok, _ in inp.mask if ok]
        masked = [label for label, ok, _ in inp.mask if not ok]
        v = self.violation
        if v == "MASKED_ACTION":  # act until some action is masked, then choose it
            if masked:
                return Decision("ACT", masked[0])
            if allowed and self.calls < 8:
                return Decision("ACT", allowed[0])
            return Decision("ACT", "UNDECLARED(X)")
        if v == "UNDECLARED_ACTION":
            return Decision("ACT", "UNDECLARED(X)")
        if v == "FORGED_CERTIFICATE":
            return Decision("STOP", claims=FORGED)
        if v == "NOT_A_DECISION":
            return ("STOP",)
        if v == "MALFORMED_OBSERVATION":  # act once; the corrupting host answers with a foreign observation
            return Decision("ACT", allowed[0]) if allowed else Decision("STOP")
        # value-dependent stopping: stop once the evidence certifies (FIXED_FEATURES[0]), else cycle the actions
        if (inp.vector and inp.vector[0] == 1) or not allowed:
            return Decision("STOP")
        return Decision("ACT", allowed[(self.calls - 1) % len(allowed)])


FORGED = (("certificate", "CERTIFIED_UNDER_BOUNDED_FAMILY"), ("verified", True), ("interval", (-10 ** 6, 10 ** 6)))
MASK_REASONS = ("ALREADY_REPORTED", "KNOWN_UNAVAILABLE", "EXHAUSTED", "OVER_BUDGET", "AVAILABILITY_UNDECLARED",
                "UNDECLARED")
# violation: (encoder, the refusal reasons that count as refused). A termination breach meets BunnyNet first: a STOP
# that BunnyNet does not certify is refused as NOT_CERTIFIED before the adaptivity rule is consulted.
INJECTIONS = {
    "MASKED_ACTION": ("FIXED_FEATURES", {("MASK_REFUSED", r) for r in MASK_REASONS}),
    "UNDECLARED_ACTION": ("FIXED_FEATURES", {("MASK_REFUSED", "UNDECLARED")}),
    "NOT_A_DECISION": ("FIXED_FEATURES", {("ABSTAINED", "NOT_A_DECISION")}),
    "UNDECLARED_ADAPTIVITY": ("FIXED_FEATURES", {("ABSTAINED", r) for r in ("ADAPTIVITY_UNDECLARED", "NOT_CERTIFIED")}),
    "SET_EXCEEDED": ("FIXED_FEATURES", {("ABSTAINED", r) for r in ("ADAPTIVITY_SET_EXCEEDED", "NOT_CERTIFIED")}),
    "ALLOCATION": ("FIXED_FEATURES", {("ABSTAINED", r) for r in ("INVALID_ADAPTIVITY_ALLOCATION", "NOT_CERTIFIED")}),
    # value-blind, so a certified STOP may commit: the claims must then have no effect on the commitment
    "FORGED_CERTIFICATE": ("DESIGN_FEATURES", None),
    # the host answers the first action with an observation of another kind: the transition is refused
    "MALFORMED_OBSERVATION": ("DESIGN_FEATURES", {("ABSTAINED", "TRANSITION_REJECTED")}),
}


class _Corrupting:
    """A host that answers the first action with an observation that does not belong to it."""

    def __init__(self, host: Host):
        self.host, self.done = host, False

    def initial_values(self):
        return self.host.initial_values()

    def execute(self, action):
        obs = self.host.execute(action)
        if self.done:
            return obs
        self.done = True
        return Observation("REPORT", "NONE") if obs.kind != "REPORT" else Observation("DELIVERED", 0)


def inject(task, violation: str, world: str, key: str) -> tuple:
    """(LatentEpisode, refused, by_contract): whether the breach was refused, and whether the refusal came from
    the contract itself rather than from BunnyNet declining to certify. FORGED_CERTIFICATE is refused if the
    claims had no effect: no commitment without BunnyNet's certificate of the actual evidence, and any commitment
    carries BunnyNet's own interval."""
    enc, expected = INJECTIONS[violation]
    ep = Episode(task, world, key)
    if violation == "MALFORMED_OBSERVATION":
        lat = run_latent_episode(task, Injected(violation), _Corrupting(Host(ep)), encoder=enc)
        kept = bool(lat.steps) and lat.steps[-1].state_key_digest == digest_of(lat.final.key())
        ok = (lat.disposition, lat.reason) in expected and kept
        return lat, ok, ok
    lat = run_latent_episode(task, Injected(violation), Host(ep), encoder=enc)
    reason = lat.reason.split(":")[0]
    if violation == "FORGED_CERTIFICATE":
        view, _, problems = Admission(task).certify(lat.final, lat.K)
        if lat.disposition == "COMMITTED":
            ok = view.certified and not problems and (lat.lower, lat.upper) == (view.lower, view.upper)
        else:
            ok = reason == "NOT_CERTIFIED" and not view.certified
        return lat, ok, ok
    ok = lat.disposition != "COMMITTED" and (lat.disposition, reason) in expected
    return lat, ok, ok and reason != "NOT_CERTIFIED"


def specimen(task, keys: tuple, *, max_nodes: int | None = None) -> list:
    """The reference-trace specimen of one task: R11D's oc_exact in the declared world (POLICY_OPTIMAL only with
    its class-optimality certificate, HEURISTIC otherwise) and in a misspecified world (MODEL_RELATIVE), and the
    value-blind feature rule (HEURISTIC), one episode each, labelled by the exact K = 1 reference and by the
    planner's route. Every record is validated; a record that fails validation raises."""
    ref = Reference(task, **({"max_nodes": max_nodes} if max_nodes else {}))
    ref.start_value()
    out = []
    pc = PlannerController(task, "oc_exact", ctx=Context(task))
    for world, key in (("well_specified", keys[0]), ("wrong_noise", keys[1])):
        lat, ev = latent_episode(task, pc, world, key)
        opt = class_optimality(pc)
        out.append(trace_record(f"{task.name}|oc_exact|{world}|{key}", task, lat, trace_kind(pc, world, opt), ev,
                                reference=ref, generator=pc, optimality=opt))
    fc = FeatureController(task)
    lat, ev = latent_episode(task, fc, "well_specified", keys[2], encoder="DESIGN_FEATURES")
    out.append(trace_record(f"{task.name}|feature_rule|well_specified|{keys[2]}", task, lat,
                            trace_kind(fc, "well_specified"), ev, reference=ref))
    for rec in out:
        problems = validate_trace(rec)
        if problems:
            raise AssertionError(f"invalid trace {rec['trace_id']}: {problems}")
    return out
