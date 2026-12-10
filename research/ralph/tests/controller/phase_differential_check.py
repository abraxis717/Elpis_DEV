"""Differential check: ralph.decision.plan versus the frozen AE, AG and AJ exact_plan.

Run as a script with PYTHONPATH = research/ralph/src plus the phase source directories
(r20n0ae/src, r20n0ag/src, r20n0aj/src); test_phase_differential.py does exactly that in a
subprocess. The phase modules are imported by name from that explicit environment; nothing
edits sys.path. The adapters below are duck-typed views of the phase problems; the phase
modules are not modified and ralph.decision never imports them.

Prints one JSON document: number of cases per phase and every mismatch (value, action,
root Q values, node count), compared for exact (bit-for-bit) equality.
"""
from __future__ import annotations

import json
import random
import sys

import n0ae_correlated_reference as ae
import n0ag_latent_partition_reference as ag
import n0aj_calibration_anchor_reference as aj

from ralph.decision import plan


class AEProblem:
    def __init__(self, scene):
        self.scene = scene

    def key(self, b):
        return b.observations

    def terminal(self, b):
        return ae.terminal(self.scene, b)

    def actions(self, b):
        return tuple(i for i in range(len(self.scene.sources)) if ae.feasible(self.scene, b, i))

    def cost(self, b, i):
        return self.scene.sources[i].cost

    def outcomes(self, b, i):
        p = ae.predictive_positive(self.scene, b, i)
        out = []
        if p > 0:
            out.append((p, b.append(self.scene, i, 1)))
        if p < 1:
            out.append((1 - p, b.append(self.scene, i, -1)))
        return tuple(out)

    @staticmethod
    def label(i):
        return f"READ({i})"


class AGProblem(AEProblem):
    def terminal(self, b):
        return ag.terminal(self.scene, b)

    def actions(self, b):
        return tuple(i for i in range(len(self.scene.sources)) if ag.feasible(self.scene, b, i))

    def outcomes(self, b, i):
        p = ag.predictive_positive(self.scene, b, i)
        out = []
        if p > 0:
            out.append((p, b.append(self.scene, i, 1)))
        if p < 1:
            out.append((1 - p, b.append(self.scene, i, -1)))
        return tuple(out)


class AJProblem(AEProblem):
    def terminal(self, b):
        return aj.terminal(self.scene, b)

    def actions(self, b):
        return tuple(i for i in range(self.scene.n_total) if aj.feasible(self.scene, b, i))

    def cost(self, b, i):
        s = self.scene
        return s.base.sources[i].cost if i < s.n_base else s.probes[i - s.n_base].cost

    def outcomes(self, b, i):
        p = aj.predictive_positive(self.scene, b, i)
        out = []
        if p > 0:
            out.append((p, b.append(self.scene, i, 1)))
        if p < 1:
            out.append((1 - p, b.append(self.scene, i, -1)))
        return tuple(out)


def compare(phase, ref, mine, case):
    diffs = []
    if ref.value != mine.value:
        diffs.append(("value", ref.value, mine.value))
    if ref.action != mine.action:
        diffs.append(("action", ref.action, mine.action))
    if tuple(ref.root_q) != tuple(mine.root_q):
        diffs.append(("root_q", ref.root_q, mine.root_q))
    if ref.nodes != mine.nodes:
        diffs.append(("nodes", ref.nodes, mine.nodes))
    return [{"phase": phase, "case": case, "field": f, "reference": repr(a), "generic": repr(b)} for f, a, b in diffs]


def ae_cases():
    rng = random.Random(20261210)
    for k in range(40):
        probs = tuple(rng.choice((0., .05, .2, .4)) for _ in range(rng.randint(1, 3)))
        src = tuple(ae.Source(rng.choice(("A", "B", "N")), rng.uniform(.6, .97), rng.uniform(0, .1),
                              rng.randrange(len(probs))) for _ in range(rng.randint(2, 6)))
        if not {"A", "B"} <= {s.role for s in src}:
            continue
        scene = ae.Scene(src, probs, rng.randint(1, 4))
        yield f"ae-random-{k}", scene, ae.State()
    fixed = ae.Scene((ae.Source("A", .9, .02, 0), ae.Source("B", .9, .02, 0), ae.Source("A", .9, .02, 0),
                      ae.Source("B", .9, .02, 0)), (.2,), 4)
    yield "ae-fixed-root", fixed, ae.State()
    yield "ae-fixed-mid", fixed, ae.State(((0, 1), (1, -1)))


def ag_cases():
    base = aj.fixture().base
    yield "ag-aj-fixture-base", base, ag.State()
    rng = random.Random(77)
    for k in range(12):
        src = tuple(ag.PublicSource(r, rng.uniform(.7, .97), rng.uniform(0, .05)) for r in ("A", "B", "A", "B"))
        hyps = (ag.DependencyHypothesis((0, 0, 1, 1), (rng.choice((.1, .28)), rng.choice((.1, .28)))),
                ag.DependencyHypothesis((0, 1, 1, 0), (rng.choice((.1, .28)), rng.choice((.1, .28)))))
        w = rng.choice((.3, .5, .7))
        yield f"ag-random-{k}", ag.PublicScene(src, hyps, (w, 1 - w), rng.randint(2, 4)), ag.State()


def aj_cases():
    scene = aj.fixture()
    yield "aj-fixture-root", scene, aj.AnchorState()
    yield "aj-fixture-after-probe", scene, aj.AnchorState(((scene.n_base, 1),))
    rng = random.Random(4242)
    for k in range(8):
        probes = (aj.CalibrationProbe(rng.choice((.9, .98)), rng.choice((.0, .015, .03))),
                  aj.CalibrationProbe(rng.choice((.9, .98)), rng.choice((.0, .015, .03))))
        yield f"aj-random-{k}", aj.AnchoredScene(scene.base, probes, ((0, 0), (0, 1))), aj.AnchorState()


class ReversedOutcomes(AEProblem):
    """Mutation: same outcomes in reverse order. Float sums are order sensitive, so a faithful
    differential comparison must notice it in at least one case."""

    def outcomes(self, b, i):
        return tuple(reversed(super().outcomes(b, i)))


def sensitivity():
    reversed_hits = tie_hits = 0
    for case, scene, state in ae_cases():
        ref = ae.exact_plan(scene, state)
        reversed_hits += bool(compare("AE", ref, plan(ReversedOutcomes(scene), state, tie_eps=ae.TIE_EPS), case))
        tie_hits += bool(compare("AE", ref, plan(AEProblem(scene), state, tie_eps=0.0), case))
    return {"reversed_outcome_order_detected": reversed_hits, "zero_tie_tolerance_detected": tie_hits}


def main():
    mismatches, counts = [], {}
    for phase, cases, make, ref_plan, tie in (("AE", ae_cases, AEProblem, ae.exact_plan, ae.TIE_EPS),
                                              ("AG", ag_cases, AGProblem, ag.exact_plan, ag.TIE_EPS),
                                              ("AJ", aj_cases, AJProblem, aj.exact_plan, ag.TIE_EPS)):
        n = 0
        for case, scene, state in cases():
            ref = ref_plan(scene, state)
            mine = plan(make(scene), state, max_nodes=20000, tie_eps=tie)
            mismatches += compare(phase, ref, mine, case)
            n += 1
        counts[phase] = n
    actions = {"AE_read_decisions": sum(ae.exact_plan(sc, st).action.startswith("READ") for _, sc, st in ae_cases())}
    print(json.dumps({"cases": counts, "mismatches": mismatches, "mutation_sensitivity": sensitivity(),
                      "root_decisions": actions}, sort_keys=True))
    return 1 if mismatches else 0


if __name__ == "__main__":
    sys.exit(main())
