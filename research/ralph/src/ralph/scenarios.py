"""BN-C16 synthetic decision scenarios (R9D). Nonprospective mechanics fixtures.

Each scenario fixes a dictionary, declared assumptions, initial evidence, acquisition
candidates, a query, rewards, a budget and a deterministic synthetic world. They re-test, in
the continuous linear-Gaussian setting, four lessons of the discrete RALPH phases (AE–AO);
the phase results themselves are not reused as claims here:

* S1  most informative != most task-relevant (AI, AM)
* S2  a calibration read beats a correlated read (AJ, AK)
* S3  complementarity: two reads useless alone, admissible together (AO)
* S4  abstention beats an unsupported commitment (AE terminal UNKNOWN)
* S5  an explicit stochastic action-outcome model changes the optimal plan

Numbers are chosen so each lesson can be checked by hand; the comments give the exact values.
Coverage: Chebyshev, alpha = 1/4 (k^2 = 4), fixed time at the single data look.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction as F

from .bunnynet.contracts import (BOUNDED_SYSTEMATIC_PERTURBATION, INDEPENDENT_BLOCKS, KNOWN_COVARIANCE, LINEAR_MODEL,
                                 NO_SYSTEMATIC_PERTURBATION, ZERO_MEAN_NOISE, BiasModel)
from .bunnynet.exact import identity
from .bunnynet.governor import AddEvidence, AddPartition, AdmissionQuery, BunnyNet
from .bunnynet.provenance import BlockProvenance
from .bunnynet.sufficient_state import EvidenceBlock
from .bunnynet.uncertainty import CoverageSpec
from .contracts import TerminalRewards
from .evidence import Candidate, SyntheticLinearWorld

CLEAN = BlockProvenance(clean=True)
BASE = (LINEAR_MODEL, KNOWN_COVARIANCE, ZERO_MEAN_NOISE, INDEPENDENT_BLOCKS)
COVERAGE = CoverageSpec("CHEBYSHEV", F(1, 4))
REWARDS = TerminalRewards(commit=1, abstain=0)


@dataclass(frozen=True)
class Scenario:
    name: str
    lesson: str
    d: int
    assumptions: tuple
    partitions: tuple  # pid, ...
    setup: tuple  # ((pid, EvidenceBlock, BlockProvenance), ...)
    candidates: tuple
    target: tuple
    u_max: F
    max_acquisitions: int
    world: SyntheticLinearWorld
    rewards: TerminalRewards = REWARDS
    coverage: CoverageSpec = COVERAGE
    worlds: tuple = field(default=())  # optional alternative worlds: ((label, world), ...)

    def query(self) -> AdmissionQuery:
        return AdmissionQuery("identity", self.target, self.u_max, self.coverage)

    def fresh(self) -> BunnyNet:
        bn = BunnyNet(self.d, assumptions=self.assumptions)
        for pid in self.partitions:
            out = bn.apply(AddPartition(pid))
            assert out.ok, out
        for pid, block, prov in self.setup:
            out = bn.apply(AddEvidence(pid, block, prov))
            assert out.ok, out
        return bn

    def prior_precision(self):
        return identity(self.d)


def _clean(cid, source, pid, row, var, cost, success=1):
    return Candidate(cid, source, pid, (row,), ((var,),), cost, CLEAN, success)


def s1_informative_vs_relevant() -> Scenario:
    # theta = (theta1, theta2), target theta1, u_max = 2, k = 2.
    # Start: V(theta1) = 4, radius 4. After x1 (var 1): V = 4/5, radius 2*sqrt(4/5) ~ 1.789 <= 2: admitted.
    # After y_precise (var 1/100): V(theta1) unchanged. Information gain under prior I: y_precise 81,
    # x1 9/5, so the uncertainty-only rule takes the irrelevant read.
    setup = (("base", EvidenceBlock("b1", "survey", ((1, 0),), ((4,),), (0,)), CLEAN),
             ("base", EvidenceBlock("b2", "survey", ((0, 1),), ((4,),), (0,)), CLEAN))
    cands = (_clean("y_precise", "precise-y", "acq_y", (0, 1), F(1, 100), F(1, 10)),
             _clean("x1", "plain-x", "acq_x", (1, 0), 1, F(1, 10)))
    world = SyntheticLinearWorld((F(3, 2), -1))
    return Scenario("S1_informative_vs_relevant", "most informative != most task-relevant", 2,
                    BASE + (NO_SYSTEMATIC_PERTURBATION,), ("base", "acq_x", "acq_y"), setup, cands, (1, 0), F(2), 1,
                    world)


def s2_calibration_vs_correlated() -> Scenario:
    # xi = (mu, b): a field sensor reads mu + b, a reference standard reads b (known truth removed).
    # Start: one field read, so mu is not identifiable. corr (another field read, var 1/100) keeps
    # rank(G) = 1; cal gives G = [[1,1],[1,2]], V(mu) = 2, radius 2*sqrt(2) ~ 2.83 <= 3: admitted.
    # Information gain under prior I: corr 203/3, cal 5/3.
    setup = (("field", EvidenceBlock("f0", "field-sensor", ((1, 1),), ((1,),), (1,)), CLEAN),)
    cands = (_clean("corr", "field-sensor", "field", (1, 1), F(1, 100), F(1, 20)),
             _clean("cal", "reference-standard", "calibration", (0, 1), 1, F(1, 10)))
    world = SyntheticLinearWorld((0, 1))  # mu = 0, b = 1: the field read f0 = 1 above is noise-free
    return Scenario("S2_calibration_vs_correlated", "a calibration read beats a correlated read", 2,
                    BASE + (NO_SYSTEMATIC_PERTURBATION,), ("calibration", "field"), setup, cands, (1, 0), F(3), 1,
                    world)


def s3_complementarity() -> Scenario:
    # Empty start. No single read identifies mu. {dup, cal}: G = [[4,4],[4,5]], V = 5/4, radius sqrt(5)
    # ~ 2.236 <= 3 at cost 3/20; {field, cal}: V = 2, radius ~ 2.83 at cost 1/5. Every one-step J < 0,
    # so the greedy rule abstains; the two-step plan is worth 1 - 3/20 = 17/20.
    cands = (_clean("field", "field-sensor", "field", (1, 1), 1, F(1, 10)),
             _clean("dup", "field-sensor", "field", (1, 1), F(1, 4), F(1, 20)),
             _clean("cal", "reference-standard", "calibration", (0, 1), 1, F(1, 10)))
    world = SyntheticLinearWorld((F(1, 2), 1))
    return Scenario("S3_complementarity", "complementary reads: useless alone, admissible together", 2,
                    BASE + (NO_SYSTEMATIC_PERTURBATION,), ("calibration", "field"), (), cands, (1, 0), F(3), 2, world)


def s4_abstention() -> Scenario:
    # One coordinate mu read by a drifting sensor with a declared per-read bias bound 2 (DIRECTIONS).
    # For the mean of n reads B_prov = 2 for every n, so U >= 2 > u_max = 1: never admitted. The
    # variance-only radius after 3 reads (var 1/4 each) is 2*sqrt(1/12) ~ 0.577 <= 1, so a controller
    # that ignores the bias would commit. The world realizes the worst case (+2 on every read).
    bias = BiasModel(((1,),), 2, "declared drift bound of the sensor (synthetic)")
    prov = BlockProvenance(bias=bias)
    cands = tuple(Candidate(f"r{i}", "drifting-sensor", "drift", ((1,),), ((F(1, 4),),), F(1, 10), prov)
                  for i in range(1, 4))
    world = SyntheticLinearWorld((5,), systematic=tuple((f"r{i}", (2,)) for i in range(1, 4)))
    return Scenario("S4_abstention_vs_unsupported", "abstention beats an unsupported commitment", 1,
                    BASE + (BOUNDED_SYSTEMATIC_PERTURBATION,), ("drift",), (), cands, (1,), F(1), 3, world)


def s5_stochastic_outcomes() -> Scenario:
    # As S1 but two reads of theta1: risky (succeeds with declared probability 1/2, cost 1/20) and safe
    # (always succeeds, cost 1/5). Either success admits. Optimal plan: risky, then safe if it failed:
    # -1/20 + 1/2 + 1/2(-1/5 + 1) = 17/20. Greedy compares J(risky) = 9/20 with J(safe) = 4/5, takes safe:
    # 4/5. Realized outcomes can favour either; the optimality claim is in expectation under the model.
    setup = (("base", EvidenceBlock("b1", "survey", ((1, 0),), ((4,),), (0,)), CLEAN),
             ("base", EvidenceBlock("b2", "survey", ((0, 1),), ((4,),), (0,)), CLEAN))
    cands = (_clean("risky", "fast-lab", "acq_r", (1, 0), 1, F(1, 20), F(1, 2)),
             _clean("safe", "slow-lab", "acq_s", (1, 0), 1, F(1, 5)))
    good = SyntheticLinearWorld((F(3, 2), -1))
    bad = SyntheticLinearWorld((F(3, 2), -1), failures=frozenset({"risky"}))
    return Scenario("S5_stochastic_outcomes", "an explicit outcome model changes the optimal plan", 2,
                    BASE + (NO_SYSTEMATIC_PERTURBATION,), ("acq_r", "acq_s", "base"), setup, cands, (1, 0), F(2), 2,
                    good, worlds=(("risky_succeeds", good), ("risky_fails", bad)))


def all_scenarios() -> tuple:
    return (s1_informative_vs_relevant(), s2_calibration_vs_correlated(), s3_complementarity(), s4_abstention(),
            s5_stochastic_outcomes())
