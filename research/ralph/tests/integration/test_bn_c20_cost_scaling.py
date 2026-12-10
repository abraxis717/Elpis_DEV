"""BN-C20: cost and scaling, deterministic part (R9E).

The measured tables (bytes, operations, times, transient memory, observer overhead on the Tower)
come from ``qualification/r9e_cost_scaling.py``; timings are never asserted. These tests pin
the size and cost properties that do not depend on the machine.
"""
import unittest
from fractions import Fraction as F

from ralph.bunnynet import (BOUNDED_SYSTEMATIC_PERTURBATION, INDEPENDENT_BLOCKS, KNOWN_COVARIANCE, LINEAR_MODEL,
                            NO_SYSTEMATIC_PERTURBATION, ZERO_MEAN_NOISE, AddEvidence, AddPartition, AdmissionQuery,
                            BunnyNet, CoverageSpec, Disposition as D, EvidenceBlock, MergePartitions, RevokeSource)
from ralph.bunnynet.contracts import BiasModel
from ralph.bunnynet.provenance import BlockProvenance
from ralph.contracts import TerminalRewards
from ralph.controller import AcquisitionProblem, Belief, PlanningOracle
from ralph.decision import PlanningExhausted, plan
from ralph.evidence import Candidate

A = (LINEAR_MODEL, KNOWN_COVARIANCE, ZERO_MEAN_NOISE, INDEPENDENT_BLOCKS, NO_SYSTEMATIC_PERTURBATION,
     BOUNDED_SYSTEMATIC_PERTURBATION)
CLEAN = BlockProvenance(clean=True)
COVERAGE = CoverageSpec("CHEBYSHEV", F(1, 4))


def exact(d, n):
    bn = BunnyNet(d, assumptions=A)
    bn.apply(AddPartition("p"))
    for i in range(n):
        row = tuple(((i + 1) * (j + 2)) % 7 - 3 + (1 if j == i % d else 0) for j in range(d))
        assert bn.apply(AddEvidence("p", EvidenceBlock(f"b{i}", "s", (row,), ((1 + i % 3,),), (F(i, 3),)),
                                    CLEAN)).disposition is D.COMMITTED
    rep = bn.assess(AdmissionQuery("identity", tuple(1 if j == 0 else 0 for j in range(d)), 10, COVERAGE))
    return bn, dict(rep.resources)


def partitioned(P):
    bias = BiasModel(((1,),), F(1, 10), "synthetic per-read offset bound (cost fixture)")
    bn = BunnyNet(2, assumptions=A)
    for k in range(P):
        bn.apply(AddPartition(f"p{k}"))
        for i in range(2):
            bn.apply(AddEvidence(f"p{k}", EvidenceBlock(f"b{k}_{i}", f"s{k}", ((1, i),), ((2,),), (F(k + i, 2),)),
                                 BlockProvenance(bias=bias)))
    return bn


def acquisition(m):
    bn = BunnyNet(1, assumptions=A)
    bn.apply(AddPartition("lab"))
    bn.apply(AddEvidence("lab", EvidenceBlock("prior", "lab", ((1,),), ((4,),), (0,)), CLEAN))
    cands = tuple(Candidate(f"c{i}", f"src{i}", "lab", ((1,),), ((i + 2,),), F(1, 50), CLEAN,
                            F(1) if i % 2 == 0 else F(3, 4)) for i in range(m))
    return AcquisitionProblem(PlanningOracle(bn.state, cands, AdmissionQuery("identity", (1,), 2, COVERAGE)),
                              TerminalRewards(commit=1, abstain=0), m)


class Costs(unittest.TestCase):
    def test_statistical_core_is_constant_and_the_provenance_ledger_grows(self):
        sizes = {}
        for n in (1, 8, 32):
            bn, res = exact(2, n)
            sizes[n] = bn.state.representation_bytes()
            self.assertEqual(bn.state.statistical_core_scalars(), 6)  # (W, c, q) for d = 2
        # Per-block provenance entries (kept for revocation and audit) make the canonical state grow with n.
        per_block = (sizes[32] - sizes[8]) / 24
        self.assertTrue(20 <= per_block <= 60, per_block)

    def test_assessment_cost_depends_on_d_not_on_the_number_of_blocks(self):
        ops = {}
        for d in (1, 2, 4):
            _, a = exact(d, 8)
            _, b = exact(d, 64)
            self.assertEqual(a["operations"], b["operations"])
            ops[d] = a["operations"]
        self.assertLess(ops[1], ops[2])
        self.assertLess(ops[2], ops[4])

    def test_float64_state_is_constant_size(self):
        import numpy as np
        from ralph.bunnynet.numerical import SquareRootState
        rng = np.random.default_rng(0)
        for d in (2, 8):
            st = SquareRootState(d)
            for n in (1, 100):
                for _ in range(n):
                    st.add_whitened(rng.standard_normal((1, d + 1)), 1)
                self.assertEqual(st.nbytes(), (d + 1) ** 2 * 8)

    def test_merging_trades_revocability_for_size(self):
        bn = partitioned(4)
        query = AdmissionQuery("identity", (1, 0), 10, COVERAGE)
        before = bn.assess(query)
        self.assertEqual(bn.state.statistical_core_scalars(), 24)
        lost, name = set(), "p0"
        for k in range(1, 4):
            prop = bn.propose(MergePartitions(name, f"p{k}", f"m{k}"))
            self.assertIs(bn.commit(prop).disposition, D.COMMITTED)
            lost |= set(dict(prop.outcome.details)["revocation_lost"])
            name = f"m{k}"
        self.assertEqual(bn.state.statistical_core_scalars(), 6)
        self.assertEqual(lost, {"s0", "s1", "s2", "s3"})
        self.assertEqual(bn.assess(query).radius_upper, before.radius_upper)  # DIRECTIONS terms survive a merge
        self.assertIs(bn.apply(RevokeSource("s2")).disposition, D.UNSUPPORTED_UNCERTIFIED)  # declared loss

    def test_planning_is_bounded_and_exhaustion_is_not_infeasibility(self):
        self.assertEqual(plan(acquisition(3), Belief()).value, F(24, 25))
        self.assertEqual(plan(acquisition(3), Belief()).nodes, 11)
        with self.assertRaises(PlanningExhausted) as ctx:
            plan(acquisition(6), Belief(), max_nodes=100)
        self.assertEqual((ctx.exception.limit, ctx.exception.observed), (100, 101))
        # The same problem is solvable with a larger budget: exhaustion said nothing about feasibility.
        self.assertEqual(plan(acquisition(6), Belief()).value, F(24, 25))


if __name__ == "__main__":
    unittest.main()
