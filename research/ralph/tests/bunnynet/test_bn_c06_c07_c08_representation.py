"""Shared retained representations with ONE P for all tasks.

BN-C06: shared-subspace mismatch. Each task alone needs one retained row, but no single
row serves both, so the shared dimension is two (upper bound by a verified witness, lower
bound by an exact rank-one exclusion).

BN-C07: the joint variance/bias counterexample. X = [[1,0],[0,0],[0,1]], Sigma = I, a = (1,0):
unbiased estimators are w = (1, s, 0) with V = 1 + s^2 and, for the bias direction (1,1,0)
with radius 1, B = |1 + s|. With V_max = 5/4 and B_max = 1/4 each limit is satisfiable
separately (s = 0, s = -1), but not jointly.

BN-C08: X_1 = [e1, e3], X_2 = [e2, e3], Sigma = I, a = (1, 0) for both tasks.
  minimum shared dimension for unbiasedness 1; both BLUEs 2; all score directions 3;
  rank-one worst-case excess variance exactly 1; with limits V <= 5/4 the minimum feasible
  shared dimension is 2.
"""
import unittest
from fractions import Fraction as F

from bn_fixtures import eye
from ralph.bunnynet.contracts import BiasModel, Disposition as D
from ralph.bunnynet.representation import (RepresentationTask, blue_span, compressed_blue, rank_one_estimators,
                                           rank_one_lower_bound, rank_one_reduction, rank_one_variance_forms,
                                           score_span, task_line_feasibility, task_obligations,
                                           verify_claimed_rank, verify_rank_one_exclusion,
                                           verify_shared_representation)

I3 = eye(3)
X1 = ((1, 0), (0, 0), (0, 1))  # columns e1, e3
X2 = ((0, 0), (1, 0), (0, 1))  # columns e2, e3


def pair(limit):
    return (RepresentationTask("t1", X1, (1, 0), I3, F(limit)), RepresentationTask("t2", X2, (1, 0), I3, F(limit)))


class C06SharedSubspaceMismatch(unittest.TestCase):
    def setUp(self):
        self.tasks = (RepresentationTask("first", eye(2), (1, 0), eye(2), F(1)),
                      RepresentationTask("second", eye(2), (0, 1), eye(2), F(1)))

    def test_each_task_alone_needs_one_row(self):
        for t, P in zip(self.tasks, (((1, 0),), ((0, 1),))):
            v = verify_shared_representation((t,), P, ((1,),))
            self.assertIs(v.disposition, D.FEASIBLE_CERTIFIED)
            self.assertEqual(v.stored_rows, 1)

    def test_no_shared_row_rank_two_required(self):
        red = rank_one_reduction(self.tasks)
        self.assertEqual(red.basis, ())  # X^T p parallel to e1 and to e2 forces p = 0
        lb = rank_one_lower_bound(self.tasks)
        self.assertIs(lb.disposition, D.INFEASIBLE_CERTIFIED)
        v = verify_shared_representation(self.tasks, eye(2), ((1, 0), (0, 1)))
        self.assertIs(v.disposition, D.FEASIBLE_CERTIFIED)
        self.assertEqual((v.stored_rows, v.effective_rank, v.estimator_rank), (2, 2, 2))

    def test_failed_witness_is_not_a_lower_bound(self):
        v = verify_shared_representation(self.tasks, eye(2), ((1, 1), (0, 1)))
        self.assertIs(v.disposition, D.NOT_ADMITTED)  # this witness fails; nothing is concluded about m*
        self.assertIn(("first", "unbiased"), v.failed)

    def test_per_task_compressions_cannot_hide_a_shared_rank(self):
        ok, r = verify_claimed_rank(((1, 0), (0, 1)), 1)
        self.assertEqual((ok, r), (False, 2))


class C07JointVarianceBias(unittest.TestCase):
    def setUp(self):
        self.task = RepresentationTask("c07", ((1, 0), (0, 0), (0, 1)), (1, 0), I3, F(5, 4),
                                       BiasModel(((1,), (1,), (0,)), 1, "declared drift on channels 1-2"), F(1, 4))

    def test_separately_satisfiable(self):
        best_variance = task_obligations(self.task, (1, 0, 0))
        best_bias = task_obligations(self.task, (1, -1, 0))
        self.assertTrue(best_variance["unbiased"] and best_variance["variance_ok"])
        self.assertFalse(best_variance["bias_ok"])  # B = 1
        self.assertTrue(best_bias["unbiased"] and best_bias["bias_ok"])
        self.assertFalse(best_bias["variance_ok"])  # V = 2

    def test_jointly_infeasible_with_exact_certificate(self):
        r = task_line_feasibility(I3, self.task)
        self.assertIs(r.disposition, D.INFEASIBLE_CERTIFIED)
        self.assertEqual(r.bias_interval, (F(-5, 4), F(-3, 4)))
        self.assertEqual(r.min_variance_on_interval, F(25, 16))  # > 5/4
        self.assertEqual((r.unconstrained_min_variance, r.unconstrained_min_bias), (1, 0))

    def test_exhaustive_rational_grid_agrees(self):
        for k in range(-400, 401):
            s = F(k, 100)
            ob = task_obligations(self.task, (1, s, 0))
            self.assertFalse(ob["admissible"])

    def test_feasible_once_limits_overlap(self):
        loose = RepresentationTask("c07b", self.task.design, (1, 0), I3, F(3, 2), self.task.bias, F(1, 2))
        r = task_line_feasibility(I3, loose)
        self.assertIs(r.disposition, D.FEASIBLE_CERTIFIED)
        self.assertTrue(task_obligations(loose, (1, r.parameter, 0))["admissible"])


class C08SharedDimensionLadder(unittest.TestCase):
    def test_unbiasedness_needs_one_row(self):
        tasks = pair(2)
        P = ((1, 1, 0),)
        v = verify_shared_representation(tasks, P, ((1,), (1,)))
        self.assertIs(v.disposition, D.FEASIBLE_CERTIFIED)
        self.assertEqual(v.stored_rows, 1)
        for t in tasks:
            self.assertEqual(compressed_blue(P, t)[2], 2)

    def test_both_blues_need_two_rows_and_all_scores_three(self):
        rank_b, _, ws = blue_span(pair(1))
        self.assertEqual(ws, ((1, 0, 0), (0, 1, 0)))
        self.assertEqual(rank_b, 2)
        self.assertEqual(score_span(pair(1))[0], 3)

    def test_rank_one_worst_case_excess_is_exactly_one(self):
        red = rank_one_reduction(pair(2))
        self.assertTrue(red.feasible)
        # every rank-one representation keeps a vector p = (p1, p2, 0); excess t and 1/t with t = (p2/p1)^2
        ws = rank_one_estimators(red, (1, 1, 0))
        self.assertEqual([task_obligations(t, w)["variance"] for t, w in zip(pair(2), ws)], [2, 2])
        for k in (1, 7, 1000):
            limit = 2 - F(1, k)
            forms = rank_one_variance_forms(pair(limit), red)
            self.assertTrue(verify_rank_one_exclusion(forms, (1, 1)))  # (2 - limit) I is positive definite
        self.assertFalse(verify_rank_one_exclusion(rank_one_variance_forms(pair(2), red), (1, 1)))

    def test_with_limit_five_quarters_minimum_feasible_dimension_is_two(self):
        tasks = pair(F(5, 4))
        lb = rank_one_lower_bound(tasks)
        self.assertIs(lb.disposition, D.INFEASIBLE_CERTIFIED)
        red = rank_one_reduction(tasks)
        self.assertTrue(verify_rank_one_exclusion(rank_one_variance_forms(tasks, red), lb.multipliers))
        v = verify_shared_representation(tasks, ((1, 0, 0), (0, 1, 0)), ((1, 0), (0, 1)))
        self.assertIs(v.disposition, D.FEASIBLE_CERTIFIED)
        self.assertEqual(v.stored_rows, 2)

    def test_unresolved_search_is_reported_as_such(self):
        lb = rank_one_lower_bound(pair(2))  # rank one IS feasible at V = 2: no exclusion certificate exists
        self.assertIs(lb.disposition, D.SEARCH_UNRESOLVED)

    def test_forged_multipliers_rejected(self):
        tasks = pair(F(5, 4))
        forms = rank_one_variance_forms(tasks, rank_one_reduction(tasks))
        self.assertFalse(verify_rank_one_exclusion(forms, (1, 0)))
        self.assertFalse(verify_rank_one_exclusion(forms, (-1, 5)))
        self.assertFalse(verify_rank_one_exclusion(forms, (1,)))


if __name__ == "__main__":
    unittest.main()
