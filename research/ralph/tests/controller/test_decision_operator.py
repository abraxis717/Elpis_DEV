"""R9D: properties of the shared Bellman operator on small exact problems."""
import unittest
from fractions import Fraction as F

from ralph.decision import InvalidOutcomeModel, PlanningExhausted, evaluate_policy, one_step_values, plan


class Toy:
    """Two reads, each useless alone, together worth 1. Terminal: 1 if both read, else 1/10.
    Read 'a' succeeds with probability p_a (else nothing happens); read 'b' always succeeds."""

    def __init__(self, p_a=F(1), cost=F(1, 5), budget=2):
        self.p_a, self.c, self.budget = p_a, cost, budget

    def key(self, b):
        return b

    def terminal(self, b):
        got, _ = b
        return (F(1), "STOP_GOOD") if got == frozenset("ab") else (F(1, 10), "STOP_POOR")

    def actions(self, b):
        got, tried = b
        if len(tried) >= self.budget:
            return ()
        return tuple(x for x in "ab" if x not in tried)

    def cost(self, b, x):
        return self.c

    def outcomes(self, b, x):
        got, tried = b
        p = self.p_a if x == "a" else F(1)
        out = [(p, (got | {x}, tried | {x}))]
        if p < 1:
            out.append((1 - p, (got, tried | {x})))
        return out

    @staticmethod
    def label(x):
        return f"READ({x})"


START = (frozenset(), frozenset())


class Operator(unittest.TestCase):
    def test_full_recursion_finds_the_complementary_pair(self):
        p = plan(Toy(), START)
        self.assertEqual(p.value, 1 - 2 * F(1, 5))
        self.assertEqual(p.action, "READ(a)")
        self.assertEqual(p.terminal_value, F(1, 10))

    def test_myopic_rule_misses_it(self):
        J = dict(one_step_values(Toy(), START))
        self.assertEqual(J, {"a": -F(1, 5), "b": -F(1, 5)})
        greedy = plan(Toy(), START, depth=1)
        self.assertIsNone(greedy.choice)
        self.assertEqual(greedy.action, "STOP_POOR")
        self.assertEqual(plan(Toy(), START, depth=2).value, plan(Toy(), START).value)

    def test_bellman_identity_at_every_reachable_belief(self):
        toy = Toy(p_a=F(2, 3))
        seen, stack = set(), [START]
        while stack:
            b = stack.pop()
            if b in seen:
                continue
            seen.add(b)
            v = plan(toy, b).value
            qs = []
            for a in toy.actions(b):
                q = -toy.cost(b, a)
                for p, nb in toy.outcomes(b, a):
                    q += p * plan(toy, nb).value
                    stack.append(nb)
                qs.append(q)
            self.assertEqual(v, max([toy.terminal(b)[0]] + qs))

    def test_policy_evaluation_matches_the_optimum_and_bounds_baselines(self):
        toy = Toy(p_a=F(2, 3))
        best = plan(toy, START)
        follow, _ = evaluate_policy(toy, START, lambda pr, b: plan(pr, b).choice)
        self.assertEqual(follow, best.value)
        stop, _ = evaluate_policy(toy, START, lambda pr, b: None)
        self.assertEqual(stop, F(1, 10))
        b_first, _ = evaluate_policy(toy, START, lambda pr, b: pr.actions(b)[-1] if pr.actions(b) else None)
        self.assertLessEqual(b_first, best.value)
        self.assertLessEqual(stop, best.value)

    def test_node_budget_is_resource_exhaustion(self):
        with self.assertRaises(PlanningExhausted) as cm:
            plan(Toy(), START, max_nodes=2)
        self.assertEqual(cm.exception.limit, 2)

    def test_invalid_outcome_models_are_refused(self):
        class Bad(Toy):
            def __init__(self, outs):
                super().__init__()
                self.outs = outs

            def outcomes(self, b, x):
                return self.outs
        for outs in ([(F(1, 2), START)], [(F(3, 2), START), (-F(1, 2), START)], [(F(0), START), (F(1), START)], []):
            with self.assertRaises(InvalidOutcomeModel):
                plan(Bad(outs), START)

    def test_float_values_follow_the_same_operations(self):
        class FloatToy(Toy):
            def terminal(self, b):
                v, lab = super().terminal(b)
                return float(v), lab

            def cost(self, b, x):
                return float(self.c)
        p = plan(FloatToy(), START, tie_eps=1e-11)
        self.assertEqual(p.value, -0.2 + (-0.2 + 1.0))  # q = -c; q += 1.0 * V(next) at each level


if __name__ == "__main__":
    unittest.main()
