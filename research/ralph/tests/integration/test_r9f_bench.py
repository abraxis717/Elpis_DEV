"""R9F synthetic suite (torch-free): determinism, generator-vs-declaration bookkeeping, oracle and
scoring, and every policy run on the fixture with its contract checked task by task.

No outcome threshold is asserted here; outcomes are measured and reported by
``qualification/r9f_active_matrix.py`` on a real Tower Session.
"""
import unittest
from collections import Counter
from fractions import Fraction as F

from archive_fixture import ArchiveSession, identity

from ralph.integration.active_bench import REGISTRY, Truth, fault_bin, make_suite, oracle, summarize, verdict
from ralph.integration.tower_active import ALIAS, MEASUREMENT, POLICIES, Outcome, Task, family_order, run_policy


class SuiteConstruction(unittest.TestCase):
    def test_seeded_and_independent_of_the_tolerance(self):
        a = make_suite(9, 20)
        self.assertEqual(a, make_suite(9, 20))
        self.assertEqual(make_suite(9, 20, u_max=6).pages, a.pages)
        self.assertNotEqual(make_suite(10, 20).pages, a.pages)

    def test_pages_are_exactly_the_generated_records(self):
        suite = make_suite(9, 60)
        expected = Counter()
        for t in suite.truths:
            for name, value, source, index, _ in t.readings:
                expected[f"{name} val: {value} src: {source}{index}".encode().ljust(32)] += 1
            chain = (t.task.entity,) + t.aliases
            for alias_name, target in zip(t.aliases, chain):
                expected[f"Key {alias_name} links to {target}".encode().ljust(32)] += 1
        self.assertEqual(Counter(suite.pages), expected)
        self.assertTrue(all(MEASUREMENT.fullmatch(p) or ALIAS.fullmatch(p) for p in suite.pages))

    def test_the_generator_honours_declarations_except_in_the_faulty_source(self):
        suite = make_suite(9, 150)
        faults = 0
        for t in suite.truths:
            offsets = dict(t.offsets)
            self.assertIn(t.faulty, (None, "FS", "FB"))
            if t.faulty:
                faults += 1
                self.assertTrue(3 <= abs(t.fault_offset) <= 30)
                self.assertEqual(offsets[t.faulty], t.fault_offset)
            primary = {(s, k): v for _, v, s, k, kind in t.readings if kind == "primary"}
            for _, value, source, index, kind in t.readings:
                err = value - t.theta - offsets[source]
                if kind == "primary":
                    self.assertLessEqual(abs(err), 2 if source in ("CA", "CB") else 1)
                    if source in ("FS", "FB") and source != t.faulty:
                        self.assertLessEqual(abs(offsets[source]), REGISTRY[source].bias_bound)
                elif kind == "mirror":
                    self.assertEqual(primary[source, index], value)
                else:
                    self.assertNotEqual(primary[source, index], value)
        self.assertGreater(faults, 30)


class Scoring(unittest.TestCase):
    def truth(self, theta=500):
        return Truth(Task("ENTAA", 3), theta, (), None, 0, (), (("ENTAA", 501, "CA", 1, "primary"),), ())

    def test_verdicts(self):
        t = self.truth()
        commit = Outcome("ralph_resolve", "ENTAA", decision="COMMIT", estimate=F(1003, 2), radius=F(3, 2))
        self.assertEqual(verdict(commit, t), "CORRECT")
        commit.radius = F(1, 2)
        self.assertEqual(verdict(commit, t), "FALSE_CLAIM")
        commit.estimate, commit.radius = 500.5, 0.5  # an empirical float claim is judged as stated
        self.assertEqual(verdict(commit, t), "CORRECT")
        self.assertEqual(verdict(Outcome("ralph_resolve", "ENTAA"), t), "ABSTAIN")
        self.assertEqual((fault_bin(3), fault_bin(-11), fault_bin(30)), ("3-5", "6-11", "20-30"))
        with self.assertRaises(ValueError):
            fault_bin(2)

    def test_oracle_uses_only_honest_declared_primary_readings(self):
        two_clean = Truth(Task("ENTAA", 3), 500, (), None, 0, (),
                          (("ENTAA", 501, "CA", 1, "primary"), ("ENTAA", 499, "CB", 1, "primary")), ())
        self.assertEqual(oracle(two_clean), {"feasible": True, "feasible_union1": False, "honest_readings": 2})
        mirrored = Truth(Task("ENTAA", 3), 500, (), None, 0, (),
                         (("ENTAA", 501, "CA", 1, "primary"), ("ENTAA", 501, "CA", 1, "mirror"),
                          ("ENTAA", 530, "FB", 1, "primary"), ("ENTAA", 515, "XQ", 1, "primary")), ())
        self.assertEqual(oracle(mirrored)["honest_readings"], 2)
        faulty = Truth(Task("ENTAA", 3), 500, (), "FB", 30, (), mirrored.readings, ())
        self.assertEqual(oracle(faulty), {"feasible": False, "feasible_union1": False, "honest_readings": 1})


class PoliciesOnTheFixture(unittest.TestCase):
    def test_every_policy_keeps_its_contract_on_every_task(self):
        suite = make_suite(9, 40)
        session = ArchiveSession(suite.pages)
        before = session.state()
        rows = []
        for truth in suite.truths:
            res = {p: run_policy(p, session, identity, truth.task, REGISTRY) for p in POLICIES}
            rows.append((truth, oracle(truth), res))
            for policy, out in res.items():
                with self.subTest(task=truth.task.entity, policy=policy):
                    self.assertLessEqual(out.selects, truth.task.select_budget)
                    self.assertEqual(sum(s.cost for s in out.steps), out.selects)
                    self.assertEqual(out.steps[-1].act.value, out.decision)
                    if out.decision == "COMMIT":
                        self.assertEqual(out.audit_commits, 0 if policy == "empirical" else 1)
                    if policy.startswith("ralph"):
                        self.assertLessEqual(set(out.sources_used), set(REGISTRY))
                        self.assertEqual(out.duplicates_counted, 0)
                    if policy != "ralph_resolve":
                        self.assertIsNone(out.revoked)
                    elif out.revoked is not None:
                        self.assertTrue(all(out.revoked in e for e in out.inconsistent_pairs))
                        sources = tuple(sorted(out.sources_used + (out.revoked,)))
                        self.assertEqual(out.member_look, 2 + family_order(sources, REGISTRY).index(out.revoked))
        self.assertEqual(session.state(), before)
        summary = summarize(rows)
        for policy, v in summary["policies"].items():
            with self.subTest(policy=policy):
                self.assertEqual(v["commit"] + v["abstain"], 40)
                self.assertEqual(v["correct"] + v["false_claim"], v["commit"])
        for world in ("honest_world", "fault_world"):
            self.assertEqual(sum(summary[world][POLICIES[0]].values()), summary[world]["tasks"])
        self.assertEqual(summary["honest_world"]["tasks"] + summary["fault_world"]["tasks"], 40)


if __name__ == "__main__":
    unittest.main()
