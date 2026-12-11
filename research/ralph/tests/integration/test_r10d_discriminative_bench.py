"""R10D: the discriminative-acquisition bench (evidence-level calibration worlds; torch-free).

Generator determinism and violator accounting, shared acquisition pools, matched budgets, policies that
see designs only (truth- and value-blind), certified commits re-verified, the ledger's structural checks,
the anchor outage (a false outcome model) and the faulty standard (a false reference). Evaluation runs:
``qualification/r10d_discriminative_matrix.py``."""
import unittest
from dataclasses import replace
from fractions import Fraction as F

from ralph.discriminative import CalibrationProblem, DesignEvaluator, declaration_ledger
from ralph.integration import discriminative_bench as db
from ralph.integration.discriminative_bench import (ANSWER_ALPHA, BUDGET, CHAIN_FIELD, DELTA, INSTRUMENTS, KIND, NAMES,
                                                    POLICIES, REWARDS, TOLERANCES, WORLDS, decide, make_policy,
                                                    make_task, run_episode, run_task, start_diagnostics,
                                                    valid_explanations)

SEED = 1000  # development seed only


def problem(u):
    return CalibrationProblem(DesignEvaluator(INSTRUMENTS, KIND, alpha=ANSWER_ALPHA, u_max=u, delta=DELTA), REWARDS,
                              BUDGET)


class Generator(unittest.TestCase):
    def test_deterministic(self):
        self.assertEqual(make_task(SEED, "honest", 2), make_task(SEED, "honest", 2))
        self.assertNotEqual(make_task(SEED, "honest", 2).initial, make_task(SEED, "honest", 3).initial)
        self.assertNotEqual(make_task(SEED, "honest", 2).initial, make_task(SEED + 1, "honest", 2).initial)
        with self.assertRaises(ValueError):
            make_task(SEED, "nowhere", 0)

    def test_violator_accounting(self):
        for i in range(8):
            for world in WORLDS:
                t = make_task(SEED, world, i)
                self.assertEqual(t.offset != 0, world in ("common_mode", "false_independence"), (world, i))
                present = set(t.initial_counts())
                self.assertTrue(present <= set(CHAIN_FIELD) and len(present) >= 2)
                tags = dict(t.tags)
                expected = {"honest": (), "common_mode": (), "anchor_outage": (), "faulty_anchor": ("AN",),
                            "false_independence": ("AN",),
                            "faulty_standard": ("ST",), "one_violator": (tags.get("violator"),),
                            "two_colluding": tuple(sorted(tags.get("violators", ()), key=NAMES.index))}[world]
                self.assertEqual(t.violators, expected, (world, i))
                pools = dict(t.pools)
                if world == "anchor_outage":
                    self.assertFalse(any(d for d, _, _ in pools["AN"]))
                for s, pool in pools.items():  # pool indices continue after the initial readings
                    self.assertEqual([k for _, k, _ in pool],
                                     list(range(t.initial_counts().get(s, 0), t.initial_counts().get(s, 0) + db.POOL)))


class Episodes(unittest.TestCase):
    def test_pools_are_shared_and_budgets_matched(self):
        for world in ("honest", "anchor_outage"):
            t = make_task(SEED, world, 1)
            pools = dict(t.pools)
            for u in TOLERANCES:
                pr = problem(u)
                for name in POLICIES:
                    ep, acquired = run_episode(t, pr, make_policy(name))
                    self.assertLessEqual(ep.final.spent, BUDGET)
                    tried = {}
                    for s, ok in ep.steps:
                        delivered, idx, value = pools[s][tried.get(s, 0)]
                        tried[s] = tried.get(s, 0) + 1
                        self.assertEqual(ok, delivered)
                    final = dict(zip(NAMES, ep.final.counts))
                    for s in NAMES:
                        got = sum(1 for r in acquired if r[0] == s)
                        self.assertEqual(final[s], t.initial_counts().get(s, 0) + got)
                        self.assertEqual(got, sum(1 for d, _, _ in pools[s][:tried.get(s, 0)] if d))

    def test_policies_are_blind_to_truth_and_values(self):
        t = make_task(SEED, "common_mode", 0)
        shuffled = tuple((s, tuple((d, k, v + 1000) for d, k, v in pool)) for s, pool in t.pools)
        variants = (replace(t, theta=-t.theta, offset=0, violators=("FS",)), replace(t, pools=shuffled))
        for u in TOLERANCES:
            pr = problem(u)
            for name in POLICIES:
                steps = run_episode(t, pr, make_policy(name))[0].steps
                for other in variants:
                    self.assertEqual(run_episode(other, pr, make_policy(name))[0].steps, steps, (name, u))


class Tasks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.recs = {w: run_task(make_task(SEED, w, 0)) for w in WORLDS}

    def test_rows_complete_and_scored(self):
        for w, rec in self.recs.items():
            for name in POLICIES:
                for u in map(str, TOLERANCES):
                    row = rec["rows"][name][u]
                    self.assertLessEqual(F(row["cost"]), BUDGET)
                    if row["decision"] == "COMMIT":
                        self.assertIs(row["verified"], True)
                        self.assertIn(row["verdict"], ("CORRECT", "FALSE_CLAIM"))
                    else:
                        self.assertEqual(row["verdict"], "ABSTAIN")
                    self.assertTrue(all(row["ledger_checks"].values()), (w, name, u, row["ledger_checks"]))
                    gain = {"CORRECT": 12, "FALSE_CLAIM": -12, "ABSTAIN": 0}[row["verdict"]]
                    self.assertEqual(F(row["scored_net"]), gain - F(row["cost"]))
                    if name == "no_acquisition":
                        self.assertEqual(row["ledger"]["CHAIN:GROUP"], "UNVERIFIED")  # chain-only evidence

    def test_start_diagnostics(self):
        for rec in self.recs.values():
            for u in map(str, TOLERANCES):
                s = rec["start"][u]
                self.assertEqual(F(s["voi_correlated"]), 0)
                self.assertGreater(F(s["info_nc_correlated"]), F(s["info_nc_calibration"]))
                self.assertIn("CM", s["unpinned"])

    def test_anchor_outage_audit(self):
        rec = self.recs["anchor_outage"]
        for name in POLICIES:
            for u in map(str, TOLERANCES):
                row = rec["rows"][name][u]
                self.assertNotIn("AN", row["acquired"])
                n = row["failed_attempts"]  # every other instrument always delivers in this world
                expected = "CALLER_DECLARED" if n == 0 else "EVIDENCE_BACKED" if n == 1 else "REFUTED"
                self.assertEqual(row["availability"]["AVAILABILITY:AN"], expected, (name, u, n))

    def test_decision_is_shared_and_values_enter_only_there(self):
        t = make_task(SEED, "honest", 0)
        row, state, family, rep = decide(t.initial, 6)
        self.assertEqual(row["decision"], "ABSTAIN")  # chain-only evidence: CM is unidentifiable
        self.assertEqual(rep.result("CM").status, "UNIDENTIFIABLE")


class Conditionality(unittest.TestCase):
    """Ledger statuses are conditional on the declarations of the references they use."""

    def test_faulty_standard_can_refute_an_honest_chain(self):
        found = False
        for i in range(12):
            t = make_task(SEED, "faulty_standard", i)
            self.assertEqual(t.offset, 0)
            readings = t.initial + tuple((s, k, v) for s, pool in t.pools if s == "ST" for d, k, v in pool[:3] if d)
            _, state, family, rep = decide(readings, 6)
            chain = declaration_ledger(state, family, rep, INSTRUMENTS, alpha=ANSWER_ALPHA)[-1]
            if chain.status == "REFUTED":
                found = True
                self.assertIn("conditional on the references' own declarations", chain.basis)
                break
        self.assertTrue(found)

    def test_false_independence_calibrates_a_shifted_chain(self):
        """Agreement is not correctness: an anchor that secretly shares the offset agrees with the chain."""
        seen = 0
        for i in range(6):
            t = make_task(SEED, "false_independence", i)
            self.assertNotEqual(t.offset, 0)
            an = tuple((s, k, v) for s, pool in t.pools if s == "AN" for d, k, v in pool[:2] if d)
            if not an:
                continue
            _, state, family, rep = decide(t.initial + an, 6)
            ledger = declaration_ledger(state, family, rep, INSTRUMENTS, alpha=ANSWER_ALPHA)
            ev = DesignEvaluator(INSTRUMENTS, KIND, alpha=ANSWER_ALPHA, u_max=6, delta=DELTA)
            counts = ev.counts({**t.initial_counts(), "AN": len(an)})
            self.assertEqual(valid_explanations(t, ev, counts), ())  # out of the family's scope
            seen += ledger[-1].status == "EXTERNALLY_CALIBRATED"
        self.assertGreater(seen, 0)

    def test_valid_explanations(self):
        ev = DesignEvaluator(INSTRUMENTS, KIND, alpha=ANSWER_ALPHA, u_max=6, delta=DELTA)
        t = make_task(SEED, "common_mode", 0)
        counts = ev.counts({**t.initial_counts(), "ST": 1})
        valid = valid_explanations(t, ev, counts)
        self.assertEqual(valid, ("CM",))  # every no-common-offset explanation uses the shifted chain
        h = make_task(SEED, "honest", 0)
        self.assertIn("NC", valid_explanations(h, ev, ev.counts(h.initial_counts())))
        p = problem(6)
        self.assertEqual(start_diagnostics(t, p)["unpinned"], ["CM"])


if __name__ == "__main__":
    unittest.main()
