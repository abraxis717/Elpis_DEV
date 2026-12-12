"""R11D bench: the evaluation generator, the worlds, the host boundary and the exact policy values
(``ralph.integration.deliberation_bench``).

Controls exercised here: R11-C15 (the declared model's exact values agree with the separate generator's
Monte Carlo in the well-specified world), R11-C16 (each misspecified world changes the element it names),
R11-C18 (the host hands out observations only) and R11-C23 (deterministic replay of a task run).
"""
import ast
import math
import unittest
from fractions import Fraction as F
from pathlib import Path

from ralph.deliberation import NONE, Action, Context, make_policy, run_episode
from ralph.integration.deliberation_bench import (FAMILIES, WIDE, WORLDS, Episode, Host, applicable, make_task,
                                                  model_value, net, run_task, score, world_prior)

BENCH = Path(__file__).resolve().parents[2] / "src" / "ralph" / "integration" / "deliberation_bench.py"


class Generators(unittest.TestCase):
    def test_families_are_deterministic_and_valid(self):
        for fam in FAMILIES:
            for seed in (1000, 1001):
                with self.subTest(family=fam, seed=seed):
                    t = make_task(fam, seed)
                    self.assertEqual(t.digest(), make_task(fam, seed).digest())
                    self.assertEqual(t.family, fam)
                    self.assertTrue(all(s.cost > 0 for s in t.sources))

    def test_episodes_are_deterministic_and_paired(self):
        t = make_task("C_competing", 1000)
        a, b = Episode(t, "well_specified", "k|1"), Episode(t, "well_specified", "k|1")
        self.assertEqual((a.theta, a.scenario), (b.theta, b.scenario))
        src = t.source("RF")
        self.assertEqual([a.reading(src, k) for k in range(5)], [b.reading(src, k) for k in range(5)])
        c = Episode(t, "costlier_actions", "k|1")  # common random numbers across worlds
        self.assertEqual((c.theta, c.scenario, c.reading(src, 3)), (a.theta, a.scenario, a.reading(src, 3)))

    def test_host_hands_out_observations_only(self):
        t = make_task("C_competing", 1000)
        host = Host(Episode(t, "well_specified", "k|2"))
        public = {n for n in vars(host) if not n.startswith("_")}
        self.assertEqual(public, {"actual_cost", "actions"})
        init = host.initial_values()
        self.assertEqual(len(init), 2)
        obs = host.execute(Action("ACQUIRE", "RF"))
        self.assertEqual(obs.kind, "DELIVERED")
        self.assertEqual(host.actual_cost, t.source("RF").cost)

    def test_policies_module_never_imports_the_bench(self):
        tree = ast.parse(BENCH.read_text())
        mods = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
        self.assertIn("deliberation", {m.split(".")[-1] for m in mods if m})
        for name in ("torch", "numpy"):
            self.assertFalse(any(name in (m or "") for m in mods))


class Worlds(unittest.TestCase):
    def test_each_world_changes_what_it_names(self):
        t = make_task("C_competing", 1001)
        base = Episode(t, "well_specified", "w|0")
        self.assertTrue(base.scope_valid())
        noisy = Episode(t, "wrong_noise", "w|0")
        self.assertGreater(WIDE[t.source("PA").noise].variance, t.source("PA").variance)
        self.assertFalse(noisy.scope_valid())
        self.assertEqual(Episode(t, "costlier_actions", "w|0").cost_factor, F(3, 2))
        self.assertEqual(Episode(t, "different_consequences", "w|0").loss, 3 * t.loss)
        omit = Episode(t, "family_omits_truth", "w|0")
        self.assertEqual(omit.omitted[0][0], "RF")  # the trusted reference violates
        self.assertFalse(omit.scope_valid())
        shared = [Episode(t, "unmodeled_dependence", f"w|{i}").shared for i in range(200)]
        self.assertEqual(set(shared), {-2, 0, 2})
        self.assertNotEqual(world_prior(t, "prior_shift"), world_prior(t, "well_specified"))
        self.assertEqual(sum(world_prior(t, "prior_shift").values()), 1)
        avail = Episode(make_task("D_failure_aware", 1000), "wrong_availability", "w|0")
        xp = avail.task.source("XP")
        self.assertEqual(avail.success(xp), xp.success / 2)
        self.assertEqual(avail.success(avail.task.source("YR")), F(3, 4))

    def test_prior_shift_needs_scenario_uncertainty(self):
        self.assertFalse(applicable("prior_shift", make_task("B_complementary", 1000)))
        self.assertTrue(applicable("prior_shift", make_task("A_diagnostic", 1000)))
        a = make_task("A_diagnostic", 1000)
        shifted = world_prior(a, "prior_shift")
        self.assertEqual(sum(p for z, p in shifted.items() if z.violator == "E2"), F(3, 4))

    def test_declarations_accepted_scope_is_invalid_when_stale(self):
        t = make_task("E_irreversible", 1000)
        eps = [Episode(t, "well_specified", f"s|{i}") for i in range(100)]
        for ep in eps:
            self.assertEqual(ep.scope_valid(), ep.scenario.violator is None)
        self.assertTrue(any(ep.scenario.violator == "ST" for ep in eps))


class Values(unittest.TestCase):
    def test_model_value_matches_the_generator(self):
        """R11-C15: the exact expected utility under the declared model agrees with the separate generator's
        Monte Carlo mean (well-specified world) within four standard errors."""
        for fam, seed, names in (("E_irreversible", 1001, ("no_acquisition", "oc_exact")),
                                 ("D_failure_aware", 1000, ("direct_threshold", "design_exact"))):
            t = make_task(fam, seed)
            for name in names:
                pol = make_policy(name, Context(t))
                vals = []
                for i in range(400):
                    ep = Episode(t, "well_specified", f"mc|{fam}|{i}")
                    host = Host(ep)
                    res = run_episode(t, pol, host)
                    row = score(ep, host, res)
                    vals.append(float(row["utility"] - row["cost"]))
                exact = float(model_value(t, pol))
                mean = sum(vals) / len(vals)
                sd = math.sqrt(sum((v - mean) ** 2 for v in vals) / (len(vals) - 1))
                with self.subTest(family=fam, policy=name):
                    self.assertLessEqual(abs(mean - exact), 4 * sd / math.sqrt(len(vals)) + 1e-9, (mean, exact))

    def test_scoring(self):
        t = make_task("C_competing", 1000)
        pol = make_policy("design_exact", Context(t))
        ep = Episode(t, "well_specified", "sc|0")
        host = Host(ep)
        row = score(ep, host, run_episode(t, pol, host))
        self.assertEqual(row["decision"], "COMMIT")
        self.assertTrue(row["correct"])
        self.assertEqual(row["utility"], t.reward)
        self.assertEqual(net(row, F(0)), t.reward - row["cost"])
        self.assertEqual(net(row, F(1, 10 ** 6)), t.reward - row["cost"] - F(row["units"], 10 ** 6))
        self.assertLessEqual(row["point_error"], (t.u_max))
        self.assertGreater(row["plan_units"], 0)


class Replay(unittest.TestCase):
    def test_run_task_replays(self):
        """R11-C23: two runs of the same task give identical rows (latency excluded)."""
        def strip(run):
            return {k: [{f: v for f, v in r.items() if f not in ("seconds", "plan_seconds")} for r in rows]
                    for k, rows in run.rows.items()}

        a = run_task("E_irreversible", 1000, episodes=6, worlds=("well_specified", "wrong_noise"))
        b = run_task("E_irreversible", 1000, episodes=6, worlds=("well_specified", "wrong_noise"))
        self.assertEqual(strip(a), strip(b))
        self.assertEqual(a.values, b.values)
        self.assertEqual(set(a.rows), {(w, p) for w in ("well_specified", "wrong_noise") for p in a.values})


if __name__ == "__main__":
    unittest.main()
