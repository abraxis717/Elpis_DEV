"""BN-C17 (disabled-path parity) and BN-C19 (external clock invariance) on the real Tower (R9E).

Each mode of ``tower_parity_probe.py`` runs in its own process with an explicit PYTHONPATH
(research/ralph/src and research/pytorch/src; the Tower-only run names research/pytorch/src
alone). The probe digests everything the Tower owns; parity means equal digests. Two runs break
the observer contract on purpose and must be detected.
"""
import importlib.util
import json
import os
import pathlib
import subprocess
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parent
RALPH = HERE.parents[1]
PYTORCH = RALPH.parent / "pytorch"
PROBE = HERE / "tower_parity_probe.py"
SESSIONS = {"session_main", "session_typed_seed1", "session_typed_seed3", "session_reuse", "session_hops"}
RUNS = {"baseline": ("baseline", "none", False), "tower_only": ("baseline", "none", True),
        "disabled": ("disabled", "none", False), "shadow": ("shadow", "none", False),
        "shadow_sparse": ("shadow_sparse", "none", False), "violate_check": ("shadow", "check", False),
        "violate_state": ("shadow", "state", False)}


def run_probe(mode: str, violate: str, tower_only: bool) -> dict:
    path = [PYTORCH / "src"] if tower_only else [RALPH / "src", PYTORCH / "src"]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(str(p) for p in path), PYTHONDONTWRITEBYTECODE="1",
               CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    proc = subprocess.run([sys.executable, "-B", str(PROBE), "--mode", mode, "--violate", violate], cwd=RALPH,
                          env=env, capture_output=True, text=True, timeout=900)
    if proc.returncode:
        raise AssertionError(f"probe {mode}/{violate} failed:\n{proc.stderr[-4000:]}")
    return json.loads(proc.stdout)


@unittest.skipUnless(importlib.util.find_spec("torch") is not None, "torch is not installed: no Tower to probe")
class TowerParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.out = {name: run_probe(*spec) for name, spec in RUNS.items()}
        cls.base = cls.out["baseline"]["tower"]

    def diff(self, name):
        return {k for k, v in self.base.items() if self.out[name]["tower"].get(k) != v}

    def test_bn_c17_disabled_path_is_invariant(self):
        for name in ("tower_only", "disabled"):
            with self.subTest(run=name):
                self.assertEqual(self.diff(name), set())
        self.assertEqual(self.out["baseline"]["ralph_loaded"], [])
        self.assertEqual(self.out["tower_only"]["ralph_loaded"], [])
        loaded = set(self.out["disabled"]["ralph_loaded"])
        self.assertTrue({"ralph.bunnynet.numerical", "ralph.controller", "ralph.integration.tower_shadow"} <= loaded)
        # Parameters, names, state_dict keys and tensors, gradients, checkpoint: all inside the digest.
        for key in ("parameter_names", "parameters", "state_dict_keys", "state_dict", "training_grads",
                    "training_updated_parameters", "checkpoint_sha256", "revision_after_training", "clocks"):
            self.assertIn(key, self.base)
        self.assertGreater(self.base["training_grad_count"], 0)

    def test_shadow_observation_and_deliberation_do_not_interfere(self):
        for name in ("shadow", "shadow_sparse"):
            with self.subTest(run=name):
                self.assertEqual(self.diff(name), set())
                ralph = self.out[name]["ralph"]
                self.assertTrue(ralph["plain_records"])
                self.assertEqual(ralph["observer"]["score_status"], ["UNCERTIFIED_NEURAL_SCORE"])
                self.assertEqual(ralph["score_without_calibration"], "UNCERTIFIED_EVIDENCE")
                self.assertEqual(ralph["score_with_calibration"], "CALIBRATED_BY_DECLARATION")
                self.assertTrue(ralph["provenance_bounded"])
        self.assertEqual(self.out["shadow"]["ralph"]["observer"]["observed"], 25)
        self.assertEqual(self.out["shadow_sparse"]["ralph"]["observer"]["observed"], 14)
        # Every-cycle observation also tries the invalidated and the closed session, and is refused there.
        self.assertEqual(self.out["shadow"]["ralph"]["refusals"]["main"],
                         [["scrolled", "no trace: the last cycle was invalidated (for example by a scroll)"],
                          ["closed", "session is closed"]])
        self.assertEqual(self.out["shadow_sparse"]["ralph"]["refusals"]["main"], [])

    def test_bn_c19_internal_reasoning_does_not_advance_the_token_clock(self):
        # Tower-internal reasoning: 1, 3 or 8 APRA hops over the same inputs give the same clock.
        base = self.out["baseline"]
        self.assertTrue(base["hop_clock_invariant"])
        self.assertEqual(base["hop_path_lengths"], {"1": [1] * 4, "3": [3] * 4, "8": [8] * 4})
        # (raw position, recurrent position) per cycle: +1 decode, +32 tool, +9 user, whatever the hop count.
        self.assertEqual(base["hop_positions"], [[393, 41], [394, 42], [426, 74], [435, 83]])
        # RALPH-internal reasoning: observation, planning and admission between cycles never move the clock.
        for name in ("shadow", "shadow_sparse"):
            with self.subTest(run=name):
                d = self.out[name]["ralph"]["deliberation"]
                self.assertEqual(d["clock_moves"], 0)
                self.assertEqual(d["calls"], self.out[name]["ralph"]["observer"]["observed"])
                self.assertEqual(d["plans"], [["17/20", "ACQUIRE(dup)", 6, "NONIDENTIFIABLE_CERTIFIED"]])
        for name in RUNS:
            with self.subTest(run=name):
                self.assertEqual(self.out[name]["hop_clocks"], base["hop_clocks"])
                self.assertEqual(self.out[name]["tower"]["hop_clocks"], self.base["hop_clocks"])

    def test_commitment_paths_are_exercised_identically(self):
        cycles = self.out["baseline"]["cycles"]
        self.assertEqual(cycles["typed_seed1"][0], ["init", ["VERIFIED_COMMIT", "VERIFIED_EXPLICIT", "VERIFIED_EXPLICIT", [0, 32]]])
        self.assertEqual(cycles["typed_seed3"][0][1][:2], ["HOP_BUDGET", "UNVERIFIED"])
        self.assertIn("REUSED_LATENT", [c[1][0] for c in cycles["reuse"] if c[1]])
        self.assertIn("VERIFIED_COMMIT", self.out["shadow"]["ralph"]["observer"]["terminations"])
        for name in RUNS:
            with self.subTest(run=name):
                self.assertEqual(self.out[name]["cycles"], cycles)
                self.assertEqual(self.out[name]["main_clocks"], self.out["baseline"]["main_clocks"])

    def test_the_probe_detects_contract_violations(self):
        # Calling Session.check() (a counter) or nudging the ERSA state must change the session digests only.
        for name in ("violate_check", "violate_state"):
            with self.subTest(run=name):
                self.assertEqual(self.diff(name), SESSIONS | {"digest"})

    def test_parameter_delta_is_zero(self):
        counts = {self.out[name]["tower"]["parameter_count"] for name in RUNS}
        self.assertEqual(len(counts), 1)


if __name__ == "__main__":
    unittest.main()
