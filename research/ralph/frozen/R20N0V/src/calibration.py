"""Independent attribution summaries for predicted-versus-realized action value.

Importing this module has no filesystem side effects. Episode is the sampling unit;
multiple states/alternatives in an episode are NOT counted as independent trials.
"""
from __future__ import annotations
from dataclasses import dataclass
from collections import defaultdict
from math import sqrt, isfinite


@dataclass(frozen=True)
class CounterfactualRecord:
    arm: str
    family: str
    train_seed: int
    episode_id: int
    depth: int
    source_count: int
    cost: float
    feasible: bool
    predicted_read_value: float
    predicted_exit_value: float
    realized_forced_read_return: float
    realized_immediate_exit_return: float
    oracle_read_value: float | None = None
    oracle_exit_value: float | None = None

    def __post_init__(self):
        if not 0 <= self.depth <= 3 or not 1 <= self.source_count <= 16:
            raise ValueError("invalid decision-state dimensions")
        for x in (self.cost, self.predicted_read_value, self.predicted_exit_value,
                  self.realized_forced_read_return, self.realized_immediate_exit_return):
            if not isfinite(x):
                raise ValueError("nonfinite measurement")
        if self.cost < 0:
            raise ValueError("negative cost")
        if self.oracle_read_value is not None and not isfinite(self.oracle_read_value):
            raise ValueError("nonfinite oracle read value")
        if self.oracle_exit_value is not None and not isfinite(self.oracle_exit_value):
            raise ValueError("nonfinite oracle exit value")


def summarize(rows: list[CounterfactualRecord]):
    """Returns descriptive results and clustered 95% normal CIs for biases.

    The CI uses independent evaluation episodes as clusters, preserving within-
    episode correlation of states/alternatives. Training-seed uncertainty is NOT
    represented by this CI; keep per-train-seed results distinct.
    """
    if not rows:
        raise ValueError("empty audit")
    groups = defaultdict(list)
    for r in rows:
        groups[(r.arm, r.family, r.train_seed, r.depth)].append(r)
    results = []
    for key, group in sorted(groups.items()):
        clusters = defaultdict(list)
        for r in group:
            clusters[r.episode_id].append(r)
        diffs = []
        margins = []
        regrets = []
        false_reads = 0
        missed_reads = 0
        for _, chunk in sorted(clusters.items()):
            # one episode may contribute multiple candidates at the same depth
            diffs.append(sum(r.predicted_read_value - r.realized_forced_read_return for r in chunk) / len(chunk))
            margins.append(sum((r.predicted_read_value-r.predicted_exit_value) - (r.realized_forced_read_return-r.realized_immediate_exit_return) for r in chunk) / len(chunk))
            for r in chunk:
                if r.predicted_read_value > r.predicted_exit_value and r.realized_forced_read_return < r.realized_immediate_exit_return:
                    false_reads += 1
                if r.predicted_read_value <= r.predicted_exit_value and r.realized_forced_read_return > r.realized_immediate_exit_return:
                    missed_reads += 1
                if r.oracle_read_value is not None and r.oracle_exit_value is not None:
                    regrets.append(max(0.0, r.oracle_read_value - r.oracle_exit_value))
        def measure(xs):
            n = len(xs)
            mean = sum(xs) / n
            if n < 2:
                return {"mean":mean, "ci95":None, "n_episodes":n}
            variance = sum((x - mean)**2 for x in xs) / (n-1)
            half = 1.96 * sqrt(variance / n)
            return {"mean": mean, "ci95": [mean-half, mean+half], "n_episodes":n}
        results.append({"arm":key[0],"family":key[1],"train_seed":key[2],
                        "depth":key[3],"n_rows":len(group),
                        "q_read_bias":measure(diffs),
                        "q_action_margin_bias":measure(margins),
                        "wrong_read_realizations":false_reads,
                        "missed_read_realizations":missed_reads,
                        "note":"Realized classifications are noisy; compare conditional averages for decision quality"})
    return results
