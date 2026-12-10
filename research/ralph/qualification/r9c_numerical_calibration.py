"""R9C calibration: float64 square-root backend versus the exact reference and a normal-equations control.

Run from research/ralph with PYTHONPATH=src. Prints one JSON document. Every number is
measured on this machine; wall-clock times are machine-dependent and reported as such.

Family A (conditioning): six unit-variance rows (1, 1 + i*eps), z_i = 2 + i*eps, target (0, 1).
The exact BLUE (Fraction) is the reference. Errors are absolute for the estimate and
relative for the variance.

Family B (memory): 300 random independent scalar blocks in d = 2. The square-root state
stays (d+1)^2 float64 values; the exact statistics' largest numerator/denominator grows.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from fractions import Fraction as F

from ralph.bunnynet.contracts import LinearModel
from ralph.bunnynet.estimators import blue
from ralph.bunnynet.exact import dot
from ralph.bunnynet.numerical import CLAIM, SquareRootState, normal_equations_estimate
from ralph.bunnynet.sufficient_state import EvidenceBlock, add_block, new_stream


def conditioning(levels):
    rows = []
    for k in levels:
        eps = F(1, 10**k)
        blocks = [EvidenceBlock(f"b{i}", "s", ((1, 1 + i * eps),), ((1,),), (F(2) + i * eps,)) for i in range(6)]
        X = tuple(b.design[0] for b in blocks)
        z = tuple(b.observations[0] for b in blocks)
        ex = blue(LinearModel(X, tuple(tuple(int(i == j) for j in range(6)) for i in range(6))), (0, 1))
        tau, V = float(dot(ex.weights, z)), float(ex.variance)
        st = SquareRootState(2)
        for b in blocks:
            st.add_block(b)
        num = st.estimate((0, 1))
        row = {"eps": f"1e-{k}", "exact_estimate": tau, "exact_variance": V, "numerical_status": num.status.value,
               "numerical_rank": num.numerical_rank, "condition_of_sqrt_factor": num.condition}
        if num.estimate is not None:
            row["sqrt_abs_err"] = abs(num.estimate - tau)
            row["sqrt_rel_var_err"] = abs(num.variance - V) / V
        try:
            ne_tau, ne_V = normal_equations_estimate(blocks, (0, 1))
            row["normal_abs_err"] = abs(ne_tau - tau)
            row["normal_rel_var_err"] = abs(ne_V - V) / V
        except Exception as e:  # singular normal matrix in float64 is itself a finding
            row["normal_failure"] = type(e).__name__
        rows.append(row)
    return rows


def memory(n_blocks=300, seed=31):
    rng = random.Random(seed)
    st, exact = SquareRootState(2), new_stream(2)
    samples, t_sqrt, t_exact = [], 0.0, 0.0
    for i in range(n_blocks):
        b = EvidenceBlock(f"b{i}", "s", ((F(rng.randint(1, 9), rng.randint(1, 9)), F(rng.randint(-9, 9), 7)),),
                          ((F(rng.randint(1, 5), rng.randint(1, 5)),),), (F(rng.randint(-50, 50), 11),))
        t0 = time.perf_counter()
        st.add_block(b)
        t1 = time.perf_counter()
        exact = add_block(exact, b)
        t2 = time.perf_counter()
        t_sqrt += t1 - t0
        t_exact += t2 - t1
        if i + 1 in (10, 100, 300):
            bits = max(max(x.numerator.bit_length(), x.denominator.bit_length()) for r in exact.stats.W for x in r)
            samples.append({"blocks": i + 1, "sqrt_state_bytes": st.nbytes(), "exact_max_rational_bits": bits})
    return {"samples": samples, "wall_seconds_sqrt_updates": t_sqrt, "wall_seconds_exact_updates": t_exact,
            "note": "wall-clock, single run, machine-dependent"}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    args = ap.parse_args(argv)
    doc = {"claim": CLAIM, "conditioning": conditioning((4, 5, 6, 7, 8, 9)), "memory": memory()}
    text = json.dumps(doc, indent=2, sort_keys=True)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
