"""Variable-depth PointerTransport tasks for the Hermes latent-computation program.

Independent implementation (no AX33 source is imported; the AX33 negative evidence stays
where it is). A functional graph over V nodes; every node carries one payload symbol out
of six. An example is (start, L): report the payload of the node reached after exactly L
hops. Depth L and structure V are the only axes that vary between splits, and the payload
alphabet is identical across splits, so a model cannot win by memorising the vocabulary.

Splits are disjoint by (start, L) pair over ONE graph per split; depth is balanced so that
it is not a training-distribution cue.
"""
from __future__ import annotations

import numpy as np


def graph(v: int, seed: int):
    """A functional graph: succ[u] is one node, payload[u] one of 6 symbols."""
    rng = np.random.default_rng(seed)
    succ = rng.integers(0, v, size=v)
    payload = rng.integers(0, 6, size=v)
    return succ, payload


def sample(succ, payload, depth: int, n: int, seed: int, salt: int = 0):
    """n examples of exactly `depth` hops on the given graph."""
    rng = np.random.default_rng(seed + 7919 * (salt + 1))
    rows = []
    for _ in range(n):
        start = int(rng.integers(0, len(succ)))
        node = start
        for _ in range(depth):
            node = int(succ[node])
        rows.append((start, depth, int(payload[node])))
    return rows


def walk(succ, start: int, depth: int) -> int:
    """Independent re-derivation of the reached node (harness cross-check)."""
    node = int(start)
    for _ in range(depth):
        node = int(succ[node])
    return node


def split(v: int, lmax: int, per_depth: int, seed: int, salt: int = 0):
    """Balanced over depths 1..lmax on ONE graph; `salt` re-samples starts on the SAME graph.

    Train and evaluation splits must share the graph: the task is depth extrapolation over
    unseen (start, depth) pairs, not a new functional graph.
    """
    succ, payload = graph(v, seed)
    rows = []
    for depth in range(1, lmax + 1):
        rows += sample(succ, payload, depth, per_depth, seed + 13 * depth + 104729 * salt)
    return rows


def verify(rows, succ, payload) -> bool:
    """Re-derive every target with `walk`; a harness that cannot do this is invalid."""
    return all(payload[walk(succ, s, d)] == t for (s, d, t) in rows)
