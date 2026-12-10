"""Deterministic exact fixtures for the BunnyNet qualification suites (no randomness at import)."""
from __future__ import annotations

import random
from fractions import Fraction as F

from ralph.bunnynet.contracts import (BASE_ASSUMPTIONS, BOUNDED_SYSTEMATIC_PERTURBATION, INDEPENDENT_BLOCKS,
                                      NO_SYSTEMATIC_PERTURBATION)

STREAM_ASSUMPTIONS = BASE_ASSUMPTIONS | {INDEPENDENT_BLOCKS}
FULL_ASSUMPTIONS = STREAM_ASSUMPTIONS | {BOUNDED_SYSTEMATIC_PERTURBATION, NO_SYSTEMATIC_PERTURBATION}


def eye(n):
    return tuple(tuple(F(int(i == j)) for j in range(n)) for i in range(n))


def diag(*xs):
    n = len(xs)
    return tuple(tuple(F(xs[i]) if i == j else F(0) for j in range(n)) for i in range(n))


def rand_int_matrix(rng: random.Random, n: int, m: int, lo: int = -3, hi: int = 3):
    return tuple(tuple(F(rng.randint(lo, hi)) for _ in range(m)) for _ in range(n))


def rand_pd(rng: random.Random, n: int):
    """B^T B + I with small integer B: exactly symmetric positive definite."""
    B = rand_int_matrix(rng, n, n, -2, 2)
    return tuple(tuple(sum((B[k][i] * B[k][j] for k in range(n)), F(0)) + (1 if i == j else 0)
                       for j in range(n)) for i in range(n))


def rand_vec(rng: random.Random, n: int, lo: int = -5, hi: int = 5):
    return tuple(F(rng.randint(lo, hi), rng.randint(1, 3)) for _ in range(n))
