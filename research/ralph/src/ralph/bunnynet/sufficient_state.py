"""Exact recurrent sufficient statistics for declared Gaussian linear models.

For blocks z_t = D_t xi + eps_t (D_t in shared dictionary coordinates, eps_t with
known positive-definite covariance Sigma_t), the state keeps

    W = sum_t D_t^T Sigma_t^{-1} D_t,   c = sum_t D_t^T Sigma_t^{-1} z_t,   q = sum_t z_t^T Sigma_t^{-1} z_t.

For a model xi = L theta (X_t = D_t L): G = L^T W L, h = L^T c, and the quadratic
objective J(theta) = theta^T G theta - 2 theta^T h + q is reproduced exactly. With
L = I this is the fixed-model state (G, h, q).

Additive updates are valid only for mutually independent blocks. A block that
declares cross-covariance with earlier blocks is handled by exact joint
re-whitening of its correlation group, which needs the raw evidence of every block
in that group; otherwise the update is refused (UNSUPPORTED_CORRELATION). Nothing
here infers independence: correlation must be declared.

In exact arithmetic every identity in this module holds with equality.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from fractions import Fraction

from .contracts import validate_covariance
from .exact import (ZERO, Mat, SpecificationError, Vec, as_mat, as_vec, canonical, dot,
                    mat_add, mat_sub, matmul, matvec, quad, solve_pd, solve_pd_matrix,
                    transpose, vec_add, vec_sub, zero_vec, zeros)
from .resources import Meter, meter_or_default


class UnsupportedCorrelation(Exception):
    """A declared cross-block correlation cannot be represented by the retained state."""


@dataclass(frozen=True)
class EvidenceBlock:
    """One observation block in dictionary coordinates, with declared provenance."""

    block_id: str
    source_id: str
    design: Mat
    covariance: Mat
    observations: Vec
    cross_covariance: tuple = ()  # ((other_block_id, C), ...) with C = Cov(eps_this, eps_other)

    def __post_init__(self):
        if not isinstance(self.block_id, str) or not self.block_id:
            raise SpecificationError("block_id", "non-empty str")
        if not isinstance(self.source_id, str) or not self.source_id:
            raise SpecificationError("source_id", "non-empty str")
        X = as_mat(self.design, f"{self.block_id}.design")
        n = len(X)
        S = validate_covariance(as_mat(self.covariance, f"{self.block_id}.covariance", shape=(n, n)),
                                f"{self.block_id}.covariance")
        z = as_vec(self.observations, f"{self.block_id}.observations", length=n)
        cross = []
        for item in self.cross_covariance:
            other, C = item
            if not isinstance(other, str) or other == self.block_id:
                raise SpecificationError("cross_covariance", "invalid partner block id")
            cross.append((other, as_mat(C, f"{self.block_id}.cross_covariance", shape=(n, None))))
        object.__setattr__(self, "design", X)
        object.__setattr__(self, "covariance", S)
        object.__setattr__(self, "observations", z)
        object.__setattr__(self, "cross_covariance", tuple(cross))

    @property
    def n(self) -> int:
        return len(self.design)

    @property
    def d(self) -> int:
        return len(self.design[0])

    def canonical(self) -> str:
        return "Block" + canonical((self.block_id, self.source_id, self.design, self.covariance,
                                    self.observations, self.cross_covariance))


@dataclass(frozen=True)
class SufficientStats:
    W: Mat
    c: Vec
    q: Fraction
    n_obs: int = 0

    @property
    def d(self) -> int:
        return len(self.c)

    def canonical(self) -> str:
        return "Stats" + canonical((self.W, self.c, self.q, self.n_obs))

    def scalar_count(self) -> int:
        """Statistical core size: d(d+1)/2 unique W entries + d + 1."""
        d = self.d
        return d * (d + 1) // 2 + d + 1


def empty_stats(d: int) -> SufficientStats:
    if type(d) is not int or d < 1:
        raise SpecificationError("d", "positive int")
    return SufficientStats(zeros(d, d), zero_vec(d), ZERO, 0)


def stats_add(a: SufficientStats, b: SufficientStats) -> SufficientStats:
    return SufficientStats(mat_add(a.W, b.W), vec_add(a.c, b.c), a.q + b.q, a.n_obs + b.n_obs)


def stats_sub(a: SufficientStats, b: SufficientStats) -> SufficientStats:
    return SufficientStats(mat_sub(a.W, b.W), vec_sub(a.c, b.c), a.q - b.q, a.n_obs - b.n_obs)


def contribution(X: Mat, S: Mat, z: Vec, meter: Meter | None = None) -> SufficientStats:
    """(X^T S^{-1} X, X^T S^{-1} z, z^T S^{-1} z) for one jointly-distributed block."""
    meter = meter_or_default(meter)
    SX = solve_pd_matrix(S, X, meter)
    Sz = solve_pd(S, z, meter)
    W = matmul(transpose(X), SX, meter)
    c = matvec(transpose(X), Sz, meter)
    return SufficientStats(W, c, dot(z, Sz, meter), len(z))


def joint_system(blocks, meter: Meter | None = None):
    """Stack blocks and assemble their full joint covariance from declared cross-covariances.

    Undeclared pairs are independent (zero cross-covariance). Each pair may be declared
    from either side; declaring it from both sides with different values is refused.
    """
    blocks = tuple(blocks)
    ids = [b.block_id for b in blocks]
    if len(set(ids)) != len(ids):
        raise SpecificationError("blocks", "duplicate block ids")
    d = blocks[0].d
    if any(b.d != d for b in blocks):
        raise SpecificationError("blocks", "dictionary dimension mismatch")
    offsets, total = {}, 0
    for b in blocks:
        offsets[b.block_id] = total
        total += b.n
    S = [[ZERO] * total for _ in range(total)]
    declared = {}
    for b in blocks:
        o = offsets[b.block_id]
        for i in range(b.n):
            for j in range(b.n):
                S[o + i][o + j] = b.covariance[i][j]
    for b in blocks:
        for other, C in b.cross_covariance:
            if other not in offsets:
                continue
            ob = blocks[ids.index(other)]
            if len(C[0]) != ob.n:
                raise SpecificationError("cross_covariance", f"{b.block_id}->{other} shape")
            key = tuple(sorted((b.block_id, other)))
            oriented = C if key[0] == b.block_id else transpose(C)
            if key in declared and declared[key] != oriented:
                raise SpecificationError("cross_covariance", f"conflicting declarations for {key}")
            declared[key] = oriented
    for (x, y), C in declared.items():
        ox, oy = offsets[x], offsets[y]
        for i in range(len(C)):
            for j in range(len(C[0])):
                S[ox + i][oy + j] = C[i][j]
                S[oy + j][ox + i] = C[i][j]
    S = tuple(tuple(r) for r in S)
    validate_covariance(S, "joint covariance", meter)
    X = tuple(row for b in blocks for row in b.design)
    z = tuple(v for b in blocks for v in b.observations)
    return X, S, z


def batch_reference(blocks, meter: Meter | None = None) -> SufficientStats:
    """Full-history reference: one joint contribution of all blocks with the full covariance."""
    X, S, z = joint_system(blocks, meter)
    return contribution(X, S, z, meter)


@dataclass(frozen=True)
class StreamState:
    """Recurrent exact state with optional raw retention for correlated re-whitening.

    ``groups`` partition the block ids into correlation groups. The stats equal the sum of
    the joint contributions of the groups (independent across groups).
    """

    stats: SufficientStats
    groups: tuple = ()
    retained: tuple = ()  # EvidenceBlock objects whose raw evidence is kept
    retain_raw: bool = False

    def canonical(self) -> str:
        return "Stream" + canonical((self.stats, self.groups, self.retained, self.retain_raw))

    def retained_ids(self) -> frozenset:
        return frozenset(b.block_id for b in self.retained)

    def block_ids(self) -> frozenset:
        return frozenset(i for g in self.groups for i in g)


def new_stream(d: int, *, retain_raw: bool = False) -> StreamState:
    return StreamState(empty_stats(d), (), (), retain_raw)


def add_block(state: StreamState, block: EvidenceBlock, meter: Meter | None = None) -> StreamState:
    """Pure update. Independent blocks add their contribution; correlated blocks re-whiten their group."""
    meter = meter_or_default(meter)
    if not isinstance(block, EvidenceBlock):
        raise SpecificationError("block", "EvidenceBlock required")
    if block.d != state.stats.d:
        raise SpecificationError("block", f"dictionary dimension {block.d} != {state.stats.d}")
    if block.block_id in state.block_ids():
        raise SpecificationError("block", f"duplicate block id {block.block_id}")
    partners = {other for other, _ in block.cross_covariance}
    unknown = partners - state.block_ids()
    if unknown:
        raise SpecificationError("cross_covariance", f"unknown partner blocks {sorted(unknown)}")
    retained = state.retained + ((block,) if state.retain_raw or partners else ())
    if not partners:
        stats = stats_add(state.stats, contribution(block.design, block.covariance, block.observations, meter))
        return StreamState(stats, state.groups + ((block.block_id,),), retained if state.retain_raw else state.retained,
                           state.retain_raw)
    merged = [g for g in state.groups if partners & set(g)]
    members = [i for g in merged for i in g]
    have = {b.block_id: b for b in state.retained}
    missing = [i for i in members if i not in have]
    if missing:
        raise UnsupportedCorrelation(f"correlated partner evidence not retained: {sorted(missing)}")
    old = [have[i] for i in members]
    stats = state.stats
    for g in merged:
        stats = stats_sub(stats, batch_reference([have[i] for i in g], meter))
    stats = stats_add(stats, batch_reference(old + [block], meter))
    groups = tuple(g for g in state.groups if g not in merged) + (tuple(members) + (block.block_id,),)
    keep = state.retained + (block,)
    return StreamState(stats, groups, keep, state.retain_raw)


def innovation_block(prior_blocks, block: EvidenceBlock, block_id: str | None = None,
                     meter: Meter | None = None) -> EvidenceBlock:
    """Innovation transform of a correlated block against earlier evidence (exact).

    With C = Cov(eps_new, eps_prior) and K = C Sigma_prior^{-1}:
    z~ = z_new - K z_prior, X~ = X_new - K X_prior, Sigma~ = Sigma_new - K C^T.
    eps~ = eps_new - K eps_prior is uncorrelated with eps_prior, so the returned block is
    independent of the prior blocks and additive updating with it equals joint whitening.
    Computing it needs the prior raw evidence; a source may also supply it directly.
    """
    meter = meter_or_default(meter)
    prior_blocks = tuple(prior_blocks)
    Xp, Sp, zp = joint_system(prior_blocks, meter)
    offsets, total = {}, 0
    for b in prior_blocks:
        offsets[b.block_id] = total
        total += b.n
    C = [[ZERO] * total for _ in range(block.n)]
    for other, M in block.cross_covariance:
        if other not in offsets:
            raise SpecificationError("cross_covariance", f"partner {other} not among the prior blocks")
        o = offsets[other]
        for i in range(block.n):
            for j in range(len(M[0])):
                C[i][o + j] = M[i][j]
    C = tuple(tuple(r) for r in C)
    KT = solve_pd_matrix(Sp, transpose(C), meter)  # Sigma_prior^{-1} C^T  (n_prior x n_new)
    K = transpose(KT)
    z = vec_sub(block.observations, matvec(K, zp, meter))
    X = mat_sub(block.design, matmul(K, Xp, meter))
    S = mat_sub(block.covariance, matmul(K, transpose(C), meter))
    return EvidenceBlock(block_id or block.block_id + "~innovation", block.source_id, X, S, z)


def naive_additive(state: StreamState, block: EvidenceBlock, meter: Meter | None = None) -> SufficientStats:
    """The INVALID update for correlated blocks (ignores cross-covariance). For controls only."""
    return stats_add(state.stats, contribution(block.design, block.covariance, block.observations, meter))


def model_projection(stats: SufficientStats, L: Mat, meter: Meter | None = None):
    """(G, h, q) for the model xi = L theta: G = L^T W L, h = L^T c."""
    L = as_mat(L, "model map", shape=(stats.d, None))
    G = matmul(matmul(transpose(L), stats.W, meter), L, meter)
    h = matvec(transpose(L), stats.c, meter)
    return G, h, stats.q


def residual_objective(stats: SufficientStats, theta: Vec, L: Mat | None = None, meter: Meter | None = None) -> Fraction:
    """J(theta) = theta^T G theta - 2 theta^T h + q (equals the whitened residual sum of squares)."""
    if L is None:
        G, h, qq = stats.W, stats.c, stats.q
    else:
        G, h, qq = model_projection(stats, L, meter)
    theta = as_vec(theta, "theta", length=len(h))
    return quad(theta, G, meter) - 2 * dot(theta, h, meter) + qq


def direct_residual(blocks, theta: Vec, L: Mat | None = None, meter: Meter | None = None) -> Fraction:
    """Independent check of J(theta) from raw evidence: r^T Sigma^{-1} r with r = z - X theta."""
    X, S, z = joint_system(blocks, meter)
    xi = tuple(theta) if L is None else matvec(L, tuple(theta), meter)
    r = vec_sub(z, matvec(X, xi, meter))
    return dot(r, solve_pd(S, r, meter), meter)
