"""Exact rational linear algebra for the BunnyNet reference.

Values are ``fractions.Fraction``; vectors are tuples, matrices are tuples of row
tuples. Floats are refused: a float such as 0.1 is not the rational 1/10, and the
reference must not silently change the declared model. Every routine that does
arithmetic charges a ``Meter`` (see resources.py).

Nothing here regularizes, pivots away singularities or rounds. A singular or
indefinite matrix is reported as such; it is never replaced by a nearby matrix.
"""
from __future__ import annotations

from fractions import Fraction
import hashlib
from typing import Iterable, Sequence

from .resources import Meter, meter_or_default

Vec = tuple  # tuple[Fraction, ...]
Mat = tuple  # tuple[tuple[Fraction, ...], ...]

ZERO = Fraction(0)
ONE = Fraction(1)


class SpecificationError(ValueError):
    """An invalid model, scalar domain or dimension. Maps to INVALID_SPECIFICATION."""

    def __init__(self, field: str, reason: str):
        super().__init__(f"{field}: {reason}")
        self.field = field
        self.reason = reason


def q(x, field: str = "value") -> Fraction:
    """Exact rational from int, Fraction or a decimal/ratio string. Floats are refused."""
    if isinstance(x, bool):
        raise SpecificationError(field, "bool is not a rational value")
    if isinstance(x, Fraction):
        return x
    if isinstance(x, int):
        return Fraction(x)
    if isinstance(x, str):
        try:
            return Fraction(x.strip())
        except (ValueError, ZeroDivisionError) as e:
            raise SpecificationError(field, f"unparseable rational {x!r}") from e
    raise SpecificationError(field, f"{type(x).__name__} refused in the exact reference (use int, Fraction or str)")


def as_vec(xs, field: str = "vector", *, length: int | None = None) -> Vec:
    if isinstance(xs, (str, bytes)) or not isinstance(xs, Iterable):
        raise SpecificationError(field, "vector must be a sequence")
    v = tuple(q(x, field) for x in xs)
    if not v:
        raise SpecificationError(field, "empty vector")
    if length is not None and len(v) != length:
        raise SpecificationError(field, f"length {len(v)} != {length}")
    return v


def as_mat(rows, field: str = "matrix", *, shape: tuple[int | None, int | None] = (None, None)) -> Mat:
    if isinstance(rows, (str, bytes)) or not isinstance(rows, Iterable):
        raise SpecificationError(field, "matrix must be a sequence of rows")
    m = tuple(tuple(q(x, field) for x in row) for row in rows)
    if not m or not m[0]:
        raise SpecificationError(field, "empty matrix")
    width = len(m[0])
    if any(len(r) != width for r in m):
        raise SpecificationError(field, "ragged matrix")
    r, c = shape
    if r is not None and len(m) != r:
        raise SpecificationError(field, f"{len(m)} rows, expected {r}")
    if c is not None and width != c:
        raise SpecificationError(field, f"{width} columns, expected {c}")
    return m


def shape(A: Mat) -> tuple[int, int]:
    return len(A), len(A[0])


def zeros(n: int, m: int) -> Mat:
    return tuple(tuple(ZERO for _ in range(m)) for _ in range(n))


def zero_vec(n: int) -> Vec:
    return tuple(ZERO for _ in range(n))


def identity(n: int) -> Mat:
    return tuple(tuple(ONE if i == j else ZERO for j in range(n)) for i in range(n))


def unit(n: int, i: int) -> Vec:
    return tuple(ONE if j == i else ZERO for j in range(n))


def transpose(A: Mat) -> Mat:
    return tuple(zip(*A))


def column(A: Mat, j: int) -> Vec:
    return tuple(row[j] for row in A)


def from_columns(cols: Sequence[Vec]) -> Mat:
    if not cols:
        raise SpecificationError("columns", "no columns")
    return tuple(zip(*cols))


def hstack(*blocks: Mat) -> Mat:
    n = len(blocks[0])
    if any(len(b) != n for b in blocks):
        raise SpecificationError("hstack", "row count mismatch")
    return tuple(tuple(x for b in blocks for x in b[i]) for i in range(n))


def vstack(*blocks: Mat) -> Mat:
    m = len(blocks[0][0])
    if any(len(b[0]) != m for b in blocks):
        raise SpecificationError("vstack", "column count mismatch")
    return tuple(row for b in blocks for row in b)


def block_diag(*blocks: Mat) -> Mat:
    total = sum(len(b) for b in blocks)
    rows = []
    offset = 0
    for b in blocks:
        n = len(b)
        for row in b:
            rows.append(tuple([ZERO] * offset + list(row) + [ZERO] * (total - offset - n)))
        offset += n
    return tuple(rows)


def dot(x: Vec, y: Vec, meter: Meter | None = None) -> Fraction:
    if len(x) != len(y):
        raise SpecificationError("dot", "length mismatch")
    meter = meter_or_default(meter)
    meter.charge(2 * len(x))
    return meter.scalar(sum((a * b for a, b in zip(x, y)), ZERO))


def matvec(A: Mat, x: Vec, meter: Meter | None = None) -> Vec:
    if len(A[0]) != len(x):
        raise SpecificationError("matvec", f"shape {shape(A)} vs {len(x)}")
    meter = meter_or_default(meter)
    out = tuple(dot(row, x, meter) for row in A)
    return out


def vecmat(x: Vec, A: Mat, meter: Meter | None = None) -> Vec:
    """x^T A as a vector."""
    return matvec(transpose(A), x, meter)


def matmul(A: Mat, B: Mat, meter: Meter | None = None) -> Mat:
    if len(A[0]) != len(B):
        raise SpecificationError("matmul", f"shape {shape(A)} @ {shape(B)}")
    meter = meter_or_default(meter)
    Bt = transpose(B)
    out = tuple(tuple(dot(r, c, meter) for c in Bt) for r in A)
    meter.matrix(out)
    return out


def mat_add(A: Mat, B: Mat) -> Mat:
    if shape(A) != shape(B):
        raise SpecificationError("mat_add", "shape mismatch")
    return tuple(tuple(a + b for a, b in zip(r, s)) for r, s in zip(A, B))


def mat_sub(A: Mat, B: Mat) -> Mat:
    if shape(A) != shape(B):
        raise SpecificationError("mat_sub", "shape mismatch")
    return tuple(tuple(a - b for a, b in zip(r, s)) for r, s in zip(A, B))


def mat_scale(A: Mat, c: Fraction) -> Mat:
    return tuple(tuple(c * a for a in r) for r in A)


def vec_add(x: Vec, y: Vec) -> Vec:
    if len(x) != len(y):
        raise SpecificationError("vec_add", "length mismatch")
    return tuple(a + b for a, b in zip(x, y))


def vec_sub(x: Vec, y: Vec) -> Vec:
    if len(x) != len(y):
        raise SpecificationError("vec_sub", "length mismatch")
    return tuple(a - b for a, b in zip(x, y))


def vec_scale(x: Vec, c: Fraction) -> Vec:
    return tuple(c * a for a in x)


def l1(x: Vec) -> Fraction:
    return sum((abs(a) for a in x), ZERO)


def is_zero_vec(x: Vec) -> bool:
    return all(a == 0 for a in x)


def is_symmetric(A: Mat) -> bool:
    n, m = shape(A)
    return n == m and all(A[i][j] == A[j][i] for i in range(n) for j in range(i + 1, n))


def quad(x: Vec, A: Mat, meter: Meter | None = None) -> Fraction:
    """x^T A x."""
    return dot(x, matvec(A, x, meter), meter)


def ldl(S: Mat, meter: Meter | None = None):
    """Exact LDL^T of a symmetric matrix without pivoting.

    Returns (L, d) with unit lower-triangular L and pivots d, or None when some
    pivot is <= 0. For a symmetric matrix, elimination without pivoting has all
    pivots positive if and only if the matrix is positive definite.
    """
    if not is_symmetric(S):
        return None
    meter = meter_or_default(meter)
    n = len(S)
    meter.dimension(n)
    A = [list(r) for r in S]
    L = [[ONE if i == j else ZERO for j in range(n)] for i in range(n)]
    d = []
    for k in range(n):
        pivot = A[k][k]
        if pivot <= 0:
            return None
        d.append(pivot)
        for i in range(k + 1, n):
            if A[i][k] == 0:
                continue
            f = meter.scalar(A[i][k] / pivot)
            L[i][k] = f
            meter.charge(2 * (n - k))
            row_k = A[k]
            row_i = A[i]
            for j in range(k, n):
                row_i[j] = meter.scalar(row_i[j] - f * row_k[j])
    return tuple(tuple(r) for r in L), tuple(d)


def is_positive_definite(S: Mat, meter: Meter | None = None) -> bool:
    return ldl(S, meter) is not None


def solve_pd(S: Mat, b: Vec, meter: Meter | None = None) -> Vec:
    """Exact solution of S x = b for symmetric positive-definite S."""
    meter = meter_or_default(meter)
    f = ldl(S, meter)
    if f is None:
        raise SpecificationError("covariance", "not symmetric positive definite")
    L, d = f
    n = len(S)
    if len(b) != n:
        raise SpecificationError("solve_pd", "length mismatch")
    y = list(b)
    for i in range(n):  # forward: L y = b
        meter.charge(2 * i)
        y[i] = meter.scalar(y[i] - sum((L[i][k] * y[k] for k in range(i)), ZERO))
    for i in range(n):
        y[i] = y[i] / d[i]
    x = [ZERO] * n
    for i in reversed(range(n)):  # backward: L^T x = y
        meter.charge(2 * (n - i))
        x[i] = meter.scalar(y[i] - sum((L[k][i] * x[k] for k in range(i + 1, n)), ZERO))
    return tuple(x)


def solve_pd_matrix(S: Mat, B: Mat, meter: Meter | None = None) -> Mat:
    """S^{-1} B column by column for symmetric positive-definite S."""
    cols = [solve_pd(S, column(B, j), meter) for j in range(len(B[0]))]
    return from_columns(cols)


def rref(A: Mat, meter: Meter | None = None):
    """Reduced row-echelon form over Q. Returns (R, pivot_columns)."""
    meter = meter_or_default(meter)
    M = [list(r) for r in A]
    n, m = len(M), len(M[0])
    pivots = []
    r = 0
    for c in range(m):
        if r == n:
            break
        p = next((i for i in range(r, n) if M[i][c] != 0), None)
        if p is None:
            continue
        M[r], M[p] = M[p], M[r]
        inv = ONE / M[r][c]
        M[r] = [meter.scalar(x * inv) for x in M[r]]
        meter.charge(m)
        for i in range(n):
            if i != r and M[i][c] != 0:
                f = M[i][c]
                meter.charge(2 * m)
                M[i] = [meter.scalar(a - f * b) for a, b in zip(M[i], M[r])]
        pivots.append(c)
        r += 1
    out = tuple(tuple(row) for row in M)
    meter.matrix(out)
    return out, tuple(pivots)


def rank(A: Mat, meter: Meter | None = None) -> int:
    return len(rref(A, meter)[1])


def nullspace(A: Mat, meter: Meter | None = None) -> tuple:
    """A basis of {x : A x = 0}, one vector per free column (exact)."""
    R, pivots = rref(A, meter)
    m = len(A[0])
    free = [c for c in range(m) if c not in pivots]
    basis = []
    for f in free:
        v = [ZERO] * m
        v[f] = ONE
        for row, pc in enumerate(pivots):
            v[pc] = -R[row][f]
        basis.append(tuple(v))
    return tuple(basis)


def solve(A: Mat, b: Vec, meter: Meter | None = None):
    """A particular exact solution of A x = b, or None if the system is inconsistent."""
    if len(A) != len(b):
        raise SpecificationError("solve", "length mismatch")
    aug = tuple(tuple(row) + (bi,) for row, bi in zip(A, b))
    R, pivots = rref(aug, meter)
    m = len(A[0])
    if m in pivots:
        return None
    x = [ZERO] * m
    for row, pc in enumerate(pivots):
        x[pc] = R[row][m]
    return tuple(x)


def det(A: Mat, meter: Meter | None = None) -> Fraction:
    meter = meter_or_default(meter)
    n, m = shape(A)
    if n != m:
        raise SpecificationError("det", "square matrix required")
    M = [list(r) for r in A]
    sign = ONE
    out = ONE
    for c in range(n):
        p = next((i for i in range(c, n) if M[i][c] != 0), None)
        if p is None:
            return ZERO
        if p != c:
            M[c], M[p] = M[p], M[c]
            sign = -sign
        out = meter.scalar(out * M[c][c])
        for i in range(c + 1, n):
            if M[i][c] != 0:
                f = M[i][c] / M[c][c]
                meter.charge(2 * n)
                M[i] = [meter.scalar(a - f * b) for a, b in zip(M[i], M[c])]
    return sign * out


def column_basis(A: Mat, meter: Meter | None = None) -> Mat:
    """Linearly independent columns of A spanning its column space, as a matrix."""
    _, pivots = rref(A, meter)
    if not pivots:
        return ()
    return from_columns([column(A, j) for j in pivots])


def orthogonal_projector(B: Mat, meter: Meter | None = None) -> Mat:
    """Euclidean orthogonal projector onto span(columns of B). Rational for rational B."""
    meter = meter_or_default(meter)
    n = len(B)
    basis = column_basis(B, meter)
    if not basis:
        return zeros(n, n)
    gram = matmul(transpose(basis), basis, meter)
    X = solve_pd_matrix(gram, transpose(basis), meter)  # (B^T B)^{-1} B^T
    return matmul(basis, X, meter)


def canonical(obj) -> str:
    """Deterministic text encoding of nested tuples/lists/dicts of Fractions, ints, strs."""
    if isinstance(obj, Fraction):
        return f"{obj.numerator}/{obj.denominator}"
    if isinstance(obj, bool):
        return "T" if obj else "F"
    if isinstance(obj, int):
        return f"{obj}/1"
    if isinstance(obj, str):
        return "s" + repr(obj)
    if obj is None:
        return "None"
    if isinstance(obj, (tuple, list)):
        return "(" + ",".join(canonical(x) for x in obj) + ")"
    if isinstance(obj, (frozenset, set)):
        return "{" + ",".join(sorted(canonical(x) for x in obj)) + "}"
    if isinstance(obj, dict):
        return "{" + ",".join(f"{canonical(k)}:{canonical(v)}" for k, v in sorted(obj.items(), key=lambda kv: canonical(kv[0]))) + "}"
    if hasattr(obj, "canonical"):
        return obj.canonical()
    raise TypeError(f"no canonical encoding for {type(obj).__name__}")


def digest(obj) -> str:
    return hashlib.sha256(canonical(obj).encode()).hexdigest()
