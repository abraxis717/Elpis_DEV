"""Faithful re-expression of the qualified Sophontic geometric operators (R1/P1.8).

Recovered verbatim-in-semantics from SOPHONTIC_P2C3E/semantic_train.py (canonical
authority, Sophontic commit df9caf53...). These are exactly the operators the
recovered authority permits for faithful, independently-qualified re-expression:

  - RMS-normalized direction  N(x) = sqrt(768) * x / max(||x||_2, 1e-12)
  - address construction      hash('ELPIS-ERSA-QUERY-KEY-v1\\0' + query) -> seeded
                              normalized Gaussian [4,32]
  - deterministic two-key Gram-Schmidt orthogonalization
  - rank-one orthogonal projection  P_k(S)_h = (S_h k_h) k_h^T   (P_k^2 = P_k)
  - derived orthogonal typed-carrier address
  - exact typed possible-world masks (1=False, 2=True, 3=Unknown; 0 absent)
  - protected replacement  S' = S + P_k(S_hat - S)

Explicitly NOT re-expressed (authority does not permit / upstream-private):
  - the G4 mixer forward (advance / addressed_advance / infer_key_axis depend on
    the upstream model; its training entry point is UNKNOWN)
  - wholesale shared cognitive geometry (unqualified hypothesis -> HOLD)
  - any geodesic, metric tensor, connection, curvature or invented geometric
    equation. The directive prohibits these; the real authority is Euclidean +
    orthogonal-projection + typed-carrier.
"""
import math
import hashlib
import torch
import torch.nn.functional as F

LATENT = 768
N_KEYS = 4
KEY_DIM = 32

# Truth-functional tree syntax (source-defined). op 0=AND 1=OR 2=XOR 3=IMPLIES.
TREES = {
    'A': 0, 'B': 1, 'AND': (0, 0, 1), 'OR': (1, 0, 1), 'XOR': (2, 0, 1),
    'IMPLIES': (3, 0, 1),
    'NAND = XOR(IMPLIES(A,B),A)': (2, (3, 0, 1), 0),
    'NOR = XOR(IMPLIES(A,B),B)': (2, (3, 0, 1), 1),
    'XNOR = IMPLIES(XOR(A,B),AND(A,B))': (3, (2, 0, 1), (0, 0, 1)),
}


def normalize_direction(x: torch.Tensor) -> torch.Tensor:
    """RMS-normalized direction N(x). The geometric primitive of every advance."""
    return F.normalize(x, dim=-1, eps=1e-12) * math.sqrt(LATENT)


def address_key(query: str, device) -> torch.Tensor:
    """Stable random code derived ONLY from the exact query bytes (no label/slot/world)."""
    raw = hashlib.sha256(b'ELPIS-ERSA-QUERY-KEY-v1\0' + query.encode('utf-8')).digest()
    generator = torch.Generator(device='cpu').manual_seed(int.from_bytes(raw[:8], 'little') & ((1 << 63) - 1))
    return F.normalize(torch.randn(N_KEYS, KEY_DIM, generator=generator, dtype=torch.float32), dim=-1).to(device)


def orthogonal_keys(keys, queries):
    """Deterministic two-key Gram-Schmidt. No truth, world, or gold input."""
    i, j = sorted(range(2), key=lambda i: queries[i].encode('utf-8'))
    a = keys[i]
    b = keys[j] - (keys[j] * a).sum(-1, keepdim=True) * a
    if not bool((b.norm(dim=-1) > 0.1).all()):
        raise ValueError('degenerate key pair')
    b = F.normalize(b, dim=-1)
    out = [None, None]
    out[i] = a
    out[j] = b
    if float((a * b).sum(-1).abs().max()) >= 2e-6:
        raise ValueError('orthogonality')
    return tuple(out)


def project(c: torch.Tensor, key: torch.Tensor, axis: int) -> torch.Tensor:
    """Rank-one orthogonal projection P_k of cell c along unit key, on tensor dim axis."""
    if c.ndim != 4 or c.shape[1:] != (N_KEYS, KEY_DIM, KEY_DIM) or key.shape != (N_KEYS, KEY_DIM):
        raise ValueError('project geometry')
    k = key.to(c)
    if axis == 2:
        return k[None, :, :, None] * (c * k[None, :, :, None]).sum(2, keepdim=True)
    if axis == 3:
        return k[None, :, None, :] * (c * k[None, :, None, :]).sum(3, keepdim=True)
    raise RuntimeError('invalid axis')


def derived_address(keys, queries, device) -> torch.Tensor:
    """Typed-carrier address: a unit key orthogonal to every existing key."""
    key = address_key('ELPIS-TYPED-DERIVED-V1\0' + '\0'.join(sorted(queries)), device)
    for k in keys:
        key = key - (key * k).sum(-1, keepdim=True) * k
    if not bool((key.norm(dim=-1) > 0.1).all()):
        raise ValueError('degenerate derived key')
    key = F.normalize(key, dim=-1)
    if max(float((key * k).sum(-1).abs().max()) for k in keys) >= 2e-6:
        raise ValueError('derived orthogonality')
    return key


def protected_replace(c: torch.Tensor, proposed: torch.Tensor, key: torch.Tensor, axis: int) -> torch.Tensor:
    """Protected replacement S' = S + P_k(S_hat - S). Commits only the addressed
    cell subspace; components orthogonal to the key are preserved exactly."""
    return c + project(proposed - c, key, axis)


def _bool_tree(tree, ab: torch.Tensor) -> torch.Tensor:
    if isinstance(tree, int):
        return ab[:, tree]
    op, l, r = tree
    a = _bool_tree(l, ab)
    b = _bool_tree(r, ab)
    return (a & b) if op == 0 else (a | b) if op == 1 else (a ^ b) if op == 2 else (~a | b)


def possible_mask(tree, masks: torch.Tensor) -> torch.Tensor:
    """Exact typed possible-world mask. Shared assignments preserve repeated-variable
    identity. Returns 1 where some allowed world is False, +2 where some is True."""
    worlds = torch.tensor([[False, False], [False, True], [True, False], [True, True]], device=masks.device)
    allowed = ((masks[:, None, :] & (1 + worlds.long())[None, :, :]) != 0).all(-1)
    if not bool(allowed.any(1).all()):
        raise ValueError('empty possible world set')
    v = _bool_tree(tree, worlds)
    return (allowed & ~v[None, :]).any(1).long() + 2 * (allowed & v[None, :]).any(1).long()