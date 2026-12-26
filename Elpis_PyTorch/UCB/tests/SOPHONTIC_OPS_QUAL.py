"""Independent qualification of the faithful Sophontic operator re-expression (R1/P1.8).

Verifies the recovered geometric invariants by execution, not by inspection:
  - projection idempotence P_k^2 = P_k  (both axes)
  - P_j P_k = 0 for orthogonal keys
  - protected replacement preserves orthogonal components exactly, replaces the key component
  - address_key determinism + query-sensitivity
  - Gram-Schmidt + derived-address orthogonality (< 2e-6)
  - RMS normalization preserves norm sqrt(768)
  - typed possible_mask matches an independent brute-force world enumeration
Exit 0 on PASS.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "geometry"))
import torch
import sophontic_ops as S

torch.manual_seed(0)
DEV = "cpu"
fails = []
nchecks = 0


def check(name, cond):
    global nchecks
    nchecks += 1
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}")
    if not cond:
        fails.append(name)


# --- address_key determinism + sensitivity ---
k1 = S.address_key("alpha", DEV)
k2 = S.address_key("alpha", DEV)
k3 = S.address_key("beta", DEV)
check("address_key deterministic", torch.equal(k1, k2))
check("address_key query-sensitive", not torch.equal(k1, k3))
check("address_key unit rows", float((k1.norm(dim=-1) - 1).abs().max()) < 1e-5)

# --- projection idempotence (both axes) ---
cell = torch.randn(2, 4, 32, 32)
key = S.address_key("proj", DEV)
P2 = S.project(cell, key, 2)
check("P_k idempotent (axis=2)", float((S.project(P2, key, 2) - P2).abs().max()) < 1e-5)
P3 = S.project(cell, key, 3)
check("P_k idempotent (axis=3)", float((S.project(P3, key, 3) - P3).abs().max()) < 1e-5)

# --- P_j P_k = 0 for orthogonal keys ---
ka = S.address_key("ka", DEV)
kb_raw = S.address_key("kb", DEV)
ka_o, kb_o = S.orthogonal_keys([ka, kb_raw], ["ka", "kb"])
cellk = ka_o[None, :, :, None] * torch.randn(1, 4, 32, 32)
cross = S.project(S.project(cellk, ka_o, 3), kb_o, 3)
check("P_j P_k = 0 for orthogonal keys", float(cross.abs().max()) < 1e-5)

# --- protected replacement preserves orthogonal components ---
c0 = torch.randn(1, 4, 32, 32)
chat = torch.randn(1, 4, 32, 32)
ckey = S.address_key("prot", DEV)
sprime = S.protected_replace(c0, chat, ckey, 3)
orth_c = c0 - S.project(c0, ckey, 3)
orth_s = sprime - S.project(sprime, ckey, 3)
check("protected replace preserves orthogonal component", float((orth_s - orth_c).abs().max()) < 1e-5)
check("protected replace sets key component to proposal",
      float((S.project(sprime, ckey, 3) - S.project(chat, ckey, 3)).abs().max()) < 1e-4)

# --- Gram-Schmidt + derived address orthogonality ---
ka2, kb2 = S.orthogonal_keys([ka, kb_raw], ["ka", "kb"])
check("Gram-Schmidt orthogonal (<2e-6)", float((ka2 * kb2).sum(-1).abs().max()) < 2e-6)
derived = S.derived_address([ka], ["only"], DEV)
check("derived address orthogonal to key (<2e-6)", float((derived * ka).sum(-1).abs().max()) < 2e-6)
check("derived address unit", float((derived.norm(dim=-1) - 1).abs().max()) < 1e-5)

# --- RMS normalization ---
x = torch.randn(3, 768) * 5
n = S.normalize_direction(x)
check("RMS normalization norm == sqrt(768)", float((n.norm(dim=-1) - 768 ** 0.5).abs().max()) < 1e-3)
check("RMS normalization direction preserved",
      float((torch.nn.functional.cosine_similarity(x, n, dim=-1) - 1).abs().max()) < 1e-5)


# --- typed possible_mask vs independent brute-force world enumeration ---
def brute_mask(tree, mask_row):
    """Independent scalar reference: enumerate all 4 worlds, filter by mask, evaluate tree."""
    worlds = [(False, False), (False, True), (True, False), (True, True)]

    def allowed(w):
        return all((mask_row[i] & (1 + int(w[i]))) != 0 for i in (0, 1))

    def run(t, w):
        if isinstance(t, int):
            return w[t]
        op, l, r = t
        a, b = run(l, w), run(r, w)
        return (a and b) if op == 0 else (a or b) if op == 1 else (a != b) if op == 2 else ((not a) or b)

    has_false = any((not run(tree, w)) for w in worlds if allowed(w))
    has_true = any(run(tree, w) for w in worlds if allowed(w))
    return int(has_false) + 2 * int(has_true)


mask_rows = [[1, 3], [3, 3], [1, 2], [2, 2], [3, 1], [2, 3]]
for tree_name, tree in S.TREES.items():
    for mask_row in mask_rows:
        pm = int(S.possible_mask(tree, torch.tensor([mask_row], device=DEV)))
        bf = brute_mask(tree, mask_row)
        check(f"possible_mask[{tree_name}] mask={mask_row}", pm == bf)

print()
if fails:
    print(f"SOPHONTIC OPS QUALIFICATION FAIL: {len(fails)} failures: {fails}")
    sys.exit(1)
print(f"SOPHONTIC OPS QUALIFICATION PASS ({nchecks} checks)")
sys.exit(0)