# Sophontic geometry — mathematical and source authority recovery (B4)

Source: `ELPIS_OODA_SOPHONTIC_PREFLIGHT_00.md` (Downloads, read-only). Disposition there: **PARTIAL** — read-only integration authority established; wholesale shared cognitive geometry remains an unqualified hypothesis.

## 1. Canonical authority

| Item | Value |
|---|---|
| Canonical workspace | `/mnt/primesauce/models/Sophontic_AI/DEV/SOPHONTIC_P2C3E_20261214T141257Z.czqnu3c3` |
| Qualification | `PASS_VERSIONED_TYPED_CARRIER_REENTRY_SAMPLE` |
| Checkpoint | `Geometric-Reasoner-124M/demo/models/weights/sophontic-reasoner-phase4b-step1000.safetensors` |
| Checkpoint SHA-256 | `07ec2e4489b3bfdfaf5aa19e5b39221908ae73eae186ea2b7148fb35c78ce843` |
| Parameters | 163,041,792 (not nominal 124M); latent dim 768 |
| Model | GPT-2-derived, 12 blocks, width 768, context 1024, four latent slots (COCONUT), vocab 50,260 |
| Repository commit | Sophontic `df9caf53b5a0f43f6fa61e9fd96b1a74fd497b60`; QSD `97bbd423779f41859f4a05fd47658cad5cb86269` |
| Runtime | `models/Sophontic_AI/runtime/torch28-cu128-uy3gy4rv/bin/python`; Python 3.11.9; torch 2.8.0+cu128; SM120; FP32 |

## 2. The actual geometry — what IS and IS NOT qualified (critical)

The neural state is a **finite Euclidean ambient vector** `h ∈ R^768` (FP32). Four handoff vectors form `Z ∈ R^(B×4×768)`.

**NOT present / NOT qualified:** learned metric tensor `g(z)`, connection, charts, geodesic integrator, constrained manifold, energy function driving recurrence, symplectic structure, general parallel transport. **No qualified invariant under arbitrary coordinate changes, rotation, chart transition, or isometry.** Dot products / cosine / norm diagnostics are **not** an intrinsic-metric qualification. A recurrent transformer trajectory is **not** a geodesic. **No geodesic operator is qualified.**

**Qualified geometric operators (the real authority — preserve these, do not substitute):**
1. **RMS-normalized direction** `N(x)=sqrt(768)·x/max(||x||₂,1e-12)` (PyTorch `F.normalize`).
2. **Address construction** — hash domain `ELPIS-ERSA-QUERY-KEY-v1\0` + UTF-8 query, seed CPU RNG from first 8 digest bytes (LE, masked 63 bits) → normalized Gaussian [4,32]; Gram-Schmidt orthogonalization, reject norm ≤0.1, orthogonality tolerance 2e-6.
3. **Rank-one orthogonal projection** — per head `S_h ∈ R^(32×32)`, unit `k_h ∈ R^32`; `P_k(S)_h=(S_h k_h)k_h^T`; canonical key axis = tensor dim 3 in `[B,4,32,32]`; `P_k²=P_k`, `P_jP_k=0` for orthogonal j.
4. **Protected replacement** — `S' = S + P_k(S_hat − S)`; preserves orthogonal components, replaces the key component. Addressed replacement, not general incremental evidence aggregation.
5. **Exact typed operations** — discrete possible-world semantics (masks 1=False, 2=True, 3=Unknown; 0 absent/invalid); transportable without a neural forward.
6. **Neural transport** — normalized publication direction added to one internal handoff; trained compatibility for three admitted truth values only (not geometric parallel transport).

**Authoritative source symbols** (`SOPHONTIC_P2C3E/semantic_train.py`): `advance`, `address_key`, `addressed_advance`, `orthogonal_keys`, `project`, `infer_key_axis`, `possible_mask`, `derived_address`, `TypedBank`, `conditioned_forward`, `CarrierAuthority`, `carrier_forward`. These are experimental PyTorch helpers over the canonical G4 mixer — not operators inside the upstream Sophontic model. Do not conflate formal QSD registry relations, CHX Boolean relations, and the 768 neural coordinates.

## 3. State ownership + compatibility contracts (relevant to OODA integration)

- **State ownership:** ERSA sole persistent neural workspace owner (proposed); HARP immutable evidence leases; **TBCC R10B sole native temporal admission authority**; candidate state separate until owner commit.
- **TBCC conditioning compatibility:** legacy eight-int16 truth publication projection qualified; R10B 79-feature/632-byte frame requires a typed bridge; **no duplicate clock/spine**.
- **Differentiability:** continuous neural maps/projection trainable; hard masks, addresses, admission, metadata **non-differentiable**; joint predictive BPTT unqualified.
- **Relevant geometric state variables for OODA:** the 768-d latent, the four latent handoffs `Z`, the ERSA addressed cell `[B,4,32,32]` (16384 B/lane), the typed carrier (26 of 128 coefficients in the third orthogonal key).
- **Temporal variables that can legitimately influence geometry:** the validated six native coordinates (R10B) + separate scoped typed semantic carrier; F1C source-conditioned recurrence is a sample only.

## 4. Integration blockers (from the preflight)

No shared latent-state ABI; no verified external single-step resume; continuous feedback retention HOLD (P2C3D); **missing TEMP/CHX typed mapping**; byte-level predictive head and transaction integration unqualified; standalone resumable Sophontic step ABI absent.

## 5. B4 disposition

- **Mathematical authority recovered:** YES — the qualified operators are rank-one orthogonal projection + protected replacement + typed carrier reentry over Euclidean ambient coordinates, defined in `semantic_train.py`.
- **Faithful PyTorch representation exists:** PARTIAL — `semantic_train.py` helpers are PyTorch but are experimental, not a standalone resumable ABI; the upstream model's training entry point / private gradient algorithm is UNKNOWN.
- **Geodesic / hyperbolic / curvature:** **NOT the authority.** The directive's prohibition on "generic hyperbolic embeddings, arbitrary curvature, LoRA, temperature scaling or invented geometric equations" maps directly: the real Sophontic authority is the Euclidean + orthogonal-projection + typed-carrier operators above. **Do not invent geodesics.**
- **Active Sophontic integration:** remains **HOLD** for *wholesale shared cognitive geometry* (unqualified hypothesis), but the recovered operators are available for faithful, independently-qualified re-expression. Independent development proceeds; no HOLD blocks TBCC work.