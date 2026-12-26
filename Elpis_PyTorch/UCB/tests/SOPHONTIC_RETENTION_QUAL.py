#!/usr/bin/env python3
"""Sophontic protected-coordinate retention qualification.

Tests that the protected-replacement operator S' = S + P_k(S_hat - S) preserves
the coordinates ORTHOGONAL to the addressing key EXACTLY across multiple complete
recurrent transitions, including nonlinear proposed-state operations. This
establishes (fail-closed, per transition) that single-operation orthogonality does
NOT silently guarantee long-horizon preservation -- retention is measured, not
assumed, exactly as the R2-review Sophontic supplement requires.

Also qualifies the supporting geometric laws the retention depends on:
  * projection idempotency  P_k(P_k(c)) = P_k(c)
  * derived-address orthogonality to every existing key
  * protected-replacement commits ONLY the addressed subspace
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

WS = Path(__file__).resolve().parents[1]
SRC = str(WS / "src")
sys.path.insert(0, SRC)

from geometry.sophontic_ops import (  # noqa: E402
    KEY_DIM, N_KEYS, address_key, derived_address, orthogonal_keys, project,
    protected_replace,
)

nchecks = 0
fails: list[str] = []
TOL = 1e-5


def check(cond, msg):
    global nchecks
    nchecks += 1
    if cond:
        print(f"[PASS] {msg}")
    else:
        fails.append(msg)
        print(f"[FAIL] {msg}")


def expect_raise(fn, substr, label):
    global nchecks
    nchecks += 1
    try:
        fn()
    except ValueError as exc:
        if substr in str(exc):
            print(f"[PASS] {label} -> ValueError({substr!r})")
        else:
            fails.append(f"{label}: wrong message {exc}")
            print(f"[FAIL] {label}: wrong message {exc}")
    except Exception as exc:
        fails.append(f"{label}: wrong exception {type(exc).__name__}")
        print(f"[FAIL] {label}: wrong exception {type(exc).__name__}")
    else:
        fails.append(f"{label}: no exception raised")
        print(f"[FAIL] {label}: no exception raised")


def orthogonal_component(c, key, axis):
    """The component of c orthogonal to the unit key along `axis`."""
    return c - project(c, key, axis)


def main():
    torch.manual_seed(0)
    device = "cpu"

    # ---- 0. key geometry ----------------------------------------------------
    queries = ["alpha", "beta"]
    keys_raw = [address_key(q, device) for q in queries]
    kA, kB = orthogonal_keys(keys_raw, queries)
    check(float((kA * kB).sum(-1).abs().max()) < 2e-6,
          "Gram-Schmidt keys are orthogonal")

    # address key used for the retention assay (unit-norm rows)
    key = address_key("ELPIS-RETENTION-ASSAY-v1", device)
    check(bool((key.norm(dim=-1) - 1.0).abs().max() < 1e-5),
          "address key rows are unit norm")

    # derived address is orthogonal to every existing key
    deriv = derived_address([kA, kB], queries, device)
    check(max(float((deriv * k).sum(-1).abs().max()) for k in (kA, kB)) < 2e-6,
          "derived address orthogonal to both base keys")

    # ---- 1. projection idempotency (retention depends on P_k^2 = P_k) -------
    cell = torch.randn(1, N_KEYS, KEY_DIM, KEY_DIM, dtype=torch.float32)
    p1 = project(cell, key, axis=3)
    p2 = project(p1, key, axis=3)
    check(float((p1 - p2).abs().max()) < TOL, "projection is idempotent along the key")

    # ---- 2. single-operation protected replacement preserves orthogonality ---
    proposed = torch.randn(1, N_KEYS, KEY_DIM, KEY_DIM, dtype=torch.float32)
    replaced = protected_replace(cell, proposed, key, axis=3)
    ortho0 = orthogonal_component(cell, key, axis=3)
    ortho1 = orthogonal_component(replaced, key, axis=3)
    check(float((ortho0 - ortho1).abs().max()) < TOL,
          "single protected replacement preserves orthogonal component")

    # ---- 3. LONG-HORIZON retention across many recurrent transitions --------
    # Each transition uses a DIFFERENT proposed state, including genuinely
    # nonlinear operations, to prove retention is not an artifact of a linear
    # or trivial proposal.
    S = cell.clone()
    ortho_ref = orthogonal_component(S, key, axis=3)
    worst_err = 0.0
    n_transitions = 24
    for step in range(n_transitions):
        mode = step % 4
        if mode == 0:                       # linear random proposal
            proposed = torch.randn(1, N_KEYS, KEY_DIM, KEY_DIM, dtype=torch.float32)
        elif mode == 1:                     # nonlinear: tanh-scaled proposal
            proposed = torch.tanh(torch.randn(1, N_KEYS, KEY_DIM, KEY_DIM,
                                              dtype=torch.float32) * 3.0) * 5.0
        elif mode == 2:                     # nonlinear: squared proposal
            r = torch.randn(1, N_KEYS, KEY_DIM, KEY_DIM, dtype=torch.float32)
            proposed = r * r * torch.sign(r)
        else:                               # far-from-current proposal
            proposed = ortho_ref * 0.0 + torch.randn(1, N_KEYS, KEY_DIM, KEY_DIM,
                                                     dtype=torch.float32) * 50.0
        S = protected_replace(S, proposed, key, axis=3)
        ortho_now = orthogonal_component(S, key, axis=3)
        err = float((ortho_now - ortho_ref).abs().max())
        worst_err = max(worst_err, err)
        check(err < TOL,
              f"transition {step} (mode {mode}) preserves orthogonal component "
              f"(max err {err:.2e} < {TOL:.0e})")

    check(worst_err < TOL,
          f"long-horizon retention holds across {n_transitions} transitions "
          f"(worst err {worst_err:.2e})")

    # ---- 4. the addressed (key-parallel) subspace DOES change ---------------
    # Retention of the orthogonal complement must NOT imply the whole state is
    # frozen: the key-parallel component must actually move.
    key_component_before = project(S, key, axis=3)
    S2 = protected_replace(S, torch.randn(1, N_KEYS, KEY_DIM, KEY_DIM,
                                          dtype=torch.float32) * 10.0, key, axis=3)
    key_component_after = project(S2, key, axis=3)
    check(float((key_component_before - key_component_after).abs().max()) > TOL,
          "key-parallel component changes under replacement (state is not frozen)")

    # ---- 5. fail-closed: wrong projection geometry is rejected --------------
    expect_raise(lambda: project(torch.randn(2, 3, 4, 5), key, axis=3),
                 "project geometry", "malformed cell geometry rejected")

    # ---- 6. fail-closed: degenerate key pair is rejected --------------------
    dup = [address_key("x", device), address_key("x", device)]
    expect_raise(lambda: orthogonal_keys(dup, ["x", "x"]), "",
                 "degenerate key pair rejected")

    overall = not fails
    print(f"\nSOPHONTIC RETENTION QUALIFICATION {'PASS' if overall else 'FAIL'} "
          f"({nchecks} checks, {len(fails)} failures)")
    if fails:
        for f in fails:
            print(f"  FAILED: {f}")
    return 0 if overall else 1


if __name__ == "__main__":
    sys.exit(main())