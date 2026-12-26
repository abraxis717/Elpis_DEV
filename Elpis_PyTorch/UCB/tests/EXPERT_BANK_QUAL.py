"""P3 substrate qualification: expert bank + L0-L4 candidates + parameter inventory
+ cognitive-dependence neutrality hooks. Fail-closed: every check is explicit, and
rejection paths are proven (unknown level, non-bool neutrality flag)."""
from __future__ import annotations

import sys
from pathlib import Path

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS / "src"))

import torch  # noqa: E402
from learning.expert_bank import (  # noqa: E402
    CANDIDATES, ExpertBank, NeutralityProfile, apply_neutrality,
    build_candidate, parameter_inventory,
)

nchecks = 0
fails = []


def check(name, cond):
    global nchecks
    nchecks += 1
    if cond:
        print(f"[PASS] {name}")
    else:
        print(f"[FAIL] {name}")
        fails.append(name)


def expect_raise(name, fn, exc):
    global nchecks
    nchecks += 1
    try:
        fn()
    except exc:
        print(f"[PASS] {name}")
    except Exception as e:  # wrong exception type still counts as failure
        print(f"[FAIL] {name} (raised {type(e).__name__}, expected {exc.__name__})")
        fails.append(name)
    else:
        print(f"[FAIL] {name} (no raise)")
        fails.append(name)


def main():
    torch.manual_seed(0)
    d_in, d_hidden = 64, 128
    h = torch.randn(8, d_in)

    # 1. every candidate builds
    for level in CANDIDATES:
        bank = build_candidate(level, d_in, d_hidden)
        check(f"build {level}", isinstance(bank, ExpertBank) and bank.level == level)

    # 2. L0 baseline is the identity (control arm)
    l0 = build_candidate("L0", d_in, d_hidden)
    check("L0 baseline identity", torch.equal(l0(h), h))
    check("L0 is_baseline", l0.is_baseline)
    check("L0 has no experts", len(l0.experts) == 0)
    check("L0 has no router", l0.router is None)

    # 3. expert candidates transform (not identity) + finite
    for level in ("L1", "L2", "L3", "L4"):
        bank = build_candidate(level, d_in, d_hidden, trainable=True)
        out = bank(h)
        check(f"{level} transforms", out.shape == h.shape and not torch.equal(out, h))
        check(f"{level} finite", bool(torch.isfinite(out).all()))

    # 4. frozen by default (no autonomous weight mutation); trainable on request
    l1_def = build_candidate("L1", d_in, d_hidden)
    check("L1 frozen by default", all(not p.requires_grad for p in l1_def.parameters()))
    l1_tr = build_candidate("L1", d_in, d_hidden, trainable=True)
    check("L1 trainable on request", all(p.requires_grad for p in l1_tr.parameters()))

    # 5. parameter inventory correctness (L0 baseline has no parameters)
    for level in CANDIDATES:
        bank = build_candidate(level, d_in, d_hidden, trainable=True)
        inv = parameter_inventory(bank)
        if level == "L0":
            check(f"{level} inventory total==0 (baseline, no experts)", inv["total"] == 0)
        else:
            check(f"{level} inventory total>0", inv["total"] > 0)
        check(f"{level} inventory trainable==total", inv["trainable"] == inv["total"])
        check(f"{level} inventory frozen==0", inv["frozen"] == 0)
    inv_f = parameter_inventory(build_candidate("L1", d_in, d_hidden))
    check("frozen inventory trainable==0", inv_f["trainable"] == 0)
    check("frozen inventory frozen==total", inv_f["frozen"] == inv_f["total"])

    # 6. router presence matches candidate semantics (R3 §7)
    check("L2 has router (4-expert MoE)", build_candidate("L2", d_in, d_hidden, trainable=True).router is not None)
    check("L3 has router (8-expert MoE)", build_candidate("L3", d_in, d_hidden, trainable=True).router is not None)
    check("L4 has router (hybrid)", build_candidate("L4", d_in, d_hidden, trainable=True).router is not None)
    check("L1 no router (SwiGLU)", build_candidate("L1", d_in, d_hidden, trainable=True).router is None)

    # 7. expert-count semantics (R3 §7)
    check("L1 one expert (SwiGLU)", len(build_candidate("L1", d_in, d_hidden).experts) == 1)
    check("L2 four experts", len(build_candidate("L2", d_in, d_hidden).experts) == 4)
    check("L3 eight experts", len(build_candidate("L3", d_in, d_hidden).experts) == 8)
    check("L4 five experts (hybrid)", len(build_candidate("L4", d_in, d_hidden).experts) == 5)

    # 8. neutrality hooks: expert neutralization restores identity; fail-closed
    l1 = build_candidate("L1", d_in, d_hidden, trainable=True)
    check("expert neutralization -> identity",
          torch.equal(apply_neutrality(l1, NeutralityProfile(expert=True), h), h))
    check("no neutralization -> transformed",
          not torch.equal(apply_neutrality(l1, NeutralityProfile(), h), h))
    expect_raise("neutrality non-bool rejected",
                 lambda: apply_neutrality(l1, NeutralityProfile(apra="yes"), h), ValueError)
    expect_raise("unknown level rejected",
                 lambda: ExpertBank("L9", d_in, d_hidden), ValueError)

    # 9. neutrality profile bookkeeping
    prof = NeutralityProfile(apra=True, temporal=True)
    check("neutralized_inputs order", prof.neutralized_inputs() == ["apra", "temporal"])
    check("profile.any true", prof.any())
    check("empty profile.any false", not NeutralityProfile().any())

    # 10. L0 neutrality is identity regardless of profile (baseline has no expert)
    check("L0 neutrality identity",
          torch.equal(apply_neutrality(l0, NeutralityProfile(expert=True), h), h))

    print(f"\nEXPERT BANK QUAL: {nchecks} checks, {len(fails)} failures")
    if fails:
        print("FAILURES:", fails)
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())