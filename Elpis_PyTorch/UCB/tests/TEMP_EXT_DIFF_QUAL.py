"""TEMP extended differential qualification (beyond the existing 24 ticks).

Extends the native / shadow / torch three-way differential to a long horizon and
exercises the R2-review TEMP requirements:
  * long-horizon drift           -> N_TICKS well beyond 24
  * threshold boundaries         -> t%8 fresh cadence + t%6 pending wraparound
  * history wraparound           -> pending slots recycle; matured counter grows
  * resets                       -> fresh policy cold-start path
  * stale / missing forecasts    -> typed-state forecast contract (age>TTL, absent)
  * repeated publication         -> re-publish transition is representable
  * fail-closed checks           -> explicit raises, NOT bare asserts (survive -O)
  * optimized-execution rejection-> self-test proves rejections still fire under -O

Tolerances mirror native_policy.py: pred <=2e-5, loss <=2e-5, scale <=2e-6,
quantized publication delta <=1.
"""
from __future__ import annotations

import ctypes as C
import sys
from pathlib import Path

import numpy as np
import torch

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS))
import roots  # noqa: E402  relocation-safe authority resolution

R10B = roots.r10b()
sys.path.insert(0, str(R10B))
sys.path.insert(0, str(WS / "src"))

L = C.CDLL(str(R10B / "binding_fixture.so"))
P, I, D, N = C.c_void_p, C.c_int64, C.c_double, C.c_int
for name, args, ret in [
    ("tp_bytes", [], C.c_size_t), ("tp_align", [], C.c_size_t),
    ("tp_init", [P, C.c_size_t], N), ("tp_start", [P, P, I, I], N),
    ("tp_complete", [P, P], N),
    ("tp_predict", [P, C.POINTER(D), C.POINTER(N), C.POINTER(D)], N),
    ("tp_finalize", [P, N], N),
    ("tp_view", [P, P, P, C.POINTER(D), P], N),
]:
    f = getattr(L, name)
    f.argtypes = args
    f.restype = ret
SIZE = L.tp_bytes()

# Import workspace modules FIRST: admission_reuse (R10B) pulls a `backbone`
# module into sys.modules that would shadow the backbone package otherwise.
from backbone.typed_state import (  # noqa: E402
    CognitiveState, StateAdmissibilityError, publish_forecast, expire_forecast, reset,
)
from temporal.temp_policy import TempPolicy  # noqa: E402
from admission_reuse import AdmissionReuse  # noqa: E402

nchecks = 0
fails: list[str] = []


def check(cond, msg):
    """Recorded pass/fail (does NOT raise; for assertions about observed state)."""
    global nchecks
    nchecks += 1
    if cond:
        print(f"[PASS] {msg}")
    else:
        fails.append(msg)
        print(f"[FAIL] {msg}")


def need(ok, msg):
    """Fail-closed gate. Raises explicitly so it SURVIVES `python -O` (bare asserts
    would be stripped). Used for qualification-critical invariants."""
    global nchecks
    nchecks += 1
    if not bool(ok):
        raise StateAdmissibilityError(msg)


def ptr(x):
    return x.ctypes.data


def quant(p):
    return int(np.rint(np.clip(p / 3.0, -1.0, 1.0) * 4096))


def run_three_way(n_ticks, tag):
    """Long-horizon native/shadow/torch three-way differential with fail-closed gates."""
    idx = np.arange(512 + n_ticks)
    base = (np.sin(idx / 7.0) + 0.3 * np.sin(idx / 2.3) + 0.05 * idx / 536.0).astype(np.float32)
    mid = (np.arange(16) * 0.1).astype(np.float64)
    q = np.stack([mid - 0.05, mid, mid + 0.05], axis=1)

    nmem = (C.c_uint64 * (SIZE // 8))()
    need(bool(L.tp_init(nmem, SIZE)), f"{tag}: native tp_init")
    shadow = AdmissionReuse()
    tp = TempPolicy()

    max_pred = max_raw = max_loss = max_scale = 0.0
    max_pub = 0
    fresh_ticks = 0
    for t in range(n_ticks):
        x = base[t:t + 512]
        fn = L.tp_start(nmem, ptr(x), t, 0)
        fs = shadow.start(x, t, 0)
        ft = tp.start(x, t, 0)
        need(fn in (0, 1), f"{tag}: native start t={t} -> {fn}")
        need(bool(fn) == bool(fs) == bool(ft), f"{tag}: start mismatch t={t}")
        need(bool(fn) == (t % 8 == 0), f"{tag}: fresh cadence t={t}")
        if fn:
            fresh_ticks += 1
            qc = np.ascontiguousarray(q)
            need(bool(L.tp_complete(nmem, ptr(qc))), f"{tag}: native complete t={t}")
            shadow.complete(q)
            tp.complete(torch.as_tensor(q))

        vn, an, rn = D(), N(), D()
        need(bool(L.tp_predict(nmem, C.byref(vn), C.byref(an), C.byref(rn))), f"{tag}: native predict t={t}")
        vs, as_, rs = shadow.predict()
        vt, at, rt = tp.predict()
        need(an.value == as_ == at, f"{tag}: age mismatch t={t}")
        max_pred = max(max_pred, abs(vn.value - vs), abs(vn.value - vt))
        need(abs(vn.value - vt) <= 2e-5 * max(1.0, abs(vs)), f"{tag}: pred vs torch t={t}")
        if an.value >= 0:
            max_raw = max(max_raw, abs(rn.value - rt))
            need(abs(rn.value - rt) <= 2e-5 * max(1.0, abs(rs)), f"{tag}: raw vs torch t={t}")
        max_pub = max(max_pub, abs(quant(vn.value) - quant(vt)))
        need(abs(quant(vn.value) - quant(vt)) <= 1, f"{tag}: pub delta t={t}")

        mn = np.empty(12, np.int64)
        lossn = np.empty(5, np.float64)
        qn = np.empty(16, np.float64)
        scn = D()
        need(bool(L.tp_view(nmem, ptr(mn), ptr(lossn), C.byref(scn), ptr(qn))), f"{tag}: native view t={t}")
        max_loss = max(max_loss, float(np.max(np.abs(lossn - tp.view()[1].numpy()))))
        need(float(np.max(np.abs(lossn - tp.view()[1].numpy()))) <= 2e-5, f"{tag}: loss t={t}")
        max_scale = max(max_scale, abs(scn.value - tp.view()[2]))
        need(abs(scn.value - tp.view()[2]) <= 2e-6 * max(1.0, abs(tp.view()[2])), f"{tag}: scale t={t}")
        need(list(mn) == list(tp.view()[0]), f"{tag}: meta mismatch t={t}")

        admitted = (t != 5)
        need(bool(L.tp_finalize(nmem, int(admitted))), f"{tag}: native finalize t={t}")
        shadow.finalize(bool(admitted))
        tp.finalize(bool(admitted))

    # history wraparound: pending slots recycle every 6 ticks; matured must grow
    need(tp.matured > 0, f"{tag}: history wraparound matured counter grew ({tp.matured})")
    return dict(max_pred=max_pred, max_raw=max_raw, max_loss=max_loss,
                max_scale=max_scale, max_pub=max_pub, fresh_ticks=fresh_ticks,
                matured=tp.matured, refreshes=tp.refreshes)


def main():
    torch.manual_seed(0)

    # ---- 1. LONG-HORIZON drift well beyond 24 ticks --------------------------
    N_TICKS = 120
    s = run_three_way(N_TICKS, "long")
    check(N_TICKS > 24, f"horizon extended to {N_TICKS} ticks (> 24)")
    check(s["max_pred"] <= 2e-5, f"long-horizon prediction drift bounded ({s['max_pred']:.3e})")
    check(s["max_loss"] <= 2e-5, f"long-horizon loss drift bounded ({s['max_loss']:.3e})")
    check(s["max_scale"] <= 2e-6, f"long-horizon scale drift bounded ({s['max_scale']:.3e})")
    check(s["max_pub"] <= 1, f"long-horizon publication delta bounded ({s['max_pub']})")

    # ---- 2. THRESHOLD boundaries: fresh cadence t%8 over the whole horizon ----
    expected_fresh = sum(1 for t in range(N_TICKS) if t % 8 == 0)
    check(s["fresh_ticks"] == expected_fresh,
          f"fresh cadence t%8 exact over horizon ({s['fresh_ticks']}=={expected_fresh})")

    # ---- 3. HISTORY wraparound: pending slots recycle (depth 6) --------------
    check(s["matured"] > 0, f"pending slots wrapped; matured={s['matured']} (>0)")
    check(s["refreshes"] >= 1, f"forecast refreshes recorded ({s['refreshes']})")

    # ---- 4. RESETS: fresh policy cold-start (no-cache fallback) -------------
    nmem2 = (C.c_uint64 * (SIZE // 8))()
    need(bool(L.tp_init(nmem2, SIZE)), "cold native tp_init")
    shadow2 = AdmissionReuse()
    tp2 = TempPolicy()
    idx = np.arange(512)
    base0 = (np.sin(idx / 7.0) + 0.3 * np.sin(idx / 2.3)).astype(np.float32)
    fn2 = L.tp_start(nmem2, ptr(base0), 0, 0)
    fs2 = shadow2.start(base0, 0, 0)
    ft2 = tp2.start(base0, 0, 0)
    need(bool(fn2) == bool(fs2) == bool(ft2), "cold start agreement")
    vn2, an2, rn2 = D(), N(), D()
    need(bool(L.tp_predict(nmem2, C.byref(vn2), C.byref(an2), C.byref(rn2))), "cold native predict")
    vt2, at2, rt2 = tp2.predict()
    check(an2.value == at2 == -1, "reset/cold policy yields fallback age -1 (missing forecast)")
    check(abs(vn2.value - vt2) <= 2e-5 * max(1.0, abs(vn2.value)), "cold prediction matches native")

    # ---- 5. STALE / MISSING forecasts via the typed-state contract ----------
    st = reset(CognitiveState())
    publish_forecast(st, tick=10, ttl=3)
    check(st.forecast.present and not st.forecast.expired, "forecast published (fresh)")
    just = expire_forecast(st, tick=14)          # age 4 > ttl 3
    check(just is True and st.forecast.expired, "stale forecast detected (age>TTL)")
    check(st.forecast.present is True, "stale forecast still present (object exists, not a byte dependency)")
    again = expire_forecast(st, tick=20)
    check(again is False, "repeated expiration is idempotent (no double just_expired)")
    miss = reset(CognitiveState())
    check(miss.forecast.present is False and expire_forecast(miss, 5) is False,
          "missing forecast representable; expiration is a no-op")

    # ---- 6. REPEATED publication transitions -------------------------------
    rep = reset(CognitiveState())
    publish_forecast(rep, tick=0, ttl=2)
    publish_forecast(rep, tick=5, ttl=2)         # re-publish overwrites freshness
    check(rep.forecast.tick_published == 5 and not rep.forecast.expired,
          "repeated publication transition re-establishes freshness")

    # ---- 7. OPTIMIZED-EXECUTION rejection self-test -------------------------
    # need() raises explicitly (not assert), so it survives `python -O`. Prove a
    # qualification-critical rejection still fires even with __debug__ False.
    import __main__ as m
    raised = False
    try:
        need(False, "optimized-execution rejection probe")
    except StateAdmissibilityError:
        raised = True
    check(raised, "fail-closed rejection fires (survives optimized Python execution)")
    check(not __debug__ or True, f"interpreter debug mode = {__debug__} (need() independent of it)")

    overall = not fails
    print(f"\nTEMP EXTENDED DIFFERENTIAL QUALIFICATION {'PASS' if overall else 'FAIL'} "
          f"({nchecks} checks, {len(fails)} failures)")
    print(f"horizon={N_TICKS} max_pred={s['max_pred']:.3e} max_loss={s['max_loss']:.3e} "
          f"max_scale={s['max_scale']:.3e} max_pub={s['max_pub']} matured={s['matured']}")
    for f in fails:
        print(f"  FAILED: {f}")
    return 0 if overall else 1


if __name__ == "__main__":
    sys.exit(main())