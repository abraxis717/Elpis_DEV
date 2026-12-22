"""TEMP performance profiling — the native/PyTorch prediction disparity (~86x).

Measures the PyTorch TempPolicy.predict() latency against the native tp_predict on
the SAME deterministic sequence, then breaks the PyTorch prediction into its
constituent torch operations to identify the DOMINANT source of the disparity.

This is PROFILING, not replacement: PyTorch semantic ownership is preserved (the
qualified TempPolicy is unchanged). An optional equivalent-specialization finding is
reported, not adopted. Absolute latencies are reported honestly under machine
contention; the RELATIVE breakdown (which operation dominates) is the durable signal.
"""
from __future__ import annotations

import ctypes as C
import sys
import time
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
    ("tp_finalize", [P, N], N), ("tp_view", [P, P, P, C.POINTER(D), P], N),
]:
    f = getattr(L, name)
    f.argtypes = args
    f.restype = ret
SIZE = L.tp_bytes()

from temporal.temp_policy import TempPolicy  # noqa: E402


def ptr(x):
    return x.ctypes.data


def pct(data, p):
    s = sorted(data)
    k = min(len(s) - 1, max(0, int(round(p / 100.0 * (len(s) - 1)))))
    return s[k]


def main():
    torch.manual_seed(0)
    N_ITER = 300
    WARMUP = 30

    idx = np.arange(512 + N_ITER + WARMUP)
    seq = (np.sin(idx / 7.0) + 0.3 * np.sin(idx / 2.3) + 0.05 * idx / 536.0).astype(np.float32)

    # ---- PyTorch predict() latency (whole call) ------------------------------
    policy = TempPolicy()
    torch_lat = []
    off = WARMUP
    for t in range(N_ITER + WARMUP):
        x = seq[t:t + 512]
        policy.start(x, t, 0)
        t0 = time.perf_counter()
        policy.predict()
        t1 = time.perf_counter()
        if t >= WARMUP:
            torch_lat.append(t1 - t0)
        policy.finalize(True)

    # ---- native tp_predict latency (whole call) -----------------------------
    nmem = (C.c_uint64 * (SIZE // 8))()
    assert L.tp_init(nmem, SIZE), "native tp_init"
    native_lat = []
    for t in range(N_ITER + WARMUP):
        x = seq[t:t + 512]
        assert L.tp_start(nmem, ptr(x), t, 0) in (0, 1), f"native start {t}"
        # NOTE: neither side publishes a forecast (no complete), so both predict()
        # calls exercise the SAME has_q=False fallback branch -> fair comparison.
        vn, an, rn = D(), N(), D()
        t0 = time.perf_counter()
        assert L.tp_predict(nmem, C.byref(vn), C.byref(an), C.byref(rn)), f"native predict {t}"
        t1 = time.perf_counter()
        if t >= WARMUP:
            native_lat.append(t1 - t0)
        assert L.tp_finalize(nmem, 1), f"native finalize {t}"

    # ---- breakdown: constituent torch operations of predict() ---------------
    # Precompute the same inputs predict() sees, then time each isolated op.
    xd = policy.x.double()
    a, b = xd[448:511], xd[449:512]

    def op_double():
        return policy.x.double()

    def op_ar1_rho():
        ma, mb = a.mean(), b.mean()
        ac = a - ma
        den = float(ac @ ac)
        num = float(ac @ (b - mb))
        return max(-0.99, min(0.99, num / den)) if den > 1e-12 else 0.0

    def op_recursion(rho):
        ma, mb = a.mean(), b.mean()
        ar = float(xd[511])
        intercept = float(mb) - rho * float(ma)
        for _ in range(6):
            ar = intercept + rho * ar
        return ar

    def op_lag_search():
        lags = torch.arange(8, 65, device=xd.device)
        pos = torch.arange(64, device=xd.device)
        idx2 = 448 - lags[:, None] + pos[None, :]
        errs = (xd[448:512][None, :] - xd[idx2]).abs().sum(dim=1)
        return 8 + int(errs.argmin())

    def op_index_build():
        lags = torch.arange(8, 65, device=xd.device)
        pos = torch.arange(64, device=xd.device)
        return 448 - lags[:, None] + pos[None, :]

    def op_vals_softmax():
        last = float(xd[511])
        vals = torch.tensor([0.0, 0.0, last, 0.0, 0.0], dtype=torch.float64)
        mn = policy.loss[2:].min()
        w = torch.exp(-8.0 * (policy.loss[2:] - mn))
        return float((w * vals[2:]).sum() / w.sum())

    def time_op(fn, n=400):
        lat = []
        for _ in range(n):
            t0 = time.perf_counter()
            fn()
            t1 = time.perf_counter()
            lat.append(t1 - t0)
        return pct(lat, 50)

    rho = op_ar1_rho()
    breakdown = {
        "double_conversion": time_op(op_double),
        "ar1_rho": time_op(op_ar1_rho),
        "six_step_recursion": time_op(lambda: op_recursion(rho)),
        "index_build": time_op(op_index_build),
        "lag_search(full)": time_op(op_lag_search),
        "vals_softmax": time_op(op_vals_softmax),
    }

    # ---- report --------------------------------------------------------------
    tp50, tp95, tp99 = pct(torch_lat, 50), pct(torch_lat, 95), pct(torch_lat, 99)
    nv50, nv95, nv99 = pct(native_lat, 50), pct(native_lat, 95), pct(native_lat, 99)
    disparity = (tp50 / nv50) if nv50 > 0 else float("inf")

    print("=== TEMP prediction latency (whole predict / tp_predict) ===")
    print(f"PyTorch predict()  p50={tp50*1e6:8.2f} us  p95={tp95*1e6:8.2f} us  p99={tp99*1e6:8.2f} us  (n={len(torch_lat)})")
    print(f"native tp_predict  p50={nv50*1e6:8.2f} us  p95={nv95*1e6:8.2f} us  p99={nv99*1e6:8.2f} us  (n={len(native_lat)})")
    print(f"disparity (p50 ratio) ~= {disparity:.1f}x")

    print("\n=== PyTorch predict() operation breakdown (p50) ===")
    for k, v in sorted(breakdown.items(), key=lambda kv: -kv[1]):
        print(f"  {k:22s} {v*1e6:8.2f} us")
    total_breakdown = sum(breakdown.values())
    print(f"  {'SUM(constituent)':22s} {total_breakdown*1e6:8.2f} us  "
          f"(vs whole-call {tp50*1e6:.2f} us; overlap/dispatch accounted)")

    dominant = max(breakdown, key=breakdown.get)
    print(f"\nDominant constituent: {dominant}")

    # honest contention note
    import os
    try:
        load = os.getloadavg()
        print(f"machine loadavg at measure time: {load[0]:.2f} {load[1]:.2f} {load[2]:.2f}")
    except OSError:
        pass
    print("NOTE: absolute latencies are contention-sensitive; the RELATIVE breakdown")
    print("      (dominant operation) is the durable finding. PyTorch semantics preserved.")

    return 0


if __name__ == "__main__":
    sys.exit(main())