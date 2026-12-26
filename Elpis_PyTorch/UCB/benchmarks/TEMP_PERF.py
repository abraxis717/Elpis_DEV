"""Temporal performance measurement (R1/P1 objectives).

Measures the native TBCC TEMP policy (binding_fixture.so via ctypes) and the
model-owned PyTorch re-expression (temporal.temp_policy) over one deterministic
sliding-window sequence, reporting per-operation latency against the engineering
objectives:
  pressure / state update  (tp_start)   -> microseconds
  forecast consumption     (tp_predict) -> microseconds
  admission                (tp_finalize)-> microseconds
  Chronos forecasting is measured separately (benchmarks/CHRONOS_BENCH.py).
Timing includes the real call overhead (ctypes / Python dispatch), i.e. the
consumption cost actually paid by a caller.
"""
import sys
import ctypes as C
import time
import numpy as np
import torch
from pathlib import Path

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS))
import roots  # noqa: E402  relocation-safe authority resolution

R10B = roots.r10b()
sys.path.insert(0, str(R10B))
sys.path.insert(0, str(WS / "src"))
from temporal.temp_policy import TempPolicy

WARMUP, N_ITER = 8, 240
L = C.CDLL(str(R10B / "binding_fixture.so"))
P, I, D, N = C.c_void_p, C.c_int64, C.c_double, C.c_int
for name, args, ret in [
    ("tp_bytes", [], C.c_size_t), ("tp_align", [], C.c_size_t),
    ("tp_init", [P, C.c_size_t], N), ("tp_start", [P, P, I, I], N),
    ("tp_complete", [P, P], N),
    ("tp_predict", [P, C.POINTER(D), C.POINTER(N), C.POINTER(D)], N),
    ("tp_finalize", [P, N], N),
]:
    f = getattr(L, name)
    f.argtypes = args
    f.restype = ret
SIZE = L.tp_bytes()
ptr = lambda x: x.ctypes.data

idx = np.arange(512 + N_ITER + 8)
base = (np.sin(idx / 7.0) + 0.3 * np.sin(idx / 2.3) + 0.05 * idx / 536.0).astype(np.float32)
mid = (np.arange(16) * 0.1).astype(np.float64)
q = np.stack([mid - 0.05, mid, mid + 0.05], axis=1)
qc = np.ascontiguousarray(q)


def bench_native():
    mem = (C.c_uint64 * (SIZE // 8))()
    assert L.tp_init(mem, SIZE)
    ts, tc, tp_, tf = [], [], [], []
    tick = -1
    for it in range(WARMUP + N_ITER):
        x = base[it:it + 512]
        t0 = time.perf_counter_ns()
        fresh = L.tp_start(mem, ptr(x), tick + 1, 0)
        t1 = time.perf_counter_ns()
        if fresh:
            assert L.tp_complete(mem, ptr(qc))
        t2 = time.perf_counter_ns()
        vn, an, rn = D(), N(), D()
        assert L.tp_predict(mem, C.byref(vn), C.byref(an), C.byref(rn))
        t3 = time.perf_counter_ns()
        assert L.tp_finalize(mem, 1)
        t4 = time.perf_counter_ns()
        tick += 1
        if it >= WARMUP:
            ts.append(t1 - t0)
            if fresh:
                tc.append(t2 - t1)
            tp_.append(t3 - t2)
            tf.append(t4 - t3)
    return ts, tc, tp_, tf


def bench_torch():
    m = TempPolicy()
    ts, tc, tp_, tf = [], [], [], []
    tick = -1
    for it in range(WARMUP + N_ITER):
        x = base[it:it + 512]
        xt = torch.as_tensor(x)
        t0 = time.perf_counter_ns()
        fresh = m.start(xt, tick + 1, 0)
        t1 = time.perf_counter_ns()
        if fresh:
            m.complete(torch.as_tensor(q))
        t2 = time.perf_counter_ns()
        m.predict()
        t3 = time.perf_counter_ns()
        m.finalize(True)
        t4 = time.perf_counter_ns()
        tick += 1
        if it >= WARMUP:
            ts.append(t1 - t0)
            if fresh:
                tc.append(t2 - t1)
            tp_.append(t3 - t2)
            tf.append(t4 - t3)
    return ts, tc, tp_, tf


def stats_us(ns):
    a = np.asarray(ns, dtype=np.float64) / 1000.0
    return dict(mean=float(a.mean()), p50=float(np.percentile(a, 50)),
                p99=float(np.percentile(a, 99)), n=int(a.size))


ns, nc, npd, nf = bench_native()
ts_, tc_, tp_, tf_ = bench_torch()
report = dict(
    objective="temporal performance (native vs model-owned PyTorch)",
    warmup=WARMUP, n_iter=N_ITER,
    native=dict(start=stats_us(ns), complete=stats_us(nc), predict=stats_us(npd), finalize=stats_us(nf)),
    torch=dict(start=stats_us(ts_), complete=stats_us(tc_), predict=stats_us(tp_), finalize=stats_us(tf_)),
    objectives_us=dict(pressure_state_update="<= a few us", forecast_consumption="<= a few us",
                       admission="<= a few us", incremental_state_update="<= 1 ms (sub-ms)"),
)
print("TEMPERATURE PERFORMANCE REPORT")
for backend in ("native", "torch"):
    print(f"  [{backend}]")
    for op in ("start", "complete", "predict", "finalize"):
        s = report[backend][op]
        print(f"    {op:9s} mean={s['mean']:8.2f}us  p50={s['p50']:8.2f}us  p99={s['p99']:8.2f}us  n={s['n']}")
Path(WS / "reports" / "TEMP_PERF.json").write_text(__import__("json").dumps(report, indent=1))
print("wrote reports/TEMP_PERF.json")