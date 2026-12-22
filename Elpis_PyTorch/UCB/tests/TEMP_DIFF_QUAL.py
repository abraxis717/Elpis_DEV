"""Native/PyTorch differential qualification for the TBCC TEMP policy (P1.5).

Three-way comparison on one deterministic sliding-window sequence:
  native = TBCC_R10B binding_fixture.so (tp_* via ctypes)  -- canonical C authority
  shadow = admission_reuse.AdmissionReuse  -- predecessor Python reference (native-verified)
  torch  = src/temporal/temp_policy.TempPolicy  -- this R1 model-owned re-expression

Tolerances mirror native_policy.py: prediction <=2e-5, loss <=2e-5, scale <=2e-6,
quantized publication delta <=1. A clean pass on all three proves the PyTorch
re-expression is faithful to the native temporal mechanics.
"""
import sys
import ctypes as C
import numpy as np
import torch
from pathlib import Path

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS))
import roots  # noqa: E402  relocation-safe authority resolution

R10B = roots.r10b()
sys.path.insert(0, str(R10B))        # reuse.py, admission_reuse.py (read-only authority)
sys.path.insert(0, str(WS / "src"))  # temporal.temp_policy

# ---- native via ctypes (binding_fixture.so exports the tp_* policy) ----------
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
nmem = (C.c_uint64 * (SIZE // 8))()
assert L.tp_init(nmem, SIZE), "native tp_init"


def ptr(x):
    return x.ctypes.data


# ---- predecessor shadow -----------------------------------------------------
from admission_reuse import AdmissionReuse

shadow = AdmissionReuse()

# ---- this R1 PyTorch re-expression ------------------------------------------
from temporal.temp_policy import TempPolicy

tp = TempPolicy()

# ---- deterministic sequence (sliding window => consistent history shift) ----
N_TICKS = 24
idx = np.arange(512 + N_TICKS)
base = (np.sin(idx / 7.0) + 0.3 * np.sin(idx / 2.3) + 0.05 * idx / 536.0).astype(np.float32)
mid = (np.arange(16) * 0.1).astype(np.float64)
q = np.stack([mid - 0.05, mid, mid + 0.05], axis=1)  # (16,3) lo,mid,hi monotone


def quant(p):
    return int(np.rint(np.clip(p / 3.0, -1.0, 1.0) * 4096))


stats = dict(max_pred=0.0, max_raw=0.0, max_loss=0.0, max_scale=0.0, max_pub=0.0,
             state_checks=0, fallback=0, lineage=0)

for t in range(N_TICKS):
    x = base[t:t + 512]
    fn = L.tp_start(nmem, ptr(x), t, 0)
    fs = shadow.start(x, t, 0)
    ft = tp.start(x, t, 0)
    assert fn in (0, 1), f"native start t={t} -> {fn}"
    assert bool(fn) == bool(fs) == bool(ft), f"start mismatch t={t}: {fn},{fs},{ft}"
    assert bool(fn) == (t % 8 == 0), f"fresh cadence t={t}: {fn}"

    if fn:
        qc = np.ascontiguousarray(q)
        assert L.tp_complete(nmem, ptr(qc)), f"native complete t={t}"
        shadow.complete(q)
        tp.complete(torch.as_tensor(q))

    vn, an, rn = D(), N(), D()
    assert L.tp_predict(nmem, C.byref(vn), C.byref(an), C.byref(rn)), f"native predict t={t}"
    vs, as_, rs = shadow.predict()
    vt, at, rt = tp.predict()

    assert an.value == as_ == at, f"age mismatch t={t}: {an.value},{as_},{at}"
    stats["max_pred"] = max(stats["max_pred"], abs(vn.value - vs), abs(vn.value - vt))
    assert abs(vn.value - vs) <= 2e-5 * max(1.0, abs(vs)), f"pred vs shadow t={t}: {vn.value} vs {vs}"
    assert abs(vn.value - vt) <= 2e-5 * max(1.0, abs(vs)), f"pred vs torch t={t}: {vn.value} vs {vt}"
    if an.value >= 0:
        stats["max_raw"] = max(stats["max_raw"], abs(rn.value - rs), abs(rn.value - rt))
        assert abs(rn.value - rs) <= 2e-5 * max(1.0, abs(rs)), f"raw vs shadow t={t}"
        assert abs(rn.value - rt) <= 2e-5 * max(1.0, abs(rs)), f"raw vs torch t={t}"
        stats["lineage"] += 1
    else:
        stats["fallback"] += 1

    stats["max_pub"] = max(stats["max_pub"], abs(quant(vn.value) - quant(vs)),
                           abs(quant(vn.value) - quant(vt)))
    assert abs(quant(vn.value) - quant(vs)) <= 1 and abs(quant(vn.value) - quant(vt)) <= 1, f"pub t={t}"

    mn = np.empty(12, np.int64)
    lossn = np.empty(5, np.float64)
    qn = np.empty(16, np.float64)
    scn = D()
    assert L.tp_view(nmem, ptr(mn), ptr(lossn), C.byref(scn), ptr(qn)), f"native view t={t}"

    stats["max_loss"] = max(stats["max_loss"], float(np.max(np.abs(lossn - shadow.loss))))
    assert float(np.max(np.abs(lossn - shadow.loss))) <= 2e-5 * max(1.0, float(np.max(np.abs(shadow.loss)))), f"loss vs shadow t={t}"
    e = abs(scn.value - (shadow.scale if shadow.scale is not None else 0.0))
    stats["max_scale"] = max(stats["max_scale"], e)
    assert e <= 2e-6 * max(1.0, abs(shadow.scale or 0.0)), f"scale vs shadow t={t}"

    meta_t, loss_t, scale_t, q_t = tp.view()
    assert list(mn) == meta_t, f"meta mismatch t={t}: native {list(mn)} vs torch {meta_t}"
    assert float(np.max(np.abs(lossn - loss_t.numpy()))) <= 2e-5, f"loss vs torch t={t}"
    assert abs(scn.value - scale_t) <= 2e-6 * max(1.0, abs(scale_t)), f"scale vs torch t={t}"
    stats["state_checks"] += 1

    admitted = (t != 5)  # one deliberate rejection to exercise the reject path
    assert L.tp_finalize(nmem, int(admitted)), f"native finalize t={t}"
    shadow.finalize(bool(admitted))
    tp.finalize(bool(admitted))

# ---- cold-start (no-cache fallback path) differential ----
nmem2 = (C.c_uint64 * (SIZE // 8))()
assert L.tp_init(nmem2, SIZE), "cold native tp_init"
shadow2 = AdmissionReuse()
tp2 = TempPolicy()
x0 = base[0:512]
fn2 = L.tp_start(nmem2, ptr(x0), 0, 0)
fs2 = shadow2.start(x0, 0, 0)
ft2 = tp2.start(x0, 0, 0)
assert bool(fn2) == bool(fs2) == bool(ft2), f"cold start mismatch: {fn2},{fs2},{ft2}"
vn2, an2, rn2 = D(), N(), D()
assert L.tp_predict(nmem2, C.byref(vn2), C.byref(an2), C.byref(rn2)), "cold native predict"
vs2, as2, rs2 = shadow2.predict()
vt2, at2, rt2 = tp2.predict()
assert an2.value == as2 == at2 == -1, f"cold age should be -1: {an2.value},{as2},{at2}"
assert abs(vn2.value - vs2) <= 2e-5 * max(1.0, abs(vs2)), f"cold pred vs shadow: {vn2.value} vs {vs2}"
assert abs(vn2.value - vt2) <= 2e-5 * max(1.0, abs(vs2)), f"cold pred vs torch: {vn2.value} vs {vt2}"
stats["fallback"] += 1

print("TEMP differential qualification PASS (native == shadow == torch)")
print(f"ticks={N_TICKS} state_checks={stats['state_checks']} fallback={stats['fallback']} lineage={stats['lineage']}")
print(f"max_pred_error : {stats['max_pred']:.3e}")
print(f"max_raw_error  : {stats['max_raw']:.3e}")
print(f"max_loss_error : {stats['max_loss']:.3e}")
print(f"max_scale_error: {stats['max_scale']:.3e}")
print(f"max_pub_delta  : {stats['max_pub']}")