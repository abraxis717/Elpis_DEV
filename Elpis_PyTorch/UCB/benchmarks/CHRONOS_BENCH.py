"""Chronos3 checkpoint profiling + forecasting benchmark (R1/P1.3).

Loads the frozen Chronos3-tiny forecaster directly via elpis_temporal_native on
the CPU-reference runtime (torch 2.9.1+cpu, CPU-only), verifies model/config
integrity against the run.sh SHA pins, and measures forecasting latency plus the
quantile/horizon structure. Inference-only; no model mutation. Bounded: OMP=2,
HF offline, requires >=8 GiB MemAvailable before loading.
"""
import os
import sys
import json
import time
import hashlib
import numpy as np
from pathlib import Path

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS))
import roots  # noqa: E402  relocation-safe authority resolution

ROOT = roots.chronos_root()
NATIVE = roots.chronos_native()
MODEL = roots.chronos_model()

# Environment + resource ceilings (run.sh authority).
os.environ["ROOT"] = str(ROOT)
os.environ["NATIVE"] = str(NATIVE)
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
sys.path.insert(0, str(NATIVE))  # elpis_temporal_native

mem_kib = int(next(l.split()[1] for l in open("/proc/meminfo") if l.startswith("MemAvailable")))
assert mem_kib >= 8 * 1024 * 1024, f"MemAvailable {mem_kib/1024/1024:.1f} GiB < 8 GiB ceiling"

import torch
from safetensors.torch import load_file
from elpis_temporal_native import Chronos3Config, Chronos3Model


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# Integrity pins (run.sh authority).
PIN_MODEL = "cb2bcc4c3fdd82bf1a76c19f1265c2eea42eb0639f010239e5f35bd9417ed582"
PIN_CONFIG = "987951c221b210544209b1a5bf35dd7406f5eb5923d92a796c1667fcd9e383d5"
assert sha(MODEL / "model.safetensors") == PIN_MODEL, "model.safetensors pin mismatch"
assert sha(MODEL / "config.json") == PIN_CONFIG, "config.json pin mismatch"

cfg = json.loads((MODEL / "config.json").read_text())
model = Chronos3Model(Chronos3Config.from_dict(cfg)).float().cpu()
w = load_file(str(MODEL / "model.safetensors"), device="cpu")
assert len(w) == 144 and set(w) == set(model.state_dict()), "tensor inventory mismatch"
model.load_state_dict(w, strict=True)
del w
model.eval().requires_grad_(False)

idx = [cfg["chronos_config"]["quantiles"].index(q) for q in (0.1, 0.5, 0.9)]


def context(family, seed):
    """Deterministic forecaster inputs (predecessor temp_loader.context)."""
    r = np.random.default_rng(seed)
    t = np.arange(512 + 64 + 16)
    noise = r.normal(0, .15, len(t))
    phase = r.uniform(0, 6.28)
    period = r.uniform(17, 51)
    base = np.sin(2 * np.pi * t / period + phase)
    if family == "periodic":
        y = base + .35 * np.sin(4 * np.pi * t / period + phase) + noise
    elif family == "modulated":
        y = (.7 + .3 * np.sin(t / 67 + phase)) * np.sin(2 * np.pi * t / period + 1.4 * np.sin(t / 83)) + noise
    elif family == "ar":
        y = np.zeros(len(t))
        e = r.normal(0, .25, len(t))
        for i in range(1, len(t)):
            y[i] = .93 * y[i - 1] + e[i]
    else:
        y = .65 * base + np.repeat(r.uniform(-1.3, 1.3, 13), 48)[:len(t)] + noise
    y = (y - y[:512].mean()) / max(.1, y[:512].std())
    return y.astype("<f4")


@torch.inference_mode()
def infer(x):
    q = model(context=torch.tensor(x, dtype=torch.float32).unsqueeze(0),
              text=None, num_output_patches=1).quantile_preds
    assert q.shape == (1, 103, 16) and bool(torch.isfinite(q).all()) and bool((q.diff(dim=1) >= 0).all())
    return q[0, idx, :].T.numpy().astype(np.float64)


WARMUP, N_ITER = 4, 24
lat, shapes = [], set()
for it in range(WARMUP + N_ITER):
    fam = ["periodic", "modulated", "ar", "regime"][it % 4]
    x = context(fam, 98109900 + it)
    t0 = time.perf_counter_ns()
    q = infer(x[:512])
    t1 = time.perf_counter_ns()
    if it >= WARMUP:
        lat.append((t1 - t0) / 1e6)
    shapes.add(tuple(q.shape))

a = np.asarray(lat)
report = dict(
    objective="Chronos3-tiny forecasting benchmark (P1.3)",
    model="chronos-3-tiny (frozen, inference-only)",
    integrity=dict(model_safetensors=PIN_MODEL, config=PIN_CONFIG, verified=True, tensors=144),
    runtime=f"python {sys.version.split()[0]} / torch {torch.__version__}",
    mem_available_gib=round(mem_kib / 1024 / 1024, 1),
    warmup=WARMUP, n_iter=N_ITER,
    infer_shapes=sorted(str(s) for s in shapes),
    latency_ms=dict(mean=float(a.mean()), p50=float(np.percentile(a, 50)),
                    p99=float(np.percentile(a, 99)), min=float(a.min()), max=float(a.max())),
    structure="quantile_preds (batch,103,16); selects quantiles .1/.5/.9 -> (16,3)",
    families=["periodic", "modulated", "ar", "regime"],
)
print(json.dumps(report, indent=1))
(WS / "reports" / "CHRONOS_BENCH.json").write_text(json.dumps(report, indent=1))
print("wrote reports/CHRONOS_BENCH.json")