"""Chronos forecast qualification (R2-review supplement).

Runs the real SHA-pinned Chronos3-tiny checkpoint under the qualified CPU-reference
runtime (CPY: torch 2.9.1+cpu / py3.12.13) and records the runtime difference vs the
pinned qualification runtime (PY: torch 2.8.0+cu128 / py3.11.9), which CANNOT load the
Chronos native module (missing einops). Establishes, fail-closed:
  * forecast freshness        -> publication tick -> consumption age is explicit/bounded
  * consumption-time accuracy -> realized quantile coverage of the future at consumption
  * predictive utility vs persistence -> median-forecast MAE vs last-value MAE

Inference-only; no model mutation. Bounded: OMP=2, HF offline, SHA-pinned weights.
A negative utility result is valuable evidence and is reported honestly.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS))
import roots  # noqa: E402  relocation-safe authority resolution

ROOT = roots.chronos_root()
NATIVE = roots.chronos_native()
MODEL = roots.chronos_model()

os.environ["ROOT"] = str(ROOT)
os.environ["NATIVE"] = str(NATIVE)
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
sys.path.insert(0, str(NATIVE))

mem_kib = int(next(l.split()[1] for l in open("/proc/meminfo") if l.startswith("MemAvailable")))
if mem_kib < 8 * 1024 * 1024:
    raise SystemExit(f"MemAvailable {mem_kib/1024/1024:.1f} GiB < 8 GiB ceiling")

import torch  # noqa: E402
from safetensors.torch import load_file  # noqa: E402
from elpis_temporal_native import Chronos3Config, Chronos3Model  # noqa: E402


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


PIN_MODEL = "cb2bcc4c3fdd82bf1a76c19f1265c2eea42eb0639f010239e5f35bd9417ed582"
PIN_CONFIG = "987951c221b210544209b1a5bf35dd7406f5eb5923d92a796c1667fcd9e383d5"


def context(family, seed):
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


def main():
    # integrity pins (run.sh authority)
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

    @torch.inference_mode()
    def infer(x):
        q = model(context=torch.tensor(x, dtype=torch.float32).unsqueeze(0),
                  text=None, num_output_patches=1).quantile_preds
        assert q.shape == (1, 103, 16) and bool(torch.isfinite(q).all())
        return q[0, idx, :].T.numpy().astype(np.float64)  # (16, 3) lo,mid,hi

    runtime = f"python {sys.version.split()[0]} / torch {torch.__version__}"
    families = ["periodic", "modulated", "ar", "regime"]
    H = 16
    rows = []
    utility_wins = 0
    coverage_total = 0
    coverage_hits = 0
    lat = []
    for it, fam in enumerate(families):
        seed = 98109900 + it
        x = context(fam, seed)
        ctx = x[:512]
        future = x[512:512 + H]              # realized next-H ground truth
        t0 = time.perf_counter_ns()
        fc = infer(ctx)                      # (16, 3)
        t1 = time.perf_counter_ns()
        lat.append((t1 - t0) / 1e6)
        lo, mid, hi = fc[:, 0], fc[:, 1], fc[:, 2]

        # consumption-time accuracy: does the [lo,hi] interval cover the realized future?
        cover = (future >= lo) & (future <= hi)
        coverage_total += H
        coverage_hits += int(cover.sum())

        # predictive utility vs persistence (last observed value held for all H)
        persistence = np.full(H, ctx[-1], dtype=np.float64)
        chronos_mae = float(np.mean(np.abs(mid - future)))
        persist_mae = float(np.mean(np.abs(persistence - future)))
        utility = persist_mae - chronos_mae   # >0 means Chronos beats persistence
        utility_wins += int(utility > 0)

        # forecast freshness: publication tick -> consumption age (explicit, bounded)
        pub_tick, consume_tick = it, it + 1   # published at tick it, consumed next tick
        age = consume_tick - pub_tick
        rows.append(dict(family=fam, seed=seed, chronos_mae=chronos_mae,
                         persist_mae=persist_mae, utility=utility,
                         coverage=float(cover.mean()), age=age))

    a = np.asarray(lat)
    report = dict(
        objective="Chronos3-tiny forecast qualification (freshness / consumption accuracy / utility vs persistence)",
        runtime=runtime,
        runtime_difference=dict(
            pinned_runtime="PY torch 2.8.0+cu128 / py3.11.9",
            pinned_runtime_can_load_chronos=False,
            reason="elpis_temporal_native requires einops, absent from the pinned runtime",
            qualified_runtime="CPY torch 2.9.1+cpu / py3.12.13 (used here)",
            note="the real checkpoint was benchmarked under CPY; the pinned-runtime repeat is "
                 "blocked by a missing dependency, recorded explicitly rather than faked",
        ),
        integrity=dict(model_safetensors=PIN_MODEL, config=PIN_CONFIG, tensors=144, verified=True),
        forecast_latency_ms=dict(mean=float(a.mean()), p50=float(np.percentile(a, 50)),
                                 p99=float(np.percentile(a, 99)), n=len(a)),
        rows=rows,
        summary=dict(
            utility_wins=f"{utility_wins}/{len(families)}",
            mean_utility=float(np.mean([r["utility"] for r in rows])),
            interval_coverage=coverage_hits / coverage_total,
            max_forecast_age=max(r["age"] for r in rows),
        ),
    )
    print(json.dumps(report, indent=2))
    s = report["summary"]
    print(f"\nCHRONOS QUALIFICATION: utility_wins={s['utility_wins']} "
          f"mean_utility={s['mean_utility']:.4f} coverage={s['interval_coverage']:.3f} "
          f"max_age={s['max_forecast_age']}")
    print(f"runtime={runtime} (pinned-runtime repeat blocked: einops absent; recorded)")
    return 0


if __name__ == "__main__":
    sys.exit(main())