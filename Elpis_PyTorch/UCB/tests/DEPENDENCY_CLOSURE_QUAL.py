"""Dependency-closure qualification (HOLIDAY_DEV_FREEZE section 5).

Establishes, fail-closed:
  * every named authority resolves through roots (ELPIS_ROOT or the mirror)
  * SHA-256 pins of the critical weight/corpus artifacts
  * CHECKPOINTS.json consistency with the checkpoint file
  * import closure of the external packages (elpis_ooda, ooda_dev, elpis_tower)
  * ooda_dev pin constants agree with the artifacts on disk
  * the recovered Sophontic authority carries its mathematical sources and
    authoritative symbols
  * the R10B native TEMP authority carries its binding fixture (loadable,
    exporting the tp_* policy) and its C sources incl. the CHX seam
  * runtime availability (this interpreter; CPY for the Chronos consumers)
  * offline discipline of the Chronos consumers
  * the workspace dependencies/ mirror is self-contained for key artifacts

Dependency closure is NOT cognitive qualification: it proves the consolidated
tree can locate, pin and import its authorities after relocation. It does not
claim complete cognitive qualification.
"""
from __future__ import annotations

import ctypes as C
import hashlib
import json
import subprocess
import sys
from pathlib import Path

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS))
import roots  # noqa: E402  relocation-safe authority resolution

# Pins documented by ooda_dev.checkpoint / CHRONOS_QUAL / W5C4D4 experiments.
PIN_PREFIX8 = "534a91836b1bf2afd2106947f0fa689e2df6a8e873ecde01894ef02b3d020457"
PIN_R4A = "6f59e37af82657f8d59410b38f1558a8120fea251fd14c8c2078771b57508482"
PIN_SCIFACT = "536e14446a0ba56ed1398ab1055f39fe852686ecad24a6306c80c490fa8e0165"
PIN_CHRONOS_MODEL = "cb2bcc4c3fdd82bf1a76c19f1265c2eea42eb0639f010239e5f35bd9417ed582"
PIN_CHRONOS_CONFIG = "987951c221b210544209b1a5bf35dd7406f5eb5923d92a796c1667fcd9e383d5"

# Authoritative source symbols recovered from SOPHONTIC_P2C3E/semantic_train.py.
SOPHONTIC_SYMBOLS = (
    "advance", "address_key", "addressed_advance", "orthogonal_keys",
    "project", "infer_key_axis", "possible_mask", "derived_address",
    "TypedBank", "conditioned_forward", "CarrierAuthority", "carrier_forward",
)

R10B_TP_SYMBOLS = ("tp_bytes", "tp_align", "tp_init", "tp_start", "tp_complete",
                   "tp_predict", "tp_finalize", "tp_view")

nchecks = 0
fails: list[str] = []


def check(name, cond):
    global nchecks
    nchecks += 1
    if not cond:
        fails.append(name)
        print(f"[FAIL] {name}")
    return bool(cond)


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    # ---- 1. authority resolution (roots.dep is itself fail-closed) ----------
    auth = {
        "ooda_root": roots.ooda_root(),
        "ooda_src": roots.ooda_src(),
        "ooda_dev_src": roots.ooda_dev_src(),
        "tower_src": roots.tower_src(),
        "prefix8": roots.prefix8(),
        "r10b": roots.r10b(),
        "scifact": roots.scifact(),
        "sophontic_authority": roots.sophontic_authority(),
        "chronos_root": roots.chronos_root(),
        "chronos_model": roots.chronos_model(),
        "chronos_native": roots.chronos_native(),
        "chronos_acquisition": roots.chronos_acquisition(),
    }
    for name, p in auth.items():
        check(f"authority resolves: {name}", p.is_dir() or p.is_file())

    # ---- 2. SHA-256 pins of the critical artifacts --------------------------
    check("prefix8 pin", sha(auth["prefix8"]) == PIN_PREFIX8)
    r4a = auth["ooda_root"] / "checkpoints" / "r4a_unified.pt"
    check("r4a_unified checkpoint present", r4a.is_file())
    if r4a.is_file():
        check("r4a_unified pin", sha(r4a) == PIN_R4A)
    check("scifact pin", sha(auth["scifact"]) == PIN_SCIFACT)
    model_sf = auth["chronos_model"] / "model.safetensors"
    model_cfg = auth["chronos_model"] / "config.json"
    check("chronos model.safetensors present", model_sf.is_file())
    check("chronos config.json present", model_cfg.is_file())
    if model_sf.is_file():
        check("chronos model pin", sha(model_sf) == PIN_CHRONOS_MODEL)
    if model_cfg.is_file():
        check("chronos config pin", sha(model_cfg) == PIN_CHRONOS_CONFIG)

    # ---- 3. CHECKPOINTS.json consistency ------------------------------------
    cps_path = auth["ooda_root"] / "CHECKPOINTS.json"
    check("CHECKPOINTS.json present", cps_path.is_file())
    if cps_path.is_file():
        cps = json.loads(cps_path.read_text())
        check("CHECKPOINTS.json lists r4a_unified", "r4a_unified" in cps)
        check("CHECKPOINTS.json sha matches artifact",
              cps.get("r4a_unified", {}).get("sha256") == PIN_R4A)

    # ---- 4. import closure of the external packages -------------------------
    sys.path.insert(0, str(auth["ooda_src"]))
    sys.path.insert(0, str(auth["ooda_dev_src"]))
    sys.path.insert(0, str(auth["tower_src"]))
    try:
        import elpis_ooda  # noqa: F401
        import elpis_ooda.checkpoint  # noqa: F401
        check("elpis_ooda imports", True)
    except Exception as e:
        check(f"elpis_ooda imports ({e})", False)
    try:
        import elpis_tower  # noqa: F401
        check("elpis_tower imports", True)
    except Exception as e:
        check(f"elpis_tower imports ({e})", False)
    try:
        import ooda_dev
        import ooda_dev.checkpoint as odc
        check("ooda_dev imports", True)
        check("ooda_dev exposes open_model", callable(getattr(ooda_dev, "open_model", None)))
        check("ooda_dev PREFIX8 pin constant agrees", odc.PREFIX8_SHA256 == PIN_PREFIX8)
        check("ooda_dev R4A pin constant agrees", odc.R4A_FILE_SHA256 == PIN_R4A)
    except Exception as e:
        check(f"ooda_dev imports ({e})", False)

    # ---- 5. Sophontic authority: mathematical sources -----------------------
    sop = auth["sophontic_authority"]
    for rel in ("semantic_train.py", "apra_contract.py.txt", "manifest.json",
                "report.json"):
        check(f"sophontic authority source: {rel}", (sop / rel).is_file())
    sem_path = sop / "semantic_train.py"
    if sem_path.is_file():
        sem = sem_path.read_text(errors="replace")
        missing = [s for s in SOPHONTIC_SYMBOLS if s not in sem]
        check("sophontic authoritative symbols present in semantic_train.py",
              not missing)
        if missing:
            print(f"        missing symbols: {missing}")

    # ---- 6. R10B native TEMP authority --------------------------------------
    r10 = auth["r10b"]
    for rel in ("binding_fixture.so", "temporal_policy.c", "temporal_policy_simd.c",
                "chx.c", "chx.h", "reuse.py", "admission_reuse.py", "SHA256SUMS"):
        check(f"R10B native authority: {rel}", (r10 / rel).is_file())
    so = r10 / "binding_fixture.so"
    if so.is_file():
        try:
            lib = C.CDLL(str(so))
            check("R10B binding_fixture.so exports tp_* policy",
                  all(hasattr(lib, n) for n in R10B_TP_SYMBOLS))
        except OSError as e:
            check(f"R10B binding_fixture.so loads ({e})", False)

    # ---- 7. runtime availability --------------------------------------------
    import torch
    check("qualification interpreter imports torch", True)
    check("qualification interpreter is the pinned Python series (3.11)",
          sys.version_info[:2] == (3, 11))
    check("qualification interpreter torch is the pinned 2.8 series",
          torch.__version__.startswith("2.8."))
    print(f"        PY: python {sys.version.split()[0]} / torch {torch.__version__}")
    try:
        cpy = roots.cpy_runtime()
        check("CPY runtime resolves", cpy.is_file())
        r = subprocess.run(
            [str(cpy), "-c",
             "import torch, einops, safetensors, numpy as np;"
             "print(torch.__version__, np.__version__)"],
            capture_output=True, text=True, timeout=180)
        check("CPY runtime imports Chronos dependencies "
              "(torch/einops/safetensors/numpy)", r.returncode == 0)
        if r.returncode == 0:
            print(f"        CPY: {r.stdout.strip()}")
        else:
            print(f"        CPY stderr: {r.stderr.strip()[:200]}")
    except FileNotFoundError as e:
        check(f"CPY runtime resolves ({e})", False)

    # ---- 8. offline discipline of the Chronos consumers ---------------------
    for rel in ("tests/CHRONOS_QUAL.py", "benchmarks/CHRONOS_BENCH.py"):
        src = (WS / rel).read_text()
        check(f"offline discipline in {rel}",
              "HF_HUB_OFFLINE" in src and "TRANSFORMERS_OFFLINE" in src)

    # ---- 9. workspace mirror self-containment -------------------------------
    deps = WS / "dependencies"
    check("dependencies mirror present", deps.is_dir())
    check("mirror carries prefix8", (deps / roots.PREFIX8_REL).is_file())
    check("mirror carries r4a checkpoint",
          (deps / "Elpis_PyTorch/OODA/checkpoints/r4a_unified.pt").is_file())
    check("mirror carries scifact", (deps / roots.SCIFACT_REL).is_file())
    check("mirror carries chronos model",
          (deps / roots.CHRONOS_MODEL_REL / "model.safetensors").is_file())
    check("mirror carries R10B authority",
          (deps / roots.R10B_REL / "binding_fixture.so").is_file())
    check("mirror carries sophontic authority",
          (deps / roots.SOPHONTIC_REL / "semantic_train.py").is_file())

    receipt = dict(
        objective="dependency closure (HOLIDAY_DEV_FREEZE section 5)",
        scope="dependency closure only — NOT cognitive qualification",
        elpis_root=str(roots.elpis_root()),
        pins=dict(prefix8=PIN_PREFIX8, r4a_unified=PIN_R4A,
                  scifact=PIN_SCIFACT, chronos_model=PIN_CHRONOS_MODEL,
                  chronos_config=PIN_CHRONOS_CONFIG),
        runtime=dict(python=sys.version.split()[0], torch=torch.__version__),
        checks=nchecks, failures=fails,
        pass_=not fails,
    )
    out = WS / "reports" / "DEPENDENCY_CLOSURE_RECEIPT.json"
    out.write_text(json.dumps(receipt, indent=2))
    print(f"\nDEPENDENCY CLOSURE: {nchecks} checks, {len(fails)} failures")
    if fails:
        print("FAILURES:", fails)
        return 1
    print("receipt:", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
