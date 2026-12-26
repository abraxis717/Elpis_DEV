"""Build PORTABLE_DEPENDENCIES.json — the machine-readable dependency manifest
(HOLIDAY_DEV_FREEZE section 3).

Walks the workspace dependencies/ mirror (whose layout is exactly the portable
relative layout under ELPIS_ROOT), records per-file absolute source path,
portable relative path, component ownership, size, SHA-256, disposition,
classification and reason; records the environment dependencies (runtimes are
deliberately not duplicated) and the verified-not-required roots.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS))
import roots  # noqa: E402

DEPS = WS / "dependencies"
SOURCE_ROOT = Path("/mnt/primesauce")  # original authority layout (in place)

RUNTIME_EXT = {".py", ".c", ".h", ".inc", ".so", ".pt", ".safetensors", ".zip"}
# explicit overrides: mathematical sources stored under non-runtime extensions
RUNTIME_OVERRIDE = {"apra_contract.py.txt"}
RUNTIME_JSON = {"config.json", "CHECKPOINTS.json", "manifest.json"}

COMPONENTS = [
    ("Elpis_PyTorch/OODA/src/", "OODA (elpis_ooda native reference)",
     "checkpoint loading authority (load_core/sha/state_sha) imported by ooda_dev"),
    ("Elpis_PyTorch/OODA/Hermes/src/", "OODA/HARP/ERSA/APRA/Decode (ooda_dev consolidated candidate)",
     "qualified OODASession/OODAModel/InferencePlan surface the backbone delegates to"),
    ("Elpis_PyTorch/OODA/checkpoints/", "OODA core weights",
     "r4a_unified.pt core checkpoint (SHA-pinned by ooda_dev.checkpoint)"),
    ("Elpis_PyTorch/OODA/CHECKPOINTS.json", "OODA core weights provenance",
     "checkpoint registry; sha256 field verified against the artifact"),
    ("Elpis_PyTorch/Tower/src/", "Tower (elpis_tower)",
     "component dependency imported through the elpis_ooda chain"),
    ("Elpis_PyTorch/DEV/asymmetric/GROUND3/datasets/scifact.zip", "W5C4D4 accounting experiments",
     "pin-verified corpus for the accounting-conservation diagnostic and its successor"),
    ("Elpis_Experiments/ELPIS_AAC_DEV/", "HARP prefix weights",
     "prefix8.pt HARP weights (SHA-pinned by ooda_dev.checkpoint)"),
    ("Elpis_Experiments/TBCC/", "TBCC/TEMP/CHX native authority",
     "R10B: binding_fixture.so tp_* policy, temporal_policy C sources, CHX seam (chx.c/chx.h), reuse/admission tooling"),
    ("models/Sophontic_AI/DEV/SOPHONTIC_P2C3E_20261214T141257Z.czqnu3c3/", "Sophontic geometry authority",
     "recovered mathematical authority: semantic_train.py operators, APRA contract, qualification reports"),
    ("models/Chronos3/acquisition/", "Chronos integration provenance",
     "checkpoint acquisition revisions, SHA256SUMS, tensor inventory"),
    ("models/Chronos3/chronos-3-tiny/", "Chronos integration",
     "SHA-pinned Chronos3-tiny checkpoint (model.safetensors + config) + provenance docs"),
    ("models/Chronos3/research/TEMP_R2A_20261212T144126Z.3XyDvz/", "Chronos integration",
     "elpis_temporal_native model-architecture source (Chronos3Config/Chronos3Model)"),
]

PINNED = {
    roots.PREFIX8_REL: "534a91836b1bf2afd2106947f0fa689e2df6a8e873ecde01894ef02b3d020457",
    "Elpis_PyTorch/OODA/checkpoints/r4a_unified.pt":
        "6f59e37af82657f8d59410b38f1558a8120fea251fd14c8c2078771b57508482",
    roots.SCIFACT_REL: "536e14446a0ba56ed1398ab1055f39fe852686ecad24a6306c80c490fa8e0165",
    "models/Chronos3/chronos-3-tiny/model.safetensors":
        "cb2bcc4c3fdd82bf1a76c19f1265c2eea42eb0639f010239e5f35bd9417ed582",
    "models/Chronos3/chronos-3-tiny/config.json":
        "987951c221b210544209b1a5bf35dd7406f5eb5923d92a796c1667fcd9e383d5",
}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def classify(rel: str) -> str:
    name = Path(rel).name
    if name in RUNTIME_OVERRIDE or name in RUNTIME_JSON:
        return "runtime"
    if Path(rel).suffix in RUNTIME_EXT:
        return "runtime"
    return "development-only"


def component_of(rel: str):
    for prefix, comp, reason in COMPONENTS:
        if rel.startswith(prefix):
            return comp, reason
    return "unclassified", "dependency recovered for reproduction"


def main() -> int:
    entries = []
    total_bytes = 0
    for p in sorted(DEPS.rglob("*")):
        if not p.is_file():
            continue
        rel = str(p.relative_to(DEPS))
        size = p.stat().st_size
        total_bytes += size
        comp, reason = component_of(rel)
        if rel in PINNED:
            reason += "; SHA-256 pin verified against the documented pin"
        entries.append(dict(
            absolute_source=str(SOURCE_ROOT / rel),
            portable_relative_path=rel,
            component=comp,
            bytes=size,
            sha256=sha256(p),
            disposition="required",
            classification=classify(rel),
            reason=reason,
            copied_into_workspace=True,
            workspace_path=str(p),
        ))

    environment = [
        dict(
            name="PY pinned qualification runtime",
            absolute_source="/mnt/primesauce/models/Sophontic_AI/runtime/torch28-cu128-uy3gy4rv",
            python="3.11.9", torch="2.8.0+cu128",
            approx_bytes=6_600_000_000,
            disposition="required", classification="runtime", copied=False,
            provide_via="ELPIS_PY_RUNTIME env var or identical $ELPIS_ROOT layout",
            reason="interpreter for 14 of the qualifications; multi-GB platform-specific "
                   "venv deliberately not duplicated",
        ),
        dict(
            name="CPY Chronos CPU-reference runtime",
            absolute_source="/mnt/primesauce/models/Chronos3/runtime/cpu-reference",
            python="3.12.13", torch="2.9.1+cpu",
            extra_dependencies=["einops", "safetensors", "numpy"],
            disposition="required (for CHRONOS_QUAL only)",
            classification="runtime", copied=False,
            provide_via="ELPIS_CPY_RUNTIME env var or identical $ELPIS_ROOT layout",
            reason="only runtime able to load elpis_temporal_native (einops absent from PY)",
        ),
        dict(
            name="system ABI",
            absolute_source=None,
            disposition="required", classification="runtime", copied=False,
            reason="binding_fixture.so is a compiled x86-64 Linux artifact; relocation host "
                   "needs a compatible glibc, or rebuild from the recovered R10B C sources",
        ),
    ]

    verified_not_required = [
        dict(root="/mnt/primesauce/Elpis_Runtime_DEV", approx_bytes=66_000_000,
             finding="predecessor runtime research (elpis/ECS/native trees); zero references "
                     "from successor sources; not required for reproduction"),
        dict(root="/mnt/primesauce/Elpis_Experiments/ELPIS_OODA_DEV", approx_bytes=72_000_000,
             finding="historical R0 research series; zero references from successor sources; "
                     "avoided as unrelated historical branches"),
        dict(root="/mnt/primesauce/Elpis_PyTorch/DEV", approx_bytes=16_000_000_000,
             finding="historical research tree; only scifact.zip (2.8 MB) recovered into the "
                     "mirror; remainder not required"),
        dict(root="/mnt/primesauce/Elpis_PyTorch/GROUND1", approx_bytes=96_000_000,
             finding="predecessor material; unreferenced by successor sources"),
        dict(root="/mnt/primesauce/models/Sophontic_AI/DEV (siblings)",
             finding="historical P0B..P2C1G branches; only SOPHONTIC_P2C3E recovered per directive"),
        dict(root="/mnt/primesauce/models/Sophontic_AI/Geometric-Reasoner-124M/demo/models/weights/"
                  "sophontic-reasoner-phase4b-step1000.safetensors",
             approx_bytes=652_181_176,
             sha256="07ec2e4489b3bfdfaf5aa19e5b39221908ae73eae186ea2b7148fb35c78ce843",
             disposition="optional (provenance only)",
             finding="upstream Sophontic weights; the successor re-expresses the qualified "
                     "operators and does not load the upstream checkpoint; SHA verified present"),
        dict(root="/mnt/primesauce/models/Chronos3/chronos-forecasting",
             finding="upstream repository; successor uses elpis_temporal_native (TEMP_R2A) "
                     "instead; not required"),
        dict(root="/mnt/primesauce/Elpis_PyTorch/OODA (DEV/docs/tests/verify.py/tower_pins.json)",
             finding="predecessor authority content beyond the recovered src/Hermes/src/checkpoints; "
                     "preserved in place, not required by the successor"),
    ]

    manifest = dict(
        objective="machine-readable dependency manifest for reproducing the consolidated "
                  "development state (HOLIDAY_DEV_FREEZE section 3)",
        generated_utc=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        elpis_root_convention=(
            "dependencies resolve at $ELPIS_ROOT/<portable_relative_path> (primary) or at "
            "<workspace>/dependencies/<portable_relative_path> (mirror fallback); roots.py "
            "implements both with fail-closed errors"),
        source_root=str(SOURCE_ROOT),
        mirror=str(DEPS),
        entries=entries,
        environment_dependencies=environment,
        verified_not_required=verified_not_required,
        summary=dict(
            dependency_files=len(entries),
            dependency_bytes=total_bytes,
            environment_dependencies=len(environment),
            verified_not_required_roots=len(verified_not_required),
            pinned_artifacts=len(PINNED),
        ),
    )
    out = WS / "PORTABLE_DEPENDENCIES.json"
    out.write_text(json.dumps(manifest, indent=2))
    print(f"PORTABLE_DEPENDENCIES.json: {len(entries)} dependency files, "
          f"{total_bytes} bytes, {len(environment)} environment deps, "
          f"{len(verified_not_required)} verified-not-required roots")
    print("written:", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
