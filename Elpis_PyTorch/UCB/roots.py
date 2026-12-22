"""Relocation-safe root resolution for the UCB successor development workspace.

Every external authority is resolved through this module so the workspace keeps
operating after relocation to removable storage (HOLIDAY_DEV_FREEZE section 4):

  1. ``ELPIS_ROOT`` environment variable — the portable project root.
     Dependencies resolve at ``$ELPIS_ROOT/<portable-relative-path>``.
  2. The workspace-local ``dependencies/`` mirror — the same portable-relative
     layout kept inside this workspace, so the workspace is self-contained
     even when only the workspace directory is transferred.
  3. Fail-closed: a clear error naming both candidate paths that were tried.

Runtime interpreters are environment dependencies and are deliberately NOT
duplicated (multi-gigabyte platform-specific venvs):

  ``ELPIS_PY_RUNTIME``  — pinned qualification interpreter
                          (torch 2.8.0+cu128 / Python 3.11.9)
  ``ELPIS_CPY_RUNTIME`` — Chronos CPU-reference interpreter
                          (torch 2.9.1+cpu / Python 3.12.13, with einops)

Nothing here requires Downloads, /home/joe/, network access, or the original
Ouroboros filesystem layout. Predecessor authorities are never modified; this
module only resolves paths to them.
"""
from __future__ import annotations

import os
from pathlib import Path

WS = Path(__file__).resolve().parent          # UCB_OVERNIGHT_20261220
DEPS = WS / "dependencies"                    # portable mirror (ELPIS_ROOT layout)

# Default derivation assumes the canonical nesting:
#   <ELPIS_ROOT>/Elpis_PyTorch/UCB_OVERNIGHT_20261220/roots.py
_DEFAULT_ROOT = WS.parents[1]

# Portable-relative dependency paths. A USB snapshot carries these under
# ELPIS_ROOT; the local mirror carries the same layout under dependencies/.
OODA_REL = "Elpis_PyTorch/OODA"
TOWER_REL = "Elpis_PyTorch/Tower"
PREFIX8_REL = ("Elpis_Experiments/ELPIS_AAC_DEV/research/"
               "HARP_R8B_QUERY_ALIGNED_HIERARCHY_20261216T141704Z.ha6p0ca3/prefix8.pt")
R10B_REL = "Elpis_Experiments/TBCC/research/TBCC_R10B_20261214T135923Z.cqYPSR"
SCIFACT_REL = "Elpis_PyTorch/DEV/asymmetric/GROUND3/datasets/scifact.zip"
SOPHONTIC_REL = "models/Sophontic_AI/DEV/SOPHONTIC_P2C3E_20261214T141257Z.czqnu3c3"
CHRONOS_REL = "models/Chronos3"
CHRONOS_MODEL_REL = "models/Chronos3/chronos-3-tiny"
CHRONOS_NATIVE_REL = "models/Chronos3/research/TEMP_R2A_20261212T144126Z.3XyDvz"
CHRONOS_ACQ_REL = "models/Chronos3/acquisition"
PY_RUNTIME_REL = "models/Sophontic_AI/runtime/torch28-cu128-uy3gy4rv/bin/python"
CPY_RUNTIME_REL = "models/Chronos3/runtime/cpu-reference/bin/python"


def elpis_root() -> Path:
    """The portable project root (ELPIS_ROOT env, else canonical derivation)."""
    env = os.environ.get("ELPIS_ROOT")
    return Path(env).resolve() if env else _DEFAULT_ROOT


def dep(relative: str, *, required: bool = True) -> Path:
    """Resolve a portable-relative path: ELPIS_ROOT first, then the mirror."""
    primary = elpis_root() / relative
    if primary.exists():
        return primary
    mirror = DEPS / relative
    if mirror.exists():
        return mirror
    if required:
        raise FileNotFoundError(
            f"missing required dependency '{relative}'; tried {primary} and "
            f"{mirror}. Set ELPIS_ROOT to the portable project root, or "
            f"populate the workspace dependencies/ mirror.")
    return mirror


# ---- named authorities -------------------------------------------------------

def ooda_root() -> Path:
    """Canonical OODA root (CHECKPOINTS.json + checkpoints/ + src/)."""
    return dep(OODA_REL)


def ooda_src() -> Path:
    """Native elpis_ooda reference package (checkpoint loading authority)."""
    return dep(OODA_REL + "/src")


def ooda_dev_src() -> Path:
    """Consolidated ooda_dev candidate (qualified OODASession/OODAModel)."""
    return dep(OODA_REL + "/Hermes/src")


def tower_src() -> Path:
    """elpis_tower components (dependency of elpis_ooda)."""
    return dep(TOWER_REL + "/src")


def prefix8() -> Path:
    """HARP prefix8 weights (SHA-pinned by ooda_dev.checkpoint)."""
    return dep(PREFIX8_REL)


def r10b() -> Path:
    """TBCC R10B native temporal authority (binding_fixture.so, C sources,
    reuse.py / admission_reuse.py; also carries the chx.c/chx.h CHX seam)."""
    return dep(R10B_REL)


def scifact() -> Path:
    """SciFact corpus archive used by the W5C4D4 accounting experiments."""
    return dep(SCIFACT_REL)


def sophontic_authority() -> Path:
    """Recovered Sophontic geometry authority (SOPHONTIC_P2C3E)."""
    return dep(SOPHONTIC_REL)


def chronos_root() -> Path:
    return dep(CHRONOS_REL)


def chronos_model() -> Path:
    """SHA-pinned Chronos3-tiny checkpoint directory."""
    return dep(CHRONOS_MODEL_REL)


def chronos_native() -> Path:
    """elpis_temporal_native model-architecture source (TEMP_R2A)."""
    return dep(CHRONOS_NATIVE_REL)


def chronos_acquisition() -> Path:
    """Checkpoint acquisition provenance (revisions, tensor inventory)."""
    return dep(CHRONOS_ACQ_REL)


# ---- runtime interpreters (environment dependencies) -------------------------

def _runtime_path(env_var: str, relative: str, label: str) -> Path:
    env = os.environ.get(env_var)
    if env:
        p = Path(env)
        if not p.exists():
            raise FileNotFoundError(f"{env_var}={env} does not exist ({label})")
        return p
    candidate = dep(relative, required=False)
    if not candidate.exists():
        raise FileNotFoundError(
            f"{label} not available: set {env_var} to an interpreter, or place "
            f"the runtime under $ELPIS_ROOT/{relative} (tried "
            f"{elpis_root() / relative} and {DEPS / relative}).")
    return candidate


def py_runtime() -> Path:
    """Pinned qualification interpreter (torch 2.8.0+cu128 / py3.11.9)."""
    return _runtime_path("ELPIS_PY_RUNTIME", PY_RUNTIME_REL,
                         "pinned qualification interpreter")


def cpy_runtime() -> Path:
    """Chronos CPU-reference interpreter (torch 2.9.1+cpu / py3.12.13)."""
    return _runtime_path("ELPIS_CPY_RUNTIME", CPY_RUNTIME_REL,
                         "Chronos CPU-reference interpreter")
