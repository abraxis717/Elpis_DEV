"""External asset resolution: explicit, pinned, and fail-closed.

The public repository excludes weights, corpora and native binaries. Every such
asset is declared here with its SHA-256 pin and the capability categories that
need it. ``resolve`` returns a verified path or raises; it never substitutes an
unpinned file, never falls back to fresh initialization on your behalf, and a
pin mismatch is an error rather than a reason to try the next location.

Search order: the ``root`` argument, then ``$ELPIS_ROOT``, then (source
checkouts only) the repository itself and ``UCB/dependencies/``.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

CATEGORIES = ("package_import", "fresh_init", "structural_execution", "numerical_parity",
              "checkpoint_reproduction", "training", "full_qualification")

_R8B = "Elpis_Experiments/ELPIS_AAC_DEV/research/HARP_R8B_QUERY_ALIGNED_HIERARCHY_20261216T141704Z.ha6p0ca3"
_R10B = "Elpis_Experiments/TBCC/research/TBCC_R10B_20261214T135923Z.cqYPSR"
_SOPH = "models/Sophontic_AI/DEV/SOPHONTIC_P2C3E_20261214T141257Z.czqnu3c3"
_CHR = "models/Chronos3"


@dataclass(frozen=True)
class Asset:
    key: str
    relpath: str
    sha256: str
    required_for: tuple
    description: str


def _asset(key, relpath, sha256, required_for, description):
    unknown = set(required_for) - set(CATEGORIES)
    if unknown:
        raise ValueError(f"unknown asset categories {unknown}")
    return Asset(key, relpath, sha256, tuple(required_for), description)


ASSETS = {a.key: a for a in (
    _asset("ooda.checkpoints_manifest", "Elpis_PyTorch/OODA/CHECKPOINTS.json",
           "a330c91ce9493acdbc3fd64520979cb86e00593c61d8ac1789a9251862924696",
           ("checkpoint_reproduction",), "OODA checkpoint manifest (present only in the UCB mirror)"),
    _asset("ooda.r4a_unified", "Elpis_PyTorch/OODA/checkpoints/r4a_unified.pt",
           "6f59e37af82657f8d59410b38f1558a8120fea251fd14c8c2078771b57508482",
           ("checkpoint_reproduction", "full_qualification"), "R4A OODA core weights"),
    _asset("ooda.r4c_one_only", "Elpis_PyTorch/OODA/checkpoints/r4c_one_only.pt",
           "0191d15b069916e536957c067803a397430040e76614e8cf5944419d62429ce6",
           ("checkpoint_reproduction",), "R4C one-hop OODA core weights"),
    _asset("harp.prefix8", f"{_R8B}/prefix8.pt",
           "534a91836b1bf2afd2106947f0fa689e2df6a8e873ecde01894ef02b3d020457",
           ("checkpoint_reproduction", "full_qualification"), "HARP prefix8 weights"),
    _asset("corpus.scifact", "Elpis_PyTorch/DEV/asymmetric/GROUND3/datasets/scifact.zip",
           "536e14446a0ba56ed1398ab1055f39fe852686ecad24a6306c80c490fa8e0165",
           ("full_qualification",), "SciFact corpus used by W5C4D4 accounting"),
    _asset("chronos.model", f"{_CHR}/chronos-3-tiny/model.safetensors",
           "cb2bcc4c3fdd82bf1a76c19f1265c2eea42eb0639f010239e5f35bd9417ed582",
           ("numerical_parity", "full_qualification"), "Chronos3-tiny forecaster weights"),
    _asset("chronos.config", f"{_CHR}/chronos-3-tiny/config.json",
           "987951c221b210544209b1a5bf35dd7406f5eb5923d92a796c1667fcd9e383d5",
           ("numerical_parity", "full_qualification"), "Chronos3-tiny configuration"),
    _asset("chronos.native_payload", f"{_CHR}/research/TEMP_R2A_20261212T144126Z.3XyDvz/PAYLOAD_SHA256SUMS",
           "c4e1ee69265044580455e5dd2dbafb7b5d57f64935b2cef6d9441b3f9a45b20c",
           ("numerical_parity", "full_qualification"), "Chronos native model source payload manifest"),
    _asset("temp.binding_fixture", f"{_R10B}/binding_fixture.so",
           "233916289437068234125d0edb0952bcaf67a78b655fc9ac976aecd5d93641fe",
           ("full_qualification",), "historical native TEMP binary (policy rebuildable from pinned source)"),
    _asset("sophontic.semantic_train", f"{_SOPH}/semantic_train.py",
           "ae282f3a9646747ba3a30b0fc7c2287b4c38419ce6a90b8166acccadc5605551",
           ("numerical_parity", "full_qualification"), "original Sophontic operator authority"),
)}


class AssetError(RuntimeError):
    pass


class MissingAsset(AssetError):
    def __init__(self, asset: Asset, tried):
        self.asset, self.tried = asset, list(tried)
        where = "\n  ".join(str(p) for p in self.tried) or "(no search location: set ELPIS_ROOT or pass root=)"
        super().__init__(f"missing external asset '{asset.key}' ({asset.description}), sha256 {asset.sha256}.\n"
                         f"Needed for: {', '.join(asset.required_for)}. Tried:\n  {where}\n"
                         f"Set ELPIS_ROOT to a directory holding '{asset.relpath}'. Fresh initialization does not "
                         f"need it, but is not checkpoint parity.")


class AssetPinError(AssetError):
    pass


def source_tree() -> Path | None:
    """``Elpis_PyTorch/`` when running from a source checkout, else None."""
    here = Path(__file__).resolve()
    candidate = here.parents[2]
    return candidate if (candidate / "PROVENANCE.json").is_file() else None


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def candidates(key: str, root=None) -> list[Path]:
    asset = ASSETS[key]
    out = []
    if root is not None:
        out.append(Path(root) / asset.relpath)
    if os.environ.get("ELPIS_ROOT"):
        out.append(Path(os.environ["ELPIS_ROOT"]) / asset.relpath)
    tree = source_tree()
    if tree is not None:
        out.append(tree.parent / asset.relpath)
        out.append(tree / "UCB" / "dependencies" / asset.relpath)
    return out


def resolve(key: str, *, root=None) -> Path:
    """Return the verified path of an asset; raise MissingAsset / AssetPinError."""
    if key not in ASSETS:
        raise KeyError(f"unknown asset {key!r}; known: {sorted(ASSETS)}")
    tried = candidates(key, root)
    for path in tried:
        if path.is_file():
            digest = sha256_file(path)
            if digest != ASSETS[key].sha256:
                raise AssetPinError(f"asset '{key}' at {path} has sha256 {digest}, pinned {ASSETS[key].sha256}; "
                                    f"refusing the unpinned file")
            return path
    raise MissingAsset(ASSETS[key], tried)


def status(key: str, *, root=None) -> dict:
    asset = ASSETS[key]
    row = {"key": key, "relpath": asset.relpath, "sha256": asset.sha256, "required_for": list(asset.required_for),
           "description": asset.description}
    try:
        path = resolve(key, root=root)
        tree = source_tree()
        row.update(state="PRESENT", path=str(path.relative_to(tree.parent)) if tree and path.is_relative_to(
            tree.parent) else str(path))
    except MissingAsset:
        row.update(state="MISSING")
    except AssetPinError as exc:
        row.update(state="PIN_MISMATCH", detail=str(exc))
    return row


def inventory(*, root=None) -> dict:
    """Machine-readable state of every declared asset, by capability category."""
    rows = [status(k, root=root) for k in ASSETS]
    blocked = {c: sorted(r["key"] for r in rows if c in r["required_for"] and r["state"] != "PRESENT")
               for c in CATEGORIES}
    out = {"assets": rows, "blocked_by_category": blocked}
    tree = source_tree()
    if tree is not None:
        manifest = json.loads((tree / "UCB" / "PORTABLE_DEPENDENCIES.json").read_text())
        counts: dict = {}
        for entry in manifest["entries"]:
            rel = entry["portable_relative_path"]
            present = (tree.parent / rel).is_file() or (tree / "UCB" / "dependencies" / rel).is_file()
            bucket = counts.setdefault(entry["component"], {"listed": 0, "present": 0, "absent": 0})
            bucket["listed"] += 1
            bucket["present" if present else "absent"] += 1
        out["portable_manifest_by_component"] = counts
    return out
