#!/usr/bin/env python3
"""R1: dependency and package closure.

* every packaged module imports in an isolated interpreter (no sys.path help,
  no asset present), from the unified distribution;
* each top-level package resolves to exactly one location;
* the static import graph has no package or import-time module cycles;
* predecessor dependency copies still match their sources (66/66);
* fresh initialization works for every architecture and is deterministic;
* missing and tampered assets fail with a clear, pinned diagnostic;
* canonical sources carry no workspace-absolute paths.
"""
from __future__ import annotations

import filecmp
import importlib.metadata
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from harness import ROOT, Suite, run_main  # noqa: E402

PACKAGES = ("elpis_unified", "elpis_tower", "elpis_ooda", "ooda_dev", "elpis_torch")
MIRRORS = (("Tower/src", "UCB/dependencies/Elpis_PyTorch/Tower/src"),
           ("OODA/src", "UCB/dependencies/Elpis_PyTorch/OODA/src"),
           ("OODA/Hermes/src", "UCB/dependencies/Elpis_PyTorch/OODA/Hermes/src"))

IMPORT_PROBE = r"""
import importlib, json, os, pkgutil, sys
os.environ.pop('ELPIS_ROOT', None)
result = {'imported': 0, 'failed': {}, 'locations': {}}
for top in sys.argv[1:]:
    package = importlib.import_module(top)
    result['locations'][top] = list(package.__path__)
    names = [top] + [m.name for m in pkgutil.walk_packages(package.__path__, top + '.')]
    for name in names:
        try:
            importlib.import_module(name)
            result['imported'] += 1
        except Exception as exc:
            result['failed'][name] = f'{type(exc).__name__}: {exc}'
print(json.dumps(result))
"""

FRESH_PROBE = r"""
import hashlib, json, torch
def digest(model):
    h = hashlib.sha256()
    for k, v in model.state_dict().items():
        h.update(k.encode()); h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
def build(seed):
    from elpis_ooda.runtime import Core
    from ooda_dev.harp import Observe
    from elpis_tower.architectures.hybrid.tower import Tower
    from elpis_tower.architectures.language import LanguageTower
    from elpis_tower.config import Geometry, SubstrateSpec
    from elpis_torch.config import ModelConfig
    from elpis_torch.model import ElpisTorchLM
    torch.manual_seed(seed)
    g = Geometry(dim=64, layers=1, heads=2, key=16, value=16, conv=4, local_width=96, expert_width=64, chunk=32)
    models = {
        'ooda_core': Core(), 'harp_observe': Observe(),
        'tower_hybrid': Tower(g, substrate=SubstrateSpec('HYBRID', 32, 4), seed=seed),
        'language_tower': LanguageTower(g, substrate=SubstrateSpec('SPARSE', 32, 4), max_parameters=10**7, seed=seed),
        'elpis_torch_lm': ElpisTorchLM(ModelConfig(vocab_size=259, d_model=32, n_layers=1, n_heads=2,
                                                    max_seq_len=32, seed=seed)),
    }
    return {k: (digest(v), sum(p.numel() for p in v.parameters())) for k, v in models.items()}
a, b, c = build(7), build(7), build(8)
print(json.dumps({'a': a, 'b': b, 'c': c}))
"""


def isolated(code: str, *argv) -> dict:
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "ELPIS_ROOT")}
    with tempfile.TemporaryDirectory() as cwd:
        proc = subprocess.run([sys.executable, "-I", "-B", "-c", code, *argv], capture_output=True, text=True,
                              env=env, cwd=cwd, timeout=900)
    if proc.returncode:
        raise RuntimeError(proc.stderr[-2000:])
    return json.loads(proc.stdout.strip().splitlines()[-1])


def main() -> int:
    suite = Suite("q1_dependency_closure", "R1")

    # environment the integrated programme targets
    import torch
    suite.check(sys.version_info[:2] == (3, 11), "interpreter is Python 3.11", version=sys.version.split()[0])
    suite.check(torch.__version__.startswith("2.8."), "torch is the 2.8 series", version=torch.__version__)
    try:
        dist = importlib.metadata.distribution("elpis-pytorch")
        suite.check(True, f"unified distribution installed ({dist.version})")
    except importlib.metadata.PackageNotFoundError:
        suite.check(False, "unified distribution installed (run environment/setup_env.sh)")

    # package import closure without help from the working tree
    probe = isolated(IMPORT_PROBE, *PACKAGES)
    suite.metric("modules_imported", probe["imported"])
    suite.check(not probe["failed"], "every packaged module imports in isolation", failed=probe["failed"])
    for top, locations in probe["locations"].items():
        suite.check(len(locations) == 1 and Path(locations[0]).resolve().is_relative_to(ROOT),
                    f"{top} resolves to exactly one in-tree location", locations=locations)

    # static dependency graph
    sys.path.insert(0, str(ROOT / "tools"))
    from dependency_graph import analyze
    graph = analyze()
    (suite.evidence_dir / "R1").mkdir(parents=True, exist_ok=True)
    (suite.evidence_dir / "R1" / "dependency_graph.json").write_text(json.dumps(graph, indent=1) + "\n")
    suite.metric("package_edges", graph["package_edges"])
    suite.check(not graph["package_cycles"], "no package-level dependency cycle", cycles=graph["package_cycles"])
    suite.check(not graph["module_import_time_cycles"], "no import-time module cycle",
                cycles=graph["module_import_time_cycles"])
    suite.check(set(graph["third_party"]) <= {"torch", "numpy"}, "third-party closure is torch + numpy",
                third_party=graph["third_party"])

    # predecessor dependency contracts
    compared = differing = 0
    for source, mirror in MIRRORS:
        files = [p.relative_to(ROOT / mirror) for p in (ROOT / mirror).rglob("*.py")]
        for rel in files:
            compared += 1
            differing += not filecmp.cmp(ROOT / source / rel, ROOT / mirror / rel, shallow=False)
    suite.check(compared == 66 and differing == 0, "UCB dependency mirror matches sources (66/66)",
                compared=compared, differing=differing)

    # native TEMP differential oracle: builds from pinned source, reproducibly
    if shutil.which("cc"):
        from build_native_oracle import build
        with tempfile.TemporaryDirectory() as one, tempfile.TemporaryDirectory() as two:
            first, second = build(Path(one)), build(Path(two))
        suite.metric("native_oracle", {k: first[k] for k in ("compiler", "binding_fixture.so", "libtemp_scalar.so")})
        (suite.evidence_dir / "R1" / "native_oracle_build.json").write_text(json.dumps(first, indent=1) + "\n")
        suite.check(all(first[k] == second[k] for k in ("binding_fixture.so", "libtemp_scalar.so")),
                    "native TEMP oracle builds reproducibly from pinned sources")
    else:
        suite.block("native_temp_oracle", "no C compiler on PATH")

    # fresh initialization (not checkpoint parity)
    fresh = isolated(FRESH_PROBE)
    suite.metric("fresh_init", {k: {"parameters": v[1], "digest": v[0][:16]} for k, v in fresh["a"].items()})
    for name in fresh["a"]:
        suite.check(fresh["a"][name] == fresh["b"][name], f"{name}: fresh init is deterministic for a seed")
        suite.check(fresh["a"][name][0] != fresh["c"][name][0], f"{name}: fresh init depends on the seed")

    # asset resolution fails closed with a clear diagnostic
    from elpis_unified import assets
    inventory = assets.inventory()
    (suite.evidence_dir / "R1" / "asset_inventory.json").write_text(json.dumps(inventory, indent=1) + "\n")
    suite.metric("assets", {r["key"]: r["state"] for r in inventory["assets"]})
    suite.check(not inventory["blocked_by_category"]["package_import"]
                and not inventory["blocked_by_category"]["fresh_init"]
                and not inventory["blocked_by_category"]["training"],
                "no asset is required for import, fresh initialization or training")
    missing = [r["key"] for r in inventory["assets"] if r["state"] == "MISSING"]
    suite.check(bool(missing), "inventory reports the excluded assets as MISSING")
    for key in ("harp.prefix8", "ooda.r4a_unified"):
        if key not in missing:
            suite.note(f"{key} present here; missing-asset diagnostics not exercised for it")
            continue
        suite.expect_raise(lambda k=key: assets.resolve(k), assets.MissingAsset,
                           f"{key}: resolve raises MissingAsset naming the pin", match=assets.ASSETS[key].sha256)
    with tempfile.TemporaryDirectory() as tmp:
        forged = Path(tmp) / assets.ASSETS["harp.prefix8"].relpath
        forged.parent.mkdir(parents=True)
        forged.write_bytes(b"not the pinned weights")
        suite.expect_raise(lambda: assets.resolve("harp.prefix8", root=tmp), assets.AssetPinError,
                           "a substituted file is rejected by its pin", match="refusing the unpinned file")
    manifest = assets.resolve("ooda.checkpoints_manifest")
    suite.check(json.loads(manifest.read_text())["r4a_unified"]["sha256"] == assets.ASSETS["ooda.r4a_unified"].sha256,
                "checkpoint manifest (pinned) and asset registry agree on r4a_unified")

    # no workspace-absolute paths in canonical sources
    pattern = re.compile(r"""['"](/mnt/|/home/)""")
    offenders = [str(p.relative_to(ROOT)) for p in (ROOT / "src" / "elpis_unified").rglob("*.py")
                 if pattern.search(p.read_text())]
    suite.check(not offenders, "canonical package has no workspace-absolute paths", offenders=offenders)
    suite.note("predecessor UCB/tests/W5C4D4_R1.py keeps hardcoded /mnt/primesauce roots by directive")
    return suite.finish()


if __name__ == "__main__":
    sys.exit(run_main(main))
