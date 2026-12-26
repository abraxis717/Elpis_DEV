"""Build the source manifest: complete file inventory + SHA-256 checksums.

Covers R3 §11 deliverables and the HOLIDAY_DEV_FREEZE §6 consolidation
documents. The dependencies/ mirror is inventoried separately by
PORTABLE_DEPENDENCIES.json (per-file SHA-256, dispositions, classifications).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

WS = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


manifest: dict = {}

# source modules (regular packages, deterministic resolution)
for pattern in ("src/**/*.py",):
    for p in sorted(WS.glob(pattern)):
        rel = str(p.relative_to(WS))
        manifest[rel] = {"sha256": sha256(p), "bytes": p.stat().st_size,
                         "category": "source"}

# qualification tests
for p in sorted(WS.glob("tests/*.py")):
    rel = str(p.relative_to(WS))
    manifest[rel] = {"sha256": sha256(p), "bytes": p.stat().st_size,
                     "category": "qualification"}

# benchmarks
for p in sorted(WS.glob("benchmarks/*.py")):
    rel = str(p.relative_to(WS))
    manifest[rel] = {"sha256": sha256(p), "bytes": p.stat().st_size,
                     "category": "benchmark"}

# receipts + matrices + docs (the manifest cannot carry its own hash)
for p in sorted(WS.glob("reports/*.json")):
    rel = str(p.relative_to(WS))
    if rel == "reports/SOURCE_MANIFEST.json":
        continue
    manifest[rel] = {"sha256": sha256(p), "bytes": p.stat().st_size,
                     "category": "receipt"}
for p in sorted(WS.glob("reports/*.md")):
    rel = str(p.relative_to(WS))
    manifest[rel] = {"sha256": sha256(p), "bytes": p.stat().st_size,
                     "category": "report"}
for p in sorted(WS.glob("reports/*.txt")):
    rel = str(p.relative_to(WS))
    if rel in ("reports/SEND_BACK.txt", "reports/REVIEW_ARCHIVE.txt"):
        continue  # archive-chain pointers, rewritten after the manifest by design
    manifest[rel] = {"sha256": sha256(p), "bytes": p.stat().st_size,
                     "category": "report"}
for p in sorted(WS.glob("tools/*.py")):
    rel = str(p.relative_to(WS))
    manifest[rel] = {"sha256": sha256(p), "bytes": p.stat().st_size,
                     "category": "tool"}
# root consolidation documents (HOLIDAY_DEV_FREEZE §6) + reference pointer
for p in sorted(WS.glob("*.md")):
    rel = str(p.relative_to(WS))
    manifest[rel] = {"sha256": sha256(p), "bytes": p.stat().st_size,
                     "category": "doc"}
for p in sorted(WS.glob("*.json")):
    rel = str(p.relative_to(WS))
    manifest[rel] = {"sha256": sha256(p), "bytes": p.stat().st_size,
                     "category": "consolidation"}
p = WS / "roots.py"
if p.exists():
    manifest["roots.py"] = {"sha256": sha256(p), "bytes": p.stat().st_size,
                            "category": "source"}
p = WS / "reference" / "AUTHORITY_POINTER.md"
if p.exists():
    manifest["reference/AUTHORITY_POINTER.md"] = {
        "sha256": sha256(p), "bytes": p.stat().st_size, "category": "doc"}

out = WS / "reports/SOURCE_MANIFEST.json"
out.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")

# summary by category
by_cat: dict = {}
for rel, meta in manifest.items():
    by_cat.setdefault(meta["category"], []).append(rel)
print(f"source manifest: {len(manifest)} entries -> {out.relative_to(WS)}")
for cat in sorted(by_cat):
    print(f"  {cat}: {len(by_cat[cat])} files")

# manifest checksum (for the consolidated archive integrity chain)
print(f"manifest sha256: {sha256(out)}")