"""Build the consolidated R3 §11 review archive + SHA-256 checksum.

Collects the complete source manifest, unified model, launchers, coverage matrix,
receipts, and docs into ONE review archive, then records its SHA-256. Prior review
archives are superseded (exactly one current archive).
"""
from __future__ import annotations

import hashlib
import zipfile
from datetime import datetime, timezone
from pathlib import Path

WS = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


# collect the deliverable files (exclude any prior archives)
files: list[Path] = []
for pattern in ("src/**/*.py", "tests/*.py", "benchmarks/*.py", "tools/*.py",
                "reports/*.json", "reports/*.md", "reports/*.txt"):
    files.extend(sorted(WS.glob(pattern)))
for name in ("MORNING_HANDOVER.md", "WORKSPACE_STATUS.md",
             "TEMPORAL_GLOSSARY_AND_LINEAGE.md", "SOPHONTIC_AUTHORITY_RECOVERY.md"):
    p = WS / name
    if p.exists():
        files.append(p)

# dedupe + drop self-references
files = sorted({f.resolve() for f in files if f.exists()})

ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
archive_name = f"ELPIS_UCB_OVERNIGHT_R3_REVIEW_{ts}.zip"
archive_path = WS / "reports" / archive_name

with zipfile.ZipFile(archive_path, "w", zipfile.ZIP_DEFLATED) as zf:
    for f in files:
        zf.write(f, f.relative_to(WS))

# verify the archive integrity
with zipfile.ZipFile(archive_path) as zf:
    bad = zf.testzip()
    n_entries = len(zf.namelist())

sha = sha256(archive_path)
size = archive_path.stat().st_size

print(f"archive: {archive_name}")
print(f"entries: {n_entries}")
print(f"bytes: {size}")
print(f"testzip: {'OK' if bad is None else f'CORRUPT at {bad}'}")
print(f"sha256: {sha}")

# supersede prior review archives (exactly one current archive)
removed = []
for old in sorted((WS / "reports").glob("ELPIS_UCB_OVERNIGHT_*_REVIEW_*.zip")):
    if old != archive_path:
        old.unlink()
        removed.append(old.name)
if removed:
    print(f"superseded (removed): {removed}")

# record the archive pointer for the SEND BACK receipt
(WS / "reports" / "REVIEW_ARCHIVE.txt").write_text(
    f"{archive_name}\nsha256: {sha}\nentries: {n_entries}\nbytes: {size}\n"
)
print("archive pointer written to reports/REVIEW_ARCHIVE.txt")