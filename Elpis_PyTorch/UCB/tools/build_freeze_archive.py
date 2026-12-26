"""Build the final bounded review ZIP + SHA-256 checksum in Downloads
(HOLIDAY_DEV_FREEZE section 7).

Bounded scope: consolidated source, tests, tools, benchmarks, receipts,
consolidation documents and the source manifest. Excludes the dependencies/
mirror (authority payload that travels with the workspace itself), bytecode
caches, and prior derived review archives (superseded; preserved on disk per
"do not delete predecessor authorities or existing evidence").

The ZIP embeds the final source manifest and consolidation documents. It
EXCLUDES the dependencies/ mirror (authority payload that travels with the
workspace itself), bytecode caches, prior derived review archives, and the
archive-chain pointers reports/SEND_BACK.txt + reports/REVIEW_ARCHIVE.txt
(written after the ZIP by design; the final receipt references this ZIP).
The tool writes reports/REVIEW_ARCHIVE.txt with the ZIP name + SHA-256.
"""
from __future__ import annotations

import hashlib
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

WS = Path(__file__).resolve().parents[1]
DOWNLOADS = Path("/mnt/primesauce/Downloads")

EXCLUDE_TOP_DIRS = {"dependencies"}
EXCLUDE_FILES = {"reports/SEND_BACK.txt", "reports/REVIEW_ARCHIVE.txt"}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    if not DOWNLOADS.is_dir():
        print(f"DOWNLOADS missing: {DOWNLOADS}")
        return 1
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    zip_path = DOWNLOADS / f"ELPIS_UCB_HOLIDAY_FREEZE_{ts}.zip"
    entries: list[str] = []
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(WS.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(WS)
            parts = rel.parts
            if parts[0] in EXCLUDE_TOP_DIRS or "__pycache__" in parts:
                continue
            if str(rel) in EXCLUDE_FILES:
                continue
            if rel.suffix == ".zip":  # prior derived review archives
                continue
            zf.write(p, str(rel))
            entries.append(str(rel))
    # integrity: read back
    with zipfile.ZipFile(zip_path) as zf:
        bad = zf.testzip()
        names = zf.namelist()
    digest = sha256(zip_path)
    sha_path = DOWNLOADS / (zip_path.name + ".sha256")
    sha_path.write_text(f"{digest}  {zip_path.name}\n")
    print(f"freeze archive: {zip_path}")
    print(f"entries: {len(entries)} (readback {len(names)}), testzip: {'CLEAN' if bad is None else bad}")
    print(f"bytes: {zip_path.stat().st_size}")
    print(f"sha256: {digest}")
    print(f"checksum file: {sha_path}")
    # archive-chain pointer (written after the ZIP by design)
    note = WS / "reports" / "REVIEW_ARCHIVE.txt"
    note.write_text(
        f"REVIEW_ARCHIVE={zip_path.name}\n"
        f"REVIEW_SHA256={digest}\n"
        f"BUILT_UTC={ts}\n"
        f"ENTRIES={len(entries)}\n"
        "SCOPE=consolidated source/tests/tools/benchmarks/receipts/consolidation "
        "documents (includes reports/SOURCE_MANIFEST.json)\n"
        "EXCLUDED=dependencies/ mirror, bytecode caches, prior derived review "
        "archives, reports/SEND_BACK.txt and reports/REVIEW_ARCHIVE.txt "
        "(archive-chain pointers written after the ZIP by design)\n"
        "NOTE=the final PHASE=ELPIS_UCB_HOLIDAY_FREEZE receipt lives in "
        "reports/SEND_BACK.txt and the terminal response; it references this "
        "ZIP and its SHA-256\n")
    print(f"archive pointer: {note}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
