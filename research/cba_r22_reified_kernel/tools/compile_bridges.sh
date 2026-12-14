#!/bin/bash
# Compile generated translation-validation bridges (Part*.lean) in parallel.
# Usage: compile_bridges.sh <LINEAGE_SRC> <KB_DIR> <GEN_DIR> <LOG_DIR>
#   LINEAGE_SRC  directory holding the unmodified historical modules and their .olean files
#   KB_DIR       directory holding the compiled CBAKernel .olean files (output goes there too)
#   GEN_DIR      output root of gen_bridges.py (contains CBAKernel/Bridges/Part*.lean)
#   LOG_DIR      per-part logs and STATUS
set -u
SRC="$1"; KB="$2"; G="$3"; L="$4"
: "${LEAN:=$(ls -d "$HOME"/.elan/toolchains/*v4.36.0*/bin/lean | head -1)}"
export LEAN_PATH="$SRC:$KB" LC_ALL=C
mkdir -p "$L" "$KB/CBAKernel/Bridges"
one() { local f="$1"; local n; n=$(basename "$f" .lean); local t0; t0=$(date +%s)
  "$LEAN" --root="$G" -o "$KB/CBAKernel/Bridges/$n.olean" "$f" > "$L/$n.log" 2>&1; local rc=$?
  echo "$n rc=$rc secs=$(( $(date +%s) - t0 )) validated=$(grep -Ec "depends on axioms|does not depend on any axioms" "$L/$n.log")" >> "$L/STATUS"; }
export -f one; export KB G L LEAN
: > "$L/STATUS"
ls "$G"/CBAKernel/Bridges/Part*.lean | xargs -P 4 -I{} bash -c 'one {}'
echo DONE >> "$L/STATUS"
