#!/bin/bash
# Reproduce every result reported in ../REPORT.md from the read-only CBA R21c export.
#
# Usage: tools/build_all.sh <ARCHIVE_ROOT> <WORK_DIR>
#   ARCHIVE_ROOT  the extracted CBA_DEV_R21_CLAUDE directory. It is only read, never written.
#   WORK_DIR      a new scratch directory (module copies, .olean files, generated bridges, logs, data)
# Environment:    LEAN = path of the Lean 4.36.0 binary (default: elan's v4.36.0 toolchain)
#
# Gates (exit code): 0 all passed | 2 integrity/pins | 3 historical lineage | 4 kernel modules
#                    5 bridges (fixture regeneration not byte-identical, a part failed, a count mismatch,
#                      or an axiom outside the policy) | 6 a mutation control compiled
#                    7 kernel axiom audit (empty, or an axiom outside {propext, Quot.sound})
#                    8 fixture file | 9 a metric script failed
# A receipt (WORK_DIR/data/BUILD_RECEIPT.json) is written at every exit that is reached.
# Nothing here executes historical or workstation-specific scripts from the archive.
set -u -o pipefail
[ $# -eq 2 ] || { echo "usage: $0 ARCHIVE_ROOT WORK_DIR" >&2; exit 64; }
PKG=$(cd "$(dirname "$0")/.." && pwd)
A=$(cd "$1" && pwd)
mkdir -p "$2"; WD=$(cd "$2" && pwd)
: "${LEAN:=$(ls -d "$HOME"/.elan/toolchains/*v4.36.0*/bin/lean | head -1)}"
export LEAN LC_ALL=C
PY="python3 -I"; T="$PKG/tools"; R="$A/workspaces/r21c/REGISTRY.json"
# the 15 claims whose bridges are packaged in lean/CBAKernel/Bridges/Sample0001.lean (fixtures)
SAMPLE_RE='^(CANON\.OBA\.04\.broughtDown|M5\.A44A|R21\.MAT\.8\.2\.request|R21\.MAT\.8\.3\.willing|CBA\.CorinthiansFirst01\.15\.(resurrection|worthless|futility)Conditional|CBA\.GospelContinuation1417\.(14\.satisfaction|15\.satisfaction|16\.priorEpisodes)|R21\.MAT\.8\.28\.twoMen|CANON\.JON\.3\.4\.warning|CANON\.JON\.3\.10\.relent|R21\.MAT\.9\.34\.accusation|CBA\.Romans01\.14\.preferAbstain)$'
mkdir -p "$WD/logs" "$WD/data" "$WD/kb/CBAKernel/Bridges" "$WD/kernel"
log() { echo "[$(date -u +%FT%TZ)] $*" | tee -a "$WD/logs/BUILD.log"; }
finish() { $PY "$T/receipt.py" "$WD" "$PKG" "$A" "$1" > "$WD/data/BUILD_RECEIPT.json"
  log "receipt: $WD/data/BUILD_RECEIPT.json (exit $1)"; exit "$1"; }

log "0 integrity gate: export member hashes, seven pins, Lean binary"
$PY "$T/verify_pins.py" "$A" "$LEAN" "$WD/data/PIN_CHECK.json" > "$WD/logs/verify_pins.log" 2>&1 \
  || { log "HOLD: integrity gate failed"; finish 2; }

log "1 historical lineage: unmodified copies of the 35 qualified modules + 10 negative controls"
bash "$T/build_lineage.sh" "$A" "$WD/lineage" > "$WD/logs/lineage.log" 2>&1
if ! grep -q '^DONE' "$WD/lineage/log/STATUS" || grep -Eq '^[A-Za-z0-9]+ rc=[1-9]' "$WD/lineage/log/STATUS" \
   || grep -Eq '^NEG [A-Za-z0-9]+ rc=0$' "$WD/lineage/log/STATUS"; then log "HOLD: lineage"; finish 3; fi
$PY "$T/axiom_policy.py" 1 "$WD"/lineage/log/*.log > "$WD/logs/LINEAGE_AXIOM_POLICY" 2>&1 \
  || { log "HOLD: historical lineage uses an axiom outside {propext, Quot.sound}"; finish 3; }

log "2 kernel modules (compiled against the unmodified lineage)"
rm -rf "$WD/kernel/CBAKernel"; cp -r "$PKG/lean/CBAKernel" "$WD/kernel/CBAKernel"
export LEAN_PATH="$WD/lineage/src:$WD/kb"
: > "$WD/logs/KERNEL_STATUS"
for m in Syntax Raw Bridge Erase Models Content Identity Evidence Structure Bridges/Sample0001 Fixtures; do
  t0=$(date +%s)
  "$LEAN" --root="$WD/kernel" -o "$WD/kb/CBAKernel/$m.olean" "$WD/kernel/CBAKernel/$m.lean" \
    > "$WD/logs/kernel_${m//\//_}.log" 2>&1
  rc=$?; echo "$m rc=$rc secs=$(( $(date +%s) - t0 ))" >> "$WD/logs/KERNEL_STATUS"
  [ $rc -eq 0 ] || { log "HOLD: kernel module $m"; finish 4; }
done

log "3 determinism: regenerate the packaged fixture bridges from the registry and compare bytes"
$PY "$T/gen_bridges.py" "$R" "$WD/lineage/src" "$WD/gen_sample" --prefix Sample --ids "$SAMPLE_RE" \
  > "$WD/logs/gen_sample.log" 2>&1
if cmp -s "$WD/gen_sample/CBAKernel/Bridges/Sample0001.lean" "$PKG/lean/CBAKernel/Bridges/Sample0001.lean"
then echo SAME; else echo DIFFERENT; fi > "$WD/logs/SAMPLE_DETERMINISM"
grep -qx SAME "$WD/logs/SAMPLE_DETERMINISM" || { log "HOLD: fixture bridges not byte-identical"; finish 5; }

log "4 corpus translation validation: one bridge per historical claim declaration"
$PY "$T/gen_bridges.py" "$R" "$WD/lineage/src" "$WD/gen" --chunk 200 --prefix Part \
  > "$WD/logs/gen_parts.log" 2>&1 || { log "HOLD: bridge generator"; finish 5; }
bash "$T/compile_bridges.sh" "$WD/lineage/src" "$WD/kb" "$WD/gen" "$WD/logs/bridges"
if grep -Eq '^Part[0-9]+ rc=[1-9]' "$WD/logs/bridges/STATUS"; then log "HOLD: a bridge part failed"; finish 5; fi
NPARTS=$(ls "$WD"/gen/CBAKernel/Bridges/Part*.lean | wc -l)
NSTAT=$(grep -Ec '^Part[0-9]+ rc=0 ' "$WD/logs/bridges/STATUS")
NVAL=$(awk -F'validated=' '/^Part[0-9]+ rc=/ {s += $2} END {print s + 0}' "$WD/logs/bridges/STATUS")
NDECL=$($PY -c 'import json, sys; print(json.load(open(sys.argv[1]))["bridged"])' "$WD/gen/CBAKernel/Bridges/Part_INDEX.json")
if [ "$NSTAT" -ne "$NPARTS" ] || [ "$NVAL" -ne "$NDECL" ]; then
  log "HOLD: $NSTAT/$NPARTS parts ok, $NVAL validated vs $NDECL declarations"; finish 5; fi
$PY "$T/axiom_policy.py" "$NDECL" "$WD"/logs/bridges/Part*.log > "$WD/logs/BRIDGE_AXIOM_POLICY" 2>&1 \
  || { log "HOLD: a bridge uses an axiom outside {propext, Quot.sound}"; finish 5; }

log "5 mutation controls: every file must FAIL to compile"
mkdir -p "$WD/mut"; : > "$WD/logs/MUTATIONS"
for f in "$PKG"/lean/Mutations/Mut*.lean; do
  n=$(basename "$f" .lean); cp "$f" "$WD/mut/$n.lean"
  "$LEAN" --root="$WD/mut" "$WD/mut/$n.lean" > "$WD/logs/mut_$n.log" 2>&1; rc=$?
  echo "$n rc=$rc :: $(grep -m1 -o 'error: .*' "$WD/logs/mut_$n.log" | cut -c1-110)" >> "$WD/logs/MUTATIONS"
done
if grep -Eq ' rc=0 ' "$WD/logs/MUTATIONS"; then log "HOLD: a mutation control compiled"; finish 6; fi

log "6 axiom audit of every kernel declaration"
mkdir -p "$WD/audit"; cp "$PKG/lean/Audit/AxiomAudit.lean" "$WD/audit/AxiomAudit.lean"
"$LEAN" --root="$WD/audit" "$WD/audit/AxiomAudit.lean" > "$WD/logs/AXIOM_AUDIT.log" 2>&1 \
  || { log "HOLD: axiom audit did not run"; finish 7; }
$PY "$T/axiom_policy.py" 1 "$WD/logs/AXIOM_AUDIT.log" > "$WD/logs/KERNEL_AXIOM_POLICY" 2>&1 \
  || { log "HOLD: kernel axiom audit empty or outside {propext, Quot.sound}"; finish 7; }

log "7 registry metrics (mechanical, stated denominators)"
{ $PY "$T/registry_stats.py" "$R" "$WD/data/REGISTRY_STATS.json" > "$WD/logs/registry_stats.log" 2>&1 \
  && $PY "$T/corpus_metrics.py" "$R" "$WD/data/CORPUS_METRICS.json" > "$WD/logs/corpus_metrics.log" 2>&1 \
  && $PY "$T/sample_audit.py" "$A" "$WD/data" > "$WD/logs/sample_audit.log" 2>&1 \
  && $PY "$T/consolidation.py" "$R" "$WD/data/CONSOLIDATION_CANDIDATES.json" > "$WD/logs/consolidation.log" 2>&1 \
  && $PY "$T/event_reuse.py" "$R" event "$WD/data/EVENT_KEY_REUSE.json" > "$WD/logs/event_reuse.log" 2>&1; } \
  || { log "HOLD: a metric script failed"; finish 9; }

log "8 sidecar fixture file: registry witnesses, new IDs, compiled Lean names"
$PY "$T/check_fixtures.py" "$PKG/fixtures/R22_SIDECAR_FIXTURES.json" "$A" "$WD/logs/AXIOM_AUDIT.log" \
  "$WD/data/FIXTURE_CHECK.json" > "$WD/logs/check_fixtures.log" 2>&1 || { log "HOLD: fixture file"; finish 8; }
$PY "$T/fixture_mutations.py" "$PKG/fixtures/R22_SIDECAR_FIXTURES.json" "$A" "$WD/logs/AXIOM_AUDIT.log" \
  "$WD/fixture_mutations" "$WD/data/FIXTURE_MUTATIONS.json" > "$WD/logs/fixture_mutations.log" 2>&1 \
  || { log "HOLD: a mutated fixture file was accepted"; finish 8; }

finish 0
