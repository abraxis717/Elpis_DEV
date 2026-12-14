#!/bin/bash
# Independent rebuild of the CBA R21c Lean lineage from the read-only export, in an isolated scratch dir.
# Usage: build_lineage.sh <archive_root> <build_dir>
# Copies the 35 qualified modules (unchanged bytes) into <build_dir>/src, compiles them with Lean 4.36.0,
# then runs the 10 historical negative controls, each of which must FAIL. The archive is never written.
set -u
A="$1"; B="$2"
: "${LEAN:=$(ls -d "$HOME"/.elan/toolchains/*v4.36.0*/bin/lean | head -1)}"
mkdir -p "$B/src" "$B/log"
W=$A/workspaces
declare -A SRC=(
 [EvidencePair]=$W/foundation_CHAD_R3A/EvidencePair.lean
 [RelationalSyntax]=$W/foundation_R3B/RelationalSyntax.lean
 [PolynomialCompiler]=$W/foundation_CHAD_R4AB3/PolynomialCompiler.lean
 [Framework]=$W/base/Framework.lean
 [Matthew5]=$W/foundation_R0A/Matthew5.lean
 [Matthew5Continuation]=$W/foundation_R0B/Matthew5Continuation.lean
 [Baseline]=$W/base/Baseline.lean
 [Shard0001]=$W/base/Shard0001.lean
 [Virtues01]=$W/r2/Virtues01.lean [Relations01]=$W/r3/Relations01.lean [Foundations01]=$W/r4/Foundations01.lean
 [Sermon01]=$W/r5/Sermon01.lean [Continuity01]=$W/r6/Continuity01.lean
 [Recovered2JN]=$W/r7/Recovered2JN.lean [Recovered3JN]=$W/r7/Recovered3JN.lean [RecoveredJON]=$W/r7/RecoveredJON.lean
 [RecoveredOBA]=$W/r7/RecoveredOBA.lean [RecoveredPHM]=$W/r7/RecoveredPHM.lean
 [James01]=$W/r8/James01.lean [JohnFirst01]=$W/r9/JohnFirst01.lean [Philippians01]=$W/r10/Philippians01.lean
 [PeterJude01]=$W/r11/PeterJude01.lean [Galatians01]=$W/r12/Galatians01.lean [PeterFirst01]=$W/r13/PeterFirst01.lean
 [EphCol01]=$W/r14/EphCol01.lean [Thess01]=$W/r15/Thess01.lean [Pastoral01]=$W/r16/Pastoral01.lean
 [Romans01]=$W/r17/Romans01.lean [Hebrews01]=$W/r18/Hebrews01.lean [CorinthiansFirst01]=$W/r19/CorinthiansFirst01.lean
 [CorinthiansSecond01]=$W/r20/CorinthiansSecond01.lean [MatthewHealing01]=$W/r21a/MatthewHealing01.lean
 [MatthewResponses02]=$W/r21b/MatthewResponses02.lean [Matthew1417Draft01]=$W/r21c/Matthew1417Draft01.lean
 [PositiveImport]=$W/r21c/PositiveImport.lean
)
for m in "${!SRC[@]}"; do cp "${SRC[$m]}" "$B/src/$m.lean"; chmod u+w "$B/src/$m.lean"; done
export LEAN_PATH="$B/src"; export LC_ALL=C
build() { local m=$1; local t0=$(date +%s.%N)
  ( cd "$B/src" && "$LEAN" --root="$B/src" -o "$B/src/$m.olean" "$B/src/$m.lean" ) > "$B/log/$m.log" 2>&1; local rc=$?
  echo "$m rc=$rc secs=$(echo "$(date +%s.%N) - $t0" | bc)" | tee -a "$B/log/STATUS"; return $rc; }
for m in EvidencePair RelationalSyntax PolynomialCompiler Framework Matthew5 Matthew5Continuation; do build $m || exit 1; done
TR="Baseline Shard0001 Virtues01 Relations01 Foundations01 Sermon01 Continuity01 Recovered2JN Recovered3JN RecoveredJON RecoveredOBA RecoveredPHM James01 JohnFirst01 Philippians01 PeterJude01 Galatians01 PeterFirst01 EphCol01 Thess01 Pastoral01 Romans01 Hebrews01 CorinthiansFirst01 CorinthiansSecond01 MatthewHealing01 MatthewResponses02 Matthew1417Draft01"
export -f build; export B LEAN
echo $TR | tr ' ' '\n' | xargs -P 4 -I{} bash -c 'build {}'
build PositiveImport
# negative controls (expected to FAIL)
neg() { local name=$1 src=$2; cp "$src" "$B/src/$name.lean"; chmod u+w "$B/src/$name.lean"
  ( cd "$B/src" && "$LEAN" --root="$B/src" "$B/src/$name.lean" ) > "$B/log/$name.log" 2>&1; echo "NEG $name rc=$?" | tee -a "$B/log/STATUS"; rm -f "$B/src/$name.lean"; }
neg NegSort $W/base/NegativeSort.lean
neg NegCandidate $W/base/NegativeCandidate.lean
neg NegWrongArity $W/foundation_R3B/NegativeWrongArity.lean
neg NegWrongTypeR3B $W/foundation_R3B/NegativeWrongType.lean
neg NegPolyGate $W/foundation_CHAD_R4AB3/NegativeControl.lean
neg NegEvidence $W/foundation_CHAD_R3A/NegativeControl.lean
neg NegConverseR0A $W/foundation_R0A/NegativeConverse.lean
neg NegWrongTypeR0A $W/foundation_R0A/NegativeWrongType.lean
neg NegConverseR0B $W/foundation_R0B/NegativeConverse.lean
neg NegExceptionR0B $W/foundation_R0B/NegativeException.lean
echo DONE | tee -a "$B/log/STATUS"
