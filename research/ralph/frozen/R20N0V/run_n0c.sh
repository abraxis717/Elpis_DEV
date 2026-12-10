#!/usr/bin/env bash
set -Eeuo pipefail
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=""
cd "$(dirname "${BASH_SOURCE[0]}")"
PY="${ELPIS_PHASE_PYTHON:-python3}"
MODE="${1:-preflight}"
TEMP=$(mktemp -d /dev/shm/elpis_r20n0c_runtime.XXXXXXXX)
export TMPDIR="$TEMP" XDG_CACHE_HOME="$TEMP/cache" TORCHINDUCTOR_CACHE_DIR="$TEMP/inductor" TORCH_HOME="$TEMP/torch"
STATUS=FAIL TESTS=NOT_RUN PINS=NOT_VERIFIED PARENT=NOT_VERIFIED TRAINING=NOT_RUN PROSPECTIVE=UNOPENED DISPOSITION=NOT_RUN
finish(){
 local rc=$?
 echo '=== SEND BACK ==='
 echo 'PHASE=R20N0C_MATCHED_LEARNED_ADDRESS_GATE_OBJECTIVES_R0'
 echo "MECHANICAL_STATUS=$STATUS"
 echo "TESTS=$TESTS"
 echo "SOURCE_PINS=$PINS"
 echo "R20N0B_SOURCE_PARITY=$PARENT"
 echo "TRAINING=$TRAINING"
 echo "R20N0C_PROSPECTIVE_BANK=$PROSPECTIVE"
 echo "SCIENTIFIC_DISPOSITION=$DISPOSITION"
 echo 'NATIVE_ELPIS=HOLD_NO_AUTHENTIC_TRAINED_R20L'
 echo 'R20N0A_AND_R20N0B_PROSPECTIVE_BANKS=CONSUMED_UNTOUCHED'
 echo 'OFFLINE_ORACLE=TEACHER_AND_POSTHOC_ROOT_DIAGNOSTIC_ONLY'
 echo 'RUNTIME_PERSISTENCE=NONE_RAM_ONLY_WEIGHTS'
 if [[ -f "$TEMP/study.log" ]]; then
   grep -E '^(HISTORICAL_PARENT_WEIGHTS |TRAINED_DIGESTS |GROUPED_PARENT_TRAIN_ROW_PARITY |FAMILY |PER_SEED |MEAN_GAINS |MEAN_JOINT_VS_PAIR=|FAMILY_WINS_JOINT=|WORST_FAMILY_JOINT=|HISTORICAL_PARENT_PARITY=|FROZEN_PROMOTION_GATES |SCIENTIFIC_DISPOSITION=|PILOT |PILOT_EVALUATION_SPLIT=)' "$TEMP/study.log" || true
 fi
 echo "EXIT_STATUS=$rc"
 rm -rf -- "$TEMP"
}
trap finish EXIT
[[ "$PWD" == /dev/shm/* ]] || { echo 'ERROR: run only from /dev/shm'; exit 1; }
[[ -x "$PY" ]] || { echo "ERROR: Python executable unavailable: $PY"; exit 1; }
[[ "$MODE" == preflight || "$MODE" == run ]] || { echo 'ERROR: mode must be preflight or run'; exit 1; }
command -v timeout >/dev/null || { echo 'ERROR: timeout missing'; exit 1; }
echo '[1/5] Verify complete new package and frozen R20N0B ancestry'
"$PY" -B verify_manifest.py
"$PY" -B verify_n0c_parent.py
"$PY" -B verify_n0b_parent.py
"$PY" -B verify_n0a_parent.py
"$PY" -B verify_parent_parity.py
"$PY" -B verify_r20m0a_parity.py
"$PY" -B verify_r20m0b_parity.py
"$PY" -B verify_r20m0c_parity.py
"$PY" -B verify_r20m0d_parity.py
"$PY" -B verify_r20m0e_r1_parity.py
"$PY" -B verify_r20m0f_parity.py
"$PY" -B verify_r20m0g_parity.py
PARENT=PASS_84_84
echo '[2/5] Inherited plus new independent unit tests'
timeout --foreground --kill-after=10s 180s "$PY" -B -m unittest discover -s tests -q 2>&1 | tee "$TEMP/tests.log"
COUNT=$(sed -n 's/^Ran \([0-9][0-9]*\) tests.*$/\1/p' "$TEMP/tests.log" | tail -1)
[[ "$COUNT" == 309 ]] || { echo "ERROR: expected 309 tests, observed $COUNT"; exit 1; }
TESTS=309/309
echo '[3/5] Trained learning objective study'
if [[ "$MODE" == preflight ]]; then
  timeout --foreground --kill-after=10s 120s "$PY" -B -u -m src.n0c_pilot | tee "$TEMP/study.log"
  TRAINING=SMALL_DISJOINT_NONPROSPECTIVE_SMOKE
  DISPOSITION=NONPROSPECTIVE_MECHANICAL_VALIDATION_ONLY
else
  PROSPECTIVE=CONSUMED_ON_EVALUATION_START_OR_ERROR
  timeout --foreground --kill-after=15s 1800s "$PY" -B -u -m src.n0c_runner | tee "$TEMP/study.log"
  TRAINING=THREE_SEEDS_MATCHED_FOUR_OBJECTIVES_AND_HISTORICAL_PARENT
  DISPOSITION=$(sed -n 's/^SCIENTIFIC_DISPOSITION=//p' "$TEMP/study.log" | tail -1)
  [[ "$DISPOSITION" == LEARNED_SYNTHETIC_UTILITY_QUAL || "$DISPOSITION" == LEARNED_SYNTHETIC_UTILITY_NONQUAL ]] || {
     echo 'ERROR: completed prospective report missing'; exit 1;
  }
fi
echo '[4/5] Postcheck manifest, frozen parent lineage and source integrity'
"$PY" -B verify_manifest.py
"$PY" -B verify_n0c_parent.py
PINS=PASS
echo '[5/5] Finished'
STATUS=PASS
