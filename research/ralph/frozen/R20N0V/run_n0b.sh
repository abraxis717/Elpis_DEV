#!/usr/bin/env bash
set -Eeuo pipefail
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=""
cd "$(dirname "${BASH_SOURCE[0]}")"
PY="${ELPIS_PHASE_PYTHON:-python3}"
MODE="${1:-preflight}"
TEMP=$(mktemp -d /dev/shm/elpis_r20n0b_runtime.XXXXXXXX)
export TMPDIR="$TEMP" XDG_CACHE_HOME="$TEMP/cache" TORCHINDUCTOR_CACHE_DIR="$TEMP/inductor" TORCH_HOME="$TEMP/torch"
STATUS=FAIL TESTS=NOT_RUN PINS=NOT_VERIFIED PARENT=NOT_VERIFIED TRAINING=NOT_RUN PROSPECTIVE=UNOPENED DISPOSITION=NOT_RUN
finish(){
 local rc=$?
 echo '=== SEND BACK ==='
 echo 'PHASE=R20N0B_TRAINED_POLICY_ADDRESS_GATE_INTERVENTIONS_R0'
 echo "MECHANICAL_STATUS=$STATUS"
 echo "TESTS=$TESTS"
 echo "SOURCE_PINS=$PINS"
 echo "R20N0A_SOURCE_PARITY=$PARENT"
 echo "TRAINING=$TRAINING"
 echo "R20N0B_PROSPECTIVE_BANK=$PROSPECTIVE"
 echo "SCIENTIFIC_DISPOSITION=$DISPOSITION"
 echo 'NATIVE_R20L=HOLD_NO_AUTHENTIC_PARENT_SOURCE'
 echo 'R20N0A_PROSPECTIVE_BANK=CONSUMED_UNTOUCHED'
 echo 'REFERENCE_ORACLE=OFFLINE_DIAGNOSTIC_ONLY'
 echo 'RUNTIME_PERSISTENCE=NONE_RAM_ONLY_WEIGHTS'
 if [[ -f "$TEMP/study.log" ]]; then
   grep -E '^(TRAINED_PARENT_PARITY |HISTORICAL_WEIGHT_PARITY=|FAMILY |PER_SEED |AGGREGATE_MEAN |RELATIVE_DIAGNOSTIC=|NONADDITIVE_INTERACTIONS=|POLICY_ORACLE_RUNTIME=)' "$TEMP/study.log" || true
 fi
 echo "EXIT_STATUS=$rc"
 rm -rf -- "$TEMP"
}
trap finish EXIT
[[ "$PWD" == /dev/shm/* ]] || { echo 'ERROR: run only from /dev/shm'; exit 1; }
[[ -x "$PY" ]] || { echo "ERROR: Python executable missing: $PY"; exit 1; }
[[ "$MODE" == preflight || "$MODE" == run ]] || { echo 'ERROR: mode must be preflight or run'; exit 1; }
command -v timeout >/dev/null || { echo 'ERROR: timeout command missing'; exit 1; }
echo '[1/5] Verify all sealed sources and frozen R20N0A source authority'
"$PY" -B verify_manifest.py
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
PARENT=PASS_75_75
echo '[2/5] Full inherited and independent tests'
timeout --foreground --kill-after=10s 150s "$PY" -B -m unittest discover -s tests -q 2>&1 | tee "$TEMP/tests.log"
COUNT=$(sed -n 's/^Ran \([0-9][0-9]*\) tests.*$/\1/p' "$TEMP/tests.log" | tail -1)
[[ "$COUNT" == 270 ]] || { echo "ERROR: expected 270 tests, observed $COUNT"; exit 1; }
TESTS=270/270
echo '[3/5] Offline synthetic trained-policy intervention assay'
if [[ "$MODE" == preflight ]]; then
  timeout --foreground --kill-after=10s 90s "$PY" -B -u -m src.n0b_pilot | tee "$TEMP/study.log"
  TRAINING=SMALL_DISJOINT_PILOT_ONLY
  DISPOSITION=NONPROSPECTIVE_MECHANICAL_REFERENCE_ONLY
else
  PROSPECTIVE=CONSUMED_ON_EVALUATION_START_OR_ERROR
  timeout --foreground --kill-after=10s 600s "$PY" -B -u -m src.n0b_runner | tee "$TEMP/study.log"
  TRAINING=THREE_SEEDS_DIGESTS_REPORTED_MATCH_OR_DRIFT_EXPLICIT
  DISPOSITION=$(sed -n 's/^SCIENTIFIC_DISPOSITION=//p' "$TEMP/study.log" | tail -1)
  [[ "$DISPOSITION" == DIAGNOSTIC_ONLY_NO_NATIVE_CONTROLLER_UTILITY_CLAIM ]] || { echo 'ERROR: final diagnostic result absent'; exit 1; }
fi
echo '[4/5] Source postcheck and frozen parent parity'
"$PY" -B verify_manifest.py
"$PY" -B verify_n0b_parent.py
PINS=PASS
echo '[5/5] Completed'
STATUS=PASS
