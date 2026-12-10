#!/usr/bin/env bash
set -Eeuo pipefail
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=""
cd "$(dirname "${BASH_SOURCE[0]}")"
PY="${ELPIS_PHASE_PYTHON:-python3}"
MODE="${1:-preflight}"
TEMP="$(mktemp -d /dev/shm/elpis_r20n0f_runtime.XXXXXXXX)"
export TMPDIR="$TEMP" XDG_CACHE_HOME="$TEMP/cache" TORCHINDUCTOR_CACHE_DIR="$TEMP/inductor" TORCH_HOME="$TEMP/torch"
STATUS=FAIL TESTS=NOT_RUN PINS=NOT_VERIFIED PARENT=NOT_VERIFIED TRAINING=NOT_RUN DISPOSITION=NOT_RUN
finish(){
  local rc=$?
  local bank=UNOPENED
  if [[ -f "$TEMP/study.log" ]] && grep -q '^EVAL_BEGIN ' "$TEMP/study.log"; then
    bank=CONSUMED_ON_EVALUATION_START_OR_ERROR
  fi
  echo '=== SEND BACK ==='
  echo 'PHASE=R20N0F_ONE_BOUNDED_STUDENT_POLICY_QPI_REFRESH_R0'
  echo "MECHANICAL_STATUS=$STATUS"
  echo "TESTS=$TESTS"
  echo "SOURCE_PINS=$PINS"
  echo "R20N0E_PARENT_PARITY=$PARENT"
  echo "TRAINING=$TRAINING"
  echo "R20N0F_PROSPECTIVE_BANK=$bank"
  echo "SCIENTIFIC_DISPOSITION=$DISPOSITION"
  echo 'NATIVE_ELPIS=HOLD_NO_AUTHENTIC_TRAINED_R20L'
  echo 'PARENT_PROSPECTIVE_BANKS=CONSUMED_UNTOUCHED'
  echo 'TRAINING_STATES=PAIRED_IDENTICAL_ORDERED_PUBLIC_FEATURES'
  echo 'OFFLINE_TEACHERS=FROZEN_DONOR_QPI_VS_ONE_STUDENT_QPI_REFRESH'
  echo 'RUNTIME_ORACLE=NONE'
  echo 'INFERENCE_PERSISTENCE=NONE_WEIGHTS_RAM_ONLY'
  if [[ -f "$TEMP/study.log" ]]; then
    grep -E '^(HISTORICAL_DONOR |BANK_META |N0F_REFRESH |HISTORICAL_FIXED_QPI |TRAINED_DIGESTS |FAMILY |PER_SEED |MEAN_GAIN_REFRESH_VS_FIXED=|MEAN_REFRESH_PAIR_GAP=|FAMILY_WINS=|DESCRIPTIVE_3_SEED_T95_CI=|FROZEN_PROMOTION_GATES |PILOT_REFRESH_META |PILOT_PRE_REFRESH_IDENTICAL=|PILOT family=|PILOT_SPLIT=|INFERENCE_IMMUTABILITY )' "$TEMP/study.log" || true
  fi
  echo "EXIT_STATUS=$rc"
  rm -rf -- "$TEMP"
}
trap finish EXIT
[[ "$PWD" == /dev/shm/* ]] || { echo 'ERROR: runner requires unique /dev/shm extraction'; exit 1; }
[[ -x "$PY" ]] || { echo "ERROR: Python environment unavailable: $PY"; exit 1; }
[[ "$MODE" == preflight || "$MODE" == run ]] || { echo 'ERROR: unsupported runner mode'; exit 1; }
command -v timeout >/dev/null || { echo 'ERROR: timeout unavailable'; exit 1; }
echo '[1/5] Authenticate all source and frozen parent manifests'
"$PY" -B verify_manifest.py
"$PY" -B verify_n0f_parent.py
"$PY" -B verify_n0e_parent.py
"$PY" -B verify_n0d_parent.py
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
PARENT=PASS_113_113
echo '[2/5] Test inherited and refreshed-policy mechanics'
timeout --foreground --kill-after=10s 180s "$PY" -B -m unittest discover -s tests -q 2>&1 | tee "$TEMP/tests.log"
COUNT="$(sed -n 's/^Ran \([0-9][0-9]*\) tests.*$/\1/p' "$TEMP/tests.log" | tail -1)"
[[ "$COUNT" == 380 ]] || { echo "ERROR: test count mismatch: $COUNT"; exit 1; }
TESTS=380/380
echo '[3/5] Fixed-state, matched one-time teacher refresh'
if [[ "$MODE" == preflight ]]; then
  timeout --foreground --kill-after=10s 120s "$PY" -B -u -m src.n0f_pilot | tee "$TEMP/study.log"
  TRAINING=DISJOINT_NONPROSPECTIVE_PILOT
  DISPOSITION=REFRESH_MECHANICS_ONLY_NO_UTILITY_CLAIM
else
  TRAINING=THREE_SEED_ONE_REFRESH_AT_UPDATE_60_VS_FROZEN_QPI
  timeout --foreground --kill-after=20s 2400s "$PY" -B -u -m src.n0f_runner | tee "$TEMP/study.log"
  DISPOSITION="$(sed -n 's/^SCIENTIFIC_DISPOSITION=//p' "$TEMP/study.log" | tail -1)"
  [[ "$DISPOSITION" == LEARNED_SYNTHETIC_REFRESHED_QPI_UTILITY_QUAL || "$DISPOSITION" == LEARNED_SYNTHETIC_REFRESHED_QPI_UTILITY_NONQUAL ]] || {
    echo 'ERROR: missing prospective scientific disposition'; exit 1;
  }
fi
echo '[4/5] Post-execution authority checks'
"$PY" -B verify_manifest.py
"$PY" -B verify_n0f_parent.py
PINS=PASS
echo '[5/5] Qualification complete'
STATUS=PASS
