#!/usr/bin/env bash
set -Eeuo pipefail
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=""
cd "$(dirname "${BASH_SOURCE[0]}")"
PY="${ELPIS_PHASE_PYTHON:-python3}"
MODE="${1:-preflight}"
TEMP="$(mktemp -d /dev/shm/elpis_r20n0e_runtime.XXXXXXXX)"
export TMPDIR="$TEMP" XDG_CACHE_HOME="$TEMP/cache" TORCHINDUCTOR_CACHE_DIR="$TEMP/inductor" TORCH_HOME="$TEMP/torch"
STATUS=FAIL TESTS=NOT_RUN PINS=NOT_VERIFIED PARENT=NOT_VERIFIED TRAINING=NOT_RUN DISPOSITION=NOT_RUN
finish(){
  local rc=$?
  local bank=UNOPENED
  if [[ -f "$TEMP/study.log" ]] && grep -q '^EVAL_BEGIN ' "$TEMP/study.log"; then
    bank=CONSUMED_ON_EVALUATION_START_OR_ERROR
  fi
  echo '=== SEND BACK ==='
  echo 'PHASE=R20N0E_MATCHED_QSTAR_VS_FROZEN_DONOR_QPI_R0'
  echo "MECHANICAL_STATUS=$STATUS"
  echo "TESTS=$TESTS"
  echo "SOURCE_PINS=$PINS"
  echo "R20N0D_PARENT_PARITY=$PARENT"
  echo "TRAINING=$TRAINING"
  echo "R20N0E_PROSPECTIVE_BANK=$bank"
  echo "SCIENTIFIC_DISPOSITION=$DISPOSITION"
  echo 'NATIVE_ELPIS=HOLD_NO_AUTHENTIC_R20L_PARENT'
  echo 'R20N0A_TO_R20N0D_AND_R20L_PROSPECTIVE_BANKS=CONSUMED_UNTOUCHED'
  echo 'TEACHERS=QSTAR_VS_FROZEN_DONOR_QPI_OFFLINE_ONLY'
  echo 'STUDENT_INFERENCE_ORACLE=NONE'
  echo 'INFERENCE_PERSISTENCE=NONE_WEIGHTS_RAM_ONLY'
  if [[ -f "$TEMP/study.log" ]]; then
    grep -E '^(HISTORICAL_PARENT |TEACHER_META |TRAINED_DIGESTS |FAMILY |PER_SEED |MEAN_GAIN_QPI_VS_QSTAR=|MEAN_QPI_PAIR_GAP=|FAMILY_WINS=|DESCRIPTIVE_3_SEED_T95_CI=|FROZEN_PROMOTION_GATES |PILOT |PILOT_TEACHER_META |PILOT_SPLIT=)' "$TEMP/study.log" || true
  fi
  echo "EXIT_STATUS=$rc"
  rm -rf -- "$TEMP"
}
trap finish EXIT
[[ "$PWD" == /dev/shm/* ]] || { echo 'ERROR: runner must execute from /dev/shm'; exit 1; }
[[ -x "$PY" ]] || { echo "ERROR: Python unavailable: $PY"; exit 1; }
[[ "$MODE" == preflight || "$MODE" == run ]] || { echo 'ERROR: mode must be preflight or run'; exit 1; }
command -v timeout >/dev/null || { echo 'ERROR: timeout command unavailable'; exit 1; }
echo '[1/5] Verify sealed archive and all inherited source authorities'
"$PY" -B verify_manifest.py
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
PARENT=PASS_103_103
echo '[2/5] Full inherited and new independently collected tests'
timeout --foreground --kill-after=10s 180s "$PY" -B -m unittest discover -s tests -q 2>&1 | tee "$TEMP/tests.log"
COUNT="$(sed -n 's/^Ran \([0-9][0-9]*\) tests.*$/\1/p' "$TEMP/tests.log" | tail -1)"
[[ "$COUNT" == 365 ]] || { echo "ERROR: expected 365 tests, observed $COUNT"; exit 1; }
TESTS=365/365
echo '[3/5] Frozen-donor continuation-target experiment'
if [[ "$MODE" == preflight ]]; then
  timeout --foreground --kill-after=10s 120s "$PY" -B -u -m src.n0e_pilot | tee "$TEMP/study.log"
  TRAINING=DISJOINT_NONPROSPECTIVE_MECHANICAL_PILOT
  DISPOSITION=REFERENCE_AND_TRAINING_MECHANICS_ONLY
else
  TRAINING=THREE_SEED_MATCHED_FROZEN_DONOR_QPI_VS_QSTAR
  timeout --foreground --kill-after=15s 1800s "$PY" -B -u -m src.n0e_runner | tee "$TEMP/study.log"
  DISPOSITION="$(sed -n 's/^SCIENTIFIC_DISPOSITION=//p' "$TEMP/study.log" | tail -1)"
  [[ "$DISPOSITION" == LEARNED_SYNTHETIC_FROZEN_POLICY_TARGET_UTILITY_QUAL || "$DISPOSITION" == LEARNED_SYNTHETIC_FROZEN_POLICY_TARGET_UTILITY_NONQUAL ]] || {
    echo 'ERROR: missing completed prospective disposition'; exit 1;
  }
fi
echo '[4/5] Verify post-execution source integrity'
"$PY" -B verify_manifest.py
"$PY" -B verify_n0e_parent.py
PINS=PASS
echo '[5/5] Qualification complete'
STATUS=PASS
