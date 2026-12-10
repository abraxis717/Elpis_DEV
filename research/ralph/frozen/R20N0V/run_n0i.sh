#!/usr/bin/env bash
set -Eeuo pipefail
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=""
cd "$(dirname "${BASH_SOURCE[0]}")"
PY="${ELPIS_PHASE_PYTHON:-python3}"
MODE="${1:-preflight}"
TEMP="$(mktemp -d /dev/shm/elpis_r20n0i_runtime.XXXXXXXX)"
export TMPDIR="$TEMP" XDG_CACHE_HOME="$TEMP/cache" TORCHINDUCTOR_CACHE_DIR="$TEMP/inductor" TORCH_HOME="$TEMP/torch"
STATUS=FAIL TESTS=NOT_RUN PINS=NOT_VERIFIED PARENT=NOT_VERIFIED TRAINING=NOT_RUN DISPOSITION=NOT_RUN
finish(){
  local rc=$?
  local bank=UNOPENED
  if [[ -f "$TEMP/study.log" ]] && grep -q '^EVAL_BEGIN ' "$TEMP/study.log"; then
    bank=CONSUMED_ON_EVALUATION_START_OR_ERROR
  fi
  echo '=== SEND BACK ==='
  echo 'PHASE=R20N0I_MATCHED_LEARNED_NEUTRAL_RANK_DISTILLATION_R0'
  echo "MECHANICAL_STATUS=$STATUS"
  echo "TESTS=$TESTS"
  echo "SOURCE_PINS=$PINS"
  echo "R20N0H_FROZEN_SOURCE_PARITY=$PARENT"
  echo "TRAINING=$TRAINING"
  echo "R20N0I_PROSPECTIVE_BANK=$bank"
  echo "SCIENTIFIC_DISPOSITION=$DISPOSITION"
  echo 'HISTORICAL_PARENT=R20N0F_SIX_DIGESTS_3OF3_REQUIRED_BEFORE_EVAL'
  echo 'TRAINED_ARMS=N_BLIND_VS_N_RANK_AUX_SAME_QPI_STATES'
  echo 'INFERENCE_ORACLE=NONE'
  echo 'STRUCTURAL_GUARD=OFF_FOR_BOTH_STUDENTS_EXCEPT_DIAGNOSTIC_CONTROL'
  echo 'NATIVE_ELPIS=HOLD_SYNTHETIC_ROLE_SPECIFIC'
  echo 'OLDER_PROSPECTIVE_BANKS=CONSUMED_UNTOUCHED'
  echo 'INFERENCE_PERSISTENCE=NONE_RAM_ONLY_WEIGHTS'
  if [[ -f "$TEMP/study.log" ]]; then
    grep -E '^(STUDY=|DESIGN=|HISTORICAL_WEIGHT_PARITY |HISTORICAL_ADMISSION=|N0I_AUX_BANK |N0I_RANK_DIAGNOSTICS |TRAINED_DIGESTS |INFERENCE_WEIGHT_IMMUTABILITY |FAMILY |PER_SEED |TARGET_MEAN_GAIN=|DESCRIPTIVE_3SEED_T95_CI=|FROZEN_PROMOTION_GATES |SCIENTIFIC_DISPOSITION=|PILOT=|PILOT_STATUS=)' "$TEMP/study.log" || true
  fi
  echo "EXIT_STATUS=$rc"
  rm -rf -- "$TEMP"
}
trap finish EXIT
[[ "$PWD" == /dev/shm/* ]] || { echo 'ERROR: runner requires extraction in /dev/shm'; exit 1; }
[[ -x "$PY" ]] || { echo "ERROR: Python missing/executable: $PY"; exit 1; }
[[ "$MODE" == preflight || "$MODE" == run ]] || { echo 'ERROR: invalid phase mode'; exit 1; }
command -v timeout >/dev/null || { echo 'ERROR: timeout binary not installed'; exit 1; }
echo '[1/5] Complete source pins and protected inheritance'
"$PY" -B verify_manifest.py
"$PY" -B verify_n0i_parent.py
"$PY" -B verify_n0h_parent.py
"$PY" -B verify_n0g_parent.py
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
PARENT=PASS_140_140
echo '[2/5] All inherited and new tests'
timeout --foreground --kill-after=10s 180s "$PY" -B -m unittest discover -s tests -q 2>&1 | tee "$TEMP/tests.log"
COUNT="$(sed -n 's/^Ran \([0-9][0-9]*\) tests.*$/\1/p' "$TEMP/tests.log" | tail -1)"
[[ "$COUNT" == 456 ]] || { echo "ERROR: unexpected test count $COUNT"; exit 1; }
TESTS=456/456
echo '[3/5] Pilot or admitted fresh 3-seed learned policy comparison'
if [[ "$MODE" == preflight ]]; then
  timeout --foreground --kill-after=10s 120s "$PY" -B -u -m src.n0i_pilot | tee "$TEMP/study.log"
  TRAINING=SMALL_NONPROSPECTIVE_MATCHED_LEARNING_PILOT
  DISPOSITION=NEUTRAL_RANK_MECHANICS_ONLY_PROSPECTIVE_UNOPENED
else
  TRAINING=THREE_SEED_MATCHED_QPI_BASELINE_PLUS_PUBLIC_N_RANK_AUX
  timeout --foreground --kill-after=20s 2400s "$PY" -B -u -m src.n0i_runner | tee "$TEMP/study.log"
  DISPOSITION="$(sed -n 's/^SCIENTIFIC_DISPOSITION=//p' "$TEMP/study.log" | tail -1)"
  case "$DISPOSITION" in
    LEARNED_SYNTHETIC_NEUTRAL_RANK_DISTILLATION_QUAL|LEARNED_SYNTHETIC_NEUTRAL_RANK_DISTILLATION_NONQUAL) ;;
    *) echo 'ERROR: missing/invalid scientific disposition';exit 1;;
  esac
fi
echo '[4/5] Post-execution immutable source and inherited pin check'
"$PY" -B verify_manifest.py
"$PY" -B verify_n0i_parent.py
PINS=PASS
echo '[5/5] Completed'
STATUS=PASS
