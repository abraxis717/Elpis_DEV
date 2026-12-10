#!/usr/bin/env bash
set -Eeuo pipefail
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=""
cd "$(dirname "${BASH_SOURCE[0]}")"
PY="${ELPIS_PHASE_PYTHON:-python3}"
MODE="${1:-preflight}"
TEMP="$(mktemp -d /dev/shm/elpis_r20n0g_runtime.XXXXXXXX)"
export TMPDIR="$TEMP" XDG_CACHE_HOME="$TEMP/cache" TORCHINDUCTOR_CACHE_DIR="$TEMP/inductor" TORCH_HOME="$TEMP/torch"
STATUS=FAIL TESTS=NOT_RUN PINS=NOT_VERIFIED PARENT=NOT_VERIFIED TRAINING=NOT_RUN DISPOSITION=NOT_RUN
finish(){
  local rc=$?
  local bank=UNOPENED
  if [[ -f "$TEMP/study.log" ]] && grep -q '^EVAL_BEGIN ' "$TEMP/study.log"; then
    bank=CONSUMED_ON_EVALUATION_START_OR_ERROR
  fi
  echo '=== SEND BACK ==='
  echo 'PHASE=R20N0G_NEUTRAL_ROLE_OOD_DOMINANCE_R0'
  echo "MECHANICAL_STATUS=$STATUS"
  echo "TESTS=$TESTS"
  echo "SOURCE_PINS=$PINS"
  echo "R20N0F_FROZEN_SOURCE_PARITY=$PARENT"
  echo "TRAINING=$TRAINING"
  echo "R20N0G_PROSPECTIVE_BANK=$bank"
  echo "SCIENTIFIC_DISPOSITION=$DISPOSITION"
  if [[ "$MODE" == preflight ]]; then
    echo 'TRAINED_MODEL=NOT_RECONSTRUCTED_PREFLIGHT'
  else
    echo 'TRAINED_MODEL=HISTORICAL_PARITY_REQUIRED_BEFORE_EVAL'
  fi
  echo 'INTERVENTION=PUBLIC_NEUTRAL_READ_FILTER_NO_RETRAINING'
  echo 'TEACHER_AT_INFERENCE=NONE'
  echo 'NATIVE_ELPIS=HOLD_SYNTHETIC_ROLE_SPECIFIC'
  echo 'OLDER_PROSPECTIVE_BANKS=CONSUMED_UNTOUCHED'
  echo 'RUNTIME_PERSISTENCE=NONE_RAM_ONLY_WEIGHTS'
  if [[ -f "$TEMP/study.log" ]]; then
    grep -E '^(STUDY=|DESIGN=|HISTORICAL_ADMISSION=|HISTORICAL_WEIGHT_PARITY |NEUTRAL_TRAIN_EXPOSURE |INFERENCE_WEIGHT_IMMUTABILITY |FAMILY |PER_SEED |HELD_N6_GUARD_GAIN=|DESCRIPTIVE_3SEED_T95_CI=|HELD_N6_NEUTRAL_READS_BASE=|HELD_N6_NEUTRAL_READS_GUARD=|HELD_N6_PAIR_GAP_GUARD=|FROZEN_PROMOTION_GATES |SCIENTIFIC_DISPOSITION=|PILOT |PILOT_STATUS=)' "$TEMP/study.log" || true
  fi
  echo "EXIT_STATUS=$rc"
  rm -rf -- "$TEMP"
}
trap finish EXIT
[[ "$PWD" == /dev/shm/* ]] || { echo 'ERROR: runner requires /dev/shm extraction'; exit 1; }
[[ -x "$PY" ]] || { echo "ERROR: Python missing: $PY"; exit 1; }
[[ "$MODE" == preflight || "$MODE" == run ]] || { echo 'ERROR: invalid mode'; exit 1; }
command -v timeout >/dev/null || { echo 'ERROR: timeout unavailable'; exit 1; }
echo '[1/5] Authenticate current source and frozen lineage'
"$PY" -B verify_manifest.py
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
PARENT=PASS_122_122
echo '[2/5] Run all tests (inherited + neutral dominance)'
timeout --foreground --kill-after=10s 180s "$PY" -B -m unittest discover -s tests -q 2>&1 | tee "$TEMP/tests.log"
COUNT="$(sed -n 's/^Ran \([0-9][0-9]*\) tests.*$/\1/p' "$TEMP/tests.log" | tail -1)"
[[ "$COUNT" == 400 ]] || { echo "ERROR: unexpected test count $COUNT"; exit 1; }
TESTS=400/400
echo '[3/5] Diagnostic (preflight) or historical trained model intervention (run)'
if [[ "$MODE" == preflight ]]; then
  timeout --foreground --kill-after=10s 120s "$PY" -B -u -m src.n0g_pilot | tee "$TEMP/study.log"
  TRAINING=DISJOINT_UNTRAINED_MECHANICAL_PILOT
  DISPOSITION=NEUTRAL_ROLE_DOMINANCE_MECHANICS_ONLY_NATIVE_UTILITY_HOLD
else
  TRAINING=RECONSTRUCT_THREE_HISTORICAL_N0F_MODELS_ZERO_NEW_UPDATES
  timeout --foreground --kill-after=20s 2400s "$PY" -B -u -m src.n0g_runner | tee "$TEMP/study.log"
  DISPOSITION="$(sed -n 's/^SCIENTIFIC_DISPOSITION=//p' "$TEMP/study.log" | tail -1)"
  [[ "$DISPOSITION" == LEARNED_SYNTHETIC_NEUTRAL_DOMINANCE_UTILITY_QUAL || "$DISPOSITION" == LEARNED_SYNTHETIC_NEUTRAL_DOMINANCE_UTILITY_NONQUAL ]] || { echo 'ERROR: invalid scientific disposition'; exit 1; }
fi
echo '[4/5] Post-execution source integrity'
"$PY" -B verify_manifest.py
"$PY" -B verify_n0g_parent.py
PINS=PASS
echo '[5/5] Qualification complete'
STATUS=PASS
