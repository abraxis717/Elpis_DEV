#!/usr/bin/env bash
set -Eeuo pipefail
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=""
cd "$(dirname "${BASH_SOURCE[0]}")"
PY="${ELPIS_PHASE_PYTHON:-python3}"
MODE="${1:-preflight}"
TEMP="$(mktemp -d /dev/shm/elpis_r20n0h_runtime.XXXXXXXX)"
export TMPDIR="$TEMP" XDG_CACHE_HOME="$TEMP/cache" TORCHINDUCTOR_CACHE_DIR="$TEMP/inductor" TORCH_HOME="$TEMP/torch"
STATUS=FAIL TESTS=NOT_RUN PINS=NOT_VERIFIED PARENT=NOT_VERIFIED TRAINING=NOT_RUN DISPOSITION=NOT_RUN
finish(){
  local rc=$?
  local bank=UNOPENED
  if [[ -f "$TEMP/study.log" ]] && grep -q '^EVAL_BEGIN ' "$TEMP/study.log"; then
    bank=CONSUMED_ON_EVALUATION_START_OR_ERROR
  fi
  echo '=== SEND BACK ==='
  echo 'PHASE=R20N0H_EXACT_ZERO_INFORMATION_PUBLIC_ADMISSION_R0'
  echo "MECHANICAL_STATUS=$STATUS"
  echo "TESTS=$TESTS"
  echo "SOURCE_PINS=$PINS"
  echo "R20N0G_FROZEN_SOURCE_PARITY=$PARENT"
  echo "TRAINING=$TRAINING"
  echo "R20N0H_PROSPECTIVE_BANK=$bank"
  echo "SCIENTIFIC_DISPOSITION=$DISPOSITION"
  if [[ "$MODE" == run ]]; then
    echo 'HISTORICAL_MODELS=R20N0F_SIX_DIGESTS_3OF3_REQUIRED_PRE_EVAL'
  else
    echo 'HISTORICAL_MODELS=NOT_RECONSTRUCTED_PREFLIGHT'
  fi
  echo 'INTERVENTION=PUBLIC_N_OR_EXACT_HALF_AB_ADMISSION_NO_RETRAINING'
  echo 'REFERENCE_ORACLE=OFFLINE_PROOF_PRE_EVAL_ONLY_NOT_POLICY'
  echo 'NATIVE_ELPIS=HOLD_SYNTHETIC_ROLE_AND_RELIABILITY_CONTRACT'
  echo 'OLDER_PROSPECTIVE_BANKS=CONSUMED_UNTOUCHED'
  echo 'INFERENCE_PERSISTENCE=NONE_RAM_ONLY_WEIGHTS'
  if [[ -f "$TEMP/study.log" ]]; then
    grep -E '^(STUDY=|DESIGN=|HISTORICAL_ADMISSION=|HISTORICAL_WEIGHT_PARITY |INFERENCE_WEIGHT_IMMUTABILITY |FAMILY |PER_SEED |TARGET_MEAN_GAIN_VS_N_GUARD=|DESCRIPTIVE_3SEED_T95_CI=|FROZEN_PROMOTION_GATES |SCIENTIFIC_DISPOSITION=|PROOF |PILOT |PILOT_STATUS=)' "$TEMP/study.log" || true
  fi
  echo "EXIT_STATUS=$rc"
  rm -rf -- "$TEMP"
}
trap finish EXIT
[[ "$PWD" == /dev/shm/* ]] || { echo 'ERROR: runner requires /dev/shm extraction'; exit 1; }
[[ -x "$PY" ]] || { echo "ERROR: Python missing: $PY"; exit 1; }
[[ "$MODE" == preflight || "$MODE" == run ]] || { echo 'ERROR: invalid runner mode'; exit 1; }
command -v timeout >/dev/null || { echo 'ERROR: timeout not present'; exit 1; }
echo '[1/5] Verify current manifest and complete frozen lineage'
"$PY" -B verify_manifest.py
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
PARENT=PASS_131_131
echo '[2/5] Complete inherited and information-admission regressions'
timeout --foreground --kill-after=10s 180s "$PY" -B -m unittest discover -s tests -q 2>&1 | tee "$TEMP/tests.log"
COUNT="$(sed -n 's/^Ran \([0-9][0-9]*\) tests.*$/\1/p' "$TEMP/tests.log" | tail -1)"
[[ "$COUNT" == 433 ]] || { echo "ERROR: unexpected test count $COUNT"; exit 1; }
TESTS=433/433
echo '[3/5] Offline proof pilot, or historical-weight admitted fresh policy rollouts'
if [[ "$MODE" == preflight ]]; then
  timeout --foreground --kill-after=10s 120s "$PY" -B -u -m src.n0h_pilot | tee "$TEMP/study.log"
  TRAINING=UNTRAINED_DISJOINT_MECHANICAL_PILOT
  DISPOSITION=INFORMATION_ADMISSION_MECHANICS_ONLY_PROSPECTIVE_UNOPENED
else
  TRAINING=HISTORICAL_R20N0F_FROZEN_THREE_SEED_ZERO_ADDITIONAL_UPDATES
  timeout --foreground --kill-after=20s 2400s "$PY" -B -u -m src.n0h_runner | tee "$TEMP/study.log"
  DISPOSITION="$(sed -n 's/^SCIENTIFIC_DISPOSITION=//p' "$TEMP/study.log" | tail -1)"
  case "$DISPOSITION" in
    LEARNED_SYNTHETIC_ZERO_INFORMATION_DOMINANCE_GENERALIZATION_QUAL|LEARNED_SYNTHETIC_ZERO_INFORMATION_DOMINANCE_GENERALIZATION_NONQUAL) ;;
    *) echo 'ERROR: invalid science disposition'; exit 1;;
  esac
fi
echo '[4/5] Post-execution immutable-source check'
"$PY" -B verify_manifest.py
"$PY" -B verify_n0h_parent.py
PINS=PASS
echo '[5/5] Phase completed'
STATUS=PASS
