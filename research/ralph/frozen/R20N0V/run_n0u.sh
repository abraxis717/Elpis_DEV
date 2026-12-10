#!/usr/bin/env bash
set -Eeuo pipefail
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=""
cd "$(dirname "${BASH_SOURCE[0]}")"
PY="${ELPIS_PHASE_PYTHON:-python3}"
MODE="${1:-preflight}"
TEMP="$(mktemp -d /dev/shm/elpis_r20n0u_runtime.XXXXXXXX)"
export TMPDIR="$TEMP" XDG_CACHE_HOME="$TEMP/cache" TORCHINDUCTOR_CACHE_DIR="$TEMP/inductor" TORCH_HOME="$TEMP/torch"
STATUS=FAIL TESTS=NOT_RUN PINS=NOT_VERIFIED PARENT=NOT_VERIFIED TRAINING=NOT_RUN DISPOSITION=NOT_RUN
finish(){
  local rc=$? bank=UNOPENED
  if [[ -f "$TEMP/study.log" ]] && grep -q '^EVAL_BEGIN ' "$TEMP/study.log";then bank=CONSUMED_ON_EVALUATION_START_OR_ERROR;fi
  echo '=== SEND BACK ==='
  echo 'PHASE=R20N0U_FROZEN_PUBLIC_PAIR_POLICY_REDUCTION_R0'
  echo "MECHANICAL_STATUS=$STATUS"
  echo "TESTS=$TESTS"
  echo "SOURCE_PINS=$PINS"
  echo "R20N0T_FROZEN_SOURCE_PARITY=$PARENT"
  echo "TRAINING=$TRAINING"
  echo "R20N0U_PROSPECTIVE_BANK=$bank"
  echo "SCIENTIFIC_DISPOSITION=$DISPOSITION"
  echo 'PARENT_R20N0T=LEARNED_SYNTHETIC_OPTION_EXECUTION_FACTORIAL_DIAGNOSTIC_ONLY'
  echo 'INFERENCE_ORACLE=NONE'
  echo 'OFFLINE_EXACT_VALUE=FROZEN_PUBLIC_POLICY_NOT_QSTAR'
  echo 'RUNTIME_PERSISTENCE=NONE_RAM_ONLY_WEIGHTS'
  echo 'NEW_TRAINING_UPDATES=NONE_HISTORICAL_RECONSTRUCTION_ONLY'
  echo 'NATIVE_ELPIS=HOLD_NO_AUTHENTIC_R20L_PARENT'
  echo 'OLDER_PROSPECTIVE_BANKS=CONSUMED_UNTOUCHED'
  if [[ -f "$TEMP/study.log" ]];then
    grep -E '^(STUDY=|DESIGN=|FRESH_PUBLIC_SEEDS=|BANK=|RECONSTRUCT_BEGIN |HISTORICAL_N0I_WEIGHT_PARITY |HISTORICAL_ADMISSION=|INFERENCE_WEIGHT_IMMUTABILITY |FAMILY |PER_SEED |REPLICATES |PUBLIC_PAIR_REDUCTION |FROZEN_SAFETY_GATES |FROZEN_DESCRIPTIVE_DIAGNOSTICS |POLICY_REDUCTION_CLASS=|SCIENTIFIC_DISPOSITION=|PILOT_SCENE |PILOT_STATUS=)' "$TEMP/study.log" || true
  fi
  echo "EXIT_STATUS=$rc"
  rm -rf -- "$TEMP"
}
trap finish EXIT
[[ "$PWD" == /dev/shm/* ]] || { echo 'ERROR=EXECUTION_MUST_BE_VOLATILE';exit 1; }
[[ "$MODE" == preflight || "$MODE" == run ]] || { echo 'ERROR=INVALID_MODE';exit 1; }
[[ -x "$PY" ]] || { echo "ERROR=MISSING_PINNED_PYTHON:$PY";exit 1; }
command -v timeout >/dev/null || { echo 'ERROR=TIMEOUT_UNAVAILABLE';exit 1; }
echo '[1/5] Sealed source pins and all frozen ancestry'
"$PY" -B verify_manifest.py
"$PY" -B verify_n0u_ancestry.py
PARENT=PASS_258_258_PLUS_ARCHIVED_PARENT_MANIFEST
echo '[2/5] Inherited and new deterministic regression suite'
timeout --foreground --kill-after=10s 300s "$PY" -B -m unittest discover -s tests -q 2>&1 | tee "$TEMP/tests.log"
COUNT="$(sed -n 's/^Ran \([0-9][0-9]*\) tests.*$/\1/p' "$TEMP/tests.log" | tail -1)"
[[ "$COUNT" == 905 ]] || { echo "ERROR=REGRESSION_COUNT_MISMATCH:$COUNT";exit 1; }
TESTS="$COUNT/$COUNT"
echo '[3/5] Nonprospective untrained pilot OR prospective exact/realized equivalence audit'
if [[ "$MODE" == preflight ]];then
 timeout --foreground --kill-after=10s 120s "$PY" -B -u -m src.n0u_pilot | tee "$TEMP/study.log"
 TRAINING=UNTRAINED_NONPROSPECTIVE_PILOT_ONLY
 DISPOSITION=MECHANICAL_PREFLIGHT_PROSPECTIVE_UNOPENED
else
 TRAINING=HISTORICAL_N0I_RECONSTRUCTION_NO_NEW_UPDATES
 timeout --foreground --kill-after=20s 5400s "$PY" -B -u -m src.n0u_runner | tee "$TEMP/study.log"
 DISPOSITION="$(sed -n 's/^SCIENTIFIC_DISPOSITION=//p' "$TEMP/study.log" | tail -1)"
 [[ "$DISPOSITION" == LEARNED_SYNTHETIC_PUBLIC_PAIR_REDUCTION_DIAGNOSTIC_ONLY ]] || { echo 'ERROR=SCIENTIFIC_COMPLETION_MARKER_MISSING';exit 1; }
fi
echo '[4/5] Post-execution manifest and immutable parent verification'
"$PY" -B verify_manifest.py
"$PY" -B verify_n0u_parent.py
"$PY" -B verify_n0t_parent.py
PINS=PASS STATUS=PASS
echo '[5/5] Completed'
