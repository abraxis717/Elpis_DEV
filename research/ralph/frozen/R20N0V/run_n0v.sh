#!/usr/bin/env bash
set -Eeuo pipefail
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=""
cd "$(dirname "${BASH_SOURCE[0]}")"
PY="${ELPIS_PHASE_PYTHON:-python3}"
MODE="${1:-preflight}"
TEMP="$(mktemp -d /dev/shm/elpis_r20n0v_runtime.XXXXXXXX)"
export TMPDIR="$TEMP" XDG_CACHE_HOME="$TEMP/cache" TORCHINDUCTOR_CACHE_DIR="$TEMP/inductor" TORCH_HOME="$TEMP/torch"
STATUS=FAIL TESTS=NOT_RUN PINS=NOT_VERIFIED PARENT=NOT_VERIFIED DISPOSITION=NOT_RUN
finish(){
  local rc=$?
  echo '=== SEND BACK ==='
  echo 'PHASE=R20N0V_INDEPENDENT_PUBLIC_PAIR_SEMANTIC_MUTATION_R0'
  echo "MECHANICAL_STATUS=$STATUS"
  echo "TESTS=$TESTS"
  echo "SOURCE_PINS=$PINS"
  echo "R20N0U_FROZEN_SOURCE_PARITY=$PARENT"
  echo 'TRAINING=NONE_NO_TRAINED_MODELS_LOADED'
  echo 'R20N0V_PROSPECTIVE_BANK=NONE_MECHANICAL_FIXED_FIXTURES_ONLY'
  echo 'R20N0U_AND_ALL_OLDER_BANKS=CONSUMED_UNTOUCHED'
  echo 'INFERENCE_PERSISTENCE=NONE_ONLY_VOLATILE_SOURCE_CLONES'
  echo 'ORACLE_AT_INFERENCE=NONE'
  echo 'NATIVE_ELPIS=HOLD_NO_AUTHENTIC_R20L_PARENT'
  if [[ -f "$TEMP/study.log" ]];then
    grep -E '^(STUDY=|SCOPE=|DESIGN=|MECHANICAL_FIXTURES=|FIXTURE_SET_SHA256=|PRODUCTION_SOURCE_SHA256=|INDEPENDENT_CONTRACT_BASELINES=|FAIL_CLOSED_HARNESS_CONTROLS=|MUTATION_LEDGER_SHA256=|MUTATION_CASES=|MUTANT |FROZEN_QUALIFICATION_GATES=|QUALIFICATION_BOUNDARY=)' "$TEMP/study.log" || true
  fi
  echo "SCIENTIFIC_DISPOSITION=$DISPOSITION"
  echo "EXIT_STATUS=$rc"
  rm -rf -- "$TEMP"
}
trap finish EXIT
[[ "$PWD" == /dev/shm/* ]] || { echo 'ERROR=EXECUTION_MUST_BE_VOLATILE';exit 1; }
[[ "$MODE" == preflight || "$MODE" == run ]] || { echo 'ERROR=INVALID_MODE';exit 1; }
[[ -x "$PY" ]] || { echo "ERROR=MISSING_PYTHON:$PY";exit 1; }
command -v timeout >/dev/null || { echo 'ERROR=TIMEOUT_UNAVAILABLE';exit 1; }
echo '[1/5] Verify sealed source and all immutable ancestors'
"$PY" -B verify_manifest.py
"$PY" -B verify_n0v_ancestry.py
PARENT=PASS_269_269_PLUS_ARCHIVED_PARENT_MANIFEST
echo '[2/5] Run inherited and new deterministic regressions'
timeout --foreground --kill-after=10s 300s "$PY" -B -m unittest discover -s tests -q 2>&1 | tee "$TEMP/tests.log"
COUNT="$(sed -n 's/^Ran \([0-9][0-9]*\) tests.*$/\1/p' "$TEMP/tests.log" | tail -1)"
[[ "$COUNT" == 945 ]] || { echo "ERROR=REGRESSION_COUNT_MISMATCH:$COUNT";exit 1; }
TESTS="$COUNT/$COUNT"
echo '[3/5] Independently cross-check parent code and deliberately corrupt frozen source clones'
timeout --foreground --kill-after=10s 180s "$PY" -B -u -m src.n0v_runner | tee "$TEMP/study.log"
DISPOSITION="$(sed -n 's/^SCIENTIFIC_DISPOSITION=//p' "$TEMP/study.log" | tail -1)"
[[ "$DISPOSITION" == SOURCE_LEVEL_PAIR_SEMANTIC_MUTATION_QUAL_BOUNDED ]] || { echo 'ERROR=SEMANTIC_QUALIFICATION_NOT_ESTABLISHED';exit 1; }
echo '[4/5] Reverify every SHA-256 after all mutation tests'
"$PY" -B verify_manifest.py
"$PY" -B verify_n0v_ancestry.py
PINS=PASS STATUS=PASS
echo '[5/5] Complete'
