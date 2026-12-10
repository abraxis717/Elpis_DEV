#!/usr/bin/env bash
set -Eeuo pipefail
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=""
cd "$(dirname "${BASH_SOURCE[0]}")"
PY="${ELPIS_PHASE_PYTHON:-python3}"
MODE="${1:-preflight}"
TEMP="$(mktemp -d /dev/shm/elpis_r20n0p_runtime.XXXXXXXX)"
export TMPDIR="$TEMP" XDG_CACHE_HOME="$TEMP/cache" TORCHINDUCTOR_CACHE_DIR="$TEMP/inductor" TORCH_HOME="$TEMP/torch"
STATUS=FAIL TESTS=NOT_RUN PINS=NOT_VERIFIED PARENT=NOT_VERIFIED TRAINING=NOT_RUN DISPOSITION=NOT_RUN
finish(){
  local rc=$? bank=UNOPENED
  if [[ -f "$TEMP/study.log" ]] && grep -q '^EVAL_BEGIN ' "$TEMP/study.log";then bank=CONSUMED_ON_EVALUATION_START_OR_ERROR;fi
  echo '=== SEND BACK ==='
  echo 'PHASE=R20N0P_FROZEN_SELECTIVE_OPTION_IID_REPLICATION_R0'
  echo "MECHANICAL_STATUS=$STATUS"
  echo "TESTS=$TESTS"
  echo "SOURCE_PINS=$PINS"
  echo "R20N0O_FROZEN_SOURCE_PARITY=$PARENT"
  echo "TRAINING=$TRAINING"
  echo "R20N0P_PROSPECTIVE_BANK=$bank"
  echo "SCIENTIFIC_DISPOSITION=$DISPOSITION"
  echo 'INTERVENTION=NO_RETRAINING_IID_REPLICATION_OF_ORIGINAL_R20N0O_INFO_GATE'
  echo 'ARMS=ORIGINAL_FROZEN_LEARNED_INFO_TOTAL_PAIR'
  echo 'INFERENCE_ORACLE=NONE'
  echo 'NATIVE_ELPIS=HOLD_NO_AUTHENTIC_R20L_PARENT'
  echo 'OLDER_PROSPECTIVE_BANKS=CONSUMED_UNTOUCHED'
  echo 'INFERENCE_PERSISTENCE=NONE_RAM_ONLY_WEIGHTS'
  if [[ -f "$TEMP/study.log" ]];then
    grep -E '^(STUDY=|DESIGN=|HISTORICAL_N0I_WEIGHT_PARITY |HISTORICAL_ADMISSION=|INFERENCE_WEIGHT_IMMUTABILITY |FAMILY |PER_SEED |IID_OPTION_REPLICATION |FROZEN_PROMOTION_GATES |SCIENTIFIC_DISPOSITION=|PILOT_STATUS=)' "$TEMP/study.log" || true
  fi
  echo "EXIT_STATUS=$rc"
  rm -rf -- "$TEMP"
}
trap finish EXIT
[[ "$PWD" == /dev/shm/* ]] || { echo 'ERROR: requires /dev/shm extraction';exit 1; }
[[ -x "$PY" ]] || { echo "ERROR: Python unavailable: $PY";exit 1; }
[[ "$MODE" == preflight || "$MODE" == run ]] || { echo 'ERROR: invalid mode';exit 1; }
command -v timeout >/dev/null || { echo 'ERROR: timeout unavailable';exit 1; }
echo '[1/5] Source seal and all frozen ancestor pins'
"$PY" -B verify_manifest.py
for v in verify_n0p_parent.py verify_n0o_parent.py verify_n0n_parent.py verify_n0m_parent.py \
         verify_n0l_parent.py verify_n0k_parent.py verify_n0j_parent.py verify_n0i_parent.py \
         verify_n0h_parent.py verify_n0g_parent.py verify_n0f_parent.py verify_n0e_parent.py \
         verify_n0d_parent.py verify_n0c_parent.py verify_n0b_parent.py verify_n0a_parent.py \
         verify_parent_parity.py verify_r20m0a_parity.py verify_r20m0b_parity.py \
         verify_r20m0c_parity.py verify_r20m0d_parity.py verify_r20m0e_r1_parity.py \
         verify_r20m0f_parity.py verify_r20m0g_parity.py;do
  "$PY" -B "$v"
done
PARENT=PASS_208_208_PLUS_ARCHIVED_PARENT_MANIFEST
echo '[2/5] Full inherited and new tests'
timeout --foreground --kill-after=10s 240s "$PY" -B -m unittest discover -s tests -q 2>&1 | tee "$TEMP/tests.log"
COUNT="$(sed -n 's/^Ran \([0-9][0-9]*\) tests.*$/\1/p' "$TEMP/tests.log" | tail -1)"
[[ "$COUNT" == 709 ]] || { echo "ERROR: unexpected test count: $COUNT";exit 1; }
TESTS=709/709
echo '[3/5] Untrained preflight or fresh prospective bank'
if [[ "$MODE" == preflight ]];then
  timeout --foreground --kill-after=10s 120s "$PY" -B -u -m src.n0p_pilot | tee "$TEMP/study.log"
  TRAINING=NO_RETRAINING_UNTRAINED_NONPROSPECTIVE_PILOT
  DISPOSITION=IID_REPLICATION_MECHANICS_ONLY_PROSPECTIVE_UNOPENED
else
  TRAINING=RECONSTRUCT_HISTORICAL_N0I_ZERO_NEW_UPDATES
  timeout --foreground --kill-after=20s 3600s "$PY" -B -u -m src.n0p_runner | tee "$TEMP/study.log"
  DISPOSITION="$(sed -n 's/^SCIENTIFIC_DISPOSITION=//p' "$TEMP/study.log" | tail -1)"
  case "$DISPOSITION" in
    LEARNED_SYNTHETIC_SELECTIVE_OPTION_IID_REPLICATION_QUAL_BOUNDED|LEARNED_SYNTHETIC_SELECTIVE_OPTION_IID_REPLICATION_NONQUAL) ;;
    *) echo 'ERROR: missing/invalid scientific disposition';exit 1;;
  esac
fi
echo '[4/5] Post-run source immutability'
"$PY" -B verify_manifest.py
"$PY" -B verify_n0p_parent.py
"$PY" -B verify_n0o_parent.py
PINS=PASS
STATUS=PASS
echo '[5/5] Completed'
