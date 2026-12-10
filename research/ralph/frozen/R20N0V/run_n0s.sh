#!/usr/bin/env bash
set -Eeuo pipefail
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=""
cd "$(dirname "${BASH_SOURCE[0]}")"
PY="${ELPIS_PHASE_PYTHON:-python3}"
MODE="${1:-preflight}"
TEMP="$(mktemp -d /dev/shm/elpis_r20n0s_runtime.XXXXXXXX)"
export TMPDIR="$TEMP" XDG_CACHE_HOME="$TEMP/cache" TORCHINDUCTOR_CACHE_DIR="$TEMP/inductor" TORCH_HOME="$TEMP/torch"
STATUS=FAIL TESTS=NOT_RUN PINS=NOT_VERIFIED PARENT=NOT_VERIFIED TRAINING=NOT_RUN DISPOSITION=NOT_RUN
finish(){
  local rc=$? bank=UNOPENED
  if [[ -f "$TEMP/study.log" ]] && grep -q '^EVAL_BEGIN ' "$TEMP/study.log"; then bank=CONSUMED_ON_EVALUATION_START_OR_ERROR;fi
  echo '=== SEND BACK ==='
  echo 'PHASE=R20N0S_FROZEN_BINARY_OPTION_EXACT_REGRET_CEILING_R0'
  echo "MECHANICAL_STATUS=$STATUS"
  echo "TESTS=$TESTS"
  echo "SOURCE_PINS=$PINS"
  echo "R20N0R_FROZEN_SOURCE_PARITY=$PARENT"
  echo "TRAINING=$TRAINING"
  echo "R20N0S_PROSPECTIVE_PUBLIC_SCENE_BANK=$bank"
  echo "SCIENTIFIC_DISPOSITION=$DISPOSITION"
  echo 'PARENT_R20N0R=LEARNED_SYNTHETIC_EXACT_TEACHER_SUPPORT_FACTORIAL_UTILITY_NONQUAL'
  echo 'EXACT_VALUE=OFFLINE_FROZEN_POLICY_EXPECTATION_ONLY_NOT_QSTAR'
  echo 'DIAGNOSTIC_ORACLE=PUBLIC_SCENE_EXACT_VALUE_SIGN_OFFLINE_ONLY_NOT_DEPLOYABLE'
  echo 'RUNTIME_ORACLE=NONE'
  echo 'NEW_TRAINING_UPDATES=NONE_ONLY_HISTORICAL_RECONSTRUCTION'
  echo 'NATIVE_ELPIS=HOLD_NO_AUTHENTIC_R20L_PARENT'
  echo 'OLDER_PROSPECTIVE_BANKS=CONSUMED_UNTOUCHED'
  echo 'INFERENCE_PERSISTENCE=NONE_RAM_ONLY_WEIGHTS'
  if [[ -f "$TEMP/study.log" ]];then
    grep -E '^(STUDY=|DESIGN=|HISTORICAL_N0I_WEIGHT_PARITY |R20N0R_HISTORICAL_HEAD_PARITY |R20N0R_HISTORICAL_HEAD_MISMATCH |HISTORICAL_ADMISSION=|MODEL_AND_HEAD_IMMUTABILITY |FAMILY |PER_SEED |DESCRIPTIVE_3SEED_T95_CI|OFFLINE_CEILING_ATTRIBUTION |FROZEN_DIAGNOSTIC_CHECKS |DESCRIPTIVE_CEILING_CLASS=|SCIENTIFIC_DISPOSITION=|PILOT_STATUS=|PILOT_PUBLIC_SCENE )' "$TEMP/study.log" || true
  fi
  echo "EXIT_STATUS=$rc"
  rm -rf -- "$TEMP"
}
trap finish EXIT
[[ "$PWD" == /dev/shm/* ]] || { echo 'ERROR: run only from volatile /dev/shm extraction';exit 1; }
[[ -x "$PY" ]] || { echo "ERROR: missing Python $PY";exit 1; }
[[ "$MODE" == preflight || "$MODE" == run ]] || { echo 'ERROR: invalid mode';exit 1; }
command -v timeout >/dev/null || { echo 'ERROR: timeout unavailable';exit 1; }
echo '[1/5] Source SHA authority and all frozen source ancestors'
"$PY" -B verify_manifest.py
for v in verify_n0s_parent.py verify_n0r_parent.py verify_n0q_parent.py verify_n0p_parent.py verify_n0o_parent.py verify_n0n_parent.py verify_n0m_parent.py \
  verify_n0l_parent.py verify_n0k_parent.py verify_n0j_parent.py verify_n0i_parent.py \
  verify_n0h_parent.py verify_n0g_parent.py verify_n0f_parent.py verify_n0e_parent.py \
  verify_n0d_parent.py verify_n0c_parent.py verify_n0b_parent.py verify_n0a_parent.py \
  verify_parent_parity.py verify_r20m0a_parity.py verify_r20m0b_parity.py \
  verify_r20m0c_parity.py verify_r20m0d_parity.py verify_r20m0e_r1_parity.py \
  verify_r20m0f_parity.py verify_r20m0g_parity.py;do
  "$PY" -B "$v"
done
PARENT=PASS_239_239_PLUS_ARCHIVED_PARENT_MANIFEST
echo '[2/5] All inherited/new unit tests'
timeout --foreground --kill-after=10s 300s "$PY" -B -m unittest discover -s tests -q 2>&1 | tee "$TEMP/tests.log"
COUNT="$(sed -n 's/^Ran \([0-9][0-9]*\) tests.*$/\1/p' "$TEMP/tests.log" | tail -1)"
[[ "$COUNT" == 837 ]] || { echo "ERROR: unexpected test count $COUNT";exit 1; }
TESTS="${COUNT}/${COUNT}"
echo '[3/5] Disjoint untrained public pilot or fresh offline exact-regret study'
if [[ "$MODE" == preflight ]];then
  timeout --foreground --kill-after=10s 120s "$PY" -B -u -m src.n0s_pilot | tee "$TEMP/study.log"
  TRAINING=UNTRAINED_FIVE_SCENE_MECHANICAL_PILOT_ONLY
  DISPOSITION=MECHANICS_ONLY_PROSPECTIVE_UNOPENED
else
  TRAINING=FROZEN_R20N0I_PLUS_ALL_FOUR_R20N0R_HEADS_PER_SEED_RECONSTRUCTED_NO_NEW_TRAINING
  timeout --foreground --kill-after=20s 5400s "$PY" -B -u -m src.n0s_runner | tee "$TEMP/study.log"
  DISPOSITION="$(sed -n 's/^SCIENTIFIC_DISPOSITION=//p' "$TEMP/study.log" | tail -1)"
  [[ "$DISPOSITION" == LEARNED_SYNTHETIC_OFFLINE_OPTION_REGRET_CEILING_DIAGNOSTIC_ONLY ]] || { echo 'ERROR: scientific diagnostic marker missing';exit 1; }
fi
echo '[4/5] Post-run source, frozen lineage, cache and immutability verification'
"$PY" -B verify_manifest.py
"$PY" -B verify_n0s_parent.py
"$PY" -B verify_n0r_parent.py
PINS=PASS STATUS=PASS
echo '[5/5] Completed'
