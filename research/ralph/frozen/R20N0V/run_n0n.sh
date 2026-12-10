#!/usr/bin/env bash
set -Eeuo pipefail
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=""
cd "$(dirname "${BASH_SOURCE[0]}")"
PY="${ELPIS_PHASE_PYTHON:-python3}"
MODE="${1:-preflight}"
TEMP="$(mktemp -d /dev/shm/elpis_r20n0n_runtime.XXXXXXXX)"
export TMPDIR="$TEMP" XDG_CACHE_HOME="$TEMP/cache" TORCHINDUCTOR_CACHE_DIR="$TEMP/inductor" TORCH_HOME="$TEMP/torch"
STATUS=FAIL TESTS=NOT_RUN PINS=NOT_VERIFIED PARENT=NOT_VERIFIED TRAINING=NOT_RUN DISPOSITION=NOT_RUN
finish(){
  local rc=$? bank=UNOPENED
  if [[ -f "$TEMP/study.log" ]] && grep -q '^EVAL_BEGIN ' "$TEMP/study.log";then bank=CONSUMED_ON_EVALUATION_START_OR_ERROR;fi
  echo '=== SEND BACK ==='
  echo 'PHASE=R20N0N_FROZEN_IID_DISTRIBUTION_ALIAS_REPLICATION_R0'
  echo "MECHANICAL_STATUS=$STATUS"
  echo "TESTS=$TESTS"
  echo "SOURCE_PINS=$PINS"
  echo "R20N0M_FROZEN_SOURCE_PARITY=$PARENT"
  echo "TRAINING=$TRAINING"
  echo "R20N0N_PROSPECTIVE_BANK=$bank"
  echo "SCIENTIFIC_DISPOSITION=$DISPOSITION"
  echo 'INTERVENTIONS=NO_NEW_POLICY_IID_ALIAS_REPLICATION_OF_PAIR_START_PLUS_COMPLETION'
  echo 'ALL_ARMS=FROZEN_N0M_POLICIES_QUALIFIED_PUBLIC_N_GUARD'
  echo 'INFERENCE_ORACLE=NONE'
  echo 'HISTORICAL_N0I=6_DIGESTS_3_OF_3_REQUIRED_BEFORE_EVAL'
  echo 'NATIVE_ELPIS=HOLD_NO_AUTHENTIC_R20L'
  echo 'OLDER_PROSPECTIVE_BANKS=CONSUMED_UNTOUCHED'
  echo 'INFERENCE_PERSISTENCE=NONE_RAM_ONLY_WEIGHTS'
  if [[ -f "$TEMP/study.log" ]];then
    grep -E '^(STUDY=|DESIGN=|IDENTICAL_GENERATOR_CONTRACT |N6_SEED |IID_N6_REPLICATION |METHODOLOGICAL_STATUS=|HISTORICAL_N0I_WEIGHT_PARITY |TRAINED_HISTORICAL_MISMATCH |HISTORICAL_ADMISSION=|INFERENCE_WEIGHT_IMMUTABILITY |FAMILY |PER_SEED |MEAN_GAINS |FROZEN_PROMOTION_GATES |SCIENTIFIC_DISPOSITION=|PILOT |PILOT_STATUS=)' "$TEMP/study.log" || true
  fi
  echo "EXIT_STATUS=$rc"
  rm -rf -- "$TEMP"
}
trap finish EXIT
[[ "$PWD" == /dev/shm/* ]] || { echo 'ERROR: requires /dev/shm extraction';exit 1; }
[[ -x "$PY" ]] || { echo "ERROR: Python unavailable: $PY";exit 1; }
[[ "$MODE" == preflight || "$MODE" == run ]] || { echo 'ERROR: invalid mode';exit 1; }
command -v timeout >/dev/null || { echo 'ERROR: timeout missing';exit 1; }
echo '[1/5] Source integrity and frozen ancestor qualification'
"$PY" -B verify_manifest.py
"$PY" -B verify_n0n_parent.py
"$PY" -B verify_n0m_parent.py
"$PY" -B verify_n0l_parent.py
"$PY" -B verify_n0k_parent.py
"$PY" -B verify_n0j_parent.py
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
PARENT=PASS_188_188_PLUS_ARCHIVED_PARENT_MANIFEST
echo '[2/5] Inherited and new unit tests'
timeout --foreground --kill-after=10s 180s "$PY" -B -m unittest discover -s tests -q 2>&1 | tee "$TEMP/tests.log"
COUNT="$(sed -n 's/^Ran \([0-9][0-9]*\) tests.*$/\1/p' "$TEMP/tests.log" | tail -1)"
[[ "$COUNT" == 631 ]] || { echo "ERROR: unexpected test count: $COUNT";exit 1; }
TESTS=631/631
echo '[3/5] Pilot or admitted prospective study'
if [[ "$MODE" == preflight ]];then
  timeout --foreground --kill-after=10s 120s "$PY" -B -u -m src.n0n_pilot | tee "$TEMP/study.log"
  TRAINING=NO_RETRAINING_UNTRAINED_NONPROSPECTIVE_PILOT
  DISPOSITION=PUBLIC_PAIR_OPTION_MECHANICS_ONLY_PROSPECTIVE_UNOPENED
else
  TRAINING=RECONSTRUCT_HISTORICAL_N0I_NO_NEW_UPDATES
  timeout --foreground --kill-after=20s 3600s "$PY" -B -u -m src.n0n_runner | tee "$TEMP/study.log"
  DISPOSITION="$(sed -n 's/^SCIENTIFIC_DISPOSITION=//p' "$TEMP/study.log" | tail -1)"
  case "$DISPOSITION" in
    LEARNED_SYNTHETIC_IID_OPTION_UTILITY_QUAL_BOUNDED|LEARNED_SYNTHETIC_IID_OPTION_UTILITY_NONQUAL) ;;
    *) echo 'ERROR: invalid disposition';exit 1;;
  esac
fi
echo '[4/5] Post-run immutable-source verification'
"$PY" -B verify_manifest.py
"$PY" -B verify_n0n_parent.py
"$PY" -B verify_n0m_parent.py
PINS=PASS
echo '[5/5] Completed'
STATUS=PASS
