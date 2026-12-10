#!/usr/bin/env bash
set -Eeuo pipefail
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=""
cd "$(dirname "${BASH_SOURCE[0]}")"
PY="${ELPIS_PHASE_PYTHON:-python3}"
MODE="${1:-preflight}"
TEMP=$(mktemp -d /dev/shm/elpis_r20n0d_runtime.XXXXXXXX)
export TMPDIR="$TEMP" XDG_CACHE_HOME="$TEMP/cache" TORCHINDUCTOR_CACHE_DIR="$TEMP/inductor" TORCH_HOME="$TEMP/torch"
STATUS=FAIL TESTS=NOT_RUN PINS=NOT_VERIFIED PARENT=NOT_VERIFIED TRAINING=NOT_RUN DISPOSITION=NOT_RUN
finish(){
 local rc=$?
 local bank=UNOPENED
 if [[ -f "$TEMP/study.log" ]] && grep -q '^EVAL_BEGIN ' "$TEMP/study.log"; then
   bank=CONSUMED_ON_EVALUATION_START_OR_ERROR
 fi
 echo '=== SEND BACK ==='
 echo 'PHASE=R20N0D_FROZEN_DONOR_OCCUPANCY_VS_DEPTH_MATCHED_RANDOM_R0'
 echo "MECHANICAL_STATUS=$STATUS"
 echo "TESTS=$TESTS"
 echo "SOURCE_PINS=$PINS"
 echo "R20N0C_PARENT_PARITY=$PARENT"
 echo "TRAINING=$TRAINING"
 echo "R20N0D_PROSPECTIVE_BANK=$bank"
 echo "SCIENTIFIC_DISPOSITION=$DISPOSITION"
 echo 'NATIVE_ELPIS=HOLD_NO_AUTHENTIC_TRAINED_R20L'
 echo 'OLDER_PROSPECTIVE_BANKS=CONSUMED_UNTOUCHED'
 echo 'OFFLINE_ORACLE=TRAINING_TEACHER_POSTHOC_ROOT_DIAGNOSTIC_ONLY'
 echo 'INFERENCE_PERSISTENCE=NONE_RAM_ONLY_WEIGHTS'
 if [[ -f "$TEMP/study.log" ]]; then
   grep -E '^(HISTORICAL_PARENT |TRAINING_OCCUPANCY |TRAINED_DIGESTS |FAMILY |PER_SEED |MEAN_GAIN_OCCUPANCY_VS_DEPTH_RANDOM=|MEAN_OCCUPANCY_GAP_VS_PAIR=|FAMILY_WINS=|FROZEN_PROMOTION_GATES |SCIENTIFIC_DISPOSITION=|PILOT |PILOT_DATA |PILOT_SPLIT=)' "$TEMP/study.log" || true
 fi
 echo "EXIT_STATUS=$rc"
 rm -rf -- "$TEMP"
}
trap finish EXIT
[[ "$PWD" == /dev/shm/* ]] || { echo 'ERROR: run only from /dev/shm'; exit 1; }
[[ -x "$PY" ]] || { echo "ERROR: Python executable unavailable: $PY"; exit 1; }
[[ "$MODE" == preflight || "$MODE" == run ]] || { echo 'ERROR: mode must be preflight or run'; exit 1; }
command -v timeout >/dev/null || { echo 'ERROR: timeout missing'; exit 1; }
echo '[1/5] Package integrity and frozen N0C lineage'
"$PY" -B verify_manifest.py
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
PARENT=PASS_93_93
echo '[2/5] Inherited plus new adversarial tests'
timeout --foreground --kill-after=10s 180s "$PY" -B -m unittest discover -s tests -q 2>&1 | tee "$TEMP/tests.log"
COUNT=$(sed -n 's/^Ran \([0-9][0-9]*\) tests.*$/\1/p' "$TEMP/tests.log" | tail -1)
[[ "$COUNT" == 334 ]] || { echo "ERROR: expected 334 tests, observed $COUNT"; exit 1; }
TESTS=334/334
echo '[3/5] Fixed-donor paired state-occupancy experiment'
if [[ "$MODE" == preflight ]]; then
  timeout --foreground --kill-after=10s 120s "$PY" -B -u -m src.n0d_pilot | tee "$TEMP/study.log"
  TRAINING=SMALL_DISJOINT_NONPROSPECTIVE_SMOKE
  DISPOSITION=NONPROSPECTIVE_MECHANICAL_VALIDATION_ONLY
else
  TRAINING=THREE_SEED_FROZEN_DONOR_PAIRED_OCCUPANCY
  timeout --foreground --kill-after=15s 1800s "$PY" -B -u -m src.n0d_runner | tee "$TEMP/study.log"
  DISPOSITION=$(sed -n 's/^SCIENTIFIC_DISPOSITION=//p' "$TEMP/study.log" | tail -1)
  [[ "$DISPOSITION" == LEARNED_SYNTHETIC_OCCUPANCY_UTILITY_QUAL || "$DISPOSITION" == LEARNED_SYNTHETIC_OCCUPANCY_UTILITY_NONQUAL ]] || { echo 'ERROR: missing prospective report'; exit 1; }
fi
echo '[4/5] Recheck source pins and parent parity after execution'
"$PY" -B verify_manifest.py
"$PY" -B verify_n0d_parent.py
PINS=PASS
echo '[5/5] Completed'
STATUS=PASS
