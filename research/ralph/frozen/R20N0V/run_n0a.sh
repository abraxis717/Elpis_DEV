#!/usr/bin/env bash
set -Eeuo pipefail
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=""
cd "$(dirname "${BASH_SOURCE[0]}")"
PY="${ELPIS_PHASE_PYTHON:-python3}"
MODE="${1:-run}"
TEMP=$(mktemp -d /dev/shm/elpis_r20n0a_runtime.XXXXXXXX)
export TMPDIR="$TEMP" XDG_CACHE_HOME="$TEMP/cache" TORCHINDUCTOR_CACHE_DIR="$TEMP/inductor" TORCH_HOME="$TEMP/torch"
STATUS=FAIL TESTS=NOT_RUN PINS=NOT_VERIFIED PARENT=NOT_VERIFIED TRAINING=NOT_RUN PROSPECTIVE=UNOPENED DISPOSITION=NOT_RUN
finish(){
 local rc=$?
 echo '=== SEND BACK ==='
 echo 'PHASE=R20N0A_MATCHED_MULTISTEP_ACTION_GAIN_DISTILLATION_R0'
 echo "MECHANICAL_STATUS=$STATUS"
 echo "TESTS=$TESTS"
 echo "SOURCE_PINS=$PINS"
 echo "FROZEN_R20M0H_SOURCE_PARITY=$PARENT"
 echo "TRAINING=$TRAINING"
 echo "R20N0A_PROSPECTIVE_BANK=$PROSPECTIVE"
 echo "SCIENTIFIC_DISPOSITION=$DISPOSITION"
 echo 'NATIVE_TRAINED_R20L=HOLD_SOURCE_BYTES_UNAVAILABLE'
 echo 'R20L_ORIGINAL_PROSPECTIVE_BANK=CONSUMED_UNTOUCHED'
 echo 'WEIGHT_STORAGE=RAM_ONLY_NO_CHECKPOINT'
 echo 'INFERENCE_PERSISTENCE=NONE'
 if [[ -f "$TEMP/study.log" ]]; then
   grep -E "^(FAMILY |DEPTH_SUMMARY )" "$TEMP/study.log" || true
   grep -E '^(FAMILY_MEAN_|FAMILY_WINS=|WEAK_RETURN=|REDUNDANT_RETURN=|TRAINING_SEEDS=|PER_SEED=|EXPLORATORY_GATES=|PARAMETERS_PER_ARM=|TRAINED_DIGESTS=)' "$TEMP/study.log" || true
 fi
 echo "EXIT_STATUS=$rc"
 rm -rf -- "$TEMP"
}
trap finish EXIT
[[ "$PWD" == /dev/shm/* ]] || { echo 'ERROR: run under /dev/shm only'; exit 1; }
[[ -x "$PY" ]] || { echo 'ERROR: configured Python missing'; exit 1; }
command -v timeout >/dev/null || { echo 'ERROR: timeout missing'; exit 1; }
[[ "$MODE" == preflight || "$MODE" == run ]] || { echo 'ERROR: mode must be preflight or run'; exit 1; }
echo '[1/5] Verify complete sealed source and original frozen members'
"$PY" -B verify_manifest.py
"$PY" -B verify_n0a_parent.py
"$PY" -B verify_parent_parity.py
"$PY" -B verify_r20m0a_parity.py
"$PY" -B verify_r20m0b_parity.py
"$PY" -B verify_r20m0c_parity.py
"$PY" -B verify_r20m0d_parity.py
"$PY" -B verify_r20m0e_r1_parity.py
"$PY" -B verify_r20m0f_parity.py
"$PY" -B verify_r20m0g_parity.py
PARENT=PASS_66_66

echo '[2/5] Inherited plus new tests'
timeout --foreground --kill-after=10s 120s "$PY" -B -m unittest discover -s tests -q 2>&1 | tee "$TEMP/tests.log"
COUNT=$(sed -n 's/^Ran \([0-9][0-9]*\) tests.*$/\1/p' "$TEMP/tests.log" | tail -1)
[[ "$COUNT" == 249 ]] || { echo "ERROR: expected 249 tests, got $COUNT"; exit 1; }
TESTS=249/249

echo '[3/5] Offline scientific learning study'
if [[ "$MODE" == preflight ]]; then
 timeout --foreground --kill-after=10s 150s "$PY" -B -u -m src.n0a_pilot | tee "$TEMP/study.log"
 TRAINING=PRELIMINARY_DISJOINT_PILOT
 DISPOSITION=NONPROSPECTIVE_PILOT_ONLY
else
 PROSPECTIVE=CONSUMED_ON_EXECUTION
 timeout --foreground --kill-after=10s 300s "$PY" -B -u -m src.n0a_runner | tee "$TEMP/study.log"
 TRAINING=MATCHED_THREE_SEED_PASS
 DISPOSITION=$(sed -n 's/^SCIENTIFIC_DISPOSITION=//p' "$TEMP/study.log" | tail -1)
 [[ "$DISPOSITION" == EXPLORATORY_UTILITY_PASS || "$DISPOSITION" == SCIENTIFIC_NONQUAL ]] || { echo 'ERROR: scientific disposition missing'; exit 1; }
fi

echo '[4/5] Source postcheck and parent parity'
"$PY" -B verify_manifest.py
"$PY" -B verify_n0a_parent.py
PINS=PASS
echo '[5/5] Complete'
STATUS=PASS
