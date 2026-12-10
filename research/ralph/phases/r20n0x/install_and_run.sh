#!/usr/bin/env bash
# Authorized persistent DEV source installation; all training/evaluation volatile.
set -euo pipefail
MODE=${1:-run}
[[ "$MODE" == preflight || "$MODE" == pilot || "$MODE" == run ]] || { echo 'ERROR=BAD_MODE' >&2; exit 2; }
PV=/mnt/primesauce/RALPH/research/R20N0/frozen/R20N0V
PW=/mnt/primesauce/RALPH/research/R20N0/phases/R20N0W
DEST=/mnt/primesauce/RALPH/research/R20N0/phases/R20N0X
if [[ ${ELPIS_LOCAL_TEST_OVERRIDE:-0} == 1 ]]; then
 PV=${ELPIS_TEST_PARENT_V:?};PW=${ELPIS_TEST_PARENT_W:?};DEST=${ELPIS_TEST_DEST:?}
fi
PV_SHA=73db495ecf198970d487641ed1b23dad4d9a03f928a7d183d87d265051309dbc
PW_SHA=4b9af13c85d3f8becd7f4c409edf21556615370ff386b56b305199ba05565559
BUNDLE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
PY=${ELPIS_PHASE_PYTHON:-/mnt/primesauce/models/Elpis.MemT_DSV4Flash/PyTorch/DEV/venvs/torch-2.9.1-cu128/bin/python}
[[ -x "$PY" ]] || { echo 'ERROR=MISSING_PINNED_PYTHON' >&2; exit 2; }
[[ -f "$PV/SOURCE_SHA256.txt" && -f "$PW/MANIFEST.sha256" ]] || { echo 'ERROR=MISSING_PERSISTENT_PARENT' >&2;exit 2; }
[[ $(sha256sum "$PV/SOURCE_SHA256.txt" | cut -d' ' -f1) == "$PV_SHA" ]] || { echo 'ERROR=FROZEN_PARENT_MANIFEST_PIN_FAIL' >&2;exit 2; }
[[ $(sha256sum "$PW/MANIFEST.sha256" | cut -d' ' -f1) == "$PW_SHA" ]] || { echo 'ERROR=R20N0W_MANIFEST_PIN_FAIL' >&2;exit 2; }
(cd "$PV" && sha256sum --status -c SOURCE_SHA256.txt) || { echo 'ERROR=FROZEN_PARENT_DRIFT' >&2;exit 2; }
(cd "$PW" && sha256sum --status -c MANIFEST.sha256) || { echo 'ERROR=R20N0W_SOURCE_DRIFT' >&2;exit 2; }
(cd "$BUNDLE" && sha256sum --status -c MANIFEST.sha256) || { echo 'ERROR=NEW_SOURCE_DRIFT' >&2;exit 2; }
if [[ "$MODE" == preflight ]]; then
 echo 'PERSISTENT_PARENT_V_PARITY=PASS'
 echo 'PERSISTENT_PARENT_W_PARITY=PASS'
 echo 'NEW_DELTA_PARITY=PASS'
 echo 'PREFLIGHT_NO_DISK_MUTATION=PASS'
 exit 0
fi
STAGE='';WORK=''
cleanup() {
 local rc=$?
 trap - EXIT
 set +e
 if [[ -n "$WORK" && -d "$WORK" ]]; then
   chmod -R u+w -- "$WORK"
   rm -rf -- "$WORK" || { echo 'ERROR=TMPFS_CLEANUP_FAILURE' >&2; rc=1; }
   WORK=''
 fi
 if [[ -n "$STAGE" && -d "$STAGE" ]]; then
   chmod -R u+w -- "$STAGE"
   rm -rf -- "$STAGE" || { echo 'ERROR=INSTALL_STAGE_CLEANUP_FAILURE' >&2; rc=1; }
   STAGE=''
 fi
 exit "$rc"
}
trap cleanup EXIT
mkdir -p -- "$(dirname "$DEST")"
if [[ -e "$DEST" || -L "$DEST" ]]; then
 [[ -d "$DEST" && ! -L "$DEST" ]] || { echo 'ERROR=DEST_NOT_DIRECTORY' >&2; exit 2; }
 cmp -- "$BUNDLE/MANIFEST.sha256" "$DEST/MANIFEST.sha256" || { echo 'ERROR=EXISTING_SOURCE_MANIFEST_DRIFT' >&2; exit 2; }
 (cd "$DEST" && sha256sum --status -c MANIFEST.sha256) || { echo 'ERROR=EXISTING_PHASE_SOURCE_DRIFT' >&2;exit 2; }
 echo 'PERSISTENT_INSTALLATION=VERIFIED_EXISTING'
else
 STAGE=$(mktemp -d "$(dirname "$DEST")/.R20N0X.stage.XXXXXXXX")
 cp -a -- "$BUNDLE/." "$STAGE/"
 (cd "$STAGE" && sha256sum --status -c MANIFEST.sha256) || { echo 'ERROR=STAGED_SOURCE_DRIFT' >&2; exit 2; }
 mv -T -- "$STAGE" "$DEST"
 STAGE=''
 chmod -R a-w -- "$DEST"
 echo 'PERSISTENT_INSTALLATION=PASS'
fi
WORK=$(mktemp -d /dev/shm/elpis_r20n0x.XXXXXXXX)
cp -a -- "$DEST/." "$WORK/"
# The previous R20N0W cleanup error came from this a-w directory inheritance.
chmod -R u+w -- "$WORK"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES='' XDG_CACHE_HOME="$WORK/.cache" TMPDIR=/dev/shm
export PYTHONPATH="$PV:$PW/src:$WORK/src"
"$PY" -B -m unittest discover -s "$WORK/tests" -p 'test_n0x.py' -v
"$PY" -B "$WORK/src/n0x_residual_training.py" pilot
if [[ "$MODE" == run ]]; then
 "$PY" -B "$WORK/src/n0x_residual_training.py" evaluate
fi
(cd "$DEST" && sha256sum --status -c MANIFEST.sha256) || { echo 'ERROR=POSTRUN_PHASE_SOURCE_DRIFT' >&2; exit 2; }
(cd "$PW" && sha256sum --status -c MANIFEST.sha256) || { echo 'ERROR=POSTRUN_W_DRIFT' >&2; exit 2; }
(cd "$PV" && sha256sum --status -c SOURCE_SHA256.txt) || { echo 'ERROR=POSTRUN_V_DRIFT' >&2; exit 2; }
# Clean temporary runtime BEFORE claiming final success.
chmod -R u+w -- "$WORK"
rm -rf -- "$WORK"
WORK=''
echo 'RUNTIME_CLEANUP=PASS'
echo "PERSISTENT_SOURCE=$DEST"
echo "PERSISTENT_SOURCE_SHA256=$(sha256sum "$DEST/MANIFEST.sha256" | cut -d' ' -f1)"
echo "FROZEN_PARENT_SHA256=$PV_SHA"
echo "R20N0W_PARENT_SHA256=$PW_SHA"
echo 'FILES_ADDED=6'
echo 'FILES_MODIFIED=0'
echo "HANDOFF_BYTES=${ELPIS_HANDOFF_BYTES:-not_provided}"
echo 'RUNTIME_STORAGE=TMPFS'
echo 'RUNTIME_PERSISTENCE=NONE'
echo 'INFERENCE_NVME_WRITES=NONE_BY_DESIGN'
echo 'PERSISTENT_INSTALLATION=VERIFIED'
echo 'EXIT_STATUS=0'
