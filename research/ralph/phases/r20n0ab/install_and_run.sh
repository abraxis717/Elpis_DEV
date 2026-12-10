#!/usr/bin/env bash
# R20N0AB small successor to frozen AA; no overwrite, no prospective reuse.
set -euo pipefail
MODE=${1:-run}
[[ $MODE == preflight || $MODE == pilot || $MODE == run ]] || { echo 'ERROR=BAD_MODE';exit 2; }
ROOT=/mnt/primesauce/RALPH/research/R20N0
R20N0V="${ELPIS_TEST_PARENT_R20N0V:-$ROOT/frozen/R20N0V}"
R20N0W="${ELPIS_TEST_PARENT_R20N0W:-$ROOT/phases/R20N0W}"
R20N0X="${ELPIS_TEST_PARENT_R20N0X:-$ROOT/phases/R20N0X}"
R20N0Y="${ELPIS_TEST_PARENT_R20N0Y:-$ROOT/phases/R20N0Y}"
R20N0Z="${ELPIS_TEST_PARENT_R20N0Z:-$ROOT/phases/R20N0Z}"
R20N0AA="${ELPIS_TEST_PARENT_R20N0AA:-$ROOT/phases/R20N0AA}"
DEST=${ELPIS_TEST_DEST:-$ROOT/phases/R20N0AB}
BUNDLE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
PYBIN=${ELPIS_PHASE_PYTHON:-/mnt/primesauce/models/Elpis.MemT_DSV4Flash/PyTorch/DEV/venvs/torch-2.9.1-cu128/bin/python}
[[ -x "$PYBIN" ]] || { echo 'ERROR=MISSING_PYTHON';exit 2; }
# Verify every historical manifest digest (no dependence on Downloads).
for entry in \
  "${R20N0V}/SOURCE_SHA256.txt:73db495ecf198970d487641ed1b23dad4d9a03f928a7d183d87d265051309dbc" \
  "${R20N0W}/MANIFEST.sha256:4b9af13c85d3f8becd7f4c409edf21556615370ff386b56b305199ba05565559" \
  "${R20N0X}/MANIFEST.sha256:ee5f478b174d1db5ba7b5a8156cb5d285d42f5554967c85cbc283936613945c7" \
  "${R20N0Y}/MANIFEST.sha256:31978fc96284b994ade0586231b728bcf9470e1b9924e166d685be8e686a1278" \
  "${R20N0Z}/MANIFEST.sha256:6a2edfdfd93c55d473a48e60a6974e59432df42cc7062887d677731134c6cf20" \
  "${R20N0AA}/MANIFEST.sha256:a5f8b549a9d5784126b78db03264cd698268c77d2edbb1d3fa9f906ca8e37c5a"; do
  file=${entry%:*};expected=${entry##*:}
  [[ -f "$file" && "$(sha256sum "$file" | cut -d' ' -f1)" == "$expected" ]] || { echo "ERROR=PARENT_PIN:$file";exit 2; }
done
for entry in \
  "${R20N0V}:SOURCE_SHA256.txt" \
  "${R20N0W}:MANIFEST.sha256" \
  "${R20N0X}:MANIFEST.sha256" \
  "${R20N0Y}:MANIFEST.sha256" \
  "${R20N0Z}:MANIFEST.sha256" \
  "${R20N0AA}:MANIFEST.sha256" \
  "$BUNDLE:MANIFEST.sha256"; do
  dir=${entry%:*};name=${entry##*:}
  (cd "$dir" && sha256sum -c "$name" --status) || { echo "ERROR=SOURCE_DRIFT:$dir";exit 2; }
done
 echo 'SOURCE_PINS=PASS_V_W_X_Y_Z_AA_AB'
if [[ $MODE == preflight ]];then echo 'PREFLIGHT=PASS_NO_PERSISTENT_WRITES';exit 0;fi
STAGE='';WORK=''
cleanup(){
  local rc=$?
  trap - EXIT;set +e
  for d in "$WORK" "$STAGE";do
    if [[ -n "$d" && -d "$d" ]];then
      chmod -R u+w -- "$d" >/dev/null 2>&1
      rm -rf -- "$d" || { echo "ERROR=CLEANUP_FAILED:$d";rc=1; }
    fi
  done
  exit "$rc"
}
trap cleanup EXIT
mkdir -p -- "$(dirname "$DEST")"
if [[ -e "$DEST" || -L "$DEST" ]]; then
  [[ -d "$DEST" && ! -L "$DEST" ]] || { echo 'ERROR=INVALID_DEST';exit 2; }
  cmp -- "$BUNDLE/MANIFEST.sha256" "$DEST/MANIFEST.sha256" || { echo 'ERROR=EXISTING_PHASE_MISMATCH';exit 2; }
  (cd "$DEST" && sha256sum -c MANIFEST.sha256 --status) || { echo 'ERROR=INSTALLED_SOURCE_DRIFT';exit 2; }
  echo 'PERSISTENT_INSTALLATION=VERIFIED_EXISTING'
else
  STAGE=$(mktemp -d "$(dirname "$DEST")/.R20N0AB.stage.XXXXXXXX")
  cp -a -- "$BUNDLE/." "$STAGE/"
  (cd "$STAGE" && sha256sum -c MANIFEST.sha256 --status) || exit 2
  mv -T -- "$STAGE" "$DEST";STAGE=''
  chmod -R a-w -- "$DEST"
  echo 'PERSISTENT_INSTALLATION=COMMITTED'
fi
WORK=$(mktemp -d /dev/shm/elpis_r20n0ab.XXXXXXXX)
cp -a -- "$DEST/." "$WORK/"
chmod -R u+w -- "$WORK"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONHASHSEED=0
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES='' XDG_CACHE_HOME="$WORK/.cache" TMPDIR="$WORK"
export PYTHONPATH="$R20N0V:$R20N0W/src:$R20N0X/src:$R20N0Y/src:$R20N0Z/src:$R20N0AA/src:$WORK/src"
(cd "$WORK" && "$PYBIN" -B -m unittest discover -s "$WORK/tests" -p 'test_n0ab.py' -v)
(cd "$WORK" && "$PYBIN" -B -m unittest discover -s "$R20N0AA/tests" -p 'test_n0aa.py' -v)
(cd "$WORK" && "$PYBIN" -B "$WORK/src/n0ab_last_read_study.py" pilot)
if [[ $MODE == run ]];then
  (cd "$WORK" && timeout 1800s "$PYBIN" -B "$WORK/src/n0ab_last_read_study.py" evaluate)
fi
for entry in \
  "${R20N0V}:SOURCE_SHA256.txt" \
  "${R20N0W}:MANIFEST.sha256" \
  "${R20N0X}:MANIFEST.sha256" \
  "${R20N0Y}:MANIFEST.sha256" \
  "${R20N0Z}:MANIFEST.sha256" \
  "${R20N0AA}:MANIFEST.sha256" \
  "$DEST:MANIFEST.sha256";do
  dir=${entry%:*};name=${entry##*:}
  (cd "$dir" && sha256sum -c "$name" --status) || { echo "ERROR=POSTRUN_DRIFT:$dir";exit 2; }
done
chmod -R u+w -- "$WORK";rm -rf -- "$WORK";WORK=''
echo 'RUNTIME_CLEANUP=PASS'
echo 'PERSISTENT_SOURCE='"$DEST"
echo 'PERSISTENT_SOURCE_SHA256='"$(sha256sum "$DEST/MANIFEST.sha256" | cut -d' ' -f1)"
echo 'PARENT_AA_MANIFEST_SHA256='"$(sha256sum "$R20N0AA/MANIFEST.sha256" | cut -d' ' -f1)"
echo 'PARENT_AA_PRIOR_BANK=CONSUMED'
echo 'FILES_ADDED=5'
echo 'FILES_MODIFIED=0'
echo 'RUNTIME_STORAGE=TMPFS'
echo 'INFERENCE_NVME_WRITES=NONE_BY_DESIGN'
echo 'PERSISTENT_INSTALLATION=VERIFIED'
echo 'EXIT_STATUS=0'
