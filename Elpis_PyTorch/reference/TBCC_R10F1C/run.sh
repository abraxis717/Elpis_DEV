#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
STAGE=entry; TMP=''
finish(){ rc=$?; trap - EXIT; set +e; if [[ -n "$TMP" ]]; then rm -rf -- "$TMP"; fi; python3 -I -S -B package.py "$STAGE" "$rc"; prc=$?; if (( prc != 0 )); then exit "$prc"; fi; exit "$rc"; }
trap finish EXIT
mountpoint -q /mnt/primesauce
ulimit -c 0
ulimit -f 8192
STAGE=package_integrity
sha256sum -c SHA256SUMS > package_input.log
STAGE=volatile_environment
[[ $(findmnt -n -o FSTYPE --target /dev/shm) == tmpfs ]]
TMP=$(mktemp -d /dev/shm/tbcc-r10f1c.XXXXXX)
export TMPDIR="$TMP" XDG_CACHE_HOME="$TMP/cache" HF_HOME="$TMP/hf" TORCH_HOME="$TMP/torch" CUDA_CACHE_PATH="$TMP/cuda" TRITON_CACHE_DIR="$TMP/triton" MPLCONFIGDIR="$TMP/mpl" TIKTOKEN_CACHE_DIR="$TMP/tiktoken" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_DEVICE_ORDER=PCI_BUS_ID HOLODIFF_ALLOW_FLASH_SDPA=0
unset PYTHONPATH LD_PRELOAD LD_LIBRARY_PATH
STAGE=preflight
python3 -I -S -B verify.py pre > preflight.json 2>preflight.err
python3 -I -S -B verify_c1.py pre > r10c1_pre.json 2>r10c1_pre.err
python3 -I -S -B verify_c2.py pre > r10c2_pre.json 2>r10c2_pre.err
python3 -I -S -B verify_c3.py pre > r10c3_pre.json 2>r10c3_pre.err
python3 -I -S -B verify_c4a.py pre > r10c4a_pre.json 2>r10c4a_pre.err
python3 -I -S -B verify_c4a1.py pre > r10c4a1_pre.json 2>r10c4a1_pre.err
python3 -I -S -B verify_c4a2.py pre > r10c4a2_pre.json 2>r10c4a2_pre.err
python3 -I -S -B verify_c4b0.py pre > r10c4b0_pre.json 2>r10c4b0_pre.err
python3 -I -S -B verify_c4b1.py pre > r10c4b1_pre.json 2>r10c4b1_pre.err
python3 -I -S -B verify_d0.py pre > r10d0_pre.json 2>r10d0_pre.err
python3 -I -S -B verify_d1.py pre > r10d1_pre.json 2>r10d1_pre.err
python3 -I -S -B verify_d2.py pre > r10d2_pre.json 2>r10d2_pre.err
python3 -I -S -B verify_e0.py pre > r10e0_pre.json 2>r10e0_pre.err
python3 -I -S -B verify_e1.py pre > r10e1_pre.json 2>r10e1_pre.err
python3 -I -S -B verify_e2.py pre > r10e2_pre.json 2>r10e2_pre.err
python3 -I -S -B verify_e3a.py pre > r10e3a_pre.json 2>r10e3a_pre.err
python3 -I -S -B verify_e3b.py pre > r10e3b_pre.json 2>r10e3b_pre.err
python3 -I -S -B verify_f0.py pre > r10f0_pre.json 2>r10f0_pre.err
python3 -I -S -B verify_f0a.py pre > r10f0a_pre.json 2>r10f0a_pre.err
python3 -I -S -B verify_f0b.py pre > r10f0b_pre.json 2>r10f0b_pre.err
python3 -I -S -B verify_f1.py pre > r10f1_pre.json 2>r10f1_pre.err
python3 -I -S -B verify_f1a.py pre > r10f1a_pre.json 2>r10f1a_pre.err
python3 -I -S -B verify_f1b.py pre > r10f1b_pre.json 2>r10f1b_pre.err
MEM=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo); (( MEM >= 8*1024*1024 ))
STAGE=gpu_admission
nvidia-smi --query-gpu=name,uuid,compute_cap,memory.free --format=csv,noheader,nounits > gpu_inventory.log
GPU=$(python3 -I -S -B - <<'PY'
import csv
rows=[list(map(str.strip,r)) for r in csv.reader(open('gpu_inventory.log'))]
r=[r for r in rows if len(r)==4 and 'PRO 4000' in r[0].upper() and r[2]=='12.0' and int(r[3])>=8192]
if len(r)!=1:raise RuntimeError('unique Blackwell with >=8192 MiB free required')
print(r[0][1])
PY
)
export CUDA_VISIBLE_DEVICES="$GPU"
STAGE=consistency_transport_panel
HOST=/mnt/primesauce/models/Sophontic_AI/runtime/torch28-cu128-uy3gy4rv/bin/python
timeout -k 5s 900s "$HOST" -I -B panel.py > actual.json 2>actual.err
STAGE=postflight
python3 -I -S -B verify.py post > postflight.json 2>postflight.err
python3 -I -S -B verify_c1.py post > r10c1_post.json 2>r10c1_post.err
python3 -I -S -B verify_c2.py post > r10c2_post.json 2>r10c2_post.err
python3 -I -S -B verify_c3.py post > r10c3_post.json 2>r10c3_post.err
python3 -I -S -B verify_c4a.py post > r10c4a_post.json 2>r10c4a_post.err
python3 -I -S -B verify_c4a1.py post > r10c4a1_post.json 2>r10c4a1_post.err
python3 -I -S -B verify_c4a2.py post > r10c4a2_post.json 2>r10c4a2_post.err
python3 -I -S -B verify_c4b0.py post > r10c4b0_post.json 2>r10c4b0_post.err
python3 -I -S -B verify_c4b1.py post > r10c4b1_post.json 2>r10c4b1_post.err
python3 -I -S -B verify_d0.py post > r10d0_post.json 2>r10d0_post.err
python3 -I -S -B verify_d1.py post > r10d1_post.json 2>r10d1_post.err
python3 -I -S -B verify_d2.py post > r10d2_post.json 2>r10d2_post.err
python3 -I -S -B verify_e0.py post > r10e0_post.json 2>r10e0_post.err
python3 -I -S -B verify_e1.py post > r10e1_post.json 2>r10e1_post.err
python3 -I -S -B verify_e2.py post > r10e2_post.json 2>r10e2_post.err
python3 -I -S -B verify_e3a.py post > r10e3a_post.json 2>r10e3a_post.err
python3 -I -S -B verify_e3b.py post > r10e3b_post.json 2>r10e3b_post.err
python3 -I -S -B verify_f0.py post > r10f0_post.json 2>r10f0_post.err
python3 -I -S -B verify_f0a.py post > r10f0a_post.json 2>r10f0a_post.err
python3 -I -S -B verify_f0b.py post > r10f0b_post.json 2>r10f0b_post.err
python3 -I -S -B verify_f1.py post > r10f1_post.json 2>r10f1_post.err
python3 -I -S -B verify_f1a.py post > r10f1a_post.json 2>r10f1a_post.err
python3 -I -S -B verify_f1b.py post > r10f1b_post.json 2>r10f1b_post.err
STAGE=complete
