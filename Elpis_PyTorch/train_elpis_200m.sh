#!/usr/bin/env bash
# Train the 200M preset (elpis-200m). Extra arguments go to the harness, which prints the resolved plan and memory
# estimate before allocating and stops with the reason if the machine cannot hold it.
#
#   ./train_elpis_200m.sh --dataset /mnt/primesauce/datasets/corpus --output-dir /mnt/primesauce/Elpis_Training/200M
#   ./train_elpis_200m.sh --plan-only --hardware ouroboros
#
# --resume continues from OUTPUT_DIR; --device/--precision override the hardware choice; --dry-run checks everything.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PYTHONPATH="$here/src:$here/Tower/src:$here/OODA/src:$here/OODA/Hermes/src${PYTHONPATH:+:$PYTHONPATH}"
exec "${PYTHON:-python3}" -m elpis_unified.scale.train --preset elpis-200m "$@"
