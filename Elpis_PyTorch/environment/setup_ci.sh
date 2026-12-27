#!/usr/bin/env bash
# The CPU environment of Elpis PyTorch CI: Python 3.11, the pinned dependencies, the pinned torch CPU wheel, and this
# tree installed editable without dependency resolution. Nothing of the surrounding repository is installed.
#
#   environment/setup_ci.sh VENV_DIR
set -euo pipefail
venv=${1:?usage: environment/setup_ci.sh VENV_DIR}
cd "$(dirname "$0")/.."
python -c 'import sys; assert sys.version_info[:2] == (3, 11), sys.version'
python -m venv "$venv"
py="$venv/bin/python"
"$py" -m pip install -r environment/requirements-ci.txt
"$py" -m pip install --no-deps --index-url https://download.pytorch.org/whl/cpu "torch==2.8.0"
"$py" -m pip install --no-deps --no-build-isolation -e .
"$py" -m pip check
"$py" -c 'import numpy, torch; assert torch.__version__.endswith("+cpu"), torch.__version__; print("torch", torch.__version__, "numpy", numpy.__version__)'
