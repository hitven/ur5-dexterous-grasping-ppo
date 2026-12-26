#!/usr/bin/env bash
set -euo pipefail

source /home/hitven/miniforge3/etc/profile.d/conda.sh
conda activate isaacgym

export LD_LIBRARY_PATH=/usr/lib/wsl/lib:${CONDA_PREFIX}/lib
export LD_PRELOAD=${CONDA_PREFIX}/lib/libpython3.8.so.1.0

cd "$(dirname "$0")"
python smoke_test.py --config smoke_config.json "$@"