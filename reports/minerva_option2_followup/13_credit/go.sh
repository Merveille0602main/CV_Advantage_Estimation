#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../.." && pwd)
runtime=${MINERVA_RUNTIME:-$HOME/.cache/minerva-pilot-runtime}
export PYTHONPATH="$runtime/libero/hf-libero-0.1.4:$root/src:$runtime/MINERVA-64c3cc8be364eb62df4f9fdc4bdccb1be9d1118e/src"
export MINERVA_WEIGHTS="$runtime/t05_0.54M" LIBERO_CONFIG_PATH="$runtime/libero/config"
export MUJOCO_GL=glx PYOPENGL_PLATFORM=glx PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 LP_NUM_THREADS=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA MESA_SHADER_CACHE_DISABLE=true GALLIUM_DRIVER=d3d12 MESA_LOADER_DRIVER_OVERRIDE=d3d12
export PYTHONPATH="$here:$here/../12_difficulty_survey:$PYTHONPATH"
cd "$here"
exec "$runtime/venv/bin/python" -B -u "$@"
