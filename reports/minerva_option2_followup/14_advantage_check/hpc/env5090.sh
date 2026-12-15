#!/usr/bin/env bash
# Source after the Slurm allocation has assigned CUDA_VISIBLE_DEVICES.
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
export VLA_STAGE="$VLA_ROOT/egl/13_credit"
export PYTHONPATH="$VLA_ROOT/hpc:$VLA_STAGE:$VLA_ROOT/runtime/torch271-cu128:$PYTHONPATH"
export CUDA_CACHE_PATH="$VLA_ROOT/cache/cuda" TRITON_CACHE_DIR="$VLA_ROOT/cache/triton"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export NVIDIA_TF32_OVERRIDE=0
export PYTHONOPTIMIZE=0
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
    export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
fi
