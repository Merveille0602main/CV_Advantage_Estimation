#!/usr/bin/env bash
# Source this file from the deployment folder. No jobs are created here.
export VLA_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
export VLA_PROJECT="$VLA_ROOT/project"
export MINERVA_RUNTIME="$VLA_ROOT/runtime"
export VIRTUAL_ENV="$MINERVA_RUNTIME/venv"
export PATH="$VIRTUAL_ENV/bin:$PATH"
export VLA_STAGE="$VLA_ROOT/work/13_credit"
export VLA_FOLLOW="$VLA_PROJECT/reports/minerva_option2_followup"
export MINERVA_WEIGHTS="$MINERVA_RUNTIME/t05_0.54M"
export LIBERO_CONFIG_PATH="$MINERVA_RUNTIME/libero/config"
export STUDY_ROOT="$VLA_PROJECT/reports/minerva_three/run01"
export MINERVA_FIRST_RUN="$VLA_PROJECT/reports/minerva_goal13/20261119_run01"
export PYTHONPATH="$VLA_STAGE:$VLA_FOLLOW/12_difficulty_survey:$VLA_FOLLOW/06_event_confirmation/simulator:$VLA_FOLLOW/05_natural_drawer/simulator:$MINERVA_RUNTIME/libero/hf-libero-0.1.4:$VLA_PROJECT/src:$VLA_PROJECT/reports/minerva_three/scripts:$VLA_PROJECT/reports/minerva_goal13/scripts:$MINERVA_RUNTIME/MINERVA-64c3cc8be364eb62df4f9fdc4bdccb1be9d1118e/src"
export PYTHONNOUSERSITE=1 PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
export HF_HOME="$VLA_ROOT/cache/hf" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export WANDB_MODE=disabled TOKENIZERS_PARALLELISM=false
export MPLCONFIGDIR="$VLA_ROOT/cache/mpl" NUMBA_CACHE_DIR="$VLA_ROOT/cache/numba" TORCH_HOME="$VLA_ROOT/cache/torch"
export XDG_CACHE_HOME="$VLA_ROOT/cache" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
unset PYTHONHOME MESA_D3D12_DEFAULT_ADAPTER_NAME MESA_LOADER_DRIVER_OVERRIDE GALLIUM_DRIVER
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
    export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
else
    # Only module and checkpoint checks on login nodes, never start a simulator.
    export MUJOCO_GL=glx PYOPENGL_PLATFORM=glx
fi
