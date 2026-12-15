#!/usr/bin/env bash
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd -P)
source "$here/../../hpc/env.sh"
if [[ -z "${SLURM_JOB_ID:-}" || -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    echo "A Slurm job with an allocated GPU is required. No simulation was started." >&2
    exit 2
fi
cd "$VLA_STAGE"
exec "$VIRTUAL_ENV/bin/python" -Bu "$@"
