#!/usr/bin/env bash
set -euo pipefail
umask 077
here=$(cd "$(dirname "$0")" && pwd -P)
source "$here/../../hpc/env5090.sh"
if [[ -z "${SLURM_JOB_ID:-}" || -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    echo 'No Slurm GPU allocation. No processing started.' >&2
    exit 2
fi
cd "$VLA_STAGE"
exec "$VIRTUAL_ENV/bin/python" -Bu "$VLA_ROOT/hpc/run5090.py" "$@"
