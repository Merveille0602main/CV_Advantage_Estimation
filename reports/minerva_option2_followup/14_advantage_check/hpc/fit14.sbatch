#!/usr/bin/env bash
#SBATCH --job-name=vla14_value
#SBATCH --partition=gpu_5090
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --time=00:10:00
#SBATCH --no-requeue
#SBATCH --output=manifests/fit14-%j.out
#SBATCH --error=manifests/fit14-%j.err
set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
source hpc/env5090.sh
test "$SLURM_JOB_PARTITION" = gpu_5090
test -s manifests/verified13.sha256
test -s hpc/design14.md
test ! -e analysis14/frozen.json
date
bash "$VLA_STAGE/go.sh" "$PWD/hpc/fit14.py"
date
