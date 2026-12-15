#!/usr/bin/env bash
#SBATCH --job-name=vla13_probe
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --time=00:10:00
#SBATCH --no-requeue
#SBATCH --output=manifests/probe-%j.out
#SBATCH --error=manifests/probe-%j.err
set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
date
echo "Slurm job $SLURM_JOB_ID on $(hostname) with device ${CUDA_VISIBLE_DEVICES:-none}"
source hpc/env.sh
test -s manifests/work.ok
test -s manifests/scores.log
grep -q SCORE_CHECK_PASS manifests/scores.log
time bash work/13_credit/go.sh "$PWD/hpc/check_render.py"
date
