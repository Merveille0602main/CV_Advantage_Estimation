#!/usr/bin/env bash
#SBATCH --job-name=vla5090_test
#SBATCH --partition=gpu_5090
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --time=00:10:00
#SBATCH --no-requeue
#SBATCH --output=manifests/test5090-%j.out
#SBATCH --error=manifests/test5090-%j.err
set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
date
echo "$SLURM_JOB_ID $SLURM_JOB_PARTITION $(hostname) devices=${CUDA_VISIBLE_DEVICES:-none}"
test "$SLURM_JOB_PARTITION" = gpu_5090
source hpc/env5090.sh
test -s manifests/arch.ok
pids=()
for t in 0 5 2; do
    bash "$VLA_STAGE/go.sh" "$PWD/hpc/probe5090.py" "$t" > "manifests/test5090-$SLURM_JOB_ID-$t.log" 2>&1 &
    pids+=("$!")
    sleep 1
done
status=0
for p in "${pids[@]}"; do wait "$p" || status=1; done
for t in 0 5 2; do
    log="manifests/test5090-$SLURM_JOB_ID-$t.log"
    grep -E '^(SCORE_CHECK|GPU|NATIVE|MINERVA_POLICY|TRAIN_STEP|RENDERER)' "$log" || true
    if ! grep -qx "GPU5090_TASK_PASS $t" "$log"; then tail -30 "$log" >&2; status=1; fi
done
test "$status" = 0
echo GPU5090_PROBE_PASS
date
