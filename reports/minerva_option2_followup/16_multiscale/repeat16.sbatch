#!/usr/bin/env bash
#SBATCH --partition=gpu_5090
#SBATCH --job-name=adv16repeat
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:18:00
#SBATCH --no-requeue
#SBATCH --output=stage16/logs/%A_%a.out
#SBATCH --error=stage16/logs/%A_%a.err
set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
source hpc/env5090.sh
test "$SLURM_JOB_PARTITION" = gpu_5090
test -s manifests/gpu-tested.ok
test -n "$CUDA_VISIBLE_DEVICES"
d="$VLA_ROOT/stage16"
echo "START $SLURM_JOB_ID $(date -Is)"
workers=()
for w in 0 1 2 3; do
    bash "$VLA_STAGE/go.sh" "$VLA_ROOT/hpc/repeat16.py" "$d/metadata.csv" "$d/extra" "$SLURM_ARRAY_TASK_ID" "$w" >"$d/logs/$SLURM_JOB_ID-$w.log" 2>&1 &
    workers+=("$!")
    sleep 1
done
rc=0
for pid in "${workers[@]}"; do wait "$pid" || rc=1; done
echo "END $SLURM_JOB_ID rc=$rc $(date -Is)"
exit "$rc"
