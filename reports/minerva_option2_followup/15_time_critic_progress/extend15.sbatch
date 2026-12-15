#!/usr/bin/env bash
#SBATCH --partition=gpu_5090
#SBATCH --job-name=adv15
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:25:00
#SBATCH --no-requeue
#SBATCH --output=stage15/%A_%a.out
#SBATCH --error=stage15/%A_%a.err
set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
test "$SLURM_JOB_PARTITION" = gpu_5090
source hpc/env5090.sh
test -s manifests/gpu-tested.ok
test -n "$CUDA_VISIBLE_DEVICES"
test -n "$SLURM_ARRAY_TASK_ID"
d="$VLA_ROOT/stage15"
L=5
N=8
((SLURM_ARRAY_TASK_ID<N))
echo "START $SLURM_JOB_ID $(date -Is)"
# Test the first real sample before processing the rest of this shard.
args=("$VLA_ROOT/hpc/long15.py" "$d/metadata.csv" "$d/extra" EGL5090)
offset=$((SLURM_ARRAY_TASK_ID*L))
if [[ ! -s "$d/checked" ]]; then
  bash "$VLA_STAGE/go.sh" "${args[@]}" "$offset" "$((L*N))" --probe
  echo "$SLURM_JOB_ID" > "$d/checked"
fi
workers=()
for ((w=0;w<L;w++)); do
  lane=$((offset+w))
  bash "$VLA_STAGE/go.sh" "${args[@]}" "$lane" "$((L*N))" >"$d/job-$SLURM_JOB_ID-$lane.log" 2>&1 &
  workers+=("$!")
  sleep 1
done
rc=0
for pid in "${workers[@]}"; do wait "$pid" || rc=1; done
echo "END $SLURM_JOB_ID rc=$rc $(date -Is)"
exit "$rc"
