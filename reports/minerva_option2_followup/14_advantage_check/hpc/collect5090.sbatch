#!/usr/bin/env bash
#SBATCH --partition=gpu_5090
#SBATCH --job-name=vla5090_collect
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=02:00:00
#SBATCH --no-requeue
#SBATCH --output=manifests/collect-%A_%a.out
#SBATCH --error=manifests/collect-%A_%a.err
set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
test "$SLURM_JOB_PARTITION" = gpu_5090
source hpc/env5090.sh
phase="${1:-base}"
export VLA_SHARDS="${2:?missing frozen job map}"
test -s "manifests/$VLA_SHARDS"
[[ "$phase" == base || "$phase" == confirm ]]
test -s manifests/plan.json
test -s manifests/gpu-tested.ok
test ! -e "manifests/lanes/$phase.halt"
export LANES="${VLA_LANES:-6}"
test "$LANES" -ge 1
test "$LANES" -le "$SLURM_CPUS_PER_TASK"
test -n "${CUDA_VISIBLE_DEVICES:-}"
echo "START phase=$phase job=$SLURM_JOB_ID on $(hostname) lanes=$LANES device=$CUDA_VISIBLE_DEVICES $(date)"
workers=()
if [[ "$phase" == confirm && "$SLURM_ARRAY_TASK_ID" == 0 ]]; then
  bash "$VLA_STAGE/go.sh" "$VLA_ROOT/hpc/score_joined.py" >"$VLA_ROOT/manifests/score-$SLURM_JOB_ID.log" 2>&1 &
  workers+=("$!")
fi
for ((w=0; w<LANES; w++)); do
  if test -e "manifests/lanes/$phase.halt"; then break; fi
  log="$VLA_ROOT/manifests/worker-${SLURM_JOB_ID}-$w.log"
  "$VIRTUAL_ENV/bin/python" -Bu "$VLA_ROOT/hpc/dispatch.py" "$phase" "$w" >"$log" 2>&1 &
  workers+=("$!")
  sleep 1
done
rc=0
for pid in "${workers[@]}"; do
  wait "$pid" || rc=1
done
echo "END job=$SLURM_JOB_ID rc=$rc $(date)"
exit "$rc"
