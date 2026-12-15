#!/usr/bin/env bash
#SBATCH --partition=gpu_5090
#SBATCH --job-name=adv16phys
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:25:00
#SBATCH --no-requeue
#SBATCH --output=stage16/logs/phys-%j.out
#SBATCH --error=stage16/logs/phys-%j.err
set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
source hpc/env.sh
export MUJOCO_GL=glx PYOPENGL_PLATFORM=glx
d="$VLA_ROOT/stage16"
cd "$d/16_multiscale"
o="$d/results"
py="$VIRTUAL_ENV/bin/python"
mkdir -p "$o"
echo "START $(date -Is)"
"$py" -B -m unittest -v test_conflicts16 test_blend16
if [[ ! -s "$o/blend/protocol.json" ]]; then
    "$py" -Bu blend16.py --out "$o/blend" --reps 10000
fi
lscpu | grep -E 'Model name|Architecture' || true
"$py" -Bu verify_replay16.py replay --pack "$d/pack" --out "$o/progress16.csv" --jobs "$SLURM_CPUS_PER_TASK"
"$py" -Bu conflicts16.py --out "$o/conflicts" --progress "$o/progress16.csv" --reps 10000
echo "COMPLETE $(date -Is)"
