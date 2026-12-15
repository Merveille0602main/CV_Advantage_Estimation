#!/usr/bin/env bash
#SBATCH --partition=gpu_5090
#SBATCH --job-name=adv16stats
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --time=00:16:00
#SBATCH --no-requeue
#SBATCH --output=stage16/logs/cross-%j.out
#SBATCH --error=stage16/logs/cross-%j.err
set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
source hpc/env.sh
export MUJOCO_GL=glx PYOPENGL_PLATFORM=glx
d="$VLA_ROOT/stage16"
cd "$d/16_multiscale"
o="$d/results/repeat"
py="$VIRTUAL_ENV/bin/python"
echo "START $(date -Is)"
"$py" -B -m unittest -v test_diagnose16 test_physics16
"$py" -Bu score16.py --source "$VLA_ROOT/egl/13_credit" --old "$VLA_ROOT/stage15/extra" --critics "$VLA_ROOT/egl/13_credit/critics" --extra "$d/extra" --out "$o"
"$py" -Bu diagnose16.py --input "$o/crossed.npz" --out "$o" --reps 10000
mapfile -t panel < <("$py" -B -c 'from repeat16 import PANEL;print(*sum(PANEL.values(),()),sep="\n")')
test "${#panel[@]}" = 24
for i in 810 811 812 813; do
    "$py" -Bu physics16.py replay --pack "$d/pack" --out "$o/p$i.csv" --extra "$d/extra/$i" --jobs "$SLURM_CPUS_PER_TASK" --indices "${panel[@]}"
done
echo "COMPLETE $(date -Is)"
