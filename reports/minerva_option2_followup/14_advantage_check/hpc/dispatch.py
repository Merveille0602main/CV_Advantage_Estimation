"""A task change always starts a new interpreter, including its EGL context."""
from pathlib import Path
import json,os,sys,subprocess
import lane
phase=sys.argv[1]
worker=int(sys.argv[2])
plan=lane.read(lane.root/'manifests/plan.json')
stage=lane.root/plan['stage']
assert plan['validated'] is True and str(stage)==os.environ['VLA_STAGE']
idx=int(os.environ['SLURM_ARRAY_TASK_ID'])*int(os.environ['LANES'])+worker
targets=lane.assigned(plan,phase,idx)
for t in dict.fromkeys(row[0] for row in targets):
    if (lane.root/'manifests/lanes'/(phase+'.halt')).exists():
        raise SystemExit('halt flag in effect')
    if not any(not lane.already_handled(stage,*q,phase) for q in targets if q[0]==t):
        continue
    subprocess.run(['bash',str(stage/'go.sh'),str(lane.root/'hpc/lane.py'),phase,str(worker),str(t)],check=True)
