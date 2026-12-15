"""Provision a separate EGL cohort, reusing layouts and never WSL image/actor snapshots."""
import os,json,shutil,hashlib
from pathlib import Path
r=Path(os.environ['VLA_ROOT'])
source=r/'project/reports/minerva_option2_followup/13_credit'
stage=r/'egl/13_credit'
assert stage==Path(os.environ['VLA_STAGE'])
for s in ('compiled','logs','sets','critics','train'):
    (stage/s).mkdir(exist_ok=True,parents=True)
if not (stage.parent/'12_difficulty_survey').is_symlink():
    (stage.parent/'12_difficulty_survey').symlink_to(source.parent/'12_difficulty_survey',target_is_directory=True)
for p in source.glob('*.py'):
    dst=stage/p.name
    if not dst.exists():shutil.copy2(p,dst)
    assert p.read_bytes()==dst.read_bytes()
for group in ('critics','train'):
    shutil.copytree(source/group,stage/group,dirs_exist_ok=True,copy_function=lambda a,b:b if Path(b).exists() else shutil.copy2(a,b))
shutil.copy2(r/'hpc/go5090.sh',stage/'go.sh')
(stage/'go.sh').chmod(0o700)
base=[];frozen=[];reset=[]
for t in (0,5,2):
    for g in ('event','ordinary'):
        for k in range(50):
            rel=Path('sets')/str(t)/g/f'{k:02d}'
            old=source/rel
            if all((old/f'r{j:03d}.json').is_file() for j in range(8)):
                frozen.append([t,g,k])
                continue
            base.append([t,g,k])
            if (old/'scene.npz').is_file():
                (stage/rel).mkdir(parents=True,exist_ok=True)
                target=stage/rel/'scene.npz'
                if not target.exists():shutil.copy2(old/'scene.npz',target)
                assert (old/'scene.npz').read_bytes()==target.read_bytes()
                reset.append([t,g,k])
assert (len(base),len(frozen),len(reset))==(164,136,6)
plan=dict(stage='egl/13_credit',base=base,frozen_wsl=frozen,restart_from_layout=reset,validated=False)
dest=r/'manifests/plan.json'
if not dest.exists():dest.write_text(json.dumps(plan,indent=1))
else:
    prev=json.loads(dest.read_text())
    for k in ('base','frozen_wsl','restart_from_layout','stage'):assert plan[k]==prev[k]
print('READY5090',len(base),'to collect,',len(frozen),'frozen,',len(reset),'layout-only restarts')
