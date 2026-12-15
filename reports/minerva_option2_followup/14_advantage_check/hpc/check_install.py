"""Read-only preflight. No environment reset, policy rollout, training or scheduler calls."""
import os, sys, json, hashlib
from pathlib import Path
import importlib.metadata as md

root=Path(os.environ['VLA_ROOT'])
stage=Path(os.environ['VLA_STAGE'])
assert Path(sys.prefix)==root/'runtime/venv'
assert sys.version_info[:2]==(3,12)
assert (root/'manifests/work.ok').exists()
print('Python',sys.version.split()[0],sys.prefix,flush=True)
expected={x.split('==',1)[0]:x.split('==',1)[1] for x in (root/'incoming/versions.txt').read_text().splitlines() if '==' in x}
for package in ['numpy','torch','torchvision','mujoco','robosuite','lerobot','hf_libero','PyOpenGL','safetensors']:
    v=md.version(package)
    assert v==expected[package],(package,v,expected[package])
    print(package,v,flush=True)

import numpy as np
import torch, torchvision, cv2, mujoco
from safetensors import safe_open
from libero.libero import get_assets_path,get_libero_path
from advantage.value import ValuePredictor
import six, learner, score13, batch13
assert six.P==stage and learner.P==stage
assert os.path.samefile(get_assets_path(),root/'LIBERO/libero/libero/assets')
for name in ['assets','benchmark_root','init_states','bddl_files','datasets']:
    p=Path(get_libero_path(name))
    assert p.is_relative_to(root) and p.is_dir(),p
assert len(six.nat.CAT)==40
with safe_open(str(root/'runtime/t05_0.54M/model.safetensors'),framework='pt',device='cpu') as f:
    assert len(f.keys())>0
    print('Actor tensors',len(f.keys()))
    assert torch.isfinite(f.get_tensor(f.keys()[0])).all()

report={'python':sys.version.split()[0],'torch':torch.__version__,'assets':get_assets_path(),'scenes':{},'unfinished':[]}
# One prediction per task on the six already recorded fragments. No new observation.
for t in (0,5,2):
    raws=score13.new_data(t,'ordinary',0)
    X,duration,prior=score13.construct(t,raws)
    model=ValuePredictor(learner.ck(t,'cost90','fusion',5,0))
    y=model.predict(X['fusion']).reshape(6,5)
    assert np.isfinite(y).all() and np.ptp(y[:,0])<1e-5
    tail=stage/'sets'/str(t)/'ordinary/00/tail0.npz'
    with np.load(tail,allow_pickle=False) as z:
        assert 'z_mujoco_state' in z and z['xs'].shape[1]==8
    complete=0
    for d in sorted((stage/'sets'/str(t)).glob('*/*')):
        if not (d/'info.json').is_file(): continue
        if batch13.done(t,d.parent.name,int(d.name),0,8):
            complete+=1
        else: report['unfinished'].append(str(d.relative_to(stage)))
    report['scenes'][str(t)]=complete
    print('Task',t,'complete',complete,'V shape',y.shape,'first',float(y[0,0]),flush=True)
report['remaining_scenes']=sum(len(batch13.missing(j)) for j in batch13.jobs('base'))
report['segments']=sum(1 for _ in (stage/'sets').glob('*/*/*/seg*.json'))
report['model_count']=sum(1 for t in (0,2,5) for label in learner.LABELS for m in learner.MODES for n in (5,10) for seed in range(3) if learner.ck(t,label,m,n,seed).is_file())
assert report['model_count']==378
assert report['remaining_scenes']==300-sum(report['scenes'].values())
print('CHECK_INSTALL_PASS',json.dumps(report,sort_keys=True))
