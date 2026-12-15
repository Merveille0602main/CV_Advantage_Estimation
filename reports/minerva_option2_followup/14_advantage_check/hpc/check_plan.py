"""Validate the partition of the original 300 scene IDs without reading any labels."""
from pathlib import Path
import os,json
import lane
r=Path(os.environ['VLA_ROOT'])
plan=lane.read(r/'manifests/plan.json')
rows=lane.queue(plan,'base')
wsl={tuple(s) for s in plan['frozen_wsl']}
restart={tuple(s) for s in plan['restart_from_layout']}
universe={(t,g,k) for t in [0,5,2] for g in ['event','ordinary'] for k in range(50)}
assert not set(rows)&wsl and set(rows)|wsl==universe
assert len(rows)==len(set(rows))==164 and len(wsl)==136 and len(restart)==6 and restart <= set(rows)
for worker in range(24):
    lineup=lane.order(rows,worker)
    assert sorted(lineup)==sorted(rows)
assert len(lane.repeats('base'))==8 and len(lane.repeats('confirm'))==40
assert not set(lane.repeats('base'))&set(lane.repeats('confirm'))
stage=r/plan['stage']
assert (stage/'go.sh').read_bytes()==(r/'hpc/go5090.sh').read_bytes()
for t,g,k in restart:
    rel=Path('sets')/str(t)/g/f'{k:02d}'/'scene.npz'
    assert (stage/rel).read_bytes()==(r/'work/13_credit'/rel).read_bytes()
for f in (stage/'sets').glob('*/*/*/scene.npz'):
    assert (int(f.parts[-4]),f.parts[-3],int(f.parts[-2])) in set(rows)
print('PLAN_CHECK_PASS frozen',len(wsl),'egl',len(rows),'rebuild',len(restart),'slots',24)
