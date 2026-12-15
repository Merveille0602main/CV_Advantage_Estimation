"""One Slurm worker per CPU lane. Locks, seeds and durable records are per scene."""
import json, os, sys, tempfile, time
from pathlib import Path

root=Path(os.environ['VLA_ROOT'])
def read(f):
    return json.loads(f.read_text())
def finished(stage,t,kind,k,phase):
    d=stage/'sets'/str(t)/kind/f'{k:02d}'
    if not (d/'info.json').exists():return False
    return all((d/f'r{r:03d}.json').exists() for r in repeats(phase))
def repeats(phase):
    return tuple(range(8)) if phase=='base' else (*range(8,16),*range(32,64))
def queue(plan,phase):
    if phase not in ('base','confirm') or phase not in plan:
        raise RuntimeError('No frozen plan for phase '+phase)
    dirs=plan[phase]
    return [(int(v[0]),v[1],int(v[2])) for v in dirs]

def already_handled(stage,t,kind,k,phase):
    d=stage/'sets'/str(t)/kind/f'{k:02d}'
    if phase=='base' and (d/'early.json').is_file() and not (d/'info.json').is_file():
        item=read(d/'early.json')
        assert (item['task'],item['group'],item['k'])==(t,kind,k)
        return True
    return finished(stage,t,kind,k,phase)

def order(targets,lane):
    # Reuse one task's loaded policy across scenes and stagger workers' first choices.
    tasks=[0,5,2]
    off=lane%3
    jobs=[]
    for t in tasks[off:]+tasks[:off]:
        work=[row for row in targets if row[0]==t]
        if work:
            n=(lane//3)%len(work)
            jobs+=work[n:]+work[:n]
    return jobs

def assigned(plan,phase,idx):
    path=root/'manifests'/os.environ['VLA_SHARDS']
    table=read(path)
    assert table['phase']==phase
    assert len(table['slots'])==int(os.environ['SLURM_ARRAY_TASK_COUNT'])*int(os.environ['LANES'])
    rows=[tuple(x) for x in table['slots'][idx]]
    assert set(rows)<=set(queue(plan,phase))
    return order(rows,idx)

def invoke(phase,worker,task):
    assert os.environ.get('SLURM_JOB_ID') and os.environ.get('CUDA_VISIBLE_DEVICES')
    assert os.environ['MUJOCO_GL']=='egl'
    plan=read(root/'manifests'/'plan.json')
    stage=root/plan['stage']
    assert stage in (root/'work/13_credit',root/'egl/13_credit')
    assert stage.exists() and plan['validated'] is True
    lane=int(os.environ.get('SLURM_ARRAY_TASK_ID',0))*int(os.environ['LANES'])+worker
    targets=[row for row in assigned(plan,phase,lane) if row[0]==task]
    if not any(not already_handled(stage,*row,phase) for row in targets):return
    sys.path.insert(0,str(stage))
    os.chdir(stage)
    import six
    assert six.P==stage
    sim=None
    prev=None
    stamp=root/'manifests'/'lanes'
    stamp.mkdir(exist_ok=True)
    stop=stamp/(phase+'.halt')
    with six.torch.inference_mode(),tempfile.TemporaryDirectory(dir=stage) as tmp:
        try:
            for t,kind,k in targets:
                if stop.exists():raise RuntimeError('another worker reported an error')
                if already_handled(stage,t,kind,k,phase):continue
                name=f'{t}-{kind}-{k:02d}'
                # Each assigned scene has exactly one owner. A second claim aborts
                # before any of its data can be touched, even on a shared GPFS mount.
                claim=stamp/(os.environ['VLA_SHARDS']+'-'+name+'.claim')
                with claim.open('x') as lock:
                    print(os.environ['SLURM_JOB_ID'],lane,file=lock)
                    lock.flush()
                    if already_handled(stage,t,kind,k,phase):continue
                    print('BEGIN',time.ctime(),name,'lane',lane,flush=True)
                    start=time.monotonic()
                    try:
                        if prev!=t:
                            if sim is not None:sim.env.close();sim=None
                            sim=six.setup(t)
                            sim.base._ensure_env()
                            prev=t
                        chunks=[(0,8)] if phase=='base' else [(8,16),(32,64)]
                        for lo,hi in chunks:
                            if stop.exists():raise RuntimeError('halt flag')
                            six.run_block(sim,t,kind,k,lo,hi,Path(tmp)/'snap.npz')
                        d=six.root(t,kind,k)
                        if phase=='base' and (d/'early.json').is_file() and not (d/'info.json').is_file():
                            assert already_handled(stage,t,kind,k,phase)
                            print('EARLY_NO_DECISION',name,read(d/'early.json'),flush=True)
                            continue
                        assert finished(stage,t,kind,k,phase),name
                        meta=read(d/'info.json')
                        for r in repeats(phase):
                            z=read(d/f'r{r:03d}.json')
                            assert z['scene']==meta['scene'] and z['seed']==six.key(t,kind,k)+100+r
                            assert len(z['T'])==len(z['ok'])==6
                            assert [z['task'],z['kind'],z['index']]==[t,kind,k]
                        sec=round(time.monotonic()-start,2)
                        data=dict(job=os.environ['SLURM_JOB_ID'],node=os.uname().nodename,phase=phase,lane=lane,seconds=sec,renderer=six.nat.driver(),scene=meta['scene'])
                        six.write(stamp/(phase+'-'+name+'.json'),data)
                        print('END',time.ctime(),name,'seconds',sec,flush=True)
                    except Exception as exc:
                        if not stop.exists():stop.write_text(f'{name}: {repr(exc)}')
                        raise
        finally:
            if sim is not None:sim.env.close()

if __name__=='__main__':
    invoke(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
