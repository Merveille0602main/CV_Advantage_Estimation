"""Resume exactly the original 20-step choices. No reference files are opened."""
import argparse, csv, os, sys, time, hashlib
from pathlib import Path
import six
import numpy as np
import torch

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

@torch.inference_mode()
def collect(sim,m,d,out,only_one):
    t,k,i,b = map(int,(m['task'],m['k'],m['index'],m['frame']))
    group = m['group']
    assert (d/'scene.npz').is_file() and sim.horizon==520 and b+100<=520
    six.init(sim,t,group,k,d)
    seed=six.key(t,group,k)+800  # not used by any original scene / candidate / reference
    for j in range(1 if only_one else 6):
        f=out/f'{i:03d}_{j}.npz'
        a=d/f'act{j}.npz'
        if f.exists():
            with np.load(f) as v:
                assert v['origin']==digest(a) and v['seed']==seed and v['i']==i and v['j']==j
            continue
        since=time.perf_counter()
        at=six.unpack(sim,d/f'tail{j}.npz')
        obs,x=six.restore_at(sim,at)
        with np.load(a) as v:
            assert not int(v['terminal']) and int(v['b'])==b==len(at['a'])-20
            assert v['seed']==seed-790+j
            np.testing.assert_array_equal(x,v['x'][-1])
            np.testing.assert_array_equal(at['a'][-20:],v['a'])
            c0=v['c'][-1]
        xs=[x.copy()]; actions=[];ctx=[]
        torch.manual_seed(seed)
        handle=sim.policy.observation_encoder.register_forward_hook(six.hook(ctx))
        try:
            for step in range(21,101):
                u=sim.action(obs)
                if step==21:
                    assert len(ctx)==1
                    err=float(np.max(np.abs(ctx[0]-c0)))
                    np.testing.assert_allclose(ctx[0],c0,atol=2e-5,rtol=1e-5)
                actions.append(u.copy())
                _,(obs,x),ok=sim.step(u)
                xs.append(x.copy())
                if ok:break
            if not ok:sim.action(obs)
            else:ctx.append(np.zeros_like(c0))
        finally:handle.remove()
        assert len(xs)==len(ctx)==len(actions)+1
        assert np.isfinite(xs).all() and np.isfinite(ctx).all()
        tmp=f.with_suffix(f'.{os.getpid()}.tmp.npz')
        np.savez_compressed(tmp,origin=digest(a),i=i,j=j,b=b,backend=m['backend'],seed=seed,
                            a=np.stack(actions),x=np.stack(xs),c=np.stack(ctx),
                            end=step if ok else 0,err=err)
        tmp.replace(f)
        print('saved',i,j,step,int(ok),'ctx_err',err,'seconds',round(time.perf_counter()-since,2),flush=True)

def run():
    p=argparse.ArgumentParser()
    p.add_argument('meta',type=Path);p.add_argument('out',type=Path)
    p.add_argument('backend',choices=('WSL','EGL5090'))
    p.add_argument('lane',type=int);p.add_argument('total',type=int)
    p.add_argument('--probe',action='store_true')
    p.add_argument('--task',type=int,choices=[0,5,2])
    args=p.parse_args()
    assert __debug__ and 0<=args.lane<args.total
    assert (args.backend=='EGL5090')==(os.environ.get('MUJOCO_GL')=='egl')
    out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=True)
    meta=list(csv.DictReader(args.meta.open()))
    assert len(meta)==300 and all(int(v['index'])==i for i,v in enumerate(meta))
    rows=[m for m in meta if m['backend']==args.backend and int(m['k'])>=10]
    assert len(rows)==(164 if args.backend=='EGL5090' else 76)
    torch.set_num_threads(1)
    assigned=rows[args.lane::args.total]
    remaining=[m for m in assigned if not all((out/f"{int(m['index']):03d}_{j}.npz").is_file() for j in range(6))]
    for t in [0,5,2]:
        if args.task is not None and args.task!=t:continue
        batch=[m for m in remaining if int(m['task'])==t]
        if not batch:continue
        sim=six.setup(t)
        try:
            sim.base._ensure_env()
            for m in batch:
                collect(sim,m,six.root(t,m['group'],int(m['k'])),out,args.probe)
                if args.probe:return
        finally:sim.env.close()
        # A renderer belongs to exactly one task. Start the next task in a
        # fresh process, within the same allocation and with the same lane.
        if args.task is None and any(int(m['task'])!=t for m in remaining):
            launch=[sys.executable, '-Bu']
            if args.backend=='EGL5090':
                launch.append(str(Path(os.environ['VLA_ROOT'])/'hpc/run5090.py'))
            os.execv(sys.executable,launch+sys.argv)
    print('done',args.lane,flush=True)
if __name__=='__main__':run()
