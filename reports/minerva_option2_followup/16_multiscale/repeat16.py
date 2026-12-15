"""GPU collection for the frozen 24-scene diagnostic panel, labels never read."""
import argparse, csv, hashlib, os, time
from pathlib import Path
import numpy as np

# Both more and less disagreement, matched within the pool of EGL scenes.
# Selection uses no information about which prediction was correct.
PANEL = {
    0: (21, 36, 33, 32, 86, 40, 91, 76),
    5: (137, 127, 133, 148, 121, 125, 180, 130),
    2: (225, 226, 230, 235, 246, 276, 282, 290),
}
OFFSETS = (810, 811, 812, 813)

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def key(m):
    return 100000000+1000000*int(m['task'])+10000*int(m['k'])+5000*(m['group']=='event')

def read_panel(path):
    with path.open(encoding='utf-8-sig') as f:
        meta=list(csv.DictReader(f))
    assert len(meta)==300 and [int(m['index']) for m in meta]==list(range(300))
    group=[]
    for task,indices in PANEL.items():
        assert len(set(indices))==8
        for i in indices:
            m=meta[i]
            assert int(m['task'])==task and m['backend']=='EGL5090' and int(m['k'])>=10
            group.append(m)
    return group

def collect(sim,m,d,out,r):
    import six, torch
    t,k,i,b=map(int,(m['task'],m['k'],m['index'],m['frame']))
    assert (d/'scene.npz').is_file() and sim.horizon==520 and b+100<=520
    six.init(sim,t,m['group'],k,d)
    seed=six.key(t,m['group'],k)+r
    assert seed==key(m)+r and r in OFFSETS
    folder=out/str(r)
    folder.mkdir(parents=True,exist_ok=True)
    for j in range(6):
        f=folder/f'{i:03d}_{j}.npz'
        a=d/f'act{j}.npz'
        if f.exists():
            with np.load(f) as v:
                assert v['origin']==sha(a) and v['seed']==seed and v['i']==i and v['j']==j
            continue
        start=time.perf_counter()
        at=six.unpack(sim,d/f'tail{j}.npz')
        obs,x=six.restore_at(sim,at)
        with np.load(a) as v:
            assert not int(v['terminal']) and int(v['b'])==b==len(at['a'])-20
            assert v['seed']==key(m)+10+j
            np.testing.assert_array_equal(x,v['x'][-1])
            np.testing.assert_array_equal(at['a'][-20:],v['a'])
            c0=v['c'][-1]
        xs=[x.copy()];actions=[];ctx=[]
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
                if ok: break
            if not ok: sim.action(obs)
            else: ctx.append(np.zeros_like(c0))
        finally: handle.remove()
        assert len(xs)==len(ctx)==len(actions)+1
        assert np.isfinite(xs).all() and np.isfinite(ctx).all() and np.isfinite(actions).all()
        tmp=f.with_suffix(f'.{os.getpid()}.tmp.npz')
        np.savez_compressed(tmp,origin=sha(a),i=i,j=j,b=b,backend=m['backend'],seed=seed,
                            a=np.stack(actions),x=np.stack(xs),c=np.stack(ctx),
                            end=step if ok else 0,err=err)
        tmp.replace(f)
        print('saved',i,j,r,step,int(ok),'ctx_err',err,'seconds',round(time.perf_counter()-start,2),flush=True)

def main():
    import six, torch
    p=argparse.ArgumentParser()
    p.add_argument('meta',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('shard',type=int,choices=range(6))
    p.add_argument('lane',type=int,choices=range(4))
    args=p.parse_args()
    assert __debug__ and os.environ.get('MUJOCO_GL')=='egl'
    rows=read_panel(args.meta)[4*args.shard:4*args.shard+4]
    assert len(rows)==4 and len(set(t['task'] for t in rows))==1
    torch.set_num_threads(1)
    with torch.inference_mode():
        t=int(rows[0]['task'])
        sim=six.setup(t)
        try:
            sim.base._ensure_env()
            for m in rows:
                collect(sim,m,six.root(t,m['group'],int(m['k'])),args.out,OFFSETS[args.lane])
        finally: sim.env.close()
    print('done',args.shard,args.lane,flush=True)
if __name__=='__main__': main()
