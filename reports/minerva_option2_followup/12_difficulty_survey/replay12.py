"""Exact logged command replay. Skip prefix camera draws only where the policy is restored."""
from survey import digest,save
from native import setup,torch,CAT,driver
from protocol import P,WINDOW,GROUPS,dest,frame,seed,discounted
from types import SimpleNamespace
from sample import save_snapshot
from restore import restore
import sys,time,os,tempfile
import numpy as np

def snap(sim,raw,step,xs,actions,ctx,path):
    save_snapshot(path,sim.base,sim.policy,raw,step,0)
    with np.load(path,allow_pickle=False) as f:z={k:f[k] for k in f.files}
    return dict(z=z,x=list(xs),a=list(actions),c=list(ctx),fixture=sim.fixture12)
def anchor(sim,i):
    if getattr(sim,'fixed_layout',None) is None:
        raw,(obs,x)=sim.start(i,0)
    else:
        inner=sim.base._env
        reset=inner.reset
        def fixed():
            raw=reset()
            m=inner.env.sim.model._model
            m.body_pos[:],m.body_quat[:]=sim.fixed_layout
            return raw
        inner.reset=fixed
        try:
            raw,(obs,x)=sim.start(i,0)
        finally:inner.reset=reset
    m=sim.base._env.env.sim.model._model
    sim.fixture12=(m.body_pos.copy(),m.body_quat.copy())
    return raw, (obs,x)
def resume(sim,ep,start,at):
    # LIBERO's flat integration state omits the static fixture placements,
    # which can be resampled on hard reset. Put the actual layout back before
    # set_init_state and settle. Verify integration state, camera frames and queues.
    inner=sim.base._env
    reset=inner.reset
    def fixed():
        raw=reset()
        m=inner.env.sim.model._model
        m.body_pos[:],m.body_quat[:]=at['fixture']
        return raw
    inner.reset=fixed
    try:
        def prepare(raw):
            # The same GPU rasterization can round a few channels
            # differently. Always feed the original saved observation to both
            # policies. Reject substantive changes instead of tolerating drift.
            for key,v in raw["pixels"].items():
                saved=at['z']["current_"+key]
                if np.array_equal(v[0],saved):continue
                diff=np.abs(v[0].astype(np.int16)-saved.astype(np.int16))
                nz=int(np.count_nonzero(diff))
                print("raster",ep.metadata["init_id"],start,key,nz,int(diff.max()),flush=True)
                assert diff.mean()<=.002 and nz<=diff.size//1000
                raw["pixels"][key]=saved[None].copy()
            return sim.prepare(raw)
        proxy=SimpleNamespace(env=sim.env,base=sim.base,policy=sim.policy,prepare=prepare)
        obs,x=restore(proxy,ep,start,at['z'])
        m=inner.env.sim.model._model
        assert np.array_equal(m.body_pos,at['fixture'][0]) and np.array_equal(m.body_quat,at['fixture'][1])
        return obs,x
    finally:
        inner.reset=reset
def history(sim,t,i,b,j,r,at,tmp,train=False):
    start=0
    if at is not None:
        xs=list(at['x'])
        actions=list(at['a'])
        ctx=list(at['c'])
        start=len(actions)
        ep=SimpleNamespace(metadata=dict(env_seed=11000+i,init_id=i),action=actions,obs=xs)
        obs,x=resume(sim,ep,start,at)
        key=at['key']
    else:
        raw,(obs,x)=anchor(sim,i)
        if train:
            if not j:sim.first_pair_image={k:v.copy() for k,v in raw['pixels'].items()}
            else:
                for k,v in raw['pixels'].items():
                    diff=np.abs(v.astype(np.int16)-sim.first_pair_image[k].astype(np.int16))
                    assert diff.mean()<=.002 and np.count_nonzero(diff)<=diff.size//1000
                    raw['pixels'][k]=sim.first_pair_image[k].copy()
                obs,x=sim.prepare(raw)
        torch.manual_seed(seed(t,i,0))
        ctx=[]
        actions=[]
        xs=[x]
        key='unreached'
    def hook(module,inp,out):
        ctx.append(out[0].detach().numpy().reshape(-1).copy())
    reg=sim.policy.observation_encoder.register_forward_hook(hook)
    pre=tail=None
    try:
        for k in range(start,sim.horizon):
            if k==b:
                key=digest(sim.base._env.env.sim.get_state().flatten())
                if not train and j==0:
                    pre=snap(sim,raw,k,xs,actions,ctx,tmp)
                    pre['key']=key
                torch.manual_seed(seed(t,i,1+j))
            if k==b+WINDOW and not train:
                if not r:
                    tail=snap(sim,raw,k,xs,actions,ctx,tmp)
                    tail['key']=key
                torch.manual_seed(seed(t,i,3,r))
            u=sim.action(obs)
            actions.append(u)
            raw,(obs,x),success=sim.step(u)
            xs.append(x)
            if success:break
        assert np.stack(ctx).shape==(len(actions),96)
        return dict(x=np.stack(xs),a=np.stack(actions),c=np.stack(ctx),key=key,ok=int(success),T=len(actions),G=discounted(len(actions),success,b)),pre,tail
    finally:reg.remove()
def collect(sim,group,t,i,b,reps,tmp):
    train=group=='train'
    if train:b=0
    start=time.monotonic()
    sim.fixed_layout=None
    first=dest(group,t,i,0)
    if first.exists():
        with np.load(first) as z:sim.fixed_layout=(z['fixture_position'],z['fixture_quaternion'])
    A,pre,L=history(sim,t,i,b,0,0,None,tmp,train)
    sim.fixed_layout=sim.fixture12
    if pre is None and not train:
        # Both trajectories have already terminated before the planned decision.
        B,R=A,None
    else:B,_,R=history(sim,t,i,b,1,0,pre,tmp,train)
    assert A['key']==B['key']
    for name,cut in [('x',b+1),('c',b+1),('a',b)]:
        assert np.array_equal(A[name][:cut],B[name][:cut]), (t,i,name)
    print('device',driver(),flush=True)
    for r in range(reps):
        path=dest(group,t,i,r)
        if path.exists():
            if not r:
                with np.load(path) as prev:
                    for j,X in enumerate((A,B)):
                        for key in ['a','x','c']:
                            assert np.array_equal(X[key],prev[key+str(j)])
            continue
        data=dict(task=t,init=i,init_hash=digest(sim.base._init_states[i]),b=b,rep=r,horizon=sim.horizon,fixture_position=sim.fixture12[0],fixture_quaternion=sim.fixture12[1])
        for j,(X,tail) in enumerate(((A,L),(B,R))):
            if r and tail is not None:
                Y,_,_=history(sim,t,i,b,j,r,tail,tmp)
                for name,cut in [('x',b+WINDOW+1),('c',b+WINDOW+1),('a',b+WINDOW)]:
                    assert np.array_equal(X[name][:cut],Y[name][:cut]), (t,i,r,name)
            else:Y=X
            for name,q in Y.items():data[name+str(j)]=q
        save(path,**data)
        print(t,i,b,r,data['T0'],data['T1'],data['ok0'],data['ok1'],round(data['G0']-data['G1'],4),round(time.monotonic()-start,2),flush=True)
        start=time.monotonic()
@torch.inference_mode()
def run(group,t,shard=0,n=1,reps=1):
    work=[(i,frame(t,k)) for k,i in enumerate(GROUPS[group]) if k%n==shard and any(not dest(group,t,i,r).exists() for r in range(reps))]
    if not work:return
    print('start',t,CAT[t],group,shard,n,reps,flush=True)
    sim=setup(t)
    try:
        sim.base._ensure_env()
        with tempfile.TemporaryDirectory(dir=P) as f:
            from pathlib import Path
            for i,b in work:collect(sim,group,t,i,b,reps,Path(f)/'anchor.npz')
    finally:sim.env.close()
if __name__=='__main__':run(sys.argv[1],*map(int,sys.argv[2:]))
