"""Six genuine closed-loop fragments from one fixed decision. Show every candidate.
Ordinary and event groups get independent BDDL placements and policy streams.
Only pre-decision observations can trigger an event."""
from base13 import *
nat=native_setup()
from replay12 import snap,anchor,resume,SimpleNamespace,setup,torch,digest,save
from sample import init_capture
from protocol import WINDOW
TASKS=[0,5,2]
STAGES=['ordinary','event']
K=6
COUNT=50
def key(t,kind,k):
    return 100000000+1000000*t+10000*k+5000*STAGES.index(kind)
def root(t,kind,k):
    return P/'sets'/str(t)/kind/('%02d'%k)
def hook(arr):
    return lambda m,a,o:arr.append(o[0].detach().numpy().copy().reshape(-1))
def goals(sim):
    e=sim.base._env.env
    return tuple(int(e._eval_predicate(p)) for p in e.parsed_problem['goal_state'])
def pos(sim,t):
    e=sim.base._env.env
    obj={0:['porcelain_mug_1','white_yellow_mug_1'],5:['alphabet_soup_1','tomato_sauce_1'],2:['white_yellow_mug_1']}[t]
    return e.sim.data.body_xpos[[e.obj_body_id[n] for n in obj]].copy()
def upcoming(sim,close):
    f=sim.policy._ensembler.ensembled_actions[0]
    a=sim.command(sim.post(f[-1:].clone()))[6]
    return bool(a>0 if close else a<0)
def init(sim,t,kind,k,d):
    id=key(t,kind,k)
    file=d/'scene.npz'
    if not file.exists():
        raw,state=init_capture(sim,id)
        save(file,**state,seed=id)
    with np.load(file) as z:
        assert int(z['seed'])==id
        sim.base.init_states=True
        # Reuse slot zero only inside this private process. No official file changes.
        sim.base._init_states=[z['state'].copy() for _ in range(50)]
        sim.fixed_layout=(z['body_pos'],z['body_quat'])
        sim.fixture12=sim.fixed_layout
        return digest(z['state'])
def pack(file,s):
    save(file,**{'z_'+k:q for k,q in s['z'].items()},xs=s['x'],act=s['a'],ctx=s['c'])
def unpack(sim,file):
    with np.load(file) as z:
        return dict(z={k[2:]:z[k] for k in z.files if k.startswith('z_')},x=list(z['xs']),a=list(z['act']),c=list(z['ctx']),fixture=sim.fixture12)
def point(sim,t,kind,k,d,tmp,h):
    fname=d/'start.npz'
    if fname.exists() and (d/'info.json').exists():return unpack(sim,fname)
    raw,(obs,x)=anchor(sim,0)
    torch.manual_seed(key(t,kind,k)+1)
    ctx=[];xs=[x];actions=[]
    tracker=sim.policy.observation_encoder.register_forward_hook(hook(ctx))
    z0=pos(sim,t)[:,2];zmax=z0.copy()
    # Control chooses random regular frames independent of the return. Each of five phases is used ten times.
    stage=k%5
    frame=[35,65,95,135,175][stage]
    proposed=['close','lift','release','next','recovery'][stage]
    reason='ordinary'
    gripping=False;opened=False;grip_onset=None
    onset=None;backup=None
    band=[]
    def capture(step,tag):
        p=snap(sim,raw,step,xs,actions,ctx,tmp)
        return p,dict(task=t,group=kind,number=k,scene=h,seed=key(t,kind,k),b=step,event=tag,intent=proposed if kind=='event' else 'ordinary',
                      gripper=float(x[6]),goal=list(goals(sim)),motion_mm=np.round(1000*(pos(sim,t)[:,2]-z0),3).tolist())
    try:
        for b in range(401):
            if kind=='ordinary' and b==frame:
                at,info=capture(b,'ordinary')
                break
            if kind=='event' and b>=12:
                z=pos(sim,t)[:,2];zmax=np.maximum(zmax,z)
                close=actions[-1][6]>0
                if not gripping and all(v[6]>0 for v in actions[-4:]):
                    gripping=True;grip_onset=b-4
                if gripping and all(v[6]<0 for v in actions[-6:]):opened=True
                if not close and upcoming(sim,True) and onset is None:onset=b
                if b==[55,90,120,165,175][stage]:backup=capture(b,'scheduled_fallback')
                if stage==0 and onset is not None:reason='pre_close'
                elif stage==1 and gripping and b-grip_onset>=8:reason='initial_lift'
                elif stage==2 and gripping and close and upcoming(sim,False):reason='pre_release'
                elif stage==3 and opened and t==2 and goals(sim)[0]:reason='cup_placed_pre_door'
                elif stage==3 and opened and t!=2 and not close and upcoming(sim,True):reason='next_close'
                elif stage==4 and gripping:
                    unfinished=np.array(goals(sim)[:len(z)])==0
                    slip=(zmax-z0>.05)&(zmax-z>.035)&(z-z0<.025)&unfinished
                    if np.any(slip):reason='dropped_before_goal'
                    elif close and b-grip_onset>=25 and np.max(zmax-z0)<.015:reason='no_lift'
                    elif opened and not any(goals(sim)) and b-grip_onset>=35 and (z-z0).max()<.02:reason='release_missed'
                    elif opened and not close and upcoming(sim,True):reason='next_attempt'
                if reason!='ordinary':
                    at,info=capture(b,reason)
                    break
                if b>=min(380,[100,165,200,285,295][stage]):
                    at,info=backup
                    break
            u=sim.action(obs)
            actions.append(u)
            raw,(obs,x),done=sim.step(u)
            xs.append(x)
            if done:
                if backup is None:
                    write(d/'early.json',dict(step=b+1,task=t,group=kind,k=k))
                    return None
                at,info=backup
                break
    finally:tracker.remove()
    pack(fname,at);write(d/'info.json',info)
    print('point',t,kind,k,info['b'],info['event'],flush=True)
    return at
def restore_at(sim,p):
    ep=SimpleNamespace(metadata=dict(env_seed=11000,init_id=0),action=p['a'],obs=p['x'])
    return resume(sim,ep,len(p['a']),p)
def choice(sim,t,kind,k,d,j,base,tmp):
    name=d/('act%d.npz'%j);file=d/('tail%d.npz'%j)
    if name.exists():
        with np.load(name) as z:
            if int(z['terminal']):return None
        if file.exists():return unpack(sim,file)
    obs,x=restore_at(sim,base)
    xs=list(base['x']);actions=list(base['a']);ctx=list(base['c']);b=len(actions)
    assert np.array_equal(xs[-1],x)
    stream=key(t,kind,k)+10+j
    torch.manual_seed(stream)
    handle=sim.policy.observation_encoder.register_forward_hook(hook(ctx))
    try:
        for _ in range(WINDOW):
            u=sim.action(obs);actions.append(u)
            raw,(obs,x),ok=sim.step(u);xs.append(x)
            if ok:break
        if not ok:
            tail=snap(sim,raw,len(actions),xs,actions,ctx,tmp)
            pack(file,tail)
            sim.action(obs)
        else:
            ctx.append(np.zeros(96,np.float32));tail=None
    finally:handle.remove()
    save(name,x=np.stack(xs[b-1:]),c=np.stack(ctx[b-1:]),a=np.stack(actions[b:]),b=b,seed=stream,terminal=int(ok),
         goal=goals(sim),xyz=pos(sim,t),key=digest(base['z']['mujoco_state']))
    return tail


def follow(sim, i, at, noise):
    """Run a paired suffix from the candidate endpoint using a shared seed."""
    start = len(at['a'])
    episode = SimpleNamespace(
        metadata=dict(env_seed=11000+i, init_id=i), action=at['a'], obs=at['x']
    )
    obs, x = resume(sim, episode, start, at)
    np.testing.assert_array_equal(x, at['x'][-1])
    torch.manual_seed(noise)
    for k in range(start, sim.horizon):
        command = sim.action(obs)
        _, (obs, x), ok = sim.step(command)
        if ok:
            break
    return dict(T=k+1, ok=int(ok), seed=int(noise)), None


def run_block(sim,t,kind,k,lo,hi,tmp):
    d=root(t,kind,k)
    d.mkdir(parents=True,exist_ok=True)
    with (d/'run.lock').open('a') as f:
        try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return
        if all((d/f'r{r:03d}.json').exists() for r in range(lo,hi)) and (d/'info.json').exists():return
        st=time.monotonic()
        h=init(sim,t,kind,k,d)
        pre=point(sim,t,kind,k,d,tmp,h)
        if pre is None:return
        tails=[choice(sim,t,kind,k,d,j,pre,tmp) for j in range(K)]
        b=len(pre['a'])
        copy=[]
        for j in range(K):
            with np.load(d/f'act{j}.npz') as z:
                if j==0:x=z['x'][:2];c=z['c'][:2]
                assert np.array_equal(z['x'][:2],x) and np.array_equal(z['c'][:2],c)
                copy.append(len(z['a']))
        print('candidates',t,kind,k,b,round(time.monotonic()-st,1),flush=True)
        for r in range(lo,hi):
            name=d/f'r{r:03d}.json'
            if name.exists():continue
            noise=key(t,kind,k)+100+r
            out=[]
            for j,p in enumerate(tails):
                path=d/f'seg{r:03d}_{j}.json'
                if path.exists():
                    q=json.loads(path.read_text());assert q['seed']==noise
                elif p is None:
                    q=dict(T=b+copy[j],ok=1,seed=noise)
                else:
                    q,_=follow(sim,0,p,noise)
                    q['goal']=list(goals(sim))
                    write(path,q)
                out.append(q)
            write(name,dict(task=t,scene=h,index=k,kind=kind,b=b,r=r,seed=noise,T=[q['T'] for q in out],ok=[q['ok'] for q in out]))
            print('ref',t,kind,k,b,r,''.join(str(q['ok']) for q in out),round(time.monotonic()-st,1),flush=True)
@torch.inference_mode()
def run(t,kind,k,lo,hi):
    sim=setup(t)
    try:
        sim.base._ensure_env()
        with tempfile.TemporaryDirectory(dir=P) as tmp:run_block(sim,t,kind,k,lo,hi,Path(tmp)/'tmp.npz')
    finally:sim.env.close()
if __name__=='__main__':run(int(sys.argv[1]),sys.argv[2],*map(int,sys.argv[3:]))
