"""Stage 15 scoring. Only observations, actions, model weights and the new
single rollouts are available here. Run before analysis with analyze15.py."""
from pathlib import Path
import sys, csv, hashlib, argparse
import numpy as np
import torch
import critic15 as cr

D=Path(__file__).resolve().parent
root=D.parents[2]
from advantage.networks import scalar_mlp
for name in ['12_difficulty_survey','13_credit']:sys.path.insert(0,str(D.parent/name))
import learner

A=root/'artifacts'/'option2_stage15'
R=D.parent/'14_advantage_check'/'results'
G=root/'artifacts'/'option2_gpu_20261214'
meta=list(csv.DictReader((R/'metadata.csv').open()))
assert [int(m['index']) for m in meta]==list(range(300))
torch.set_num_threads(1)

def source(m):
    base=D.parent/'13_credit' if m['backend']=='WSL' else G/'egl'
    return base/'sets'/m['task']/m['group']/('%02d'%int(m['k']))

def features(i,j,H):
    m=meta[i]
    p=source(m)/f'act{j}.npz'
    b,t,k=int(m['frame']),int(m['task']),int(m['k'])
    key=100000000+1000000*t+10000*k+5000*(m['group']=='event')
    with np.load(p) as v:
        assert b==v['b'] and not v['terminal'] and v['seed']==key+10+j
        x,c,a=v['x'],v['c'],v['a']
    assert (x.shape,c.shape,a.shape)==((22,8),(22,96),(20,7))
    end=0;err=0.
    if H[-1]>20:
        with np.load(A/'extra'/f'{i:03d}_{j}.npz') as v:
            assert v['origin']==hashlib.sha256(p.read_bytes()).hexdigest()
            assert i==v['i'] and j==v['j'] and v['seed']==key+800 and b==v['b']
            assert v['backend']==m['backend']
            end=int(v['end'])
            assert end==0 or 20<end<=100
            assert len(v['x'])==len(v['c'])==len(v['a'])+1==(end or 100)-19
            np.testing.assert_array_equal(x[-1],v['x'][0])
            np.testing.assert_allclose(c[-1],v['c'][0],atol=2e-5,rtol=1e-5)
            err=float(v['err'])
            x=np.concatenate((x,v['x'][1:]));c=np.concatenate((c,v['c'][1:]))
    ix=np.minimum(np.r_[0,H],end or 520)
    features=np.column_stack([x[ix+1],x[ix],c[ix+1],(520-b-ix)/520])
    return features,a[0],end or 999,err

def forward(ck,x,dual=False):
    if dual:
        nn=torch.nn
        net=nn.Sequential(nn.Linear(113,256),nn.ReLU(),nn.Linear(256,256),nn.ReLU(),nn.Linear(256,2))
    else:net=scalar_mlp(113,ck['hidden'])
    net.load_state_dict(ck['state_dict'])
    net.eval()
    y=net(torch.as_tensor((x-ck['mean'])/ck['scale'],dtype=torch.float32))
    return (y.sigmoid() if dual else y.squeeze(-1)).numpy().astype(float)

def evaluate(t,idx,H,include):
    rows=[features(i,j,H) for i in idx for j in range(6)]
    x,action,end,err=map(np.stack,zip(*rows))
    assert np.all(x[:,0].reshape(-1,6,113)==x[:,0].reshape(-1,6,113)[:,:1])
    out={'id':np.array(idx),'end':end.reshape(-1,6),'err':err.reshape(-1,6)}
    flat=x.reshape(-1,113)
    absolute=520-520*x[:,:,-1]
    def score(v,discount=1.,vt=None,cost=False):
        v=v.reshape(len(x),-1)
        terminal=H>=end[:,None]
        pred=(v if vt is None else vt.reshape(len(x),-1))[:,1:]*discount**H
        reward=discount**(end[:,None]-1)
        if cost:reward=1-.1*(absolute[:,:1]+end[:,None]-1)/519
        return np.where(terminal,reward,pred)-v[:,:1]
    def add(name,val):
        assert np.isfinite(val).all()
        out.setdefault('pred_'+name,[]).append(val.reshape(len(idx),6,-1))
    for seed in cr.SEEDS:
        for lab,gamma in [('success',1.),('g990',.99),('cost90',1.)]:
            for n in (5,10):
                ck=torch.load(learner.ck(t,lab,'fusion',n,seed),weights_only=True,map_location='cpu')
                assert ck['seed']==seed and ck['gamma']==gamma and ck['n']==n
                v=forward(ck,flat).reshape(len(x),-1)
                if lab=='success' and n==5: anchor=v
                if lab=='cost90':v=v+1-.1*absolute/519
                add(f'{lab}_{n}',score(v,gamma,cost=lab=='cost90'))
            if lab=='cost90':continue
            for method in include:
                extra=method.endswith('_10k')
                if extra and gamma!=1.: continue
                original=method.removesuffix('_10k')
                m=cr.load(A/('longcritics' if extra else 'critics')/f't{t}_{original}_{lab}_{seed}.pt')
                assert len(m.checkpoint['losses'])==(10000 if extra else 1000)
                assert m.gamma==gamma and m.checkpoint['seed']==seed and m.checkpoint['data_hashes']==ck['data_hashes']
                v=m.v(flat).astype(float)
                target=m.v_target(flat).astype(float)
                name=method+'_'+lab
                add(name,score(v,gamma))
                add(name+'_target',score(v,gamma,target))
                add(name+'_qv',m.qv(x[:,0],action).astype(float))
        for lab in ['mc','dual']:
            ck=torch.load(G/'analysis14'/f't{t}_{lab}_{seed}.pt',weights_only=True,map_location='cpu')
            if lab=='mc':
                v=forward(ck,flat).reshape(len(x),-1)+1-.1*absolute/519
                add('mc',score(v,cost=True))
            else:
                z=forward(ck,flat,True).reshape(len(x),-1,2)
                prob=z[:,:,0]; remain=z[:,:,1]*(519-absolute)
                cost=1-.1*(absolute+remain)/519
                add('prob',score(prob))
                add('dual',score(prob*cost,cost=True))
                add('hybrid',score(.5*(anchor.clip(0,1)+prob)*cost,cost=True))
    for key in list(out):
        if key.startswith('pred_'):out[key]=np.stack(out[key],axis=0)
    return out

@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['one','full','partial','egl','wsl'])
    parser.add_argument('--models',nargs='*',default=['iql','sarsa','sampled'])
    parser.add_argument('--extended',action='store_true')
    args=parser.parse_args()
    if args.extended:args.models.extend(['iql_10k','sarsa_10k'])
    H=np.array([1,5,10,20]+([] if args.mode=='one' else [40,60,100]))
    pieces=[]
    for t in cr.TASKS:
        idx=[i for i,m in enumerate(meta) if int(m['task'])==t and int(m['k'])>=10]
        assert len(idx)==80
        if args.mode in ('egl','wsl'):
            which='WSL' if args.mode=='wsl' else 'EGL5090'
            idx=[i for i in idx if meta[i]['backend']==which]
        if args.mode=='partial':
            idx=[i for i in idx if all((A/'extra'/f'{i:03d}_{j}.npz').exists() for j in range(6))]
        if not idx:continue
        pieces.append(evaluate(t,idx,H,args.models))
        print('scored',t,len(idx),flush=True)
    join={k:np.concatenate([p[k] for p in pieces],axis=int(k.startswith('pred_'))) for k in pieces[0]}
    if args.mode!='partial':
        assert len(join['id'])=={'one':240,'full':240,'egl':164,'wsl':76}[args.mode]
    with np.load(R/'scores_blind.npz') as old:
        for label in ['success_5','success_10','g990_5','g990_10','cost90_5','cost90_10','mc','prob','dual','hybrid']:
            prev=old[label][join['id']]
            val=join['pred_'+label].mean(0)[:,:,:4]
            err=np.max(np.abs(val-prev))
            print('control deviation',label,err)
            np.testing.assert_allclose(prev,val,atol=1e-5,rtol=0)
    out=A/f'blind_{args.mode}.npz'
    np.savez_compressed(out.with_suffix('.tmp.npz'),**join,H=H)
    out.with_suffix('.tmp.npz').replace(out)
    print(out,hashlib.sha256(out.read_bytes()).hexdigest())
if __name__=='__main__':main()
