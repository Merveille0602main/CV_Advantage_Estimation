"""Frozen GPU fit. No six-way reference outcomes or priority selections are read."""
import hashlib, json, os, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import learner, score13, six
from advantage.schema import file_hash
from advantage.networks import scalar_mlp

root=Path(os.environ['VLA_ROOT'])
dst=root/'analysis14'
dst.mkdir(exist_ok=True)
pre=root/'analysis13'
six.P=pre
device=torch.device('cuda',0)
steps=1000
batch=128
seeds=[0,1,2]
gamma=.99
def feat(e):
    return np.column_stack([e.obs,e.remaining_steps/520.])
def tensor(x):
    return torch.as_tensor(x,dtype=torch.float32,device=device)
def sig(x):return torch.sigmoid(x)
def net():
    return nn.Sequential(nn.Linear(113,256),nn.ReLU(),nn.Linear(256,256),nn.ReLU(),nn.Linear(256,2)).to(device)
def dual_fit(eps,seed):
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    x=np.concatenate([feat(e) for e in eps])
    mu=x.mean(0); sd=x.std(0).clip(min=1e-6)
    x=tensor((x-mu)/sd)
    win=tensor(np.concatenate([np.full(len(e),float(e.reward[-1])) for e in eps]))
    d=tensor(np.concatenate([np.arange(len(e)-1,-1,-1) for e in eps]))
    cap=tensor(np.concatenate([e.remaining_steps-1 for e in eps]))
    assert win.min()==0 and win.max()==1 and (d<=cap).all()
    model=net()
    optim=torch.optim.Adam(model.parameters(),lr=3e-4)
    losses=[]
    # Same seed, index sequence, two hidden layers and updates as the single target.
    indices=torch.as_tensor(rng.integers(len(x),size=(steps,batch)),device=device)
    for ix in indices:
        yz=model(x[ix])
        loss_p=F.binary_cross_entropy_with_logits(yz[:,0],win[ix])
        seconds=(sig(yz[:,1])*cap[ix]-d[ix])/100.
        loss_d=(seconds.square()*win[ix]).sum()/win[ix].sum().clamp_min(1)
        loss=loss_p+loss_d
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()
        losses.append(torch.stack([loss_p.detach(),loss_d.detach()]))
    losses=torch.stack(losses).cpu().numpy()
    assert np.isfinite(losses).all()
    return dict(method='dual',seed=seed,mean=mu.tolist(),scale=sd.tolist(),
                state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()},
                loss_last50=losses[-50:].mean(0).tolist(),updates=steps,hidden=[256,256])
def save_fit(t,seed,eps,hashes,name):
    file=dst/f't{t}_{name}_{seed}.pt'
    if not file.exists():
        if name=='dual':ck=dual_fit(eps,seed)
        else:
            cost=[learner.targets(e,'cost90') for e in eps]
            ck=learner.fit_value(cost,method='mc',gamma=1.,n=1,updates=steps,batch_size=batch,
                                 lr=3e-4,seed=seed,hidden=(256,256))
            assert np.isfinite(ck['losses']).all()
            ck['reward_spec']='cost90'
        ck.update(data_hashes=hashes,trained=[e.episode_id for e in eps],
                  task_id=eps[0].task_id,policy_id=eps[0].policy_id,
                  fit_source=file_hash(Path(__file__)))
        torch.save(ck,file.with_suffix('.tmp'))
        file.with_suffix('.tmp').replace(file)
    record=torch.load(file,map_location='cpu',weights_only=True)
    assert record['data_hashes']==hashes and record['fit_source']==file_hash(Path(__file__))
    return file,record

def fit(t):
    tic=time.monotonic()
    eps=[a['fusion'] for a in learner.wf.records(t,['screen','train'])]
    assert len(eps)==60 and len({e.metadata['init_hash'] for e in eps})==30
    assert all(e.obs.shape[1]==112 and int(e.remaining_steps[0])==520 for e in eps)
    hashes={f'{g}/{i}':file_hash(learner.src(g,t,i)) for g in ['screen','train'] for i in learner.GROUPS[g]}
    saved={seed:{name:save_fit(t,seed,eps,hashes,name) for name in ('mc','dual')} for seed in seeds}
    with np.load(pre/f'scores_new_{t}.npz',allow_pickle=False) as z:
        group=z['group'];index=z['index']
        rows=[q for g,i in zip(group,index) for q in score13.new_data(t,str(g),int(i))]
        assert len(rows)==600 and not z['within_window'].any()
        X,dur,prior=score13.construct(t,rows)
        ep=X['fusion']; x=feat(ep); clock=520-ep.remaining_steps
        assert np.all(dur==600) and np.all(clock>=0)
        def stack(a):return np.asarray(a,dtype=np.float64).reshape(len(group),6,5)
        clock=stack(clock)
        metrics=dict(group=group,index=index,clock=clock)
        def save(name,arr):
            assert np.isfinite(arr).all() and arr.shape==(100,6,5)
            assert np.max(np.ptp(arr[:,:,0],1))<1e-5
            metrics.setdefault(name,[]).append(arr)
        maxdiff=0.
        for seed in seeds:
            for lab in ['success','cost90','g990']:
                for n in [5,10]:
                    m=learner.ValuePredictor(learner.ck(t,lab,'fusion',n,seed))
                    assert m.checkpoint['data_hashes']==hashes and m.model[0].weight.is_cuda
                    raw=stack(m.predict(ep))
                    save(f'V_{lab}_{n}',raw)
                    w=np.array([1.,5.,10.,20.])
                    pred=raw[:,:,1:]*(gamma**w if lab=='g990' else 1)-raw[:,:,:1]-(.1*w/519 if lab=='cost90' else 0.)
                    maxdiff=max(maxdiff,float(np.max(np.abs(pred-z[f'{lab}_fusion_{n}'][seed]))))
                    if lab=='success' and n==5:anchor=raw
            file,_=saved[seed]['mc']
            mc=learner.ValuePredictor(file)
            save('mc',stack(mc.predict(ep))+1-.1*clock/519.)
            _,ck=saved[seed]['dual']
            m=net();m.load_state_dict(ck['state_dict']);m.eval()
            with torch.inference_mode():
                pred=sig(m(tensor((x-np.array(ck['mean']))/np.array(ck['scale'])))).cpu().numpy()
            prob=stack(pred[:,0])
            remain=stack(pred[:,1])*(519-clock)
            assert (remain>=0).all() and ((remain+clock)<=519+1e-6).all()
            discount=1-.1*(clock+remain)/519.
            save('prob',prob);save('remaining',remain)
            save('dual',prob*discount)
            save('hybrid',.5*(np.clip(anchor,0,1)+prob)*discount)
        assert maxdiff<1e-5,maxdiff
        file=dst/f'pred_t{t}.npz'
        np.savez_compressed(file,**metrics)
        print('PREDICTED',t,len(eps),len(rows),'old-check',maxdiff,'seconds',round(time.monotonic()-tic,2),flush=True)
        return dict(train=hashes,episodes=len(eps),success=sum(int(e.reward[-1]) for e in eps),
                    mc_dual_models=6,n_rows=len(rows),score_max_error=maxdiff,
                    data_hash=file_hash(file),base_scores_hash=file_hash(pre/f'scores_new_{t}.npz'))
def main():
    result={'device':torch.cuda.get_device_name(0),'torch':str(torch.__version__),'seeds':seeds,
            'job':os.environ.get('SLURM_JOB_ID'),'design_hash':file_hash(root/'hpc/design14.md'),
            'code_hash':file_hash(Path(__file__)),'tasks':{}}
    for t in (0,5,2):result['tasks'][t]=fit(t)
    files=list(dst.glob('t*_*.pt'))
    assert len(files)==18
    result['weights']={f.name:file_hash(f) for f in files}
    (dst/'frozen.json').write_text(json.dumps(result,indent=2))
    print('FROZEN14_PASS',len(files),flush=True)
if __name__=='__main__':main()
