"""Read training pairs and fit the original TD critics for the two WSL tasks."""
import json,sys
import numpy as np
from protocol import GROUPS, GAMMA, P, dest
from advantage.multimodal import with_context,with_previous_observation
from advantage.schema import Episode,file_hash
from advantage.value import ValuePredictor,fit_value
import torch
POLICY='MINERVA-t05_0.54M-38e7414-temp0.85-ensemble0.01-step1'
MODES=('state','history','fusion')
SEEDS=(0,1,2)
TARGETS=(5,10)
def data(group,t,i):
    cat=json.loads((P/'catalog.json').read_text())[str(t)]
    with np.load(dest(group,t,i)) as z:
        assert int(z['init'])==i and int(z['task'])==t and int(z['rep'])==0
        assert z['key0']==z['key1']
        cap=cat[-1]
        assert cap==int(z['horizon'])
        b=int(z['b'])
        for j in '01':
            T=int(z['T'+j])
            x=z['x'+j]
            u=z['a'+j]
            c=z['c'+j]
            assert x.shape==(T+1,8) and c.shape==(T,96) and u.shape==(T,7)
            term=np.zeros(T,bool);term[-1]=True
            reward=np.zeros(T,dtype=np.float32);reward[-1]=int(z['ok'+j])
            assert reward[-1] or T==cap
            ep=Episode(f'i{i:02d}_{j}',f'init{i:02d}',f'{cat[0]}_{cat[1]}',POLICY,x[:-1],x[1:],u,reward,term,np.zeros(T,bool),cap-np.arange(T),
                dict(group=group,b=b,j=int(j),init=i,init_hash=str(z['init_hash'])))
            history=with_previous_observation(ep)
            fused=with_context(history,c,name='minerva_t05')
            yield dict(state=ep,history=history,fusion=fused)
def records(t,groups):
    return [e for group in groups for i in GROUPS[group] for e in data(group,t,i)]
def ckpt(t,mode,n,s):return P/'models'/str(t)/f'{mode}_td{n}_seed{s}.pt'
def train(t):
    torch.set_num_threads(1)
    groups=['screen','train']
    rows=records(t,groups)
    assert len(rows)==60 and len(set(a['state'].metadata['init_hash'] for a in rows))==30
    hashes={f'{g}/{i}':file_hash(dest(g,t,i)) for g in groups for i in GROUPS[g]}
    for mode in MODES:
        episodes=[a[mode] for a in rows]
        for n in TARGETS:
            for s in SEEDS:
                name=ckpt(t,mode,n,s)
                if name.exists():
                    assert ValuePredictor(name).checkpoint['data_hashes']==hashes
                    continue
                c=fit_value(episodes,n=n,method='nstep',gamma=GAMMA,seed=s,updates=1000,
                    batch_size=128,lr=.0003,target_refresh=20,hidden=(256,256))
                assert np.isfinite(c['losses']).all()
                c.update(data_hashes=hashes,mode=mode,trained=[e.episode_id for e in episodes])
                name.parent.mkdir(parents=True,exist_ok=True)
                torch.save(c,name.with_suffix('.tmp'))
                name.with_suffix('.tmp').replace(name)
                print(t,mode,n,s,len(episodes),sum(map(len,episodes)),round(np.mean(c['losses'][-30:]),6),flush=True)


if __name__ == "__main__":
    for task in (0, 5):
        train(task)
