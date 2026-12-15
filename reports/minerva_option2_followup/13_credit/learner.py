"""Frozen train-only features. Original TD learner with four further discounts and two time costs."""
from base13 import *
import workflow12 as wf
from dataclasses import replace
import torch
from advantage.value import fit_value,ValuePredictor
from advantage.schema import file_hash
from protocol import GROUPS
from types import SimpleNamespace
GAMMAS={'g950':.95,'g990':.99,'g995':.995,'g999':.999,'success':1.,'cost50':1.,'cost90':1.}

def src(group,t,i,r=0):
    return (P if group=='train' and t==2 else D)/group/f'{t:02d}'/f'i{i:02d}_r{r:02d}.npz'
wf.dest=src
MODES=['fusion','state','history']
LABELS=['g990','cost90','success','g999','g995','cost50','g950']
W=[1,5,10,20]
def ck(t,label,mode,n,s):
    if t in [0,5] and label=='g990':return wf.ckpt(t,mode,n,s)
    return P/'critics'/str(t)/f'{label}_{mode}_td{n}_{s}.pt'
def weight(label):return {'cost50':.5,'cost90':.1}.get(label,0.)
def targets(e,label):
    if not weight(label):return e
    a=weight(label)
    y=np.full(len(e),-a/519,dtype=np.float64)
    y[-1]=0. if e.reward[-1] else -(1-a)
    assert abs(y.sum()-((1-a*(len(e)-1)/519)*float(e.reward[-1])-1))<1e-8
    return replace(e,reward=y)
def train(t,labels):
    entries=wf.records(t,['screen','train'])
    assert len(entries)==60 and len(set(a['state'].metadata['init_hash'] for a in entries))==30
    hashes={f'{g}/{i}':file_hash(src(g,t,i)) for g in ['screen','train'] for i in GROUPS[g]}
    for label in labels:
        for mode in MODES:
            episodes=[targets(a[mode],label) for a in entries]
            for n in [5,10]:
                for s in range(3):
                    path=ck(t,label,mode,n,s)
                    if path.exists():
                        c=ValuePredictor(path).checkpoint
                        assert c['data_hashes']==hashes and c['gamma']==GAMMAS[label]
                        continue
                    path.parent.mkdir(parents=True,exist_ok=True)
                    c=fit_value(episodes,n=n,method='nstep',gamma=GAMMAS[label],seed=s,updates=1000,batch_size=128,
                                lr=.0003,target_refresh=20,hidden=(256,256))
                    assert np.isfinite(c['losses']).all()
                    c.update(data_hashes=hashes,mode=mode,reward_spec=label,trained=[e.episode_id for e in episodes])
                    torch.save(c,path.with_suffix('.tmp'))
                    path.with_suffix('.tmp').replace(path)
                    print(time.ctime(),t,label,mode,n,s,c['losses'][-1],flush=True)
def full():
    torch.set_num_threads(1)
    os.nice(7)
    for a in [0,5]:train(a,['g990','cost90','success'])
    while len(list((P/'train/02').glob('i??_r00.npz')))<20:time.sleep(30)
    train(2,LABELS[:3])
    for t in (5,0,2):train(t,LABELS[3:])
    print('training verified',flush=True)
if __name__=='__main__':full()
