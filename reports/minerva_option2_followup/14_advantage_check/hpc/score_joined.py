"""Compute the original stage 13 scores once, including only complete six-choice scenes.
Throughout prediction we read the observed 20-step fragments, never the suffix outcomes.
"""
from pathlib import Path
import json,os,time
import numpy as np
import torch
import six,score13
root=Path(os.environ['VLA_ROOT'])
out=root/'analysis13'
six.P=out
score13.P=out
skip={(e['t'],e['group'],e['k']) for e in json.loads((out/'sources.json').read_text()) if e['early']}
# If a scheduled anchor was never reached, do not invent a score to fill it.
def gpu_scores(t):
    tic=time.monotonic()
    ds=[(kind,i) for kind in ['ordinary','event'] for i in range(50) if (t,kind,i) not in skip]
    rows=[a for kind,i in ds for a in score13.new_data(t,kind,i)]
    X,dur,prior=score13.construct(t,rows)
    for a in X.values():
        b=a.obs.reshape(len(ds),6,5,-1)
        assert np.all(b[:,:,0]==b[:,:1,0])
    result={}
    for lab in score13.LABELS:
        gamma=score13.GAMMAS[lab]
        a=score13.weight(lab)
        for mode in score13.MODES:
            for n in [5,10]:
                values=[]
                for seed in range(3):
                    model=score13.ValuePredictor(score13.ck(t,lab,mode,n,seed))
                    c=model.checkpoint
                    assert c['n']==n and c['gamma']==gamma and c['mode']==mode and c['seed']==seed
                    assert all(p.is_cuda for p in model.model.parameters())
                    v=model.predict(X[mode]).reshape(len(rows),5).astype(np.float64)
                    pred=np.column_stack([np.where(dur<=w,gamma**(dur-1) if a==0 else -a*(dur-1)/519,
                            -a*w/519+(gamma**w)*v[:,j+1])-v[:,0] for j,w in enumerate(score13.W)])
                    assert np.isfinite(pred).all()
                    values.append(pred.reshape(len(ds),6,4))
                result[f'{lab}_{mode}_{n}']=np.stack(values)
    result['translation']=prior.reshape(len(ds),6,4)
    result['group']=np.array([d[0] for d in ds])
    result['index']=np.array([d[1] for d in ds])
    result['within_window']=(dur<=20).reshape(len(ds),6)
    dst=out/f'scores_new_{t}.npz'
    tmp=dst.with_suffix('.part.npz')
    np.savez_compressed(tmp,**result)
    tmp.replace(dst)
    print('FROZEN_SCORE',t,len(ds),len(rows),round(time.monotonic()-tic,2),flush=True)
for task in (0,5,2):
    if not (out/f'scores_new_{task}.npz').exists():gpu_scores(task)
print('STAGE13_SCORE_PASS')
