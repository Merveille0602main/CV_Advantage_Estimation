"""Only the observed candidate window is available at scoring time.

The original training and score scripts share the names exported below.
The six-candidate join and full scoring pass live in hpc/score_joined.py.
"""
import json

import numpy as np
from types import SimpleNamespace

from learner import D, P, GAMMAS, LABELS, MODES, W, ValuePredictor, ck, weight, wf


def new_data(t,kind,k):
    from six import root
    folder=root(t,kind,k)
    base=json.loads((folder/'info.json').read_text())
    out=[]
    for j in range(6):
        with np.load(folder/f'act{j}.npz') as z:
            out.append(dict(x=z['x'],c=z['c'],b=int(z['b']),a=z['a'],term=bool(z['terminal']),k=k,kind=kind,j=j))
            assert int(z['b'])==base['b']
    return out


def construct(t,items):
    state=[];history=[];fusion=[];remain=[];dur=[];prior=[]
    for item in items:
        b,x,c,a=item['b'],item['x'],item['c'],item['a']
        assert b>0 and 1<=len(a)<=20
        if len(a)<20:assert item['term']
        end=np.minimum([0,1,5,10,20],len(a))
        now=x[end+1];prev=x[end]
        ctx=c[np.minimum(end+1,len(c)-1)]
        state.append(now)
        history.append(np.column_stack((now,prev)))
        fusion.append(np.column_stack((now,prev,ctx)))
        remain.append(520-b-end)
        dur.append(len(a) if item['term'] else 600)
        prior.append([np.linalg.norm(a[:w,:3],axis=1).sum() for w in W])
    cat=json.loads((D/'catalog.json').read_text())[str(t)]
    X={key:SimpleNamespace(obs=np.concatenate(mat),remaining_steps=np.concatenate(remain),task_id=cat[0]+'_'+str(cat[1]),policy_id=wf.POLICY) for key,mat in [('state',state),('history',history),('fusion',fusion)]}
    return X,np.array(dur),np.array(prior)
