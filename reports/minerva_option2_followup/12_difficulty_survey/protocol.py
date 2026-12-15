"""Frozen before the task survey. Task indices are MINERVA indices, not suite orders."""
import numpy as np
from pathlib import Path
P=Path(__file__).resolve().parent
IDS=list(map(int,np.random.default_rng(20261212).permutation(50)))
GROUPS={'screen':IDS[:10],'train':IDS[10:30]}
WINDOW=20
GAMMA=.99
def frame(task,k):
    return ([35,65,95,135,175] if task<10 else [25,40,55,70,85])[k%5]
def seed(t,i,part,s=0):
    assert s<100
    return 62000000+100000*t+1000*i+100*part+s
def discounted(T,success,b):
    return GAMMA**max(0,T-1-b) if success else 0.
def dest(group,t,i,r=0):
    return P/group/('%02d'%t)/('i%02d_r%02d.npz'%(i,r))
