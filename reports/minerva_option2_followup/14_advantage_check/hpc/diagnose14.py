"""Post hoc checks on frozen scores. Run with just numpy and the results folder.
No refit, no threshold search, no changes to the main comparison.
"""
import sys, csv
from pathlib import Path
import numpy as np
from collections import defaultdict
out=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else Path(__file__).resolve().parents[1]/'results'
def load(name):
    with (out/(name+'.csv')).open(encoding="utf-8-sig") as f:return list(csv.DictReader(f))
def write(name,rows):
    with (out/(name+'.csv')).open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        for row in rows:w.writerow({k:('' if isinstance(v,float) and not np.isfinite(v) else v) for k,v in row.items()})
meta=load('metadata')
assert list(map(int,[m['index'] for m in meta]))==list(range(300))
sc=np.load(out/'scores_blind.npz')
z=np.load(out/'outcomes.npz')
keep=np.array([i for i,m in enumerate(meta) if int(m['k'])>=10])
base=[r for r in load('metrics') if r['panel']=='held' and int(r['h'])==20]
models=['random','translation','g990_5','g990_10','success_5','success_10','cost90_5','cost90_10','mc','dual','prob','hybrid']
def mean(x):
    v=x[np.isfinite(x)]
    return v.mean() if len(v) else np.nan
def ci(x,w,k):
    denom=w@np.isfinite(x).astype(float)
    v=(w@np.nan_to_num(x))[denom>0]/denom[denom>0]
    lo,hi=np.quantile(v,[.025,.975]) if len(v) else (np.nan,np.nan)
    return {k:mean(x),k+'_lo':lo,k+'_hi':hi}
def calc_auc(x,y):
    pos=x[y]; neg=x[~y]
    if not (len(pos) and len(neg)):return np.nan,np.nan
    pairs=pos[:,None]-neg[None,:]
    auc=np.mean((pairs>0)+.5*(pairs==0))
    ap=np.mean([y[x>=v].mean() for v in pos])
    return auc,ap
def class_ci(x,y,scene,w,mode):
    # Resampling whole scenes preserves the dependence between their labels.
    p=x[y]; n=x[~y]
    u=w[:,scene[y]]; v=w[:,scene[~y]]
    nu=u.sum(1); nv=v.sum(1)
    include=(nu>0)&(nv>0)
    comp=(p[:,None]>n[None,:])+.5*(p[:,None]==n[None,:])
    out={}
    with np.errstate(divide='ignore',invalid='ignore'):
        vals={'raw_auroc':((u@comp)*v).sum(1)/(nu*nv)}
        if mode not in ('translation','random'):
            vals['zero_balanced']=.5*((u@(p>0))/nu+(v@(n<=0))/nv)
    for key in ['raw_auroc','zero_balanced']:
        lo,hi=np.quantile(vals[key][include],[.025,.975]) if key in vals else (np.nan,np.nan)
        out[key+'_lo']=lo
        out[key+'_hi']=hi
    return out
def weights(x):
    w=x==x.max(1,keepdims=True)
    return w/w.sum(1,keepdims=True)
a,b=np.triu_indices(6,1)
def trial(y):return np.round(y.mean(1),12)
def byrow(y,m):return np.divide((m*y).sum(1),m.sum(1),where=m.sum(1)>0,out=np.full(len(y),np.nan))
def centered(x):return x-x.mean(1,keepdims=True)
def gap(x):return x[:,a]-x[:,b]
def direction(x,y,mask):return byrow(.5+.5*np.sign(gap(x))*np.sign(gap(y)),mask)
def boot(ids):
    # Independent verification uses different random numbers than main table.
    rng=np.random.default_rng(141207); groups=defaultdict(list)
    for j,i in enumerate(ids):
        m=meta[i];groups[m['task'],m['group'],m['backend']].append(j)
    w=np.zeros((10000,len(ids)))
    for g in groups.values():w[:,g]=rng.multinomial(len(g),np.ones(len(g))/len(g),size=len(w))
    return w
def test(label):
    t=label.split('_')[-1]
    ids=np.array([i for i in keep if label=='all' or meta[i]['task']==t])
    w=boot(ids)
    p=z['success'][ids]; time=z['T'][ids]
    u=p*(1-.1*(time-1)/519)
    np.testing.assert_allclose(u,z['cost90'][ids])
    ok=trial(p); y=trial(u)
    nonzero=gap(y)!=0
    diff=gap(ok)!=0
    speed=nonzero & ~diff
    same=np.ptp(ok,1)==0
    varying=np.ptp(y,1)>0
    assert np.array_equal(abs(gap(y))>=.02,diff)
    assert np.array_equal(np.sign(gap(ok))[diff],np.sign(gap(y))[diff])
    assert np.all(same[~varying])
    separable=abs(centered(y))>=.02
    pos=(centered(y)>0)[separable]
    flag={m['model']:m for m in base if m['subgroup']==label}
    data=dict(group=label,n=len(ids),success_scenes=int((~same).sum()),time_scenes=int((same&varying).sum()),
              flat_scenes=int((~varying).sum()),success_pairs=int(diff.sum()),time_pairs=int(speed.sum()),
              tied_pairs=int((~nonzero).sum()),rows=int(pos.size),pos=int(pos.sum()))
    for model in models:
        x=sc[model][ids,:,-1]
        wx=weights(x)
        g=(wx*centered(y)).sum(1)
        h=(wx*centered(ok)).sum(1)
        ma=direction(x,y,nonzero)
        sa=direction(x,ok,diff)
        ta=direction(x,y,speed)
        roc,ap=calc_auc(x[separable],pos)
        roc_c,ap_c=calc_auc(centered(x)[separable],pos)
        d=flag[model]
        for key,value in dict(gain=g.mean(),success_gain=h.mean(),acc=mean(ma),strong=mean(sa),auroc=roc_c,ap=ap_c).items():
            np.testing.assert_allclose(float(d[key]),value,atol=1e-10)
        assert int(d['rows'])==pos.size and int(d['positive'])==pos.sum()
        pred=x[separable]>0
        # A zero cutoff is not meaningful for the physical and random controls.
        if model in ('translation','random'):sensitivity=specificity=np.nan
        else:sensitivity=pred[pos].mean(); specificity=(~pred[~pos]).mean()
        rows.append(dict(**data,model=model,selected_successes=(wx*ok).sum()*8,trials=len(ids)*8,
                 selected_p=(wx*ok).sum()/len(ids),uniform_p=ok.mean(),gain=g.mean(),
                 p_gap_contribution=g[~same].sum()/len(ids),time_contribution=g[same].sum()/len(ids),
                 **ci(sa,w,'success_acc'),**ci(ta,w,'time_acc'),raw_auroc=roc,raw_ap=ap,
                 centered_auroc=roc_c,centered_ap=ap_c,sensitivity=sensitivity,specificity=specificity,
                 zero_balanced=(sensitivity+specificity)/2,
                 **class_ci(x[separable],pos,np.nonzero(separable)[0],w,model)))
    x=sc['hybrid'][ids,:,-1]; r=sc['success_5'][ids,:,-1]
    X=weights(x); R=weights(r)
    assert np.all(X.max(1)==1) and np.all(R.max(1)==1)
    diff_count=np.rint(((X-R)*ok).sum(1)*8).astype(int)
    for j,i in enumerate(ids):
        if label!='all':continue
        compare.append(dict(index=int(i),task=meta[i]['task'],group=meta[i]['group'],k=meta[i]['k'],
                            category='success' if not same[j] else 'time' if varying[j] else 'flat',
                            original=int(r[j].argmax()),new=int(x[j].argmax()),
                            delta_count=diff_count[j],delta_utility=((X[j]-R[j])*y[j]).sum()))
    # The direction that would replicate if only rollout randomness changed.
    # First four and last four use distinct continuation seeds.
    for name,samples in [('success',p),('cost90',u)]:
        c1=trial(samples[:,:4]); c2=trial(samples[:,4:])
        s1=centered(c1); s2=centered(c2)
        cross=(s1*s2).mean(1)
        full=(centered(trial(samples))**2).mean(1)
        den=w@full
        vals=(w@cross)[den>0]/den[den>0]
        # Equal-variance halves give an estimate for the repeatable fraction
        # of the within-scene mean-square spread of the 8-seed labels.
        signal.append(dict(group=label,metric=name,within_ms=full.mean(),cross_ms=cross.mean(),
                         repeatable_share=cross.mean()/full.mean(),share_lo=np.quantile(vals,.025),
                         share_hi=np.quantile(vals,.975)))
rows=[];compare=[];signal=[]
for sub in ['all','task_0','task_5','task_2']:test(sub)
write('diagnosis',rows);write('changed_choices',compare);write('signal',signal)
for m in rows:
    if m['model'] in ('hybrid','success_5','g990_10','cost90_5') and m['group']=='all':
        print(m['model'],*[f"{k} {m[k]:.5f}" for k in ['selected_successes','p_gap_contribution','time_contribution','success_acc','time_acc','raw_auroc','raw_ap','zero_balanced']])
for row in signal:print(row['group'], row['metric'],*(round(row[k],3) for k in ('repeatable_share','share_lo','share_hi')))
dx=np.array([m['delta_count'] for m in compare])
print('CHANGES',sum(m['original']!=m['new'] for m in compare), (dx>0).sum(), (dx<0).sum(), dx[dx>0].sum(), dx[dx<0].sum())
print("DIAGNOSE14_PASS")
