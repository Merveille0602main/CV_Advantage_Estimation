"""Read a frozen score matrix and compute scene-level held-out comparisons.
All bootstrap resampling is paired and stratified by task, scene type and backend.
"""
from pathlib import Path
import sys,csv,hashlib,argparse
from collections import defaultdict
import numpy as np

D=Path(__file__).resolve().parent
A=D.parents[2]/'artifacts'/'option2_stage15'
R=D.parent/'14_advantage_check'/'results'
def read(f):
    with f.open(encoding='utf-8-sig') as z:return list(csv.DictReader(z))
meta=read(R/'metadata.csv')
def save(f,rows):
    if not rows:return
    f.parent.mkdir(exist_ok=True,parents=True)
    with f.open('w',encoding='utf-8-sig',newline='') as z:
        w=csv.DictWriter(z,fieldnames=rows[0].keys());w.writeheader()
        for r in rows:w.writerow({k:('' if isinstance(v,float) and not np.isfinite(v) else v) for k,v in r.items()})

def mean(x):
    return float(np.nanmean(x)) if np.isfinite(x).any() else np.nan
def div(x,y):
    return np.divide(x,y,out=np.full(np.shape(x),np.nan),where=y!=0)
def weights(ids,reps=3000):
    groups=defaultdict(list)
    for j,i in enumerate(ids):
        m=meta[i]
        groups[m['task'],m['group'],m['backend']].append(j)
    rng=np.random.default_rng(151217)
    w=np.zeros((reps+1,len(ids)),np.float64)
    w[0]=1
    for g in groups.values():w[1:,g]=rng.multinomial(len(g),np.full(len(g),1/len(g)),size=reps)
    return w
def avgboot(x,w):
    return div(w@np.nan_to_num(x),w@np.isfinite(x).astype(float))
def interval(arr):
    if np.isfinite(arr[1:]).any():return np.nanquantile(arr[1:],[.025,.975])
    return np.nan,np.nan

def classify(x,positive,mask,w=None):
    # Weighted ROC and non-interpolated average precision at unique thresholds.
    i,j=np.where(mask)
    order=np.argsort(-x[i,j],kind='stable')
    i,j=i[order],j[order]
    y=positive[i,j].astype(int)
    if w is None:w=np.ones((1,len(x)))
    if not y.any() or y.all():return (np.full(len(w),np.nan),)*2
    endpoints=np.flatnonzero(np.r_[np.diff(x[i,j])!=0,True])
    bs=[]
    for start in range(0,len(w),256):
        weight=w[start:start+256,i]
        tp=np.cumsum(weight*y,axis=1)[:,endpoints]
        fp=np.cumsum(weight*(1-y),axis=1)[:,endpoints]
        dt=np.diff(tp,axis=1,prepend=0.)
        area=div((dt*(fp[:,-1:]-fp+.5*np.diff(fp,axis=1,prepend=0.))).sum(1),tp[:,-1]*fp[:,-1])
        ap=div((dt*np.nan_to_num(div(tp,tp+fp))).sum(1),tp[:,-1])
        ap[fp[:,-1]==0]=np.nan
        bs.append(np.column_stack((area,ap)))
    return np.vstack(bs).T

def centered(x):return x-x.mean(1,keepdims=True)
def pair(x,y,margin=0):
    i,j=np.triu_indices(x.shape[1],1)
    d=y[:,i]-y[:,j]
    ok=np.isfinite(d)&(d!=0)&(abs(d)>=margin)&np.isfinite(x[:,i])&np.isfinite(x[:,j])
    acc=.5+.5*np.sign(x[:,i]-x[:,j])*np.sign(d)
    return div(np.where(ok,acc,0.).sum(1),ok.sum(1)),ok.sum(1)
def gains(x,y):
    top=(x==x.max(1,keepdims=True))
    return (top*centered(y)).sum(1)/top.sum(1)
def metrics(x,y,ok,w):
    mask=abs(centered(y))>=.02
    auc,ap=classify(centered(x),centered(y)>0,mask,w)
    acc,npair=pair(x,y)
    strong,nstrong=pair(x,y,.02)
    counts=dict(n=len(x),valid=int((npair>0).sum()),pairs=int(npair.sum()),strong_n=int((nstrong>0).sum()),
        cls_scenes=int(mask.any(1).sum()),rows=int(mask.sum()),pos=int((mask&(centered(y)>0)).sum()))
    rr=dict(auroc=auc,ap=ap,acc=avgboot(acc,w),strong=avgboot(strong,w),
            gain=avgboot(gains(x,y),w),success_gain=avgboot(gains(x,ok),w))
    return counts,rr
def fields(rr,ci=False):
    out={}
    for k,arr in rr.items():
        out[k]=arr[0]
        if ci:out[k+'_lo'],out[k+'_hi']=interval(arr)
    return out

def groups(idx,term):
    yield 'all',np.arange(len(idx))
    if term.shape[0] and term.min()<=100:
        keep=(term>100).all(1)
        if keep.any():yield 'no_success_5s',np.flatnonzero(keep)
        if not keep.all():yield 'some_success_5s',np.flatnonzero(~keep)
    for key in ('task','backend','group'):
        tags=np.array([meta[i][key] for i in idx])
        for tag in np.unique(tags):yield key+'_'+tag,np.flatnonzero(tags==tag)

def load(mode):
    f=A/f'blind_{mode}.npz'
    if not f.exists() and mode in ('full','one'):
        f=D/'results'/'frozen'/f.name
    print('frozen',hashlib.sha256(f.read_bytes()).hexdigest())
    with np.load(f) as z:
        idx,hs,term=z['id'],z['H'],z['end']
        assert all(int(meta[i]['k'])>=10 for i in idx) and len(np.unique(idx))==len(idx)
        data={}
        for k in z.files:
            if not k.startswith('pred_'):continue
            a=z[k]
            assert np.isfinite(a).all()
            for j,h in enumerate([0] if k.endswith('_qv') else hs):
                data[k[5:],int(h)]=a[:,:,:,j]
    with np.load(R/'outcomes.npz') as z:
        y,ok=[np.round(z[k][idx].mean(1),12) for k in ('cost90','success')]
    with np.load(R/'scores_blind.npz') as z:
        for h,key in [(20,'translation'),(20,'random')]:
            data[key,h]=np.repeat(z[key][idx,:,3][None],3,axis=0)
    return idx,term,data,y,ok

def analyze(mode,out,reps):
    idx,term,data,y,ok=load(mode)
    agg=[];deltas=[];seeds=[];alone=[];single_ci={};single_delta=[]
    for group,g in groups(idx,term):
        W=weights(idx[g],reps)
        unity=W[:1]
        cache={}
        def calc(key):
            if key not in cache:
                x=data[key].mean(0)[g]
                cache[key]=metrics(x,y[g],ok[g],W)
            return cache[key]
        seen_contrasts=set()
        def compare(a,b):
            if (a,b) in seen_contrasts:return
            seen_contrasts.add((a,b))
            if a not in data or b not in data:return
            aa=calc(a)[1];bb=calc(b)[1]
            diff={k:aa[k]-bb[k] for k in aa}
            deltas.append(dict(group=group,n=len(g),model=a[0],h=a[1],baseline=b[0],base_h=b[1],**fields(diff,True)))
        for (name,h),a in data.items():
            x=a.mean(0)[g]
            counts,rr=metrics(x,y[g],ok[g],unity)
            e=term[g]<=h
            agg.append(dict(group=group,model=name,h=h,seconds=h/20,
                    exposed=int(e.sum()),exposed_scenes=int(e.any(1).sum()),**counts,**fields(rr)))
            if h in (0,20,40,60,100) and (group.startswith('task_') or group=='all'):
                delta=centered(y[g]); mask=abs(delta)>=.02
                auc,ap=classify(x,delta>0,mask,W if group=='all' else unity)
                if group=='all':
                    single_ci[name,h]=dict(auroc=auc,ap=ap)
                alone.append(dict(group=group,model=name,h=h,**counts,
                    **fields(dict(auroc=auc,ap=ap),True)))
            if group=='all' and name not in ('random','translation'):
                for s in range(3):
                    m=metrics(a[s,g],y[g],ok[g],unity)[1]
                    seeds.append(dict(model=name,h=h,seed=s,**fields(m)))
        if group in ['all','task_0','task_2','task_5','no_success_5s','some_success_5s']:
            for h in (20,40,60,100):
                for model in ['success_5','success_10','g990_5','g990_10','iql_success','sarsa_success','sampled_success','hybrid','dual','mc']:
                    if h>20:compare((model,h),(model,20))
                    if model!='success_5':compare((model,h),('success_5',h))
                compare(('iql_success',h),('sarsa_success',h))
                for method in ['iql','sarsa']:
                    ext=method+'_10k_success'
                    compare((ext,h),(method+'_success',h))
                    compare((ext,h),('success_5',h))
                    compare((ext+'_target',h),('success_5',h))
                    if h>20:compare((ext,h),(ext,20))
                compare(('iql_10k_success',h),('sarsa_10k_success',h))
            for key in ['iql_g990','sarsa_g990','sampled_g990','iql_success_target','sarsa_success_target','mc','dual','hybrid']:
                compare((key,20),('g990_5' if key.endswith('g990') else 'success_5',20))
            for model in ['success_5','success_10','iql_success','sarsa_success','sampled_success','g990_10']:
                compare((model,20),('random',20))
            if group=='all':
                for method in ['iql','sarsa','sampled']:
                    compare((method+'_success_qv',0),('random',20))
    for (name,h),q in single_ci.items():
        if h>20:
            single_delta.append(dict(model=name,h=h,baseline_h=20,**fields({m:v-single_ci[name,20][m] for m,v in q.items()},True)))
    save(out/'single_contrasts.csv',single_delta)
    save(out/'metrics.csv',agg);save(out/'contrasts.csv',deltas);save(out/'seeds.csv',seeds)
    save(out/'single.csv',alone)
    for row in agg:
        if row['group']=='all' and row['h']>=20 and (row['model']=='success_5' or (row['h']==20 and row['model'] in ['success_10','iql_success','sarsa_success','sampled_success','g990_10'])):
            print(row['model'],row['h'],row['rows'],row['pos'],*[round(row[k],5) for k in ('auroc','ap','acc','gain')])
    if len(idx)==240:
        old={m['model']:m for m in read(R/'metrics.csv') if m['panel']=='held' and m['subgroup']=='all' and m['h']=='20'}
        for x in agg:
            if x['group']=='all' and x['h']==20 and x['model'] in old:
                for k in ('auroc','ap','acc','gain'):
                    assert abs(x[k]-float(old[x['model']][k]))<1e-4,(x['model'],k,x[k],old[x['model']][k])
    print('passed',len(agg),len(deltas),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['one','full','partial','egl','wsl'])
    p.add_argument('--reps',type=int,default=3000)
    args=p.parse_args()
    analyze(args.mode,D/'results'/args.mode,args.reps)
