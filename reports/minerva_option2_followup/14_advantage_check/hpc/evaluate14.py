"""Analysis after prediction freeze. Reads the WSL replica, no actor or simulator."""
import numpy as np, json, csv, sys, hashlib, math
from pathlib import Path
from scipy.stats import rankdata
import reference14
from collections import defaultdict

ROOT=Path(sys.argv[1]).resolve()
run=ROOT/'artifacts/option2_gpu_20261214'
a=run/'analysis13'; b=run/'analysis14'
report=ROOT/'reports/minerva_option2_followup/14_advantage_check'
out=report/'results'
out.mkdir(exist_ok=True)
read=lambda f:json.loads(f.read_text())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def save(name,rows):
    with (out/name).open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k:(None if isinstance(v,(float,np.floating)) and not np.isfinite(v) else v) for k,v in row.items()})

integrity=read(a/'integrity.json')
assert integrity['status']=='PASS' and integrity['mode']=='base_plus_confirmation'
assert integrity['counts']['terminal_within_20']==0 and integrity['counts']['decisions']==300
frozen=read(b/'frozen.json')
assert sha(Path(__file__).with_name('design14.md'))==frozen['design_hash']
assert sha(Path(__file__).with_name('fit14.py'))==frozen['code_hash']
assert len(frozen['weights'])==18 and all(sha(b/f)==dg for f,dg in frozen['weights'].items())
assert sha(a/'scene_audit.csv')==integrity['scene_csv_sha256']
audit={(int(u['task']),u['group'],int(u['k'])):u for u in csv.DictReader((a/'scene_audit.csv').open())}
priority={(v['t'],v['kind'],v['k']) for v in read(a/'priority.json')}
meta=[]; raw=defaultdict(list); V=defaultdict(list); seeds=defaultdict(list)
horizons=(1,5,10,20)
for t in (0,5,2):
    info=frozen['tasks'][str(t)]
    assert sha(a/f'scores_new_{t}.npz')==info['base_scores_hash']
    assert sha(b/f'pred_t{t}.npz')==info['data_hash']
    with np.load(a/f'scores_new_{t}.npz') as z,np.load(b/f'pred_t{t}.npz') as n:
        assert all(np.array_equal(z[q],n[q]) for q in ('group','index')) and not np.any(z['within_window'])
        for g,k,c in zip(z['group'],z['index'],n['clock']):
            r=audit[t,str(g),int(k)]
            assert np.all(c==int(r['frame'])+np.array([0,1,5,10,20]))
            meta.append(dict(task=t,group=str(g),k=int(k),backend=r['backend'],event=r['event'],frame=int(r['frame'])))
        for lab in ('g990','cost90','success','g950','g995','g999','cost50'):
            for step in [5,10]:
                for mode in ['fusion','state','history']:
                    key=f'{lab}_{step}' if mode=='fusion' else f'{lab}_{step}_{mode}'
                    sc=z[f'{lab}_{mode}_{step}']
                    raw[key].append(sc.mean(0))
                    seeds[key].append(sc)
                    if 'V_'+key in n:
                        vals=n['V_'+key].mean(0)
                        if lab=='cost90':vals+=1-.1*n['clock']/519
                        V[key].append(vals)
        raw['translation'].append(z['translation'])
        raw['random'].append(np.zeros_like(z['translation']))
        for lab in ('mc','dual','prob','hybrid'):
            val=n[lab]
            sc=val[:,:,:,1:]-val[:,:,:,:1]
            raw[lab].append(sc.mean(0))
            seeds[lab].append(sc)
            V[lab].append(val.mean(0))
raw={k:np.concatenate(v) for k,v in raw.items()}
seeds={k:np.concatenate(v,1) for k,v in seeds.items()}
V={k:np.concatenate(v) for k,v in V.items()}
assert len(meta)==300 and all(g.shape==(300,6,4) and np.isfinite(g).all() for g in raw.values())
for k,v in V.items():
    if k.startswith('g990'):est=v[:,:,1:]*.99**np.array(horizons)-v[:,:,:1]
    else:est=v[:,:,1:]-v[:,:,:1]
    np.testing.assert_allclose(est,raw[k],atol=1e-6,rtol=0)
np.savez_compressed(out/'scores_blind.npz',**raw)

def lab(i,rr):
    m=meta[i]; t,g,k=m['task'],m['group'],m['k']
    source=report.parent/'13_credit' if m['backend']=='WSL' else run/'egl'
    d=source/'sets'/str(t)/g/f'{k:02d}'
    data=[read(d/f'r{r:03d}.json') for r in rr]
    expected=100000000+1000000*t+10000*k+5000*int(g=='event')
    assert all((j['task'],j['kind'],j['index'],j['b'],j['seed'],j['scene'])==(t,g,k,m['frame'],expected+100+r,audit[t,g,k]['scene']) for r,j in zip(rr,data))
    T=np.array([v['T'] for v in data]);ok=np.array([v['ok'] for v in data])
    assert T.min()>m['frame']+20 and ((T==520)|(ok==1)).all()
    return dict(cost90=ok*(1-.1*(T-1)/519),success=ok,g990=ok*.99**(T-1-m['frame']),T=T)
def collect(ds):return {k:np.stack([v[k] for v in ds]) for k in ds[0]}
Z=collect([lab(i,range(8)) for i in range(300)])
extra={i:lab(i,range(32,64)) for i,m in enumerate(meta) if (m['task'],m['group'],m['k']) in priority}
assert len(extra)==12 and all(meta[i]['backend']=='EGL5090' for i in extra)
extended=collect([lab(i,range(16)) for i in extra])
fresh=collect(list(extra.values()))
np.savez_compressed(out/'outcomes.npz',**Z,**{'fresh_'+k:v for k,v in fresh.items()},
        **{'extended_'+k:v for k,v in extended.items()},selected=np.array(list(extra)))
save('metadata.csv',[dict(index=i,**m,confirmation=int(i in extra)) for i,m in enumerate(meta)])
summary=reference14.run(Z,extra,meta,out)
print('REF',[(d['phase'],d['metric'],d['n'],d['agreement'],d['coverage']) for d in summary if d['task']==d['group']==d['backend']=='all'],flush=True)

def winners(x):
    w=x==x.max(1,keepdims=True)
    return w/w.sum(1,keepdims=True)
def top2(x):
    above=(x[:,None,:]>x[:,:,None]).sum(2)
    tie=(x[:,None,:]==x[:,:,None]).sum(2)
    return np.clip((2-above)/tie,0,1)
def avg(x):return np.nanmean(x) if np.isfinite(x).any() else np.nan
def divide(x,y):
    return np.divide(x,y,out=np.full_like(x,np.nan,dtype=float),where=y>0)
def cls(a,y):
    d=y-y.mean(1,keepdims=True);mask=np.abs(d)>=.02
    pos=(d[mask]>0).astype(int);score=(a-a.mean(1,keepdims=True))[mask]
    p=pos.sum();n=len(pos)-p
    if not(p and n):return dict(rows=len(pos),positive=p,auroc=np.nan,ap=np.nan)
    auc=(rankdata(score)[pos==1].sum()-p*(p+1)/2)/(n*p)
    order=np.argsort(-score,kind='stable')
    end=np.flatnonzero(np.r_[np.diff(score[order])!=0,True])
    tp=np.cumsum(pos[order])[end]
    ap=(np.diff(np.r_[0,tp])*tp/(end+1)).sum()/p
    return dict(rows=len(pos),positive=p,auroc=auc,ap=ap)
def ci_matrix(ids,draws=10000):
    # Exact number of scenes is preserved within task, sampling type, and backend.
    strata=defaultdict(list); rng=np.random.default_rng(140412)
    for k,i in enumerate(ids):
        v=meta[i]
        strata[v['task'],v['group'],v['backend']].append(k)
    w=np.zeros((draws,len(ids)))
    for part in strata.values():
        w[:,part]=rng.multinomial(len(part),np.full(len(part),1/len(part)),size=draws)
    return w
def ci(w,x):
    vals=w@np.nan_to_num(x); den=w@np.isfinite(x).astype(float)
    y=divide(vals,den)
    return np.nanquantile(y,[.025,.975]) if np.isfinite(y).any() else (np.nan,np.nan)
def interval_fields(x,w,label):
    low,high=ci(w,x)
    return {label:avg(x),label+'_lo':low,label+'_hi':high}
def metrics(x,y,ok,g):
    a,b=np.triu_indices(6,1);d=y[:,a]-y[:,b]
    acc=(1+np.sign(d)*np.sign(x[:,a]-x[:,b]))*.5
    def by(mask):return divide((acc*mask).sum(1),mask.sum(1))
    w=winners(x); v=winners(y)
    r=rankdata(x,axis=1)-3.5; s=rankdata(y,axis=1)-3.5
    rho=divide((r*s).sum(1),np.linalg.norm(r,axis=1)*np.linalg.norm(s,axis=1))
    def diff(q):return (w*(q-q.mean(1,keepdims=True))).sum(1)
    return dict(gain=diff(y),success_gain=diff(ok),g990_gain=diff(g),
        acc=by(d!=0),strong=by(abs(d)>=.02),rho=rho,hit=np.where(np.ptp(y,1)>0,(w*v).sum(1),np.nan),
        precision2=np.where(np.ptp(y,1)>0,(top2(x)*top2(y)).sum(1)/2,np.nan),
        regret=y.max(1)-(w*y).sum(1))
def group_indices(ids):
    yield 'all',ids
    for field in ('task','group','backend'):
        for v in sorted({meta[i][field] for i in ids}):yield f'{field}_{v}',np.array([i for i in ids if meta[i][field]==v])
    for t in (0,5,2):
        for field in ['group','backend']:
            for v in sorted({meta[i][field] for i in ids if meta[i]['task']==t}):
                yield f'{t}_{v}',np.array([i for i in ids if meta[i]['task']==t and meta[i][field]==v])
    for title,tags in [('recovery',{'dropped_before_goal','no_lift','release_missed'}),('fallback',{'scheduled_fallback'})]:
        mask=[i for i in ids if meta[i]['event'] in tags]
        if mask:yield title,np.array(mask)

core=['random','translation','g990_5','g990_10','success_5','success_10','cost90_5','cost90_10','mc','dual','prob','hybrid']
models=core+['success_5_state','success_5_history','g990_10_state','g990_10_history']
pairs=[('success_5','translation'),('hybrid','success_5'),('hybrid','translation'),('hybrid','dual'),
       ('dual','mc'),('dual','prob'),('success_5','g990_5'),('success_5','cost90_5'),
       ('cost90_5','g990_5'),('success_10','g990_10'),('cost90_10','g990_10'),
       ('g990_10','g990_5'),('success_10','success_5'),('cost90_10','cost90_5'),
       ('success_5','success_5_state'),('g990_10','translation')]
held=np.array([i for i,m in enumerate(meta) if m['k']>=10])
diag=np.array([i for i,m in enumerate(meta) if m['k']<10])
sel=np.array(list(extra))
assert len(held)==240 and len(diag)==60
summ=[];contrasts=[];values=[];per_scene=[];cover=[];candidates=[];single=[]
for panel,ix,zz in [('held',held,Z),('diagnostic',diag,Z),('all300',np.arange(300),Z),('fresh32',sel,fresh),
                    ('pilot8',sel,Z),('extended16',sel,extended)]:
    for subgroup,ids in group_indices(ix):
        if panel in ('diagnostic','all300') and subgroup not in ('all','task_0','task_2','task_5'):continue
        if panel in ('fresh32','pilot8','extended16') and subgroup!='all':continue
        if len(ids)<2:continue
        ii=np.arange(12) if zz is not Z else ids
        y,ok,g=[np.round(zz[q][ii].mean(1),12) for q in ('cost90','success','g990')]
        base=dict(panel=panel,subgroup=subgroup,n=len(ids))
        cover.append(dict(**base,variable=(np.ptp(y,1)>0).sum(),strong=(np.ptp(y,1)>=.02).sum(),
            any_success_gap=(np.ptp(ok,1)>0).sum(),split_success=(np.ptp(ok,1)>=.25).sum(),
            avg_success=ok.mean(),avg_u=y.mean(),avg_discount=g.mean(),oracle_gap=(y.max(1)-y.mean(1)).mean(),
            min_gap=(y.mean(1)-y.min(1)).mean()))
        w=ci_matrix(ids)
        times=[1,5,10,20] if (panel in ['held','diagnostic'] and subgroup in ['all','task_0','task_5','task_2']) else [20]
        for horizon in times:
            k=horizons.index(horizon); vec={}
            methods=list(raw) if panel=='held' and subgroup in ('all','task_0','task_2','task_5') else models
            for model in methods:
                x=raw[model][ids,:,k]
                q=metrics(x,y,ok,g)
                vec[model]=q
                d=dict(**base,model=model,h=horizon,**cls(x,y))
                for key in ('gain','success_gain','g990_gain','acc','strong','rho','hit'):
                    d.update(interval_fields(q[key],w,key))
                d.update(precision2=avg(q['precision2']),regret=avg(q['regret']),strong_scenes=int(np.isfinite(q['strong']).sum()))
                summ.append(d)
                if horizon==20 and subgroup=='all' and panel=='held' and model in core:
                    for u,i in enumerate(ids):
                        per_scene.append(dict(idx=i,**meta[i],model=model,**{j:v[u] for j,v in q.items()}))
                    if model in seeds:
                        for ss in (0,1,2):
                            qs=metrics(seeds[model][ss,ids,:,3],y,ok,g)
                            single.append(dict(model=model,seed=ss,**{z:avg(xv) for z,xv in qs.items()}))
            for a1,a2 in pairs:
                d=dict(**base,one=a1,other=a2,h=horizon)
                for key in ('gain','success_gain','acc','strong'):
                    d.update(interval_fields(vec[a1][key]-vec[a2][key],w,key))
                contrasts.append(d)
        if panel in ['held','fresh32']:
            targets={'success':ok,'cost90':y,'g990':g/.99**20}
            for model,vs in V.items():
                label='success' if model=='prob' else model.split('_')[0] if '_' in model else 'cost90'
                pred=vs[ids,:,-1]
                target=targets[label]
                diff=pred-target
                center=diff-diff.mean(1,keepdims=True)
                ia,ib=np.triu_indices(6,1)
                pd=(pred[:,ia]-pred[:,ib])
                td=(target[:,ia]-target[:,ib])
                align=divide((np.sign(pd)*np.sign(td)).sum(1),(td!=0).sum(1))
                values.append(dict(**base,model=model,target=label,rmse=np.sqrt(np.mean(diff**2)),
                    bias=diff.mean(),within_scene_rmse=np.sqrt(np.mean(center**2)),pair_error=np.sqrt(np.mean((pd-td)**2)),
                    native_rank=.5+.5*avg(align),pred_sd=np.std(pred,1).mean(),label_sd=np.std(target,1).mean(),
                    outside_unit=((pred<0)|(pred>1)).mean(),utility_gain=avg(vec[model]['gain'])))
        if subgroup=='all' and panel in ('held','diagnostic','fresh32'):
            for u,i in enumerate(ids):
                for j in range(6):
                    candidates.append(dict(panel=panel,index=i,**meta[i],j=j,success=ok[u,j],cost90=y[u,j],g990=g[u,j],
                                         **{m:raw[m][i,j,-1] for m in core if m!='random'}))
for name,rows in [('metrics',summ),('paired',contrasts),('endpoint',values),('coverage',cover),
                  ('per_scene',per_scene),('seeds',single),('candidates',candidates)]:
    save(name+'.csv',rows)
    print(name,len(rows))
print('EVAL14_PASS')
