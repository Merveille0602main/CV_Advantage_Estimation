"""Link physical events to score changes. Descriptive only, no score fitting."""
import argparse
import itertools
from collections import Counter
from pathlib import Path
import numpy as np
from conflicts16 import a,H,read_inputs,sign
from blend16 import scores
from repeat16 import OFFSETS
def at(rows):
    z={(int(row['index']),int(row['j']),int(row['h'])):row for row in rows}
    assert len(z)==len(rows)
    return z

def change(x):
    return sum(u!=v for u,v in zip(x,x[1:]))

def label(s):
    if 'T' in s:return 'tie'
    if change(s)>1:return 'multiple'
    if s[0]==s[-1]:return 'all_right' if s[0]=='C' else 'all_wrong'
    return 'corrected' if s[0]=='E' else 'spoiled'

def linked(folder):
    z=at(a.read(folder/'progress16.csv'))
    assert len(z)==240*6*4
    records=a.read(folder/'conflicts'/'segments.csv')
    summaries=[];events=[];paths=[]
    for r in records:
        i,j=int(r['index']),int(r['j'])
        trajectory=[z[i,j,h] for h in H]
        if not r['path']:continue
        ev=trajectory[-1]
        changes=dict(index=i,j=j,task=r['task'],phase=r['phase'],path=r['path'],pattern=label(r['path']),
                     first_contact=ev['first_stable_contact'],first_lift=ev['first_stable_lift'],
                     first_gain=ev['first_goal_gain'],first_loss=ev['first_goal_loss'],
                     terminal=ev['terminal'],cost90=r['cost90'],reference_sign=int(np.sign(float(r['relative_cost90']))))
        for h,u in zip(H,trajectory):changes[f'physical_{h}']=u['category']
        paths.append(changes)
        for k,(h0,h1) in enumerate(zip(H,H[1:])):
            p,q=r['path'][k:k+2]
            before,after=trajectory[k:k+2]
            if 'T' in (p,q):continue
            new=lambda key:int(bool(ev[key]) and h0<int(ev[key])<=h1)
            events.append(dict(index=i,j=j,task=r['task'],phase=r['phase'],from_h=h0,to_h=h1,kind=p+q,
                      contact=new('first_stable_contact'),lift=new('first_stable_lift'),
                      gain=new('first_goal_gain'),loss=new('first_goal_loss'),
                      goal_success=int(int(after['terminal']) and not int(before['terminal'])),
                      both_known=int(bool(before['progress_label']) and bool(after['progress_label'])),
                      changed_progress=int(bool(before['progress_label']) and bool(after['progress_label']) and
                                           before['progress_label']!=after['progress_label'])))
    assert len(paths)==465
    for h in [0,*H[:-1]]:
        for kind in ['CC','EE','CE','EC']:
            group=[u for u in events if (not h or u['from_h']==h) and u['kind']==kind]
            summaries.append(dict(from_h=h,kind=kind,n=len(group),
                **{k:sum(u[k] for u in group) for k in ('contact','lift','gain','loss','goal_success','both_known','changed_progress')}))
    a.save(folder/'conflicts'/'linked_paths.csv',paths)
    a.save(folder/'conflicts'/'event_counts.csv',summaries)
    # Contrast the aggregation rules on scenes with vs without visible success.
    idx,end,sd,raw=read_inputs()
    phase=np.array([z[i,0,20]['phase'] for i in idx])
    values=scores(sd.transpose(1,2,0,3),phase[:,None])
    y=np.round(raw['cost90'].mean(1),12)
    comparison=[]
    for group,mask in [('all',np.ones(len(idx),bool)),('none',(end>100).all(1)),
                       ('some',(end<=100).any(1)&(end>100).any(1)),('all_success',(end<=100).all(1))]:
        for k,v in values.items():
            pr,ns=a.pair(v[mask],y[mask])
            strong,nstrong=a.pair(v[mask],y[mask],.02)
            pairs=np.triu_indices(6,1)
            tie=v[mask][:,pairs[0]]==v[mask][:,pairs[1]]
            comparable=y[mask][:,pairs[0]]!=y[mask][:,pairs[1]]
            comparison.append(dict(group=group,method=k,n=int(mask.sum()),valid=(ns>0).sum(),pairs=ns.sum(),
                                  ties=(tie&comparable).sum(),rank=a.mean(pr),strong_n=(nstrong>0).sum(),
                                  strong=a.mean(strong),gain=a.gains(v[mask],y[mask]).mean()))
    a.save(folder/'blend'/'visibility.csv',comparison)

def consistency(folder):
    repeat=folder/'repeat'
    with np.load(repeat/'crossed.npz') as f:
        ids=f['ids'];pp=f['scores'][:,:,1:];end=f['end'][:,:,1:]
    all_z=[at(a.read(repeat/f'p{o}.csv')) for o in OFFSETS]
    votes={(int(v['index']),int(v['j'])):v for v in a.read(repeat/'votes.csv')}
    rows=[];details=[]
    for k,h in enumerate(H):
        sg=sign(a.centered(pp[...,k].mean(3)))
        for u,i in enumerate(ids):
            for j in range(6):
                vv=votes[i,j]
                recs=[zz[i,j,h] for zz in all_z]
                assert all(int(z['terminal'])==int(end[u,j,r]<=h) for r,z in enumerate(recs))
                assert len(set(int(z['seed']) for z in recs))==4
                if h==20:assert len(set(z['reason'] for z in recs))==1
                if h==100:
                    assert all(int(vv[f'vote_{o}'])==sg[u,j,l] for l,o in enumerate(OFFSETS))
                if not int(vv['eligible']):continue
                for l,r in itertools.combinations(range(4),2):
                    a1,a2=recs[l],recs[r]
                    p1,p2=a1['progress_label'],a2['progress_label']
                    comp=('unknown' if not (p1 and p2) else
                          'different_sign' if (p1=='1')!=(p2=='1') else 'same_sign')
                    milestone=lambda a:tuple(bool(a[key]) for key in ('first_stable_contact','first_stable_lift','first_goal_gain','first_goal_loss'))
                    rows.append(dict(h=h,index=i,j=j,r1=OFFSETS[l],r2=OFFSETS[r],physical=comp,
                                   change_milestone=int(milestone(a1)!=milestone(a2)),
                                   changed_reason=int(a1['reason']!=a2['reason']),
                                   flip=int(sg[u,j,l]*sg[u,j,r]<0),tie=int(sg[u,j,l]*sg[u,j,r]==0)))
    for h in H:
        for measure,levels in [('change_milestone',[0,1]),('changed_reason',[0,1]),
                               ('physical',['same_sign','different_sign','unknown'])]:
            for level in levels:
                rr=[r for r in rows if r['h']==h and r[measure]==level]
                n=len(rr);flips=sum(r['flip'] for r in rr)
                details.append(dict(h=h,measure=measure,level=level,n=n,scenes=len({r['index'] for r in rr}),
                            flips=flips,ties=sum(r['tie'] for r in rr),flip_rate=flips/n if n else np.nan))
    a.save(repeat/'physical_pairs.csv',details)
    # Secondary analysis requested after the main simulation. Each score
    # consumes only one suffix. Compare repeated decisions at the same start.
    phase=np.array([votes[i,0]['phase'] for i in ids])[:,None,None]
    models=scores(pp,phase)
    with np.load(a.R/'outcomes.npz') as f:
        y=np.round(f['cost90'][ids].mean(1),12)
    mask=abs(a.centered(y))>=.02
    w=a.weights(ids,10000)
    l,r=np.triu_indices(4,1)
    data={};out=[]
    for name,u in models.items():
        # u is scene x candidate x suffix
        best=(u==u.max(1,keepdims=True))
        assert best.shape==(24,6,4)
        best=best/best.sum(1,keepdims=True)
        top_flip=1-(best[:,:,l]*best[:,:,r]).sum(1).mean(1)
        centered=sign(a.centered(u))
        flips=(centered[:,:,l]*centered[:,:,r]<0).mean(2)
        gains=(best*a.centered(y)[:,:,None]).sum(1)
        hit=(centered*sign(a.centered(y))[:,:,None])
        correct=((hit>0)+.5*(hit==0)).mean(2)
        def rate(q):return a.div(w@np.where(mask,q,0).sum(1),w@mask.sum(1))
        data[name]=dict(top_switch=a.avgboot(top_flip,w),signed_flip=rate(flips),
                        correct=rate(correct),gain=a.avgboot(gains.mean(1),w),
                        selection_sd=a.avgboot(gains.std(1,ddof=1),w))
    for name,row in data.items():
        delta={k+'_vs_5s':v-data['fixed_5s'][k] for k,v in row.items()}
        out.append(dict(method=name,**a.fields({**row,**delta},True)))
    a.save(repeat/'choice_stability.csv',out)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--results',type=Path,default=Path(__file__).resolve().parent/'results')
    args=parser.parse_args()
    linked(args.results)
    consistency(args.results)
