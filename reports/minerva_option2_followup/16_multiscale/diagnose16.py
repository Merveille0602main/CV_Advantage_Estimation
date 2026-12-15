"""Crossed, paired diagnostics on independent repeats of fixed candidates.

The original suffix (800) identified conflicts. All repeat-only quantities
below use 810--813, never 800. Reference rounds 100--107 are held apart.
"""
import argparse, json, itertools, sys
from pathlib import Path
import numpy as np
from repeat16 import OFFSETS, PANEL, sha, read_panel
from blend16 import scores as multiscale
from conflicts16 import a, H, LABELS, SOURCE, MARGIN, sign
from itertools import combinations

def components(x):
    """Per candidate two-way fixed-effects decomposition in a balanced grid.
    x shape (scene, candidate, suffix, critic); caller has centered each group.
    """
    center=x.mean((2,3),keepdims=True)
    between_suffix=x.mean(3,keepdims=True)-center
    between_seed=x.mean(2,keepdims=True)-center
    leftover=x-center-between_suffix-between_seed
    parts=[(v**2).mean(axis=(2,3)) for v in (between_suffix,between_seed,leftover)]
    np.testing.assert_allclose(sum(parts),x.var(axis=(2,3)),atol=1e-14)
    return parts

def opposite(x,axis):
    # Strict reversals among all unordered pairs of repeat settings.
    a1,a2=np.triu_indices(x.shape[axis],1)
    pair=np.take(x,a1,axis=axis)*np.take(x,a2,axis=axis)
    return [(pair<0).mean((2,3)),(pair==0).mean((2,3))]

def avg(w,arr,mask):
    return a.div(w@np.where(mask,arr,0.).sum(1),w@mask.sum(1))

def stability(x,labels,mask,w):
    # Candidate-relative signs on each of the original critic checkpoints.
    v=a.centered(x)
    g=sign(v)
    s,st=opposite(g,2)
    c,ct=opposite(g,3)
    vs,vc,vi=components(v)
    sumv=avg(w,vs+vc+vi,mask)
    p=sign(v.mean(3))
    switch=(p.min(2)<0)&(p.max(2)>0)
    always=(p*labels[...,None]>0).all(2)
    never=(p*labels[...,None]<0).all(2)
    tie=(p==0).any(2)
    out=dict(suffix_flip=avg(w,s,mask),critic_flip=avg(w,c,mask),
             suffix_tie=avg(w,st,mask),critic_tie=avg(w,ct,mask),
             flip_gap=avg(w,s-c,mask),suffix_ms=avg(w,vs,mask),
             critic_ms=avg(w,vc,mask),interaction_ms=avg(w,vi,mask),
             suffix_share=a.div(avg(w,vs,mask),sumv),
             critic_share=a.div(avg(w,vc,mask),sumv),
             interaction_share=a.div(avg(w,vi,mask),sumv),
             ensemble_flip_rate=avg(w,switch,mask),
             ensemble_accuracy=avg(w,((p*labels[...,None]>0)+.5*(p==0)).mean(2),mask),
             averaged_accuracy=avg(w,(sign(v.mean((2,3)))*labels>0)+.5*(sign(v.mean((2,3)))==0),mask))
    return dict(n=int(mask.sum()),scenes=int(mask.any(1).sum()),
                all4_right=int((mask&always).sum()),all4_wrong=int((mask&never).sum()),
                any_tie=int((mask&tie).sum()),both_signs=int((mask&switch).sum()),
                **a.fields(out,True))

def reference_signs(raw):
    # A sensitivity diagnostic only; these splits are not new experiments.
    check=[]
    for left in combinations(range(8),4):
        if 0 not in left:continue
        right=sorted(set(range(8))-set(left))
        check.append(sign(a.centered(raw[:,left].mean(1)))*
                     sign(a.centered(raw[:,right].mean(1))))
    return np.stack(check)

def label_matrix(pred,y):
    short=sign(a.centered(pred[:,:,0,:,0].mean(2)))
    old=sign(a.centered(pred[:,:,0,:,-1].mean(2)))
    mask=abs(a.centered(y))>=MARGIN
    lab=sign(a.centered(y))
    return mask,lab,short,old

def run(path,out,reps=10000):
    out.mkdir(exist_ok=True,parents=True)
    with np.load(path,allow_pickle=False) as f:
        ids,pred,end=f['ids'],f['scores'],f['end']
        assert list(f['H'])==list(H) and list(f['offsets'])==[800,*OFFSETS]
    panel=read_panel(a.R/'metadata.csv')
    assert ids.tolist()==[int(m['index']) for m in panel] and len(set(ids))==24
    assert pred.shape==(24,6,5,3,4) and np.isfinite(pred).all() and end.shape==(24,6,5)
    with np.load(SOURCE) as f:
        ii=[list(f['id']).index(i) for i in ids]
        jj=[list(f['H']).index(k) for k in H]
        base=f['pred_success_5'][:,ii,:,:][:,:,:,jj].transpose(1,2,0,3)
    np.testing.assert_allclose(base,pred[:,:,0],rtol=0,atol=1e-5)
    np.testing.assert_allclose(pred[...,0],np.broadcast_to(pred[:,:,:1,:,0],pred[...,0].shape),atol=1e-6,rtol=0)
    # Use the exact stage-15 values for the identification of original cases.
    pred[:,:,0]=base
    pp=pred[:,:,1:]
    ph={int(r['index']):r['phase'] for r in a.read(LABELS) if int(r['h'])==20}
    phases=np.array([ph[i] for i in ids])
    task=np.array([int(m['task']) for m in panel])
    methods=multiscale(pp,phases[:,None,None])
    with np.load(a.R/'outcomes.npz') as f:
        raw=f['cost90'][ids]
        y=np.round(raw.mean(1),12)
    split=reference_signs(raw)
    mask,lab,short,old=label_matrix(pred,y)
    old_flip=mask&(short*old<0)
    old_same=mask&(short*old>0)
    no_early=(end[:,:,1:]>100).all((1,2))
    groups={'all':np.ones(len(ids),bool),**{f'task_{t}':task==t for t in PANEL},
            'none_completed_in_repeats':no_early}
    stats=[];summ=[];cases=[];metrics=[]
    for name,g in groups.items():
        if not g.any():continue
        w=a.weights(ids[g],reps if name=='all' else 0)
        usable=mask[g]
        for typ,selection in [('eligible',mask),('old_conflict',old_flip),('old_agree',old_same)]:
            if not selection[g].any():continue
            for k,h in enumerate(H):
                stats.append(dict(group=name,subset=typ,h=h,**stability(pp[g,...,k],lab[g],selection[g],w)))
        for method,s in methods.items():
            # These are four separate realisations of a single-suffix protocol.
            # Do not classify across a flattened fourfold-duplicated reference.
            runs=[]
            for h in range(4):
                z=s[g,:,h]; hits=sign(a.centered(z))*lab[g]
                hits=(hits>0)+.5*(hits==0)
                gain=a.gains(z,y[g]); rank=a.pair(z,y[g])[0]
                auc,ap=a.classify(a.centered(z),lab[g]>0,usable)
                runs.append([hits,gain,rank])
                metrics.append(dict(group=name,method=method,offset=OFFSETS[h],
                        auroc=auc[0],ap=ap[0],acc=avg(w[:1],hits,usable)[0],
                        gain=gain.mean(),pair_acc=a.mean(rank)))
            hit,gain,rank=[np.mean(series,axis=0) for series in zip(*runs)]
            total=dict(accuracy=avg(w,hit,usable),gain=a.avgboot(gain,w),
                       pair_acc=a.avgboot(rank,w))
            if old_flip[g].any():
                total['old_conflict_acc']=avg(w,hit,old_flip[g])
            else:total['old_conflict_acc']=np.full(len(w),np.nan)
            if method=='fixed_1s':baseline=total.copy()
            delta={k+'_vs_1s':v-baseline[k] for k,v in total.items()}
            summ.append(dict(group=name,method=method,scenes=g.sum(),eligible=usable.sum(),
                             **a.fields({**total,**delta},True)))
    # Compact audit table; retain original group, signs of all new votes, and
    # the direction supported by the held-out reference for manual review.
    longv=a.centered(pp[...,-1].mean(3))
    for k,i in enumerate(ids):
        for j in range(6):
            votes=sign(longv[k,j])
            cases.append(dict(index=i,j=j,task=task[k],phase=phases[k],eligible=int(mask[k,j]),
                  cost90=y[k,j],ref_sign=lab[k,j],split_agree=int((split[:,k,j]>0).sum()),
                  split_reverse=int((split[:,k,j]<0).sum()),old_short=short[k,j],old_long=old[k,j],
                  old_conflict=int(old_flip[k,j]),**{f'vote_{o}':votes[r] for r,o in enumerate(OFFSETS)},
                  repeated_5s_correct=int((votes*lab[k,j]>0).sum()),
                  repeated_same_as_original=int((votes*old[k,j]>0).sum()),
                  terminal_repeats=int((end[k,j,1:]<=100).sum()),
                  min_score=longv[k,j].min(),max_score=longv[k,j].max()))
    for file,data in [('stability',stats),('summaries',summ),('per_suffix',metrics),('votes',cases)]:
        a.save(out/(file+'.csv'),data)
    spec=dict(input_sha256=sha(path),offsets=list(OFFSETS),reps=reps,
              selection="24 EGL cases, 8 per task, inspected original sign disagreements. No tuning. Not a random sample.",
              flips="Fraction of opposite centered signs among all 6 suffix pairs at fixed seed or 3 seed pairs at fixed suffix. A tie is not a flip. Tie fractions reported separately.",
              variance="Exact decomposition within the observed 4-by-3 grid of centered scores. Shares are ratios of pooled mean squares. No population variance estimates.",
              summaries="Reference cost90 >=0.02 away from group mean for classification. Repeats averaged within clip for sign accuracy, within scene for gain and pair accuracy. Intervals paired stratified by scene for all only.",
              single_suffix="Per-suffix AUROC/AP use group-centered scores. Gain uses all six choices and all scenes. Ties receive half credit in sign/rank accuracy and equal shares in top choice.",
              votes="split_agree counts matching strict signs between halves over 35 paired splits of the 8 reference rounds. A vote is a centered three-network ensemble sign.",
              hashes=dict(outcomes=sha(a.R/'outcomes.npz'),frozen=sha(SOURCE),progress=sha(LABELS)))
    (out/'diagnostics.json').write_text(json.dumps(spec,indent=2)+'\n')
    print('completed',len(ids),'scenes',int(mask.sum()),'eligible',int(old_flip.sum()),'original reversals')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--input',required=True,type=Path);p.add_argument('--out',required=True,type=Path)
    p.add_argument('--reps',type=int,default=10000)
    q=p.parse_args()
    run(q.input,q.out,q.reps)
