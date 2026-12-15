"""Independent local progress and stage comparisons. No label enters any fit."""
from analyze15 import *
from itertools import combinations
OUT=D/'results'/'progress'

def context(i):
    m=meta[i]
    base=D.parent/'13_credit' if m['backend']=='WSL' else A.parent/'option2_gpu_20261214'/'egl'
    a=base/'sets'/m['task']/m['group']/('%02d'%int(m['k']))/'act0.npz'
    with np.load(a) as z:c=z['c'][1].astype(float)
    return c/np.linalg.norm(c)

def adjacent(ids,rows,prog):
    # Same phase within task. Never pair two candidates of one scene here.
    # The distance cut uses all eligible scene pairs before testing progress.
    pools=defaultdict(list)
    for j,i in enumerate(ids):
        r=rows[i,0]
        pools[r['task'],r['phase']].append(j)
    feats=np.stack([context(i) for i in ids])
    matches=[]
    for (t,phase),g in pools.items():
        opt=[]
        distances=[]
        for j,k in combinations(g,2):
            distance=np.linalg.norm(feats[j]-feats[k])
            distances.append(distance)
            for a,b in [(j,k),(k,j)]:
                if (prog[a]>0).any() and (prog[b]<=0).any():opt.append((distance,a,b))
        if not opt:continue
        lim=np.quantile(distances,.95)
        used=set()
        for distance,a,b in sorted(opt):
            if distance>lim or a in used or b in used:continue
            used.update([a,b])
            matches.append(dict(task=t,phase=phase,advancing=ids[a],other=ids[b],
                distance=distance,cutoff=lim))
    return matches

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--from-records', action='store_true',
        help='Recompute metrics from the released labels and fixed visual matches.')
    published=parser.parse_args().from_records
    idx,_,dd,y,ok=load('one')
    physical={(int(r['index']),int(r['j'])):r for r in read(OUT/'progress_labels.csv' if published else A/'progress15.csv') if r['h']=='20'}
    q={(int(r['index']),int(r['j'])):r for r in read(OUT/'physical_quantities.csv' if published else A/'progress_quantity15.csv') if r['h']=='20'}
    assert len(physical)==len(q)==(len(idx)*6 if published else 1800)
    def arr(rows,key):
        return np.array([[float(rows[i,j][key] or 'nan') for j in range(6)] for i in idx])
    prog=arr(physical,'progress_label');quant=arr(q,'value');margin=arr(q,'margin')
    assert np.all(margin==margin[:,:1])
    phase=np.array([physical[i,0]['phase'] for i in idx])
    assert all(len({physical[i,j]['phase'] for j in range(6)})==1 for i in idx)
    matrices={name:v.mean(0) for (name,h),v in dd.items() if h in (0,20)}
    matrices['cost90_reference']=y
    matrices['success_reference']=ok
    if published:
        matches=read(OUT/'matched_pairs.csv')
        used=set()
        for pair_record in matches:
            for key in ('advancing','other'):
                i=int(pair_record[key])
                if i not in idx or i in used or physical[i,0]['phase']!=pair_record['phase'] or meta[i]['task']!=pair_record['task']:
                    raise ValueError('Invalid frozen matched pair')
                used.add(i)
                pair_record[key]=i
    else:
        matches=adjacent(idx,physical,prog)
        save(OUT/'matched_pairs.csv',matches)
    link={i:j for j,i in enumerate(idx)}
    counts=[];stats=[];direct=[];files=[]
    for source,name in [(physical,'progress_labels.csv'),(q,'physical_quantities.csv')]:
        if not published:save(OUT/name,[source[i,j] for i in idx for j in range(6)])
    gs=[(g,i) for g,i in groups(idx,np.zeros((len(idx),6))+999) if g=='all' or g.startswith('task_')]
    gs.extend([('phase_'+s,np.flatnonzero(phase==s)) for s in np.unique(phase)])
    for group,g in gs:
        labels=prog[g]
        valid=np.isfinite(labels)
        tasks={meta[i]['task'] for i in idx[g]}
        match=[p for p in matches if p['task'] in tasks and p['phase'] in set(phase[g])]
        W=weights(idx[g],3000)
        for name,x in matrices.items():
            a=x[g];positive=labels>0
            # Across unrelated starts, only actual single-segment scores are used.
            auc,ap=classify(a,positive,valid,W if group=='all' else W[:1])
            ordered,n=pair(a,labels)
            geo,k=pair(a,quant[g],margin[g,:1])
            known=(labels<=0)
            dc=(np.sign(a[:,:,None]-a[:,None,:])+1)/2
            ab=positive[:,:,None]&known[:,None,:]
            within=div((dc*ab).sum((1,2)),ab.sum((1,2)))
            winc=[]
            for m in match:
                l,r=link[m['advancing']],link[m['other']]
                p=x[l,prog[l]>0];z=x[r,prog[r]<=0]
                winc.append((m['task'],m['phase'],(.5+.5*np.sign(p.mean()-z.mean()))))
            macro=[np.mean([np.mean([v for t,s,v in winc if t==task and s==phase0])
                   for phase0 in set(s for t,s,v in winc if t==task)]) for task in sorted(set(t for t,s,v in winc))]
            stats.append(dict(group=group,model=name,known=int(valid.sum()),pos=int(positive.sum()),
                prevalence=mean(positive[valid]),auroc=auc[0],ap=ap[0],
                matched_scenes_pairs=len(match),matched_macro=mean(np.array(macro)),matched_mic=mean(np.array([t[2] for t in winc])),
                binary_scenes=int(np.isfinite(within).sum()),binary_order=mean(within),
                ordinal_scenes=int((n>0).sum()),ordinal_pairs=int(n.sum()),ordinal_order=mean(ordered),
                quantity_scenes=int((k>0).sum()),quantity_pairs=int(k.sum()),quantity_order=mean(geo)))
            if group=='all':
                rr=dict(auroc=auc,ap=ap,ordinal=avgboot(ordered,W),quantity=avgboot(geo,W))
                direct.append(dict(model=name,**fields(rr,True)))
                for s,u in enumerate(k):
                    if u>0 or n[s]>0:
                        files.append(dict(model=name,index=idx[s],task=meta[idx[s]]['task'],phase=phase[s],
                            pairs_ordinal=n[s],accuracy_ordinal=ordered[s],pairs_quantity=u,accuracy_quantity=geo[s]))
        counts.append(dict(group=group,scenes=len(g),n=labels.size,advance=int((labels==1).sum()),
            stall=int((labels==0).sum()),regress=int((labels==-1).sum()),unknown=int((~valid).sum()),
            known_scenes=int(valid.any(1).sum()),ordinal_scenes=int((n>0).sum()),ordinal_pairs=int(n.sum()),
            quantity_scenes=int((k>0).sum()),quantity_pairs=int(k.sum()),matched=len(match)))
    save(OUT/'coverage.csv',counts);save(OUT/'metrics.csv',stats);save(OUT/'intervals.csv',direct)
    save(OUT/'per_scene.csv',files)
    for x in counts[:4]:print(x)
    print('matched',len(matches))
if __name__=='__main__':main()
