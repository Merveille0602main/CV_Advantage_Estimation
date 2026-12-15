"""Audit the complete six-candidate experiment and write a short audit log."""
import hashlib,json
from analyze15 import *
from collections import Counter
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def audit():
    ix,ends,data,y,ok=load('full')
    x0,t0,d0,ya,oa=load('one')
    assert len(ix)==240 and np.array_equal(ix,x0) and np.array_equal(y,ya) and np.array_equal(ok,oa)
    diff=max(np.max(abs(a-data[q])) for q,a in d0.items())
    assert diff<1e-5
    log=out=D/'results'
    with np.load(A/'blind_full.npz') as b:ctx=float(b['err'].max())
    cloud={f.split()[1]:f.split()[0] for f in (out/'cloud/egl.sha256').read_text().splitlines()}
    assert len(cloud)==984
    origins=Counter()
    rows=[]
    for i in ix:
        m=meta[i];backend=m['backend']
        for j in range(6):
            path=f'extra/{i:03d}_{j}.npz'
            dg=sha(A/path)
            if backend=='EGL5090':assert cloud[path]==dg
            else:assert path not in cloud
            origins[backend]+=1
            with np.load(A/path) as v:
                assert v['seed']==100000800+1000000*int(m['task'])+10000*int(m['k'])+5000*(m['group']=='event')
                assert int(v['end'])==(0 if ends[np.where(ix==i)[0][0],j]>100 else ends[np.where(ix==i)[0][0],j])
                assert len(v['a'])<=80 and np.isfinite(v['a']).all()
                rows.append(dict(index=i,j=j,task=m['task'],group=m['group'],k=m['k'],backend=backend,
                  frame=m['frame'],suffix_seed=int(v['seed']),success_at_relative_step=int(v['end']) or '',
                  suffix_steps=len(v['a']),max_context_error=float(v['err']),act_sha256=str(v['origin']),suffix_sha256=dg))
    assert origins==Counter(WSL=456,EGL5090=984)
    save(out/'full'/'manifest.csv',rows)
    costs=list(csv.DictReader((out/'cloud/slurm.psv').open(),delimiter='|'))
    assert sum(r['State']=='COMPLETED' for r in costs)==8
    tm=lambda s:sum(int(t)*k for t,k in zip(s.split(':'),(3600,60,1)))
    summary=dict(scenes=len(ix),candidates=len(rows),backend=origins,
        assigned_gpu_seconds=sum(tm(r['Elapsed']) for r in costs),
        seeds=len(set(r['suffix_seed'] for r in rows)),
        prefix_model_max_error=float(diff),restored_context_max_error=ctx,
        seen_success={str(h):int((ends<=h).sum()) for h in (20,40,60,100)},
        seen_scenes={str(h):int((ends<=h).any(1).sum()) for h in (20,40,60,100)},
        model_counts=[len(list((A/q).glob('*.pt'))) for q in ('critics','longcritics')],
        file_sha256={str(p.name):sha(p) for p in [A/'blind_full.npz',A/'blind_one.npz',R/'outcomes.npz',R/'metadata.csv',R/'scores_blind.npz']})
    assert summary['model_counts']==[54,18] and summary['seeds']==240
    (out/'audit.json').write_text(json.dumps(summary,indent=2)+'\n')
    print('AUDIT PASS',str(summary).split('file_sha256')[0])
if __name__=='__main__':audit()
