"""Freeze a disjoint manifest. Execute only after the preceding array has drained."""
import os,json,sys,random,hashlib,subprocess
from pathlib import Path
from collections import Counter
import lane

root=lane.root
m=root/'manifests'
plan=lane.read(m/'plan.json')
s=root/plan['stage']
def active():
    return subprocess.check_output(['squeue','-u',os.environ['USER'],'-h','-n','vla5090_collect','-o','%i'],text=True).strip()
def audit(rows,phase):
    counts=Counter()
    scenes=set()
    for t,g,k in rows:
        d=s/'sets'/str(t)/g/f'{k:02d}'
        if not (d/'info.json').exists():continue
        meta=lane.read(d/'info.json')
        assert (meta['task'],meta['group'],meta['number'])==(t,g,k)
        key=100000000+1000000*t+10000*k+(5000 if g=='event' else 0)
        assert meta['seed']==key and (t,meta['scene']) not in scenes
        scenes.add((t,meta['scene']))
        for i in lane.repeats(phase):
            f=d/f'r{i:03d}.json'
            if not f.exists():continue
            v=lane.read(f)
            assert [v['task'],v['kind'],v['index'],v['b'],v['scene'],v['seed']]==[t,g,k,meta['b'],meta['scene'],key+100+i],f
            assert len(v['T'])==len(v['ok'])==6
            for j in range(6):
                u=d/f'seg{i:03d}_{j}.json'
                if u.exists():
                    vj=lane.read(u)
                    assert [vj['T'],vj['ok'],vj['seed']]==[v['T'][j],v['ok'][j],v['seed']],u
                else:
                    assert v['ok'][j] and v['T'][j]<=meta['b']+20
                assert v['ok'][j] or v['T'][j]==520
            counts['groups']+=1
        if lane.finished(s,t,g,k,phase):counts['complete']+=1
    print('AUDIT',phase,dict(counts))
def isolate():
    batch=os.environ['VLA_ISOLATE_BATCH']
    if not batch.isdigit(): raise ValueError('Expected numeric job prefix')
    logs=list(m.glob(f'worker-{batch}[0-9][0-9]-*.log'))
    begins=Counter(v.split()[6] for f in logs for v in f.read_text().splitlines() if v.startswith('BEGIN '))
    duplicates={k:v for k,v in begins.items() if v>1}
    assert duplicates=={'2-event-29':2},duplicates
    q=m/f'isolate-{batch}'
    q.mkdir(exist_ok=True)
    d=s/'sets/2/event/29'
    if not (q/'scene-2-event-29').exists():
        d.rename(q/'scene-2-event-29')
    for name in ['base-2-event-29.json','base.halt']:
        src=m/'lanes'/name
        if src.exists():
            if name=='base.halt': assert src.read_text().startswith('2-event-29: FileNotFoundError')
            assert not (q/name).exists()
            src.rename(q/name)
    assert not d.exists()
    print('ISOLATED',duplicates,q)

def build(phase,filename,cards,nproc):
    assert not active()
    assert plan['validated'] and not (m/'lanes'/(phase+'.halt')).exists()
    rows=lane.queue(plan,phase)
    audit(rows,phase)
    todo=[row for row in rows if not lane.already_handled(s,*row,phase)]
    n=cards*nproc
    assert n>0 and len(todo)>0
    slots=[[] for _ in range(n)]
    rng=random.Random(20261214)
    pos=0
    for t in [0,5,2]:
        group=[row for row in todo if row[0]==t]
        rng.shuffle(group)
        for row in group:
            idx=(pos%cards)*nproc+(pos//cards)%nproc
            slots[idx].append(row)
            pos+=1
    flat=[r for slot in slots for r in slot]
    assert len(flat)==len(set(flat))==len(todo) and set(flat)==set(todo)
    dest=m/filename
    assert dest.parent==m and filename.endswith('.json')
    content=dict(phase=phase,cards=cards,nproc=nproc,slots=slots)
    if dest.exists():assert lane.read(dest)==json.loads(json.dumps(content))
    else:
        with dest.open('x') as f:json.dump(content,f)
    os.environ.update(VLA_SHARDS=filename,SLURM_ARRAY_TASK_COUNT=str(cards),LANES=str(nproc))
    execution=[q for i in range(n) for q in lane.assigned(plan,phase,i)]
    assert Counter(execution)==Counter(todo)
    print('SHARDS_VERIFIED',len(execution),'UNIQUE',len(set(execution)),'LANES',len(slots),[len(q) for q in slots])
if __name__=='__main__':
    if sys.argv[1]=='isolate':
        assert not active()
        isolate()
    elif sys.argv[1]=='audit':audit(lane.queue(plan,sys.argv[2]),sys.argv[2])
    else:build(sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]))
