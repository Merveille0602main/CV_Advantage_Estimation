"""Create a read-only source view. Never splice a WSL label into a native EGL scene."""
import json,os,sys
from pathlib import Path
import numpy as np
import lane
r=lane.root
plan=lane.read(r/'manifests/plan.json')
src_wsl=r/'project/reports/minerva_option2_followup/13_credit'
src_egl=r/plan['stage']
out=r/'analysis13'
out.mkdir(exist_ok=True)
def put(file,data):
    if file.exists():
        assert lane.read(file)==data,file
    else:
        with file.open('x') as f:json.dump(data,f,indent=2)
def view():
    metadata=[]
    seen=set()
    for backend,key,src in [('WSL','frozen_wsl',src_wsl),('EGL5090','base',src_egl)]:
        for t,g,k in plan[key]:
            folder=src/'sets'/str(t)/g/f'{k:02d}'
            if not lane.finished(src,t,g,k,'base'):
                if lane.already_handled(src,t,g,k,'base'):
                    metadata.append(dict(t=t,group=g,k=k,backend=backend,early=True))
                    continue
                raise RuntimeError('Incomplete: '+str(folder))
            meta=lane.read(folder/'info.json')
            assert (t,meta['scene']) not in seen
            seen.add((t,meta['scene']))
            link=out/'sets'/str(t)/g/f'{k:02d}'
            link.parent.mkdir(parents=True,exist_ok=True)
            if not link.is_symlink():link.symlink_to(folder,target_is_directory=True)
            assert link.resolve()==folder.resolve()
            metadata.append(dict(t=t,group=g,k=k,backend=backend,early=False))
    assert len(metadata)==300
    put(out/'sources.json',metadata)
    return metadata
def select(metadata):
    # Marching through only one backend permits an identical policy, renderer and controller.
    groups=[]
    for t in (0,5,2):
        for g in ('event','ordinary'):
            choices=[]
            for e in metadata:
                if e['t']!=t or e['group']!=g or e['backend']!='EGL5090' or e['early']:continue
                k=e['k']
                d=out/'sets'/str(t)/g/f'{k:02d}'
                pilot=[lane.read(d/f'r{i:03d}.json') for i in range(8)]
                p=np.mean([v['ok'] for v in pilot],axis=0)
                u=np.mean([np.array(v['ok'])*(1-.1*(np.array(v['T'])-1)/519) for v in pilot],axis=0)
                choices.append(dict(t=t,kind=g,k=k,spread=float(np.ptp(p)),utility=float(np.ptp(u)),uncertainty=float(np.mean(p*(1-p)))))
            a=max(choices,key=lambda v:(v['spread'],v['utility'],-v['k']))
            b=max((v for v in choices if v!=a),key=lambda v:(v['uncertainty'],v['utility'],-v['k']))
            groups.extend([{**a,'reason':'success_spread'},{**b,'reason':'uncertainty'}])
    put(out/'priority.json',groups)
    # No selected outcomes are printed. Only these frozen identities go to the workers.
    chosen=[[row['t'],row['kind'],row['k']] for row in groups]
    assert len(chosen)==12 and len({tuple(q) for q in chosen})==12 and all(q in plan['base'] for q in chosen)
    if 'confirm' in plan:assert plan['confirm']==chosen
    else:
        plan['confirm']=chosen
        tmp=r/'manifests/plan-confirm.tmp'
        tmp.write_text(json.dumps(plan,indent=1))
        tmp.replace(r/'manifests/plan.json')
    print('FROZEN_CONFIRM',len(chosen),'EGL only; replication r008..015 and r032..063')
if __name__=='__main__':select(view())
