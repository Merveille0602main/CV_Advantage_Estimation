"""Only inspect receipt and file existence, never query held-out scores."""
import os, json, time, statistics, sys
from pathlib import Path
import lane
r=Path(os.environ['VLA_ROOT'])
p=lane.read(r/'manifests/plan.json')
stage=r/p['stage']
phase=sys.argv[1] if len(sys.argv)>1 else 'base'
jobs=lane.queue(p,phase)
total=segs=made=in_progress=done=early=0
for t in [0,5,2]:
    full=started=parts=0
    for _,group,k in [j for j in jobs if j[0]==t]:
        d=stage/'sets'/str(t)/group/f'{k:02d}'
        if not d.exists():continue
        paths={x.name for x in d.iterdir()}
        if 'early.json' in paths and 'info.json' not in paths:
            early+=1
            continue
        started+=int('info.json' in paths)
        for rep in lane.repeats(phase):
            if f'r{rep:03d}.json' in paths:
                parts+=6
            else:
                parts+=sum(f'seg{rep:03d}_{j}.json' in paths for j in range(6))
        full+=int(all(f'r{rep:03d}.json' in paths for rep in lane.repeats(phase)))
    print('TASK',t,'scenes_started',started,'completed',full,'candidate_returns',parts)
    done+=full; segs+=parts; made+=started
expected=len(jobs)*len(lane.repeats(phase))*6
print('TOTAL',phase,'completed',done,'planned',len(jobs),'early',early,'started',made,'candidate_returns',segs,'expected',expected)
stamp=r/'manifests/lanes'
if (stamp/(phase+'.halt')).exists():print('HALT', (stamp/(phase+'.halt')).read_text())
timings=[lane.read(f)['seconds'] for f in stamp.glob(phase+'-*.json')]
if timings:print('SCENE_SECONDS',min(timings),statistics.median(timings),max(timings))
