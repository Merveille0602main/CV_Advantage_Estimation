"""Render a self-contained offline view of experiments 16.1 to 16.3."""
import csv,json
from pathlib import Path
D=Path(__file__).resolve().parent
def rows(name):
    with (D/'results'/(name+'.csv')).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))
def prepare():
    mats=[r for r in rows('conflicts/metrics') if r['scoring']=='single' and r['reference']!='success' and r['group'] in ['all','task_0','task_5','task_2']]
    models=rows('blend/metrics')
    votes={(r['index'],r['j']):[int(r['vote_'+str(i)]) for i in range(810,814)] for r in rows('repeat/votes')}
    scenes={}
    for r in rows('conflicts/segments'):
        s=scenes.setdefault(r['index'],dict(task=r['task'],frame=r['frame'],phase=r['phase'],clips=[]))
        s['clips'].append(dict(j=r['j'],label=r['path'],cost=round(float(r['cost90']),6),ok=round(8*float(r['success'])),ref=float(r['relative_cost90']),
                 u=[float(r['centered_'+str(h)]) for h in [20,40,60,100]],phy=[r['reason_'+str(h)] for h in [20,40,60,100]],votes=votes.get((r['index'],r['j']))))
    assert len(scenes)==240 and all(len(s['clips'])==6 for s in scenes.values())
    return dict(scenes=scenes,methods=models,mats=mats,stable=rows('repeat/choice_stability'))
def main():
    data=json.dumps(prepare(),ensure_ascii=False,separators=(',',':'))
    (D/'explore.html').write_text((D/'viewer16.html').read_text(encoding='utf8').replace('/*DATA16*/null',data),encoding='utf8')
if __name__=='__main__':main()
