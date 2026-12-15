"""Fixed selection rule without critic score access."""
from base13 import *
def select():
    allinfo=[]
    for t in [0,5,2]:
        ids=set()
        for kind in ['event','ordinary']:
            rows=[]
            for k in range(50):
                d=P/'sets'/str(t)/kind/f'{k:02d}'
                info=json.loads((d/'info.json').read_text())
                assert info['scene'] not in ids
                ids.add(info['scene'])
                q=[json.loads((d/f'r{r:03d}.json').read_text()) for r in range(8)]
                prob=np.mean([u['ok'] for u in q],axis=0)
                mean=np.mean([np.array(u['ok'])*(1-.1*(np.array(u['T'])-1)/519) for u in q],axis=0)
                rows.append(dict(t=t,kind=kind,k=k,spread=float(np.ptp(prob)),utility=float(np.ptp(mean)),uncertainty=float(np.mean(prob*(1-prob)))))
            a=max(rows,key=lambda q:(q['spread'],q['utility'],-q['k']))
            b=max((q for q in rows if q!=a),key=lambda q:(q['uncertainty'],q['utility'],-q['k']))
            allinfo.extend([{**a,'reason':'success_spread'},{**b,'reason':'uncertainty'}])
    p=P/'priority.json'
    if p.exists():assert json.loads(p.read_text())==allinfo
    else:write(p,allinfo)
    return allinfo
if __name__=='__main__':select()
