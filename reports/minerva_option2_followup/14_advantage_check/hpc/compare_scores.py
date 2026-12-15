"""Compare fixed offline predictions only. Do not start or step a simulator."""
import json
import sys
from pathlib import Path
import numpy as np
import learner, score13
from advantage.value import ValuePredictor
learner.torch.set_num_threads(1)
out = {}
for task in (0,5,2):
    items=score13.new_data(task,'ordinary',0)
    obs, _, _=score13.construct(task,items)
    for n in (5,10):
        model=ValuePredictor(learner.ck(task,'cost90','fusion',n,0))
        v=model.predict(obs['fusion']).reshape(6,5).astype(float)
        assert np.isfinite(v).all()
        out[f'{task}_td{n}']=v.tolist()
if len(sys.argv)==1:
    print(json.dumps(out,allow_nan=False))
else:
    ref=json.loads(Path(sys.argv[1]).read_text())
    assert ref.keys()==out.keys()
    maxerr=0.
    for k,arr in out.items():
        err=np.abs(np.array(arr)-ref[k])
        maxerr=max(maxerr,float(err.max()))
        print(k,'max_abs_error',float(err.max()))
        np.testing.assert_allclose(arr,ref[k],rtol=0,atol=1e-5)
    print('SCORE_CHECK_PASS',sum(np.size(v) for v in out.values()),'max_abs_error',maxerr)
