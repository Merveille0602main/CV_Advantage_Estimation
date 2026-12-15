"""Future compute-node compatibility test. Does not submit jobs or add evaluation data."""
import os
if not (os.getenv('SLURM_JOB_ID') and os.getenv('CUDA_VISIBLE_DEVICES') and os.getenv('MUJOCO_GL')=='egl'):
    raise SystemExit("Only run in an authorized Slurm GPU allocation with EGL.")
import json
import time
import numpy as np
import torch
import six

@torch.inference_mode()
def check():
    # These are the six in-progress scenes of the WSL snapshot. Keep the original tolerances.
    for t,cases in ((0,[('event',23),('ordinary',20)]),(5,[('event',25),('ordinary',21)]),(2,[('event',25),('ordinary',22)])):
        sim=six.setup(t)
        try:
            sim.base._ensure_env()
            for kind,k in cases:
                d=six.root(t,kind,k)
                assert (d/'scene.npz').is_file()
                h=six.init(sim,t,kind,k,d)
                assert json.loads((d/'info.json').read_text())['scene']==h
                for name in ('start.npz','tail0.npz'):
                    p=six.unpack(sim,d/name)
                    _,x=six.restore_at(sim,p)
                    np.testing.assert_array_equal(x,p['x'][-1])
                    renderer=six.nat.driver()
                    if 'NVIDIA' not in renderer.upper():
                        raise RuntimeError(f'Check GPU binding: {renderer}')
                    print('MATCH',t,kind,k,name,renderer,flush=True)
            # Repeat one completed, pre-existing rollout per task in memory.
            d=six.root(t,'ordinary',0)
            assert (d/'scene.npz').is_file()
            hist=json.loads((d/'r000.json').read_text())
            assert six.init(sim,t,'ordinary',0,d)==hist['scene']
            fragment=six.unpack(sim,d/'tail0.npz')
            tic=time.monotonic()
            out,_=six.follow(sim,0,fragment,hist['seed'])
            sec=time.monotonic()-tic
            ref=(hist['T'][0],hist['ok'][0])
            print('TIMING',t,'elapsed',round(sec,3),'steps',out['T']-len(fragment['a']),'got',out['T'],out['ok'],'expected',*ref,flush=True)
            assert (out['T'],out['ok'])==ref, 'cross-backend discrepancy; do not pool labels'
        finally:
            sim.env.close()
    print('RESTORE_CHECK_PASS')
if __name__=='__main__':
    check()
