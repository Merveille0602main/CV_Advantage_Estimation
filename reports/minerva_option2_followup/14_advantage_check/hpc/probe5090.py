"""Isolated GPU preflight with pre-existing diagnostic layouts and no test-label writes."""
import time,os,json,shutil,sys,runpy
from pathlib import Path
import six, torch,numpy as np, learner
from advantage.value import ValuePredictor
root=Path(os.environ['VLA_ROOT'])
where=root/'manifests'/('test5090-'+os.environ['SLURM_JOB_ID'])
where.mkdir(exist_ok=True)
task=int(sys.argv[1])
assert task in (0,5,2)
torch.set_num_threads(1)
v=ValuePredictor(learner.ck(0,'cost90','fusion',5,0))
assert all(p.is_cuda for p in v.model.parameters())
print('VALUE_CUDA',v.device,flush=True)
script=root/'hpc/compare_scores.py'
sys.argv=[str(script),str(script.with_name('wsl_reference.json'))]
# These static inputs are the original WSL comparison fixtures, never EGL outputs.
old_stage=six.P
try:
    six.P=root/'project/reports/minerva_option2_followup/13_credit'
    runpy.run_path(str(script),run_name='__main__')
finally:
    six.P=old_stage
# Check one optimizer step in memory, no checkpoints created or modified.
ep=next(learner.wf.data('screen',0,learner.GROUPS['screen'][0]))['fusion']
trial=learner.fit_value([ep],method='nstep',n=5,gamma=.99,updates=1,batch_size=32,seed=0,hidden=(256,256))
assert np.isfinite(trial['losses']).all()
print('TRAIN_STEP_OK',float(trial['losses'][0]),flush=True)

@torch.inference_mode()
def check(t):
    g='ordinary';k=0
    d=where/str(t)
    d.mkdir()
    original=root/'project/reports/minerva_option2_followup/13_credit/sets'/str(t)/g/f'{k:02d}'/'scene.npz'
    shutil.copyfile(original,d/'scene.npz')
    start=time.monotonic()
    sim=six.setup(t)
    try:
        sim.base._ensure_env()
        h=six.init(sim,t,g,k,d)
        pre=six.point(sim,t,g,k,d,d/'checkpoint.npz',h)
        assert pre is not None
        renderer=six.nat.driver()
        print('RENDERER',renderer,flush=True)
        assert '5090' in renderer and all(p.is_cuda for p in sim.policy.parameters())
        tail=six.choice(sim,t,g,k,d,0,pre,d/'checkpoint.npz')
        assert tail is not None
        print('NATIVE_SETUP',t,round(time.monotonic()-start,3),flush=True)
        q=six.unpack(sim,d/'tail0.npz')
        obs,x=six.restore_at(sim,q)
        np.testing.assert_array_equal(x,q['x'][-1])
        assert sim.policy._ensembler.ensembled_actions.is_cuda
        assert all(x.is_cuda for queue in sim.policy._queues.values() for x in queue)
        first=None
        for i in range(2):
            tick=time.monotonic()
            trace=[]
            original_action=sim.action
            def record(obs):
                u=original_action(obs)
                trace.append(u.copy())
                return u
            sim.action=record
            try:
                result,_=six.follow(sim,0,q,six.key(t,g,k)+100)
            finally:sim.action=original_action
            torch.cuda.synchronize()
            sec=time.monotonic()-tick
            print('GPU_TIMING',t,i,'elapsed',round(sec,3),'steps',len(trace),'T',result['T'],'ok',result['ok'],flush=True)
            if i==0:first=(result,np.stack(trace))
            else:
                assert result==first[0]
                np.testing.assert_array_equal(np.stack(trace),first[1])
        print('NATIVE_MATCH',t,'peak_mib',round(torch.cuda.max_memory_allocated()/2**20),flush=True)
    finally:sim.env.close()
check(task)
print('GPU5090_TASK_PASS',task,flush=True)
