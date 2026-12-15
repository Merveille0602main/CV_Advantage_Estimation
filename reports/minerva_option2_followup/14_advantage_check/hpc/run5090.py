"""Enforce the allocation and install GPU policy and Value adapters before any workload."""
import os, sys, runpy
from pathlib import Path
if not os.environ.get("SLURM_JOB_ID") or not os.environ.get("CUDA_VISIBLE_DEVICES"):
    raise SystemExit("An allocated 5090 is required")
if os.environ.get('MUJOCO_GL')!='egl' or not __debug__:
    raise RuntimeError("EGL and strict replay assertions are required")
import torch, torchvision
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
if not torch.cuda.is_available():
    raise RuntimeError('No CUDA driver or GPU, refusing CPU fallback')
device=torch.device("cuda:0")
torch.cuda.set_device(device)
name=torch.cuda.get_device_name(device)
print('GPU_CHECK',name,torch.__version__,torchvision.__version__,torch.version.cuda,torch.cuda.get_device_capability(device),flush=True)
assert '5090' in name and torch.cuda.get_device_capability(device)==(12,0)
assert 'sm_120' in torch.cuda.get_arch_list()
assert torch.__version__=='2.7.1+cu128' and torchvision.__version__=='0.22.1+cu128'
import policy_cuda, value_cuda
policy_cuda.install()
value_cuda.install()
stage=Path(os.environ['VLA_STAGE'])
import six, learner, score13
assert six.P==stage and learner.P==stage and score13.P==stage
assert learner.fit_value is __import__('advantage.value',fromlist=['fit_value']).fit_value
os.chdir(stage)
sys.argv=sys.argv[1:]
script=Path(sys.argv[0]).resolve()
assert script.is_file() and script.parent in (stage,Path(__file__).resolve().parent)
runpy.run_path(str(script),run_name='__main__')
