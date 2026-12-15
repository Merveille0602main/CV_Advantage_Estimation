"""MINERVA/LIBERO catalog and simulator setup. No training or inference parameters are changed."""
from pathlib import Path
import json,hashlib,fcntl
import numpy as np
from sample import Simulation,torch
from study import WEIGHTS,TASKS
from libero.libero.benchmark import task_maps
from robosuite.utils.binding_utils import MjSim
from graphics_cache import enable as keep_gl
import mujoco

P=Path(__file__).resolve().parent
CONFIG=json.loads((Path(WEIGHTS)/'config.json').read_text())
def catalog():
    all_tasks={}
    for suite,cap in [("libero_10",520),("libero_goal",300),("libero_object",280),("libero_spatial",280)]:
        for j,item in enumerate(task_maps[suite].values()):
            t=CONFIG["task_to_index"][item.language]
            assert t not in all_tasks
            all_tasks[t]=(suite,j,item.language,cap)
    assert sorted(all_tasks)==list(range(40))
    for k,v in list(TASKS.items()):assert all_tasks[k]==tuple(v)
    TASKS.update(all_tasks)
    return all_tasks
CAT=catalog()
def cache():
    if getattr(MjSim,'_drawer_mjb',False):return
    folder=P/'compiled'
    folder.mkdir(exist_ok=True)
    def loader(cls,xml):
        key=hashlib.sha256(xml.encode()).hexdigest()
        path=folder/(key+'.mjb')
        if not path.exists():
            with (folder/(key+'.lock')).open('a') as lock:
                fcntl.flock(lock,fcntl.LOCK_EX)
                if not path.exists():
                    m=mujoco.MjModel.from_xml_string(xml)
                    dest=path.with_suffix('.tmp.mjb')
                    mujoco.mj_saveModel(m,str(dest))
                    dest.replace(path)
                    return cls(m)
        return cls(mujoco.MjModel.from_binary_path(str(path)))
    MjSim.from_xml_string=classmethod(loader)
    MjSim._drawer_mjb=True
    keep_gl()
def setup(t):
    torch.set_num_threads(1)
    cache()
    return Simulation(t)
def driver():
    from OpenGL import GL
    return GL.glGetString(GL.GL_RENDERER).decode()
