"""Capture the original LIBERO placement before the environment settles."""
import random

import numpy as np
import torch
from lerobot.envs.utils import NEW_ROLLOUT_OPTION

from collect import save_snapshot
from simulator import Simulation


def set_torch_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def init_capture(sim, seed):
    """Capture the native random placement before LeRobot applies settling actions."""
    sim.base._ensure_env()
    inner = sim.base._env
    native_reset = inner.reset
    captured = {}

    def reset():
        raw = native_reset()
        captured["state"] = np.asarray(inner.get_sim_state(), dtype=np.float64).copy()
        m = inner.env.sim.model
        captured["body_pos"] = np.asarray(m.body_pos, dtype=np.float64).copy()
        captured["body_quat"] = np.asarray(m.body_quat, dtype=np.float64).copy()
        return raw

    inner.reset = reset
    sim.base.init_states = False
    try:
        set_torch_seed(seed)
        sim.policy.reset()
        raw, _ = sim.env.reset(seed=[seed], options={NEW_ROLLOUT_OPTION: True})
    finally:
        inner.reset = native_reset
    return raw, captured
