"""Restore simulator state, observations and policy memory from a saved prefix."""
import json
import random

import mujoco
import numpy as np
import torch
from lerobot.envs.utils import NEW_ROLLOUT_OPTION


def reset_history(c, ep, frame, z):
    """Replay logged commands to reconstruct controller, wrapper and observation caches."""
    seed = ep.metadata["env_seed"]
    random.seed(seed)
    np.random.seed(seed)
    c.base.init_state_id = ep.metadata["init_id"]
    c.policy.reset()
    raw, _ = c.env.reset(seed=[seed], options={NEW_ROLLOUT_OPTION: True})
    for command in ep.action[:frame]:
        raw, _, term, trunc, _ = c.env.step(command[None])
        assert not term[0] and not trunc[0]
    obs, state = c.prepare(raw)
    np.testing.assert_allclose(state, ep.obs[frame], atol=1e-7, rtol=0)
    sim = c.base._env.env.sim
    physics = np.empty_like(z["mujoco_state"])
    mujoco.mj_getState(sim.model._model, sim.data._data, physics, int(z["mj_state_spec"]))
    np.testing.assert_allclose(physics, z["mujoco_state"], atol=1e-8, rtol=0)
    for key, pixels in raw["pixels"].items():
        np.testing.assert_array_equal(pixels[0], z["current_"+key])
    for key, queue in c.policy._queues.items():
        if "queue_"+key in z:
            queue.extend(torch.from_numpy(arr.copy()) for arr in z["queue_"+key])
    for key in ("ensembled_actions", "ensembled_actions_count"):
        if key in z:
            setattr(c.policy._ensembler, key, torch.from_numpy(z[key].copy()))
    rng = json.loads(str(z["python_rng"]))
    random.setstate((rng[0], tuple(rng[1]), rng[2]))
    np_info = json.loads(str(z["np_rng_meta"]))
    np.random.set_state((np_info[0], z["np_rng_keys"], *np_info[1:]))
    torch.set_rng_state(torch.from_numpy(z["torch_rng"].copy()))
    return obs, state
