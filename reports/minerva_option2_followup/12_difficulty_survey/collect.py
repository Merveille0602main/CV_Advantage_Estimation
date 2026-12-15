"""Save a complete snapshot for replay of a MINERVA action prefix."""
import json
import os
import random

import mujoco
import numpy as np
import torch


def save_snapshot(path, base, policy, raw, frame, seed):
    """Before selecting action at frame. Episode.action[:frame] is the replay prefix."""
    sim = base._env.env.sim
    model, data = sim.model._model, sim.data._data
    spec = mujoco.mjtState.mjSTATE_INTEGRATION
    physics = np.empty(mujoco.mj_stateSize(model, spec), dtype=np.float64)
    mujoco.mj_getState(model, data, physics, spec)
    snapshot = dict(frame=frame, policy_seed=seed, mujoco_state=physics,
                    mj_state_spec=int(spec), torch_rng=torch.get_rng_state().numpy(),
                    python_rng=json.dumps(random.getstate()), sim_time=data.time)
    rng = np.random.get_state()
    snapshot.update(np_rng_keys=rng[1], np_rng_meta=json.dumps([rng[0], *rng[2:]]))
    for key, image in raw["pixels"].items():
        snapshot["current_" + key] = image[0]
    # A fixed prefix or these queues reconstructs temporal policy context.
    for key, queue in policy._queues.items():
        if queue:
            snapshot["queue_" + key] = torch.stack(list(queue)).cpu().numpy()
    ensembler = policy._ensembler
    for attr in ("ensembled_actions", "ensembled_actions_count"):
        value = getattr(ensembler, attr)
        if value is not None:
            snapshot[attr] = value.cpu().numpy()
    controller = base._env.robots[0].controller
    for attr in ("goal_pos", "goal_ori", "initial_ee_pos", "initial_ee_ori_mat"):
        value = getattr(controller, attr, None)
        if value is not None:
            snapshot["controller_" + attr] = np.asarray(value)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".partial.npz")
    np.savez_compressed(temp, **snapshot)
    os.replace(temp, path)
