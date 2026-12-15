"""Frozen MINERVA controller shared by WSL and EGL collection."""
import random

import numpy as np
import torch
from lerobot.configs.policies import PreTrainedConfig
from lerobot.envs import make_env, make_env_pre_post_processors, preprocess_observation
from lerobot.envs.configs import LiberoEnv
from lerobot.envs.utils import NEW_ROLLOUT_OPTION
from lerobot.policies import make_policy, make_pre_post_processors
from study import TASKS, WEIGHTS


class Simulation:
    def __init__(self, task):
        self.task = task
        suite, index, self.language, self.horizon = TASKS[task]
        cfg = PreTrainedConfig.from_pretrained(WEIGHTS)
        cfg.pretrained_path = WEIGHTS
        cfg.device = "cpu"
        cfg.n_action_steps = 1
        cfg.temporal_ensemble_coeff = 0.01
        cfg.noise_temperature = 0.85
        env_cfg = LiberoEnv(task=suite, task_ids=[index])
        self.env = make_env(env_cfg, n_envs=1, use_async_envs=False)[suite][index]
        self.base = self.env.envs[0].unwrapped
        assert self.base.task_description == self.language and cfg.task_to_index[self.language] == task
        assert len(self.base._init_states) >= 50 and self.base._max_episode_steps == self.horizon
        self.policy = make_policy(cfg=cfg, env_cfg=env_cfg, rename_map={}).eval()
        self.pre, self.post = make_pre_post_processors(policy_cfg=cfg, pretrained_path=WEIGHTS,
            preprocessor_overrides={"device_processor":{"device":"cpu"}, "rename_observations_processor":{"rename_map":{}}})
        self.env_pre, self.env_post = make_env_pre_post_processors(env_cfg=env_cfg, policy_cfg=cfg)
        self.task_id = f"{suite}_{index}"

    def prepare(self, raw):
        obs = preprocess_observation(raw)
        obs["task"] = [self.language]
        obs = self.env_pre(obs)
        state = obs["observation.state"][0].cpu().numpy().copy()
        assert state.shape == (8,)
        return obs, state

    def start(self, init, rep):
        env_seed, policy_seed = 11000+init, 21000+2*init+rep
        self.base.init_state_id = init
        random.seed(env_seed)
        np.random.seed(env_seed)
        self.policy.reset()
        raw, _ = self.env.reset(seed=[env_seed], options={NEW_ROLLOUT_OPTION:True})
        assert self.base.init_state_id == init+1
        torch.manual_seed(policy_seed)
        return raw, self.prepare(raw)

    def action(self, obs):
        normalized = self.policy.select_action(self.pre(obs))
        return self.command(self.post(normalized))

    def command(self, unnormalized):
        command = self.env_post({"action":unnormalized})["action"].cpu().numpy()[0].copy()
        assert command.shape == (7,) and np.isfinite(command).all()
        return command

    def step(self, command):
        raw, reward, term, trunc, info = self.env.step(command[None])
        success = bool(info["is_success"][0])
        assert success == bool(term[0]) and not trunc[0] and float(reward[0]) == float(success)
        return raw, self.prepare(raw), success
