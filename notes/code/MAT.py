#!/usr/bin/env python
"""
把 `mat/scripts/train/train_smac.py` 作为入口的 SMAC(Multi-Agent) 训练链路尽量“收拢到一个文件”。

目标：
- 训练参数/默认值/行为尽量忠于原始实现（尤其是 Runner/Policy/Trainer/Buffer 的细节）
- 不使用 wandb；统一使用 TensorBoard（仅使用 `torch.utils.tensorboard`）

说明：
- 环境部分仍复用原项目 SMAC 环境实现（`StarCraft2Env` / `RandomStarCraft2Env`），避免把 StarCraft2 环境本身塞进这个文件导致信息噪音过大。
"""

from __future__ import annotations

import argparse
import math
import os
import socket
import sys
import time
from abc import ABC, abstractmethod
from functools import reduce
from multiprocessing import Pipe, Process
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F
from torch.distributions import Categorical, Normal

# 让 `python mat/one_file_done/train_smac.py` 也能正常 `import mat.*`
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# ---------------------------
# Optional dependencies
# ---------------------------

try:
    import setproctitle  # type: ignore
except Exception:  # pragma: no cover
    setproctitle = None

try:
    from torch.utils.tensorboard import SummaryWriter  # type: ignore
except Exception as e:  # pragma: no cover
    raise RuntimeError(
        "未找到 `torch.utils.tensorboard.SummaryWriter`，请安装 TensorBoard（通常是 `pip install tensorboard`）"
    ) from e


# ---------------------------
# SMAC map params（只需要 n_agents）
# ---------------------------

map_param_registry: Dict[str, Dict[str, Any]] = {
    # 为忠于原实现，这里保留完整 registry（来自 mat/envs/starcraft2/smac_maps.py）
    # 训练脚本仅用到 n_agents，但保留其余字段更利于对照原仓库。
    "3m": {"n_agents": 3, "n_enemies": 3, "limit": 60, "a_race": "T", "b_race": "T", "unit_type_bits": 0, "map_type": "marines", "agent_unified_type": [0], "enemy_unified_type": [0]},
    "8m": {"n_agents": 8, "n_enemies": 8, "limit": 120, "a_race": "T", "b_race": "T", "unit_type_bits": 0, "map_type": "marines", "agent_unified_type": [0], "enemy_unified_type": [0]},
    "25m": {"n_agents": 25, "n_enemies": 25, "limit": 150, "a_race": "T", "b_race": "T", "unit_type_bits": 0, "map_type": "marines", "agent_unified_type": [0], "enemy_unified_type": [0]},
    "5m_vs_6m": {"n_agents": 5, "n_enemies": 6, "limit": 70, "a_race": "T", "b_race": "T", "unit_type_bits": 0, "map_type": "marines", "agent_unified_type": [0], "enemy_unified_type": [0]},
    "8m_vs_9m": {"n_agents": 8, "n_enemies": 9, "limit": 120, "a_race": "T", "b_race": "T", "unit_type_bits": 0, "map_type": "marines", "agent_unified_type": [0], "enemy_unified_type": [0]},
    "10m_vs_11m": {"n_agents": 10, "n_enemies": 11, "limit": 150, "a_race": "T", "b_race": "T", "unit_type_bits": 0, "map_type": "marines", "agent_unified_type": [0], "enemy_unified_type": [0]},
    "27m_vs_30m": {"n_agents": 27, "n_enemies": 30, "limit": 180, "a_race": "T", "b_race": "T", "unit_type_bits": 0, "map_type": "marines", "agent_unified_type": [0], "enemy_unified_type": [0]},
    "MMM": {"n_agents": 10, "n_enemies": 10, "limit": 150, "a_race": "T", "b_race": "T", "unit_type_bits": 3, "map_type": "MMM", "agent_unified_type": [2, 0, 1], "enemy_unified_type": [2, 0, 1]},
    "MMM2": {"n_agents": 10, "n_enemies": 12, "limit": 180, "a_race": "T", "b_race": "T", "unit_type_bits": 3, "map_type": "MMM", "agent_unified_type": [2, 0, 1], "enemy_unified_type": [2, 0, 1]},
    "2s3z": {"n_agents": 5, "n_enemies": 5, "limit": 120, "a_race": "P", "b_race": "P", "unit_type_bits": 2, "map_type": "stalkers_and_zealots", "agent_unified_type": [3, 4], "enemy_unified_type": [3, 4]},
    "3s5z": {"n_agents": 8, "n_enemies": 8, "limit": 150, "a_race": "P", "b_race": "P", "unit_type_bits": 2, "map_type": "stalkers_and_zealots", "agent_unified_type": [3, 4], "enemy_unified_type": [3, 4]},
    "3s5z_vs_3s6z": {"n_agents": 8, "n_enemies": 9, "limit": 170, "a_race": "P", "b_race": "P", "unit_type_bits": 2, "map_type": "stalkers_and_zealots", "agent_unified_type": [3, 4], "enemy_unified_type": [3, 4]},
    "3s_vs_3z": {"n_agents": 3, "n_enemies": 3, "limit": 150, "a_race": "P", "b_race": "P", "unit_type_bits": 0, "map_type": "stalkers", "agent_unified_type": [3], "enemy_unified_type": [4]},
    "3s_vs_4z": {"n_agents": 3, "n_enemies": 4, "limit": 200, "a_race": "P", "b_race": "P", "unit_type_bits": 0, "map_type": "stalkers", "agent_unified_type": [3], "enemy_unified_type": [4]},
    "3s_vs_5z": {"n_agents": 3, "n_enemies": 5, "limit": 250, "a_race": "P", "b_race": "P", "unit_type_bits": 0, "map_type": "stalkers", "agent_unified_type": [3], "enemy_unified_type": [4]},
    "1c3s5z": {"n_agents": 9, "n_enemies": 9, "limit": 180, "a_race": "P", "b_race": "P", "unit_type_bits": 3, "map_type": "colossi_stalkers_zealots", "agent_unified_type": [5, 3, 4], "enemy_unified_type": [5, 3, 4]},
    "2m_vs_1z": {"n_agents": 2, "n_enemies": 1, "limit": 150, "a_race": "T", "b_race": "P", "unit_type_bits": 0, "map_type": "marines", "agent_unified_type": [0], "enemy_unified_type": [4]},
    "corridor": {"n_agents": 6, "n_enemies": 24, "limit": 400, "a_race": "P", "b_race": "Z", "unit_type_bits": 0, "map_type": "zealots", "agent_unified_type": [4], "enemy_unified_type": [6]},
    "6h_vs_8z": {"n_agents": 6, "n_enemies": 8, "limit": 150, "a_race": "Z", "b_race": "P", "unit_type_bits": 0, "map_type": "hydralisks", "agent_unified_type": [8], "enemy_unified_type": [4]},
    "2s_vs_1sc": {"n_agents": 2, "n_enemies": 1, "limit": 300, "a_race": "P", "b_race": "Z", "unit_type_bits": 0, "map_type": "stalkers", "agent_unified_type": [3], "enemy_unified_type": [9]},
    "so_many_baneling": {"n_agents": 7, "n_enemies": 32, "limit": 100, "a_race": "P", "b_race": "Z", "unit_type_bits": 0, "map_type": "zealots", "agent_unified_type": [4], "enemy_unified_type": [7]},
    "bane_vs_bane": {"n_agents": 24, "n_enemies": 24, "limit": 200, "a_race": "Z", "b_race": "Z", "unit_type_bits": 2, "map_type": "bane", "agent_unified_type": [7, 6], "enemy_unified_type": [7, 6]},
    "2c_vs_64zg": {"n_agents": 2, "n_enemies": 64, "limit": 400, "a_race": "P", "b_race": "Z", "unit_type_bits": 0, "map_type": "colossus"},
    "1c2z_vs_1c1s1z": {"n_agents": 3, "n_enemies": 3, "limit": 180, "a_race": "P", "b_race": "P", "unit_type_bits": 3, "map_type": "colossi_stalkers_zealots"},
    "1c2s_vs_1c1s1z": {"n_agents": 3, "n_enemies": 3, "limit": 180, "a_race": "P", "b_race": "P", "unit_type_bits": 3, "map_type": "colossi_stalkers_zealots"},
    "2c1z_vs_1c1s1z": {"n_agents": 3, "n_enemies": 3, "limit": 180, "a_race": "P", "b_race": "P", "unit_type_bits": 3, "map_type": "colossi_stalkers_zealots"},
    "2c1s_vs_1c1s1z": {"n_agents": 3, "n_enemies": 3, "limit": 180, "a_race": "P", "b_race": "P", "unit_type_bits": 3, "map_type": "colossi_stalkers_zealots"},
    "1c1s1z_vs_1c1s1z": {"n_agents": 3, "n_enemies": 3, "limit": 180, "a_race": "P", "b_race": "P", "unit_type_bits": 3, "map_type": "colossi_stalkers_zealots"},
    "3s5z_vs_4s4z": {"n_agents": 8, "n_enemies": 8, "limit": 150, "a_race": "P", "b_race": "P", "unit_type_bits": 2, "map_type": "stalkers_and_zealots"},
    "4s4z_vs_4s4z": {"n_agents": 8, "n_enemies": 8, "limit": 150, "a_race": "P", "b_race": "P", "unit_type_bits": 2, "map_type": "stalkers_and_zealots"},
    "5s3z_vs_4s4z": {"n_agents": 8, "n_enemies": 8, "limit": 150, "a_race": "P", "b_race": "P", "unit_type_bits": 2, "map_type": "stalkers_and_zealots"},
    "6s2z_vs_4s4z": {"n_agents": 8, "n_enemies": 8, "limit": 150, "a_race": "P", "b_race": "P", "unit_type_bits": 2, "map_type": "stalkers_and_zealots"},
    "2s6z_vs_4s4z": {"n_agents": 8, "n_enemies": 8, "limit": 150, "a_race": "P", "b_race": "P", "unit_type_bits": 2, "map_type": "stalkers_and_zealots"},
    "6m_vs_6m_tz": {"n_agents": 6, "n_enemies": 6, "limit": 70, "a_race": "T", "b_race": "T", "unit_type_bits": 0, "map_type": "marines"},
    "5m_vs_6m_tz": {"n_agents": 5, "n_enemies": 6, "limit": 70, "a_race": "T", "b_race": "T", "unit_type_bits": 0, "map_type": "marines"},
    "3s6z_vs_3s6z": {"n_agents": 9, "n_enemies": 9, "limit": 170, "a_race": "P", "b_race": "P", "unit_type_bits": 2, "map_type": "stalkers_and_zealots"},
    "7h_vs_8z": {"n_agents": 7, "n_enemies": 8, "limit": 150, "a_race": "Z", "b_race": "P", "unit_type_bits": 0, "map_type": "hydralisks"},
    "2s2z_vs_zg": {"n_agents": 4, "n_enemies": 20, "limit": 200, "a_race": "P", "b_race": "Z", "unit_type_bits": 2, "map_type": "stalkers_and_zealots_vs_zergling"},
    "1s3z_vs_zg": {"n_agents": 4, "n_enemies": 20, "limit": 200, "a_race": "P", "b_race": "Z", "unit_type_bits": 2, "map_type": "stalkers_and_zealots_vs_zergling"},
    "3s1z_vs_zg": {"n_agents": 4, "n_enemies": 20, "limit": 200, "a_race": "P", "b_race": "Z", "unit_type_bits": 2, "map_type": "stalkers_and_zealots_vs_zergling"},
    "2s2z_vs_zg_easy": {"n_agents": 4, "n_enemies": 18, "limit": 200, "a_race": "P", "b_race": "Z", "unit_type_bits": 2, "map_type": "stalkers_and_zealots_vs_zergling"},
    "1s3z_vs_zg_easy": {"n_agents": 4, "n_enemies": 18, "limit": 200, "a_race": "P", "b_race": "Z", "unit_type_bits": 2, "map_type": "stalkers_and_zealots_vs_zergling"},
    "3s1z_vs_zg_easy": {"n_agents": 4, "n_enemies": 18, "limit": 200, "a_race": "P", "b_race": "Z", "unit_type_bits": 2, "map_type": "stalkers_and_zealots_vs_zergling"},
    "28m_vs_30m": {"n_agents": 28, "n_enemies": 30, "limit": 180, "a_race": "T", "b_race": "T", "unit_type_bits": 0, "map_type": "marines"},
    "29m_vs_30m": {"n_agents": 29, "n_enemies": 30, "limit": 180, "a_race": "T", "b_race": "T", "unit_type_bits": 0, "map_type": "marines"},
    "30m_vs_30m": {"n_agents": 30, "n_enemies": 30, "limit": 180, "a_race": "T", "b_race": "T", "unit_type_bits": 0, "map_type": "marines"},
    "MMM2_test": {"n_agents": 10, "n_enemies": 12, "limit": 180, "a_race": "T", "b_race": "T", "unit_type_bits": 3, "map_type": "MMM"},
}


def get_map_params(map_name: str) -> Dict[str, Any]:
    return map_param_registry[map_name]


# ---------------------------
# VecEnv wrappers（裁剪版，仅保留 ShareSubprocVecEnv / ShareDummyVecEnv）
# ---------------------------


class CloudpickleWrapper(object):
    def __init__(self, x):
        self.x = x

    def __getstate__(self):
        import cloudpickle  # type: ignore

        return cloudpickle.dumps(self.x)

    def __setstate__(self, ob):
        import pickle

        self.x = pickle.loads(ob)


class ShareVecEnv(ABC):
    closed = False

    def __init__(self, num_envs, observation_space, share_observation_space, action_space):
        self.num_envs = num_envs
        self.observation_space = observation_space
        self.share_observation_space = share_observation_space
        self.action_space = action_space

    @abstractmethod
    def reset(self):
        raise NotImplementedError

    @abstractmethod
    def step_async(self, actions):
        raise NotImplementedError

    @abstractmethod
    def step_wait(self):
        raise NotImplementedError

    def close_extras(self):
        pass

    def close(self):
        if self.closed:
            return
        self.close_extras()
        self.closed = True

    def step(self, actions):
        self.step_async(actions)
        return self.step_wait()


def shareworker(remote, parent_remote, env_fn_wrapper: CloudpickleWrapper):
    parent_remote.close()
    env = env_fn_wrapper.x()
    while True:
        cmd, data = remote.recv()
        if cmd == "step":
            ob, s_ob, reward, done, info, available_actions = env.step(data)
            if "bool" in done.__class__.__name__:
                if done:
                    ob, s_ob, available_actions = env.reset()
            else:
                if np.all(done):
                    ob, s_ob, available_actions = env.reset()
            remote.send((ob, s_ob, reward, done, info, available_actions))
        elif cmd == "reset":
            ob, s_ob, available_actions = env.reset()
            remote.send((ob, s_ob, available_actions))
        elif cmd == "reset_task":
            ob = env.reset_task()
            remote.send(ob)
        elif cmd == "close":
            env.close()
            remote.close()
            break
        elif cmd == "get_num_agents":
            remote.send((env.n_agents))
        elif cmd == "get_spaces":
            remote.send((env.observation_space, env.share_observation_space, env.action_space))
        else:
            raise NotImplementedError


class ShareSubprocVecEnv(ShareVecEnv):
    def __init__(self, env_fns, spaces=None):
        self.waiting = False
        self.closed = False
        nenvs = len(env_fns)
        self.remotes, self.work_remotes = zip(*[Pipe() for _ in range(nenvs)])
        self.ps = [
            Process(target=shareworker, args=(work_remote, remote, CloudpickleWrapper(env_fn)))
            for (work_remote, remote, env_fn) in zip(self.work_remotes, self.remotes, env_fns)
        ]
        for p in self.ps:
            p.daemon = True
            p.start()
        for remote in self.work_remotes:
            remote.close()
        self.remotes[0].send(("get_num_agents", None))
        self.n_agents = self.remotes[0].recv()
        self.remotes[0].send(("get_spaces", None))
        observation_space, share_observation_space, action_space = self.remotes[0].recv()
        super().__init__(len(env_fns), observation_space, share_observation_space, action_space)

    def step_async(self, actions):
        for remote, action in zip(self.remotes, actions):
            remote.send(("step", action))
        self.waiting = True

    def step_wait(self):
        results = [remote.recv() for remote in self.remotes]
        self.waiting = False
        obs, share_obs, rews, dones, infos, available_actions = zip(*results)
        return np.stack(obs), np.stack(share_obs), np.stack(rews), np.stack(dones), infos, np.stack(available_actions)

    def reset(self):
        for remote in self.remotes:
            remote.send(("reset", None))
        results = [remote.recv() for remote in self.remotes]
        obs, share_obs, available_actions = zip(*results)
        return np.stack(obs), np.stack(share_obs), np.stack(available_actions)

    def reset_task(self):
        for remote in self.remotes:
            remote.send(("reset_task", None))
        return np.stack([remote.recv() for remote in self.remotes])

    def close(self):
        if self.closed:
            return
        if self.waiting:
            for remote in self.remotes:
                remote.recv()
        for remote in self.remotes:
            remote.send(("close", None))
        for p in self.ps:
            p.join()
        self.closed = True


class ShareDummyVecEnv(ShareVecEnv):
    def __init__(self, env_fns):
        self.envs = [fn() for fn in env_fns]
        env = self.envs[0]
        self.n_agents = env.n_agents
        super().__init__(len(env_fns), env.observation_space, env.share_observation_space, env.action_space)
        self.actions = None

    def step_async(self, actions):
        self.actions = actions

    def step_wait(self):
        results = [env.step(a) for (a, env) in zip(self.actions, self.envs)]
        obs, share_obs, rews, dones, infos, available_actions = map(np.array, zip(*results))
        for (i, done) in enumerate(dones):
            if "bool" in done.__class__.__name__:
                if done:
                    obs[i], share_obs[i], available_actions[i] = self.envs[i].reset()
            else:
                if np.all(done):
                    obs[i], share_obs[i], available_actions[i] = self.envs[i].reset()
        self.actions = None
        return obs, share_obs, rews, dones, infos, available_actions

    def reset(self):
        results = [env.reset() for env in self.envs]
        obs, share_obs, available_actions = map(np.array, zip(*results))
        return obs, share_obs, available_actions

    def close(self):
        for env in self.envs:
            env.close()


# ---------------------------
# Common utils (from mat/utils/util.py and mat/algorithms/utils/util.py)
# ---------------------------


def check(x):
    return torch.from_numpy(x) if type(x) == np.ndarray else x


def init(module, weight_init, bias_init, gain=1):
    weight_init(module.weight.data, gain=gain)
    if module.bias is not None:
        bias_init(module.bias.data)
    return module


def get_gard_norm(it):
    sum_grad = 0
    for x in it:
        if x.grad is None:
            continue
        sum_grad += x.grad.norm() ** 2
    return math.sqrt(sum_grad)


def update_linear_schedule(optimizer, epoch, total_num_epochs, initial_lr):
    lr = initial_lr - (initial_lr * (epoch / float(total_num_epochs)))
    for param_group in optimizer.param_groups:
        param_group["lr"] = lr


def huber_loss(e, d):
    a = (abs(e) <= d).float()
    b = (e > d).float()
    return a * e**2 / 2 + b * d * (abs(e) - d / 2)


def mse_loss(e):
    return e**2 / 2


def get_shape_from_obs_space(obs_space):
    if obs_space.__class__.__name__ == "Box":
        obs_shape = obs_space.shape
    elif obs_space.__class__.__name__ == "list":
        obs_shape = obs_space
    else:
        raise NotImplementedError
    return obs_shape


def get_shape_from_act_space(act_space):
    if act_space.__class__.__name__ == "Discrete":
        act_shape = 1
    elif act_space.__class__.__name__ == "MultiDiscrete":
        act_shape = act_space.shape
    elif act_space.__class__.__name__ == "Box":
        act_shape = act_space.shape[0]
    elif act_space.__class__.__name__ == "MultiBinary":
        act_shape = act_space.shape[0]
    else:  # agar
        act_shape = act_space[0].shape[0] + 1
    return act_shape


# ---------------------------
# ValueNorm (from mat/utils/valuenorm.py)
# ---------------------------


class ValueNorm(nn.Module):
    def __init__(
        self,
        input_shape,
        norm_axes=1,
        beta=0.99999,
        per_element_update=False,
        epsilon=1e-5,
        device=torch.device("cpu"),
    ):
        super().__init__()
        self.input_shape = input_shape
        self.norm_axes = norm_axes
        self.epsilon = epsilon
        self.beta = beta
        self.per_element_update = per_element_update
        self.tpdv = dict(dtype=torch.float32, device=device)

        self.running_mean = nn.Parameter(torch.zeros(input_shape), requires_grad=False).to(**self.tpdv)
        self.running_mean_sq = nn.Parameter(torch.zeros(input_shape), requires_grad=False).to(**self.tpdv)
        self.debiasing_term = nn.Parameter(torch.tensor(0.0), requires_grad=False).to(**self.tpdv)

        self.reset_parameters()

    def reset_parameters(self):
        self.running_mean.zero_()
        self.running_mean_sq.zero_()
        self.debiasing_term.zero_()

    def running_mean_var(self):
        debiased_mean = self.running_mean / self.debiasing_term.clamp(min=self.epsilon)
        debiased_mean_sq = self.running_mean_sq / self.debiasing_term.clamp(min=self.epsilon)
        debiased_var = (debiased_mean_sq - debiased_mean**2).clamp(min=1e-2)
        return debiased_mean, debiased_var

    @torch.no_grad()
    def update(self, input_vector):
        if type(input_vector) == np.ndarray:
            input_vector = torch.from_numpy(input_vector)
        input_vector = input_vector.to(**self.tpdv)

        batch_mean = input_vector.mean(dim=tuple(range(self.norm_axes)))
        batch_sq_mean = (input_vector**2).mean(dim=tuple(range(self.norm_axes)))

        if self.per_element_update:
            batch_size = np.prod(input_vector.size()[: self.norm_axes])
            weight = self.beta**batch_size
        else:
            weight = self.beta

        self.running_mean.mul_(weight).add_(batch_mean * (1.0 - weight))
        self.running_mean_sq.mul_(weight).add_(batch_sq_mean * (1.0 - weight))
        self.debiasing_term.mul_(weight).add_(1.0 * (1.0 - weight))

    def normalize(self, input_vector):
        if type(input_vector) == np.ndarray:
            input_vector = torch.from_numpy(input_vector)
        input_vector = input_vector.to(**self.tpdv)

        mean, var = self.running_mean_var()
        out = (input_vector - mean[(None,) * self.norm_axes]) / torch.sqrt(var)[(None,) * self.norm_axes]
        return out

    def denormalize(self, input_vector):
        if type(input_vector) == np.ndarray:
            input_vector = torch.from_numpy(input_vector)
        input_vector = input_vector.to(**self.tpdv)

        mean, var = self.running_mean_var()
        out = input_vector * torch.sqrt(var)[(None,) * self.norm_axes] + mean[(None,) * self.norm_axes]
        return out.cpu().numpy()


# ---------------------------
# Transformer action helpers (from mat/algorithms/utils/transformer_act.py)
# ---------------------------


def discrete_autoregreesive_act(
    decoder, obs_rep, obs, batch_size, n_agent, action_dim, tpdv, available_actions=None, deterministic=False
):
    shifted_action = torch.zeros((batch_size, n_agent, action_dim + 1)).to(**tpdv)
    shifted_action[:, 0, 0] = 1
    output_action = torch.zeros((batch_size, n_agent, 1), dtype=torch.long)
    output_action_log = torch.zeros_like(output_action, dtype=torch.float32)

    for i in range(n_agent):
        logit = decoder(shifted_action, obs_rep, obs)[:, i, :]
        if available_actions is not None:
            logit[available_actions[:, i, :] == 0] = -1e10

        distri = Categorical(logits=logit)
        action = distri.probs.argmax(dim=-1) if deterministic else distri.sample()
        action_log = distri.log_prob(action)

        output_action[:, i, :] = action.unsqueeze(-1)
        output_action_log[:, i, :] = action_log.unsqueeze(-1)
        if i + 1 < n_agent:
            shifted_action[:, i + 1, 1:] = F.one_hot(action, num_classes=action_dim)
    return output_action, output_action_log


def discrete_parallel_act(decoder, obs_rep, obs, action, batch_size, n_agent, action_dim, tpdv, available_actions=None):
    one_hot_action = F.one_hot(action.squeeze(-1), num_classes=action_dim)
    shifted_action = torch.zeros((batch_size, n_agent, action_dim + 1)).to(**tpdv)
    shifted_action[:, 0, 0] = 1
    shifted_action[:, 1:, 1:] = one_hot_action[:, :-1, :]
    logit = decoder(shifted_action, obs_rep, obs)
    if available_actions is not None:
        logit[available_actions == 0] = -1e10

    distri = Categorical(logits=logit)
    action_log = distri.log_prob(action.squeeze(-1)).unsqueeze(-1)
    entropy = distri.entropy().unsqueeze(-1)
    return action_log, entropy


def continuous_autoregreesive_act(decoder, obs_rep, obs, batch_size, n_agent, action_dim, tpdv, deterministic=False):
    shifted_action = torch.zeros((batch_size, n_agent, action_dim)).to(**tpdv)
    output_action = torch.zeros((batch_size, n_agent, action_dim), dtype=torch.float32)
    output_action_log = torch.zeros_like(output_action, dtype=torch.float32)

    for i in range(n_agent):
        act_mean = decoder(shifted_action, obs_rep, obs)[:, i, :]
        action_std = torch.sigmoid(decoder.log_std) * 0.5
        distri = Normal(act_mean, action_std)
        action = act_mean if deterministic else distri.sample()
        action_log = distri.log_prob(action)

        output_action[:, i, :] = action
        output_action_log[:, i, :] = action_log
        if i + 1 < n_agent:
            shifted_action[:, i + 1, :] = action

    return output_action, output_action_log


def continuous_parallel_act(decoder, obs_rep, obs, action, batch_size, n_agent, action_dim, tpdv):
    shifted_action = torch.zeros((batch_size, n_agent, action_dim)).to(**tpdv)
    shifted_action[:, 1:, :] = action[:, :-1, :]

    act_mean = decoder(shifted_action, obs_rep, obs)
    action_std = torch.sigmoid(decoder.log_std) * 0.5
    distri = Normal(act_mean, action_std)
    action_log = distri.log_prob(action)
    entropy = distri.entropy()
    return action_log, entropy


# ---------------------------
# MultiAgentTransformer (from mat/algorithms/mat/algorithm/ma_transformer.py)
# ---------------------------


def init_(m, gain=0.01, activate=False):
    if activate:
        gain = nn.init.calculate_gain("relu")
    return init(m, nn.init.orthogonal_, lambda x: nn.init.constant_(x, 0), gain=gain)


class SelfAttention(nn.Module):
    def __init__(self, n_embd, n_head, n_agent, masked=False):
        super().__init__()
        assert n_embd % n_head == 0
        self.masked = masked
        self.n_head = n_head
        self.key = init_(nn.Linear(n_embd, n_embd))
        self.query = init_(nn.Linear(n_embd, n_embd))
        self.value = init_(nn.Linear(n_embd, n_embd))
        self.proj = init_(nn.Linear(n_embd, n_embd))
        self.register_buffer(
            "mask",
            torch.tril(torch.ones(n_agent + 1, n_agent + 1)).view(1, 1, n_agent + 1, n_agent + 1),
        )

    def forward(self, key, value, query):
        B, L, D = query.size()
        k = self.key(key).view(B, L, self.n_head, D // self.n_head).transpose(1, 2)
        q = self.query(query).view(B, L, self.n_head, D // self.n_head).transpose(1, 2)
        v = self.value(value).view(B, L, self.n_head, D // self.n_head).transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
        if self.masked:
            att = att.masked_fill(self.mask[:, :, :L, :L] == 0, float("-inf"))
        att = F.softmax(att, dim=-1)
        y = att @ v
        y = y.transpose(1, 2).contiguous().view(B, L, D)
        return self.proj(y)


class EncodeBlock(nn.Module):
    def __init__(self, n_embd, n_head, n_agent):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)
        self.attn = SelfAttention(n_embd, n_head, n_agent, masked=False)
        self.mlp = nn.Sequential(
            init_(nn.Linear(n_embd, 1 * n_embd), activate=True),
            nn.GELU(),
            init_(nn.Linear(1 * n_embd, n_embd)),
        )

    def forward(self, x):
        x = self.ln1(x + self.attn(x, x, x))
        x = self.ln2(x + self.mlp(x))
        return x


class DecodeBlock(nn.Module):
    def __init__(self, n_embd, n_head, n_agent):
        super().__init__()
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)
        self.ln3 = nn.LayerNorm(n_embd)
        self.attn1 = SelfAttention(n_embd, n_head, n_agent, masked=True)
        self.attn2 = SelfAttention(n_embd, n_head, n_agent, masked=True)
        self.mlp = nn.Sequential(
            init_(nn.Linear(n_embd, 1 * n_embd), activate=True),
            nn.GELU(),
            init_(nn.Linear(1 * n_embd, n_embd)),
        )

    def forward(self, x, rep_enc):
        x = self.ln1(x + self.attn1(x, x, x))
        x = self.ln2(rep_enc + self.attn2(key=x, value=x, query=rep_enc))
        x = self.ln3(x + self.mlp(x))
        return x


class Encoder(nn.Module):
    def __init__(self, state_dim, obs_dim, n_block, n_embd, n_head, n_agent, encode_state):
        super().__init__()
        self.state_dim = state_dim
        self.obs_dim = obs_dim
        self.n_embd = n_embd
        self.n_agent = n_agent
        self.encode_state = encode_state

        self.state_encoder = nn.Sequential(
            nn.LayerNorm(state_dim), init_(nn.Linear(state_dim, n_embd), activate=True), nn.GELU()
        )
        self.obs_encoder = nn.Sequential(
            nn.LayerNorm(obs_dim), init_(nn.Linear(obs_dim, n_embd), activate=True), nn.GELU()
        )

        self.ln = nn.LayerNorm(n_embd)
        self.blocks = nn.Sequential(*[EncodeBlock(n_embd, n_head, n_agent) for _ in range(n_block)])
        self.head = nn.Sequential(
            init_(nn.Linear(n_embd, n_embd), activate=True),
            nn.GELU(),
            nn.LayerNorm(n_embd),
            init_(nn.Linear(n_embd, 1)),
        )

    def forward(self, state, obs):
        if self.encode_state:
            x = self.state_encoder(state)
        else:
            x = self.obs_encoder(obs)
        rep = self.blocks(self.ln(x))
        v_loc = self.head(rep)
        return v_loc, rep


class Decoder(nn.Module):
    def __init__(self, obs_dim, action_dim, n_block, n_embd, n_head, n_agent, action_type="Discrete", dec_actor=False, share_actor=False):
        super().__init__()
        self.action_dim = action_dim
        self.n_embd = n_embd
        self.dec_actor = dec_actor
        self.share_actor = share_actor
        self.action_type = action_type

        if action_type != "Discrete":
            log_std = torch.ones(action_dim)
            self.log_std = torch.nn.Parameter(log_std)

        if self.dec_actor:
            if self.share_actor:
                self.mlp = nn.Sequential(
                    nn.LayerNorm(obs_dim),
                    init_(nn.Linear(obs_dim, n_embd), activate=True),
                    nn.GELU(),
                    nn.LayerNorm(n_embd),
                    init_(nn.Linear(n_embd, n_embd), activate=True),
                    nn.GELU(),
                    nn.LayerNorm(n_embd),
                    init_(nn.Linear(n_embd, action_dim)),
                )
            else:
                self.mlp = nn.ModuleList()
                for _ in range(n_agent):
                    actor = nn.Sequential(
                        nn.LayerNorm(obs_dim),
                        init_(nn.Linear(obs_dim, n_embd), activate=True),
                        nn.GELU(),
                        nn.LayerNorm(n_embd),
                        init_(nn.Linear(n_embd, n_embd), activate=True),
                        nn.GELU(),
                        nn.LayerNorm(n_embd),
                        init_(nn.Linear(n_embd, action_dim)),
                    )
                    self.mlp.append(actor)
        else:
            if action_type == "Discrete":
                self.action_encoder = nn.Sequential(init_(nn.Linear(action_dim + 1, n_embd, bias=False), activate=True), nn.GELU())
            else:
                self.action_encoder = nn.Sequential(init_(nn.Linear(action_dim, n_embd), activate=True), nn.GELU())
            self.obs_encoder = nn.Sequential(nn.LayerNorm(obs_dim), init_(nn.Linear(obs_dim, n_embd), activate=True), nn.GELU())
            self.ln = nn.LayerNorm(n_embd)
            self.blocks = nn.Sequential(*[DecodeBlock(n_embd, n_head, n_agent) for _ in range(n_block)])
            self.head = nn.Sequential(
                init_(nn.Linear(n_embd, n_embd), activate=True),
                nn.GELU(),
                nn.LayerNorm(n_embd),
                init_(nn.Linear(n_embd, action_dim)),
            )

    def zero_std(self, device):
        if self.action_type != "Discrete":
            self.log_std.data = torch.zeros(self.action_dim).to(device)

    def forward(self, action, obs_rep, obs):
        if self.dec_actor:
            if self.share_actor:
                logit = self.mlp(obs)
            else:
                logit = []
                for n in range(len(self.mlp)):
                    logit_n = self.mlp[n](obs[:, n, :])
                    logit.append(logit_n)
                logit = torch.stack(logit, dim=1)
        else:
            action_embeddings = self.action_encoder(action)
            x = self.ln(action_embeddings)
            for block in self.blocks:
                x = block(x, obs_rep)
            logit = self.head(x)
        return logit


class MultiAgentTransformer(nn.Module):
    def __init__(
        self,
        state_dim,
        obs_dim,
        action_dim,
        n_agent,
        n_block,
        n_embd,
        n_head,
        encode_state=False,
        device=torch.device("cpu"),
        action_type="Discrete",
        dec_actor=False,
        share_actor=False,
    ):
        super().__init__()
        self.n_agent = n_agent
        self.action_dim = action_dim
        self.tpdv = dict(dtype=torch.float32, device=device)
        self.action_type = action_type
        self.device = device

        # state unused (与原实现保持一致)
        state_dim = 37

        self.encoder = Encoder(state_dim, obs_dim, n_block, n_embd, n_head, n_agent, encode_state)
        self.decoder = Decoder(obs_dim, action_dim, n_block, n_embd, n_head, n_agent, self.action_type, dec_actor=dec_actor, share_actor=share_actor)
        self.to(device)

    def zero_std(self):
        if self.action_type != "Discrete":
            self.decoder.zero_std(self.device)

    def forward(self, state, obs, action, available_actions=None):
        ori_shape = np.shape(state)
        state = np.zeros((*ori_shape[:-1], 37), dtype=np.float32)

        state = check(state).to(**self.tpdv)
        obs = check(obs).to(**self.tpdv)
        action = check(action).to(**self.tpdv)
        if available_actions is not None:
            available_actions = check(available_actions).to(**self.tpdv)

        batch_size = np.shape(state)[0]
        v_loc, obs_rep = self.encoder(state, obs)
        if self.action_type == "Discrete":
            action = action.long()
            action_log, entropy = discrete_parallel_act(
                self.decoder, obs_rep, obs, action, batch_size, self.n_agent, self.action_dim, self.tpdv, available_actions
            )
        else:
            action_log, entropy = continuous_parallel_act(
                self.decoder, obs_rep, obs, action, batch_size, self.n_agent, self.action_dim, self.tpdv
            )
        return action_log, v_loc, entropy

    def get_actions(self, state, obs, available_actions=None, deterministic=False):
        ori_shape = np.shape(obs)
        state = np.zeros((*ori_shape[:-1], 37), dtype=np.float32)

        state = check(state).to(**self.tpdv)
        obs = check(obs).to(**self.tpdv)
        if available_actions is not None:
            available_actions = check(available_actions).to(**self.tpdv)

        batch_size = np.shape(obs)[0]
        v_loc, obs_rep = self.encoder(state, obs)
        if self.action_type == "Discrete":
            output_action, output_action_log = discrete_autoregreesive_act(
                self.decoder, obs_rep, obs, batch_size, self.n_agent, self.action_dim, self.tpdv, available_actions, deterministic
            )
        else:
            output_action, output_action_log = continuous_autoregreesive_act(
                self.decoder, obs_rep, obs, batch_size, self.n_agent, self.action_dim, self.tpdv, deterministic
            )
        return output_action, output_action_log, v_loc

    def get_values(self, state, obs, available_actions=None):
        ori_shape = np.shape(state)
        state = np.zeros((*ori_shape[:-1], 37), dtype=np.float32)
        state = check(state).to(**self.tpdv)
        obs = check(obs).to(**self.tpdv)
        v_tot, _ = self.encoder(state, obs)
        return v_tot


# ---------------------------
# Policy / Trainer / Buffer（来自 mat/algorithms/mat 和 mat/utils/shared_buffer）
# ---------------------------


class TransformerPolicy:
    def __init__(self, args, obs_space, cent_obs_space, act_space, num_agents, device=torch.device("cpu")):
        self.device = device
        self.algorithm_name = args.algorithm_name
        self.lr = args.lr
        self.opti_eps = args.opti_eps
        self.weight_decay = args.weight_decay
        self._use_policy_active_masks = args.use_policy_active_masks
        if act_space.__class__.__name__ == "Box":
            self.action_type = "Continuous"
        else:
            self.action_type = "Discrete"

        self.obs_dim = get_shape_from_obs_space(obs_space)[0]
        self.share_obs_dim = get_shape_from_obs_space(cent_obs_space)[0]
        if self.action_type == "Discrete":
            self.act_dim = act_space.n
            self.act_num = 1
        else:
            self.act_dim = act_space.shape[0]
            self.act_num = self.act_dim

        self.num_agents = num_agents
        self.tpdv = dict(dtype=torch.float32, device=device)

        if self.algorithm_name != "mat":
            raise NotImplementedError("为保持单文件清晰度：该版本只实现标准 MAT（--algorithm_name mat）。")
        MAT = MultiAgentTransformer

        self.transformer = MAT(
            self.share_obs_dim,
            self.obs_dim,
            self.act_dim,
            num_agents,
            n_block=args.n_block,
            n_embd=args.n_embd,
            n_head=args.n_head,
            encode_state=args.encode_state,
            device=device,
            action_type=self.action_type,
            dec_actor=args.dec_actor,
            share_actor=args.share_actor,
        )
        if args.env_name == "hands":
            self.transformer.zero_std()

        self.optimizer = torch.optim.Adam(
            self.transformer.parameters(), lr=self.lr, eps=self.opti_eps, weight_decay=self.weight_decay
        )

    def lr_decay(self, episode, episodes):
        update_linear_schedule(self.optimizer, episode, episodes, self.lr)

    def get_actions(self, cent_obs, obs, rnn_states_actor, rnn_states_critic, masks, available_actions=None, deterministic=False):
        cent_obs = cent_obs.reshape(-1, self.num_agents, self.share_obs_dim)
        obs = obs.reshape(-1, self.num_agents, self.obs_dim)
        if available_actions is not None:
            available_actions = available_actions.reshape(-1, self.num_agents, self.act_dim)

        actions, action_log_probs, values = self.transformer.get_actions(cent_obs, obs, available_actions, deterministic)
        actions = actions.view(-1, self.act_num)
        action_log_probs = action_log_probs.view(-1, self.act_num)
        values = values.view(-1, 1)

        # unused, just for compatibility
        rnn_states_actor = check(rnn_states_actor).to(**self.tpdv)
        rnn_states_critic = check(rnn_states_critic).to(**self.tpdv)
        return values, actions, action_log_probs, rnn_states_actor, rnn_states_critic

    def get_values(self, cent_obs, obs, rnn_states_critic, masks, available_actions=None):
        cent_obs = cent_obs.reshape(-1, self.num_agents, self.share_obs_dim)
        obs = obs.reshape(-1, self.num_agents, self.obs_dim)
        if available_actions is not None:
            available_actions = available_actions.reshape(-1, self.num_agents, self.act_dim)
        values = self.transformer.get_values(cent_obs, obs, available_actions)
        return values.view(-1, 1)

    def evaluate_actions(self, cent_obs, obs, rnn_states_actor, rnn_states_critic, actions, masks, available_actions=None, active_masks=None):
        cent_obs = cent_obs.reshape(-1, self.num_agents, self.share_obs_dim)
        obs = obs.reshape(-1, self.num_agents, self.obs_dim)
        actions = actions.reshape(-1, self.num_agents, self.act_num)
        if available_actions is not None:
            available_actions = available_actions.reshape(-1, self.num_agents, self.act_dim)
        action_log_probs, values, entropy = self.transformer(cent_obs, obs, actions, available_actions)
        action_log_probs = action_log_probs.view(-1, self.act_num)
        values = values.view(-1, 1)
        entropy = entropy.view(-1, self.act_num)
        if self._use_policy_active_masks and active_masks is not None:
            entropy = (entropy * active_masks).sum() / active_masks.sum()
        else:
            entropy = entropy.mean()
        return values, action_log_probs, entropy

    def act(self, cent_obs, obs, rnn_states_actor, masks, available_actions=None, deterministic=True):
        rnn_states_critic = np.zeros_like(rnn_states_actor)
        _, actions, _, rnn_states_actor, _ = self.get_actions(
            cent_obs, obs, rnn_states_actor, rnn_states_critic, masks, available_actions, deterministic
        )
        return actions, rnn_states_actor

    def save(self, save_dir, episode):
        torch.save(self.transformer.state_dict(), str(save_dir) + "/transformer_" + str(episode) + ".pt")

    def restore(self, model_dir):
        transformer_state_dict = torch.load(model_dir, map_location="cpu")
        self.transformer.load_state_dict(transformer_state_dict)

    def train(self):
        self.transformer.train()

    def eval(self):
        self.transformer.eval()


class MATTrainer:
    def __init__(self, args, policy: TransformerPolicy, num_agents: int, device=torch.device("cpu")):
        self.device = device
        self.tpdv = dict(dtype=torch.float32, device=device)
        self.policy = policy
        self.num_agents = num_agents

        self.clip_param = args.clip_param
        self.ppo_epoch = args.ppo_epoch
        self.num_mini_batch = args.num_mini_batch
        self.data_chunk_length = args.data_chunk_length
        self.value_loss_coef = args.value_loss_coef
        self.entropy_coef = args.entropy_coef
        self.max_grad_norm = args.max_grad_norm
        self.huber_delta = args.huber_delta

        self._use_recurrent_policy = args.use_recurrent_policy
        self._use_naive_recurrent = args.use_naive_recurrent_policy
        self._use_max_grad_norm = args.use_max_grad_norm
        self._use_clipped_value_loss = args.use_clipped_value_loss
        self._use_huber_loss = args.use_huber_loss
        self._use_valuenorm = args.use_valuenorm
        self._use_value_active_masks = args.use_value_active_masks
        self._use_policy_active_masks = args.use_policy_active_masks
        self.dec_actor = args.dec_actor

        self.value_normalizer = ValueNorm(1, device=self.device) if self._use_valuenorm else None

    def cal_value_loss(self, values, value_preds_batch, return_batch, active_masks_batch):
        value_pred_clipped = value_preds_batch + (values - value_preds_batch).clamp(-self.clip_param, self.clip_param)

        if self._use_valuenorm:
            assert self.value_normalizer is not None
            self.value_normalizer.update(return_batch)
            error_clipped = self.value_normalizer.normalize(return_batch) - value_pred_clipped
            error_original = self.value_normalizer.normalize(return_batch) - values
        else:
            error_clipped = return_batch - value_pred_clipped
            error_original = return_batch - values

        if self._use_huber_loss:
            value_loss_clipped = huber_loss(error_clipped, self.huber_delta)
            value_loss_original = huber_loss(error_original, self.huber_delta)
        else:
            value_loss_clipped = mse_loss(error_clipped)
            value_loss_original = mse_loss(error_original)

        value_loss = torch.max(value_loss_original, value_loss_clipped) if self._use_clipped_value_loss else value_loss_original

        if self._use_value_active_masks:
            value_loss = (value_loss * active_masks_batch).sum() / active_masks_batch.sum()
        else:
            value_loss = value_loss.mean()

        return value_loss

    def ppo_update(self, sample):
        (
            share_obs_batch,
            obs_batch,
            rnn_states_batch,
            rnn_states_critic_batch,
            actions_batch,
            value_preds_batch,
            return_batch,
            masks_batch,
            active_masks_batch,
            old_action_log_probs_batch,
            adv_targ,
            available_actions_batch,
        ) = sample

        old_action_log_probs_batch = check(old_action_log_probs_batch).to(**self.tpdv)
        adv_targ = check(adv_targ).to(**self.tpdv)
        value_preds_batch = check(value_preds_batch).to(**self.tpdv)
        return_batch = check(return_batch).to(**self.tpdv)
        active_masks_batch = check(active_masks_batch).to(**self.tpdv)

        values, action_log_probs, dist_entropy = self.policy.evaluate_actions(
            share_obs_batch,
            obs_batch,
            rnn_states_batch,
            rnn_states_critic_batch,
            actions_batch,
            masks_batch,
            available_actions_batch,
            active_masks_batch,
        )

        imp_weights = torch.exp(action_log_probs - old_action_log_probs_batch)
        surr1 = imp_weights * adv_targ
        surr2 = torch.clamp(imp_weights, 1.0 - self.clip_param, 1.0 + self.clip_param) * adv_targ

        if self._use_policy_active_masks:
            policy_loss = (-torch.sum(torch.min(surr1, surr2), dim=-1, keepdim=True) * active_masks_batch).sum() / active_masks_batch.sum()
        else:
            policy_loss = -torch.sum(torch.min(surr1, surr2), dim=-1, keepdim=True).mean()

        value_loss = self.cal_value_loss(values, value_preds_batch, return_batch, active_masks_batch)
        loss = policy_loss - dist_entropy * self.entropy_coef + value_loss * self.value_loss_coef

        self.policy.optimizer.zero_grad()
        loss.backward()

        if self._use_max_grad_norm:
            grad_norm = nn.utils.clip_grad_norm_(self.policy.transformer.parameters(), self.max_grad_norm)
        else:
            grad_norm = get_gard_norm(self.policy.transformer.parameters())

        self.policy.optimizer.step()
        return value_loss, grad_norm, policy_loss, dist_entropy, grad_norm, imp_weights

    def train(self, buffer):
        advantages_copy = buffer.advantages.copy()
        advantages_copy[buffer.active_masks[:-1] == 0.0] = np.nan
        mean_advantages = np.nanmean(advantages_copy)
        std_advantages = np.nanstd(advantages_copy)
        advantages = (buffer.advantages - mean_advantages) / (std_advantages + 1e-5)

        train_info = {"value_loss": 0, "policy_loss": 0, "dist_entropy": 0, "actor_grad_norm": 0, "critic_grad_norm": 0, "ratio": 0}

        for _ in range(self.ppo_epoch):
            data_generator = buffer.feed_forward_generator_transformer(advantages, self.num_mini_batch)
            for sample in data_generator:
                value_loss, critic_grad_norm, policy_loss, dist_entropy, actor_grad_norm, imp_weights = self.ppo_update(sample)
                train_info["value_loss"] += value_loss.item()
                train_info["policy_loss"] += policy_loss.item()
                train_info["dist_entropy"] += dist_entropy.item()
                train_info["actor_grad_norm"] += actor_grad_norm
                train_info["critic_grad_norm"] += critic_grad_norm
                train_info["ratio"] += imp_weights.mean()

        num_updates = self.ppo_epoch * self.num_mini_batch
        for k in train_info.keys():
            train_info[k] /= num_updates
        return train_info

    def prep_training(self):
        self.policy.train()

    def prep_rollout(self):
        self.policy.eval()


def _shuffle_agent_grid(x, y):
    rows = np.indices((x, y))[0]
    cols = np.stack([np.arange(y) for _ in range(x)])
    return rows, cols


class SharedReplayBuffer(object):
    def __init__(self, args, num_agents, obs_space, cent_obs_space, act_space, env_name):
        self.episode_length = args.episode_length
        self.n_rollout_threads = args.n_rollout_threads
        self.hidden_size = args.hidden_size
        self.recurrent_N = args.recurrent_N
        self.gamma = args.gamma
        self.gae_lambda = args.gae_lambda
        self._use_gae = args.use_gae
        self._use_popart = args.use_popart
        self._use_valuenorm = args.use_valuenorm
        self._use_proper_time_limits = args.use_proper_time_limits
        self.algo = args.algorithm_name
        self.num_agents = num_agents
        self.env_name = env_name

        obs_shape = get_shape_from_obs_space(obs_space)
        share_obs_shape = get_shape_from_obs_space(cent_obs_space)
        if type(obs_shape[-1]) == list:
            obs_shape = obs_shape[:1]
        if type(share_obs_shape[-1]) == list:
            share_obs_shape = share_obs_shape[:1]

        self.share_obs = np.zeros((self.episode_length + 1, self.n_rollout_threads, num_agents, *share_obs_shape), dtype=np.float32)
        self.obs = np.zeros((self.episode_length + 1, self.n_rollout_threads, num_agents, *obs_shape), dtype=np.float32)

        self.rnn_states = np.zeros((self.episode_length + 1, self.n_rollout_threads, num_agents, self.recurrent_N, self.hidden_size), dtype=np.float32)
        self.rnn_states_critic = np.zeros_like(self.rnn_states)

        self.value_preds = np.zeros((self.episode_length + 1, self.n_rollout_threads, num_agents, 1), dtype=np.float32)
        self.returns = np.zeros_like(self.value_preds)
        self.advantages = np.zeros((self.episode_length, self.n_rollout_threads, num_agents, 1), dtype=np.float32)

        if act_space.__class__.__name__ == "Discrete":
            self.available_actions = np.ones((self.episode_length + 1, self.n_rollout_threads, num_agents, act_space.n), dtype=np.float32)
        else:
            self.available_actions = None

        act_shape = get_shape_from_act_space(act_space)
        self.actions = np.zeros((self.episode_length, self.n_rollout_threads, num_agents, act_shape), dtype=np.float32)
        self.action_log_probs = np.zeros((self.episode_length, self.n_rollout_threads, num_agents, act_shape), dtype=np.float32)
        self.rewards = np.zeros((self.episode_length, self.n_rollout_threads, num_agents, 1), dtype=np.float32)

        self.masks = np.ones((self.episode_length + 1, self.n_rollout_threads, num_agents, 1), dtype=np.float32)
        self.bad_masks = np.ones_like(self.masks)
        self.active_masks = np.ones_like(self.masks)
        self.step = 0

    def insert(self, share_obs, obs, rnn_states_actor, rnn_states_critic, actions, action_log_probs, value_preds, rewards, masks, bad_masks=None, active_masks=None, available_actions=None):
        self.share_obs[self.step + 1] = share_obs.copy()
        self.obs[self.step + 1] = obs.copy()
        self.rnn_states[self.step + 1] = rnn_states_actor.copy()
        self.rnn_states_critic[self.step + 1] = rnn_states_critic.copy()
        self.actions[self.step] = actions.copy()
        self.action_log_probs[self.step] = action_log_probs.copy()
        self.value_preds[self.step] = value_preds.copy()
        self.rewards[self.step] = rewards.copy()
        self.masks[self.step + 1] = masks.copy()
        if bad_masks is not None:
            self.bad_masks[self.step + 1] = bad_masks.copy()
        if active_masks is not None:
            self.active_masks[self.step + 1] = active_masks.copy()
        if available_actions is not None:
            assert self.available_actions is not None
            self.available_actions[self.step + 1] = available_actions.copy()
        self.step = (self.step + 1) % self.episode_length

    def after_update(self):
        self.share_obs[0] = self.share_obs[-1].copy()
        self.obs[0] = self.obs[-1].copy()
        self.rnn_states[0] = self.rnn_states[-1].copy()
        self.rnn_states_critic[0] = self.rnn_states_critic[-1].copy()
        self.masks[0] = self.masks[-1].copy()
        self.bad_masks[0] = self.bad_masks[-1].copy()
        self.active_masks[0] = self.active_masks[-1].copy()
        if self.available_actions is not None:
            self.available_actions[0] = self.available_actions[-1].copy()

    def compute_returns(self, next_value, value_normalizer: Optional[ValueNorm] = None):
        self.value_preds[-1] = next_value
        gae = 0
        for step in reversed(range(self.rewards.shape[0])):
            if self._use_popart or self._use_valuenorm:
                assert value_normalizer is not None
                delta = self.rewards[step] + self.gamma * value_normalizer.denormalize(self.value_preds[step + 1]) * self.masks[step + 1] - value_normalizer.denormalize(self.value_preds[step])
                gae = delta + self.gamma * self.gae_lambda * self.masks[step + 1] * gae
                if self.env_name == "MPE" and step == self.rewards.shape[0] - 1:
                    gae = 0
                self.advantages[step] = gae
                self.returns[step] = gae + value_normalizer.denormalize(self.value_preds[step])
            else:
                delta = self.rewards[step] + self.gamma * self.value_preds[step + 1] * self.masks[step + 1] - self.value_preds[step]
                gae = delta + self.gamma * self.gae_lambda * self.masks[step + 1] * gae
                if self.env_name == "MPE" and step == self.rewards.shape[0] - 1:
                    gae = 0
                self.advantages[step] = gae
                self.returns[step] = gae + self.value_preds[step]

    def feed_forward_generator_transformer(self, advantages, num_mini_batch=None, mini_batch_size=None):
        episode_length, n_rollout_threads, num_agents = self.rewards.shape[0:3]
        batch_size = n_rollout_threads * episode_length
        if mini_batch_size is None:
            assert batch_size >= num_mini_batch
            mini_batch_size = batch_size // num_mini_batch

        rand = torch.randperm(batch_size).numpy()
        sampler = [rand[i * mini_batch_size : (i + 1) * mini_batch_size] for i in range(num_mini_batch)]
        rows, cols = _shuffle_agent_grid(batch_size, num_agents)

        share_obs = self.share_obs[:-1].reshape(-1, *self.share_obs.shape[2:])[rows, cols]
        obs = self.obs[:-1].reshape(-1, *self.obs.shape[2:])[rows, cols]
        rnn_states = self.rnn_states[:-1].reshape(-1, *self.rnn_states.shape[2:])[rows, cols]
        rnn_states_critic = self.rnn_states_critic[:-1].reshape(-1, *self.rnn_states_critic.shape[2:])[rows, cols]
        actions = self.actions.reshape(-1, *self.actions.shape[2:])[rows, cols]
        if self.available_actions is not None:
            available_actions = self.available_actions[:-1].reshape(-1, *self.available_actions.shape[2:])[rows, cols]
        else:
            available_actions = None
        value_preds = self.value_preds[:-1].reshape(-1, *self.value_preds.shape[2:])[rows, cols]
        returns = self.returns[:-1].reshape(-1, *self.returns.shape[2:])[rows, cols]
        masks = self.masks[:-1].reshape(-1, *self.masks.shape[2:])[rows, cols]
        active_masks = self.active_masks[:-1].reshape(-1, *self.active_masks.shape[2:])[rows, cols]
        action_log_probs = self.action_log_probs.reshape(-1, *self.action_log_probs.shape[2:])[rows, cols]
        advantages = advantages.reshape(-1, *advantages.shape[2:])[rows, cols]

        for indices in sampler:
            share_obs_batch = share_obs[indices].reshape(-1, *share_obs.shape[2:])
            obs_batch = obs[indices].reshape(-1, *obs.shape[2:])
            rnn_states_batch = rnn_states[indices].reshape(-1, *rnn_states.shape[2:])
            rnn_states_critic_batch = rnn_states_critic[indices].reshape(-1, *rnn_states_critic.shape[2:])
            actions_batch = actions[indices].reshape(-1, *actions.shape[2:])
            if available_actions is not None:
                available_actions_batch = available_actions[indices].reshape(-1, *available_actions.shape[2:])
            else:
                available_actions_batch = None
            value_preds_batch = value_preds[indices].reshape(-1, *value_preds.shape[2:])
            return_batch = returns[indices].reshape(-1, *returns.shape[2:])
            masks_batch = masks[indices].reshape(-1, *masks.shape[2:])
            active_masks_batch = active_masks[indices].reshape(-1, *active_masks.shape[2:])
            old_action_log_probs_batch = action_log_probs[indices].reshape(-1, *action_log_probs.shape[2:])
            adv_targ = advantages[indices].reshape(-1, *advantages.shape[2:])

            yield (
                share_obs_batch,
                obs_batch,
                rnn_states_batch,
                rnn_states_critic_batch,
                actions_batch,
                value_preds_batch,
                return_batch,
                masks_batch,
                active_masks_batch,
                old_action_log_probs_batch,
                adv_targ,
                available_actions_batch,
            )


# ---------------------------
# Runner / SMACRunner（来自 mat/runner/shared）
# ---------------------------


def _t2n(x: torch.Tensor):
    return x.detach().cpu().numpy()


class Runner(object):
    def __init__(self, config):
        self.all_args = config["all_args"]
        self.envs = config["envs"]
        self.eval_envs = config["eval_envs"]
        self.device = config["device"]
        self.num_agents = config["num_agents"]
        if config.__contains__("render_envs"):
            self.render_envs = config["render_envs"]

        self.env_name = self.all_args.env_name
        self.algorithm_name = self.all_args.algorithm_name
        self.experiment_name = self.all_args.experiment_name
        self.use_centralized_V = self.all_args.use_centralized_V
        self.use_obs_instead_of_state = self.all_args.use_obs_instead_of_state
        self.num_env_steps = self.all_args.num_env_steps
        self.episode_length = self.all_args.episode_length
        self.n_rollout_threads = self.all_args.n_rollout_threads
        self.n_eval_rollout_threads = self.all_args.n_eval_rollout_threads
        self.n_render_rollout_threads = self.all_args.n_render_rollout_threads
        self.use_linear_lr_decay = self.all_args.use_linear_lr_decay
        self.hidden_size = self.all_args.hidden_size
        self.use_render = self.all_args.use_render
        self.recurrent_N = self.all_args.recurrent_N

        # 禁止 wandb（按用户要求）
        if getattr(self.all_args, "use_wandb", False):
            raise RuntimeError("该 one-file 版本已禁用 wandb，请不要开启 --use_wandb。")
        self.use_wandb = False

        self.save_interval = self.all_args.save_interval
        self.use_eval = self.all_args.use_eval
        self.eval_interval = self.all_args.eval_interval
        self.log_interval = self.all_args.log_interval
        self.model_dir = self.all_args.model_dir

        self.run_dir = config["run_dir"]
        # TensorBoard：为了让 TB 页面“目录层次只有一层”，log_dir 不再跟随深层 results 路径
        # 而是写入一个扁平目录（由 main() 组装好并传入）。
        self.log_dir = str(config["tb_log_dir"])
        os.makedirs(self.log_dir, exist_ok=True)
        # 约定：所有 scalar 都收敛到 2 个主分组，便于 TensorBoard 展开对比曲线：
        # - train_xxx（不使用 "/"，避免 TB tag 分层太深）
        # - eval_xxx（不使用 "/"，避免 TB tag 分层太深）
        self.writter = SummaryWriter(self.log_dir)
        self.save_dir = str(self.run_dir / "models")
        os.makedirs(self.save_dir, exist_ok=True)

        share_observation_space = self.envs.share_observation_space[0] if self.use_centralized_V else self.envs.observation_space[0]

        print("obs_space: ", self.envs.observation_space)
        print("share_obs_space: ", self.envs.share_observation_space)
        print("act_space: ", self.envs.action_space)

        self.policy = TransformerPolicy(
            self.all_args,
            self.envs.observation_space[0],
            share_observation_space,
            self.envs.action_space[0],
            self.num_agents,
            device=self.device,
        )

        if self.model_dir is not None:
            self.restore(self.model_dir)

        self.trainer = MATTrainer(self.all_args, self.policy, self.num_agents, device=self.device)
        self.buffer = SharedReplayBuffer(
            self.all_args,
            self.num_agents,
            self.envs.observation_space[0],
            share_observation_space,
            self.envs.action_space[0],
            self.all_args.env_name,
        )

    def run(self):
        raise NotImplementedError

    def warmup(self):
        raise NotImplementedError

    def collect(self, step):
        raise NotImplementedError

    def insert(self, data):
        raise NotImplementedError

    @torch.no_grad()
    def compute(self):
        self.trainer.prep_rollout()
        if self.buffer.available_actions is None:
            next_values = self.trainer.policy.get_values(
                np.concatenate(self.buffer.share_obs[-1]),
                np.concatenate(self.buffer.obs[-1]),
                np.concatenate(self.buffer.rnn_states_critic[-1]),
                np.concatenate(self.buffer.masks[-1]),
            )
        else:
            next_values = self.trainer.policy.get_values(
                np.concatenate(self.buffer.share_obs[-1]),
                np.concatenate(self.buffer.obs[-1]),
                np.concatenate(self.buffer.rnn_states_critic[-1]),
                np.concatenate(self.buffer.masks[-1]),
                np.concatenate(self.buffer.available_actions[-1]),
            )
        next_values = np.array(np.split(_t2n(next_values), self.n_rollout_threads))
        self.buffer.compute_returns(next_values, self.trainer.value_normalizer)

    def train(self):
        self.trainer.prep_training()
        train_infos = self.trainer.train(self.buffer)
        self.buffer.after_update()
        return train_infos

    def save(self, episode):
        self.policy.save(self.save_dir, episode)

    def restore(self, model_dir):
        self.policy.restore(model_dir)

    def log_train(self, train_infos, total_num_steps):
        # 注意：不要用 SummaryWriter.add_scalars()！
        # PyTorch 的 add_scalars 会为每个 key 额外创建子 writer（导致 TB 左侧出现很多 runs/目录）。
        # 我们用 add_scalar + tag 分组的方式：train/<metric>
        for k, v in train_infos.items():
            self.writter.add_scalar(f"train/{k}", float(v), total_num_steps)

    def log_env(self, env_infos, total_num_steps):
        # eval/<metric>
        for k, v in env_infos.items():
            if len(v) > 0:
                self.writter.add_scalar(f"eval/{k}", float(np.mean(v)), total_num_steps)


class SMACRunner(Runner):
    def __init__(self, config):
        super().__init__(config)

    def run(self):
        self.warmup()
        start = time.time()
        episodes = int(self.num_env_steps) // self.episode_length // self.n_rollout_threads

        last_battles_game = np.zeros(self.n_rollout_threads, dtype=np.float32)
        last_battles_won = np.zeros(self.n_rollout_threads, dtype=np.float32)
        # RL 核心指标：episode return（每个 episode 的 reward 累积和）
        # SMAC 的 env 会把 team reward 复制给每个 agent：rewards = [[reward]] * n_agents
        # 因此这里取每个 env-thread 的 rewards[:, 0, 0] 作为“team reward 增量”，避免乘以 agent 数导致数值放大。
        episode_returns = np.zeros(self.n_rollout_threads, dtype=np.float32)
        completed_episode_returns: list[float] = []

        for episode in range(episodes):
            if self.use_linear_lr_decay:
                self.trainer.policy.lr_decay(episode, episodes)

            for step in range(self.episode_length):
                values, actions, action_log_probs, rnn_states, rnn_states_critic = self.collect(step)
                obs, share_obs, rewards, dones, infos, available_actions = self.envs.step(actions)
                # 统计 episode return（按 env-thread 累积，遇到 episode 结束就结算并清零）
                team_reward = rewards[:, 0, 0].astype(np.float32)  # shape: (n_rollout_threads,)
                episode_returns += team_reward
                dones_env = np.all(dones, axis=1)  # 每个 env-thread 是否 episode 结束（所有 agent done）
                if np.any(dones_env):
                    completed_episode_returns.extend(episode_returns[dones_env].tolist())
                    episode_returns[dones_env] = 0.0
                data = (
                    obs,
                    share_obs,
                    rewards,
                    dones,
                    infos,
                    available_actions,
                    values,
                    actions,
                    action_log_probs,
                    rnn_states,
                    rnn_states_critic,
                )
                self.insert(data)

            self.compute()
            train_infos = self.train()

            total_num_steps = (episode + 1) * self.episode_length * self.n_rollout_threads

            if (episode % self.save_interval == 0 or episode == episodes - 1):
                self.save(episode)

            if episode % self.log_interval == 0:
                end = time.time()
                fps = int(total_num_steps / (end - start)) if (end - start) > 0 else 0
                print(
                    "\n Map {} Algo {} Exp {} updates {}/{} episodes, total num timesteps {}/{}, FPS {}.\n".format(
                        self.all_args.map_name,
                        self.algorithm_name,
                        self.experiment_name,
                        episode,
                        episodes,
                        total_num_steps,
                        self.num_env_steps,
                        fps,
                    )
                )
                self.writter.add_scalar("train/fps", float(fps), total_num_steps)

                battles_won = []
                battles_game = []
                incre_battles_won = []
                incre_battles_game = []
                for i, info in enumerate(infos):
                    if "battles_won" in info[0].keys():
                        battles_won.append(info[0]["battles_won"])
                        incre_battles_won.append(info[0]["battles_won"] - last_battles_won[i])
                    if "battles_game" in info[0].keys():
                        battles_game.append(info[0]["battles_game"])
                        incre_battles_game.append(info[0]["battles_game"] - last_battles_game[i])

                denom = np.sum(incre_battles_game)
                incre_win_rate = np.sum(incre_battles_won) / denom if denom > 0 else 0.0
                print("incre win rate is {}.".format(incre_win_rate))
                self.writter.add_scalar("train/incre_win_rate", float(incre_win_rate), total_num_steps)

                last_battles_game = battles_game
                last_battles_won = battles_won

                train_infos["dead_ratio"] = 1 - self.buffer.active_masks.sum() / reduce(lambda x, y: x * y, list(self.buffer.active_masks.shape))
                # episode return（平均值）：统计这段时间内“已经结束的 episode”的回报均值
                if len(completed_episode_returns) > 0:
                    train_infos["episode_return"] = float(np.mean(completed_episode_returns))
                    train_infos["episode_return_count"] = float(len(completed_episode_returns))
                    completed_episode_returns.clear()
                self.log_train(train_infos, total_num_steps)

            if episode % self.eval_interval == 0 and self.use_eval:
                self.eval(total_num_steps)

    def warmup(self):
        obs, share_obs, available_actions = self.envs.reset()
        if not self.use_centralized_V:
            share_obs = obs
        self.buffer.share_obs[0] = share_obs.copy()
        self.buffer.obs[0] = obs.copy()
        if self.buffer.available_actions is not None:
            self.buffer.available_actions[0] = available_actions.copy()

    @torch.no_grad()
    def collect(self, step):
        self.trainer.prep_rollout()
        value, action, action_log_prob, rnn_state, rnn_state_critic = self.trainer.policy.get_actions(
            np.concatenate(self.buffer.share_obs[step]),
            np.concatenate(self.buffer.obs[step]),
            np.concatenate(self.buffer.rnn_states[step]),
            np.concatenate(self.buffer.rnn_states_critic[step]),
            np.concatenate(self.buffer.masks[step]),
            np.concatenate(self.buffer.available_actions[step]) if self.buffer.available_actions is not None else None,
        )
        values = np.array(np.split(_t2n(value), self.n_rollout_threads))
        actions = np.array(np.split(_t2n(action), self.n_rollout_threads))
        action_log_probs = np.array(np.split(_t2n(action_log_prob), self.n_rollout_threads))
        rnn_states = np.array(np.split(_t2n(rnn_state), self.n_rollout_threads))
        rnn_states_critic = np.array(np.split(_t2n(rnn_state_critic), self.n_rollout_threads))
        return values, actions, action_log_probs, rnn_states, rnn_states_critic

    def insert(self, data):
        (
            obs,
            share_obs,
            rewards,
            dones,
            infos,
            available_actions,
            values,
            actions,
            action_log_probs,
            rnn_states,
            rnn_states_critic,
        ) = data

        dones_env = np.all(dones, axis=1)
        rnn_states[dones_env == True] = np.zeros(
            ((dones_env == True).sum(), self.num_agents, self.recurrent_N, self.hidden_size), dtype=np.float32
        )
        rnn_states_critic[dones_env == True] = np.zeros(
            ((dones_env == True).sum(), self.num_agents, *self.buffer.rnn_states_critic.shape[3:]), dtype=np.float32
        )

        masks = np.ones((self.n_rollout_threads, self.num_agents, 1), dtype=np.float32)
        masks[dones_env == True] = np.zeros(((dones_env == True).sum(), self.num_agents, 1), dtype=np.float32)

        active_masks = np.ones((self.n_rollout_threads, self.num_agents, 1), dtype=np.float32)
        active_masks[dones == True] = np.zeros(((dones == True).sum(), 1), dtype=np.float32)
        active_masks[dones_env == True] = np.ones(((dones_env == True).sum(), self.num_agents, 1), dtype=np.float32)

        bad_masks = np.array([[[0.0] if info[agent_id]["bad_transition"] else [1.0] for agent_id in range(self.num_agents)] for info in infos])

        if not self.use_centralized_V:
            share_obs = obs

        self.buffer.insert(
            share_obs,
            obs,
            rnn_states,
            rnn_states_critic,
            actions,
            action_log_probs,
            values,
            rewards,
            masks,
            bad_masks,
            active_masks,
            available_actions if self.buffer.available_actions is not None else None,
        )

    def log_train(self, train_infos, total_num_steps):
        train_infos["average_step_rewards"] = float(np.mean(self.buffer.rewards))
        for k, v in train_infos.items():
            self.writter.add_scalar(f"train/{k}", float(v), total_num_steps)

    @torch.no_grad()
    def eval(self, total_num_steps):
        if self.eval_envs is None:
            return

        eval_battles_won = 0
        eval_episode = 0

        eval_episode_rewards = []
        one_episode_rewards = []

        eval_obs, eval_share_obs, eval_available_actions = self.eval_envs.reset()

        eval_rnn_states = np.zeros((self.n_eval_rollout_threads, self.num_agents, self.recurrent_N, self.hidden_size), dtype=np.float32)
        eval_masks = np.ones((self.n_eval_rollout_threads, self.num_agents, 1), dtype=np.float32)
        # eval episode return（按 env-thread 累积）
        eval_episode_returns = np.zeros(self.n_eval_rollout_threads, dtype=np.float32)
        completed_eval_returns: list[float] = []

        while True:
            self.trainer.prep_rollout()
            eval_actions, eval_rnn_states = self.trainer.policy.act(
                np.concatenate(eval_share_obs),
                np.concatenate(eval_obs),
                np.concatenate(eval_rnn_states),
                np.concatenate(eval_masks),
                np.concatenate(eval_available_actions),
                deterministic=True,
            )
            eval_actions = np.array(np.split(_t2n(eval_actions), self.n_eval_rollout_threads))
            eval_rnn_states = np.array(np.split(_t2n(eval_rnn_states), self.n_eval_rollout_threads))

            eval_obs, eval_share_obs, eval_rewards, eval_dones, eval_infos, eval_available_actions = self.eval_envs.step(eval_actions)
            one_episode_rewards.append(eval_rewards)
            eval_episode_returns += eval_rewards[:, 0, 0].astype(np.float32)

            eval_dones_env = np.all(eval_dones, axis=1)
            eval_rnn_states[eval_dones_env == True] = np.zeros(((eval_dones_env == True).sum(), self.num_agents, self.recurrent_N, self.hidden_size), dtype=np.float32)

            eval_masks = np.ones((self.all_args.n_eval_rollout_threads, self.num_agents, 1), dtype=np.float32)
            eval_masks[eval_dones_env == True] = np.zeros(((eval_dones_env == True).sum(), self.num_agents, 1), dtype=np.float32)

            for eval_i in range(self.n_eval_rollout_threads):
                if eval_dones_env[eval_i]:
                    eval_episode += 1
                    eval_episode_rewards.append(np.sum(one_episode_rewards, axis=0))
                    one_episode_rewards = []
                    completed_eval_returns.append(float(eval_episode_returns[eval_i]))
                    eval_episode_returns[eval_i] = 0.0
                    if eval_infos[eval_i][0]["won"]:
                        eval_battles_won += 1

            if eval_episode >= self.all_args.eval_episodes:
                eval_episode_rewards = np.array(eval_episode_rewards)
                # eval 指标：避免 key 里再带 eval_ 前缀（最终会落到 eval/<metric>）
                eval_env_infos = {"average_episode_rewards": eval_episode_rewards}
                self.log_env(eval_env_infos, total_num_steps)
                if len(completed_eval_returns) > 0:
                    self.writter.add_scalar("eval/episode_return", float(np.mean(completed_eval_returns)), total_num_steps)
                    self.writter.add_scalar("eval/episode_return_count", float(len(completed_eval_returns)), total_num_steps)
                eval_win_rate = eval_battles_won / eval_episode if eval_episode > 0 else 0.0
                print("eval win rate is {}.".format(eval_win_rate))
                self.writter.add_scalar("eval/win_rate", float(eval_win_rate), total_num_steps)
                break


# ---------------------------
# Config / Train entry
# ---------------------------


def get_config():
    # 基于 mat/config.py 复制，尽量保持参数、默认值、action 行为一致
    parser = argparse.ArgumentParser(description="onpolicy", formatter_class=argparse.RawDescriptionHelpFormatter)

    # prepare parameters
    # one-file 版本只保留标准 MAT，避免引入额外算法实现干扰理解
    parser.add_argument("--algorithm_name", type=str, default="mat", choices=["mat"])
    parser.add_argument("--experiment_name", type=str, default="check", help="an identifier to distinguish different experiment.")
    parser.add_argument("--seed", type=int, default=1, help="Random seed for numpy/torch")
    parser.add_argument("--cuda", action="store_false", default=True, help="by default True, will use GPU to train; or else will use CPU;")
    parser.add_argument("--cuda_deterministic", action="store_false", default=True, help="by default, make sure random seed effective. if set, bypass such function.")
    parser.add_argument("--n_training_threads", type=int, default=1, help="Number of torch threads for training")
    parser.add_argument("--n_rollout_threads", type=int, default=32, help="Number of parallel envs for training rollouts")
    parser.add_argument("--n_eval_rollout_threads", type=int, default=1, help="Number of parallel envs for evaluating rollouts")
    parser.add_argument("--n_render_rollout_threads", type=int, default=1, help="Number of parallel envs for rendering rollouts")
    parser.add_argument("--num_env_steps", type=int, default=10e6, help="Number of environment steps to train (default: 10e6)")
    parser.add_argument("--user_name", type=str, default="xxx", help="[for wandb usage], to specify user's name for simply collecting training data.")
    parser.add_argument("--use_wandb", action="store_false", default=False, help="[for wandb usage], by default True, will log date to wandb server. or else will use tensorboard to log data.")

    # env parameters
    parser.add_argument("--env_name", type=str, default="StarCraft2", help="specify the name of environment")
    parser.add_argument("--use_obs_instead_of_state", action="store_true", default=False, help="Whether to use global state or concatenated obs")

    # replay buffer parameters
    parser.add_argument("--episode_length", type=int, default=200, help="Max length for any episode")

    # network parameters
    parser.add_argument("--share_policy", action="store_false", default=True, help="Whether agent share the same policy")
    parser.add_argument("--use_centralized_V", action="store_false", default=True, help="Whether to use centralized V function")
    parser.add_argument("--stacked_frames", type=int, default=1, help="Dimension of hidden layers for actor/critic networks")
    parser.add_argument("--use_stacked_frames", action="store_true", default=False, help="Whether to use stacked_frames")
    parser.add_argument("--hidden_size", type=int, default=64, help="Dimension of hidden layers for actor/critic networks")
    parser.add_argument("--layer_N", type=int, default=2, help="Number of layers for actor/critic networks")
    parser.add_argument("--use_ReLU", action="store_false", default=True, help="Whether to use ReLU")
    parser.add_argument("--use_popart", action="store_true", default=False, help="by default False, use PopArt to normalize rewards.")
    parser.add_argument("--use_valuenorm", action="store_false", default=True, help="by default True, use running mean and std to normalize rewards.")
    parser.add_argument("--use_feature_normalization", action="store_false", default=True, help="Whether to apply layernorm to the inputs")
    parser.add_argument("--use_orthogonal", action="store_false", default=True, help="Whether to use Orthogonal initialization for weights and 0 initialization for biases")
    parser.add_argument("--gain", type=float, default=0.01, help="The gain # of last action layer")

    # recurrent parameters
    parser.add_argument("--use_naive_recurrent_policy", action="store_true", default=False, help="Whether to use a naive recurrent policy")
    parser.add_argument("--use_recurrent_policy", action="store_true", default=False, help="use a recurrent policy")
    parser.add_argument("--recurrent_N", type=int, default=1, help="The number of recurrent layers.")
    parser.add_argument("--data_chunk_length", type=int, default=10, help="Time length of chunks used to train a recurrent_policy")

    # optimizer parameters
    parser.add_argument("--lr", type=float, default=5e-4, help="learning rate (default: 5e-4)")
    parser.add_argument("--critic_lr", type=float, default=5e-4, help="critic learning rate (default: 5e-4)")
    parser.add_argument("--opti_eps", type=float, default=1e-5, help="RMSprop optimizer epsilon (default: 1e-5)")
    parser.add_argument("--weight_decay", type=float, default=0)

    # ppo parameters
    parser.add_argument("--ppo_epoch", type=int, default=15, help="number of ppo epochs (default: 15)")
    parser.add_argument("--use_clipped_value_loss", action="store_false", default=True, help="by default, clip loss value. If set, do not clip loss value.")
    parser.add_argument("--clip_param", type=float, default=0.2, help="ppo clip parameter (default: 0.2)")
    parser.add_argument("--num_mini_batch", type=int, default=1, help="number of batches for ppo (default: 1)")
    parser.add_argument("--entropy_coef", type=float, default=0.01, help="entropy term coefficient (default: 0.01)")
    parser.add_argument("--value_loss_coef", type=float, default=1, help="value loss coefficient (default: 0.5)")
    parser.add_argument("--use_max_grad_norm", action="store_false", default=True, help="by default, use max norm of gradients. If set, do not use.")
    parser.add_argument("--max_grad_norm", type=float, default=10.0, help="max norm of gradients (default: 0.5)")
    parser.add_argument("--use_gae", action="store_false", default=True, help="use generalized advantage estimation")
    parser.add_argument("--gamma", type=float, default=0.99, help="discount factor for rewards (default: 0.99)")
    parser.add_argument("--gae_lambda", type=float, default=0.95, help="gae lambda parameter (default: 0.95)")
    parser.add_argument("--use_proper_time_limits", action="store_true", default=False, help="compute returns taking into account time limits")
    parser.add_argument("--use_huber_loss", action="store_false", default=True, help="by default, use huber loss. If set, do not use huber loss.")
    parser.add_argument("--use_value_active_masks", action="store_false", default=True, help="by default True, whether to mask useless data in value loss.")
    parser.add_argument("--use_policy_active_masks", action="store_false", default=True, help="by default True, whether to mask useless data in policy loss.")
    parser.add_argument("--huber_delta", type=float, default=10.0, help="coefficience of huber loss.")

    # run parameters
    parser.add_argument("--use_linear_lr_decay", action="store_true", default=False, help="use a linear schedule on the learning rate")

    # save & log
    parser.add_argument("--save_interval", type=int, default=100, help="time duration between contiunous twice models saving.")
    parser.add_argument("--log_interval", type=int, default=5, help="time duration between contiunous twice log printing.")

    # eval
    parser.add_argument("--use_eval", action="store_true", default=False, help="by default, do not start evaluation. If set`, start evaluation alongside with training.")
    parser.add_argument("--eval_interval", type=int, default=25, help="time duration between contiunous twice evaluation progress.")
    parser.add_argument("--eval_episodes", type=int, default=32, help="number of episodes of a single evaluation.")

    # render
    parser.add_argument("--save_gifs", action="store_true", default=False, help="by default, do not save render video. If set, save video.")
    parser.add_argument("--use_render", action="store_true", default=False, help="by default, do not render the env during training. If set, start render.")
    parser.add_argument("--render_episodes", type=int, default=5, help="the number of episodes to render a given env")
    parser.add_argument("--ifi", type=float, default=0.1, help="the play interval of each rendered image in saved video.")

    # pretrained
    parser.add_argument("--model_dir", type=str, default=None, help="by default None. set the path to pretrained model.")

    # transformer
    parser.add_argument("--encode_state", action="store_true", default=False)
    parser.add_argument("--n_block", type=int, default=1)
    parser.add_argument("--n_embd", type=int, default=64)
    parser.add_argument("--n_head", type=int, default=1)
    parser.add_argument("--dec_actor", action="store_true", default=False)
    parser.add_argument("--share_actor", action="store_true", default=False)

    # online multi-task
    parser.add_argument("--train_maps", type=str, nargs="+", default=None)
    parser.add_argument("--eval_maps", type=str, nargs="+", default=None)

    # TensorBoard：默认写到扁平目录，避免 results 深层目录导致 TB UI 不可用
    parser.add_argument("--tb_root_dir", type=str, default="", help="TensorBoard log root (flat). Default: mat/tb_logs")

    return parser


def parse_args(args, parser):
    # 来自 mat/scripts/train/train_smac.py
    parser.add_argument("--map_name", type=str, default="3m", help="Which smac map to run on")
    parser.add_argument("--eval_map_name", type=str, default="3m", help="Which smac map to eval on")
    parser.add_argument(
        "--difficulty",
        type=str,
        default="7",
        choices=["1", "2", "3", "4", "5", "6", "7", "8", "9", "A"],
        help="SMAC built-in bot difficulty (default: 7=VeryHard).",
    )
    parser.add_argument("--run_dir", type=str, default="", help="Which smac map to eval on")
    parser.add_argument("--add_move_state", action="store_true", default=False)
    parser.add_argument("--add_local_obs", action="store_true", default=False)
    parser.add_argument("--add_distance_state", action="store_true", default=False)
    parser.add_argument("--add_enemy_action_state", action="store_true", default=False)
    parser.add_argument("--add_agent_id", action="store_true", default=False)
    parser.add_argument("--add_visible_state", action="store_true", default=False)
    parser.add_argument("--add_xy_state", action="store_true", default=False)
    parser.add_argument("--use_state_agent", action="store_false", default=True)
    parser.add_argument("--use_mustalive", action="store_false", default=True)
    parser.add_argument("--add_center_xy", action="store_false", default=True)
    parser.add_argument("--random_agent_order", action="store_true", default=False)
    return parser.parse_known_args(args)[0]


def make_train_env(all_args):
    # 复刻原 train_smac.py 的 env 构造逻辑
    from mat.envs.starcraft2.StarCraft2_Env import StarCraft2Env  # 环境不内联
    from mat.envs.starcraft2.Random_StarCraft2_Env import RandomStarCraft2Env

    def get_env_fn(rank):
        def init_env():
            if all_args.env_name == "StarCraft2":
                env = (
                    RandomStarCraft2Env(all_args, difficulty=str(all_args.difficulty))
                    if all_args.random_agent_order
                    else StarCraft2Env(all_args, difficulty=str(all_args.difficulty))
                )
            else:
                raise NotImplementedError("Can not support the " + all_args.env_name + " environment.")
            env.seed(all_args.seed + rank * 1000)
            return env

        return init_env

    if all_args.n_rollout_threads == 1:
        return ShareDummyVecEnv([get_env_fn(0)])
    return ShareSubprocVecEnv([get_env_fn(i) for i in range(all_args.n_rollout_threads)])


def make_eval_env(all_args):
    from mat.envs.starcraft2.StarCraft2_Env import StarCraft2Env  # 环境不内联
    from mat.envs.starcraft2.Random_StarCraft2_Env import RandomStarCraft2Env

    def get_env_fn(rank):
        def init_env():
            if all_args.env_name == "StarCraft2":
                env = (
                    RandomStarCraft2Env(all_args, difficulty=str(all_args.difficulty))
                    if all_args.random_agent_order
                    else StarCraft2Env(all_args, difficulty=str(all_args.difficulty))
                )
            else:
                raise NotImplementedError("Can not support the " + all_args.env_name + " environment.")
            env.seed(all_args.seed * 50000 + rank * 10000)
            return env

        return init_env

    if all_args.n_eval_rollout_threads == 1:
        return ShareDummyVecEnv([get_env_fn(0)])
    return ShareSubprocVecEnv([get_env_fn(i) for i in range(all_args.n_eval_rollout_threads)])


def _default_results_root() -> Path:
    # 让 one-file 脚本也输出到与原脚本一致的目录：mat/scripts/results/...
    # 原脚本：mat/scripts/train/train_smac.py -> 父目录 mat/scripts -> /results
    mat_dir = Path(__file__).resolve().parents[1]
    return mat_dir / "scripts" / "results"


def main(argv: Sequence[str]):
    parser = get_config()
    all_args = parse_args(list(argv), parser)

    # cuda
    if all_args.cuda and torch.cuda.is_available():
        print("choose to use gpu...")
        device = torch.device("cuda:0")
        torch.set_num_threads(all_args.n_training_threads)
        if all_args.cuda_deterministic:
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
    else:
        print("choose to use cpu...")
        device = torch.device("cpu")
        torch.set_num_threads(all_args.n_training_threads)

    run_dir = _default_results_root() / all_args.env_name / all_args.map_name / all_args.algorithm_name / all_args.experiment_name
    os.makedirs(str(run_dir), exist_ok=True)

    # 原实现 wandb 分支被禁用，这里沿用“非 wandb”分支的 run 号命名
    if not run_dir.exists():
        curr_run = "run1"
    else:
        exst_run_nums = [
            int(str(folder.name).split("run")[1]) for folder in run_dir.iterdir() if str(folder.name).startswith("run")
        ]
        curr_run = "run1" if len(exst_run_nums) == 0 else ("run%i" % (max(exst_run_nums) + 1))
    run_dir = run_dir / curr_run
    os.makedirs(str(run_dir), exist_ok=True)

    # TensorBoard 扁平目录：mat/tb_logs/<run_name>/
    mat_dir = Path(__file__).resolve().parents[1]
    tb_root = Path(all_args.tb_root_dir) if str(all_args.tb_root_dir).strip() else (mat_dir / "tb_logs")
    os.makedirs(str(tb_root), exist_ok=True)
    run_name = f"{all_args.env_name}_{all_args.map_name}_{all_args.algorithm_name}_{all_args.experiment_name}_seed{all_args.seed}_{curr_run}"
    tb_log_dir = tb_root / run_name
    os.makedirs(str(tb_log_dir), exist_ok=True)

    # setproctitle
    if setproctitle is not None:
        setproctitle.setproctitle(
            str(all_args.algorithm_name)
            + "-"
            + str(all_args.env_name)
            + "-"
            + str(all_args.experiment_name)
            + "@"
            + str(all_args.user_name)
        )

    # seed
    torch.manual_seed(all_args.seed)
    torch.cuda.manual_seed_all(all_args.seed)
    np.random.seed(all_args.seed)

    num_agents = get_map_params(all_args.map_name)["n_agents"]
    all_args.run_dir = run_dir

    envs = make_train_env(all_args)
    eval_envs = make_eval_env(all_args) if all_args.use_eval else None

    config = {
        "all_args": all_args,
        "envs": envs,
        "eval_envs": eval_envs,
        "num_agents": num_agents,
        "device": device,
        "run_dir": run_dir,
        "tb_log_dir": tb_log_dir,
    }

    runner = SMACRunner(config)
    runner.writter.add_text("run/meta", f"host={socket.gethostname()}\nrun_dir={run_dir}\ntb_log_dir={tb_log_dir}", 0)
    runner.writter.add_text("run/args", str(vars(all_args)), 0)

    runner.run()

    envs.close()
    if all_args.use_eval and eval_envs is not envs and eval_envs is not None:
        eval_envs.close()

    runner.writter.close()


if __name__ == "__main__":
    main(sys.argv[1:])

