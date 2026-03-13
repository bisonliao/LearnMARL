#!/usr/bin/env python3
"""
MAPPO (Multi-Agent PPO) 单文件实现，用于 SMAC/SC2。

目标：
- 严格对齐项目中的 MAPPO：ppo_learner + CentralVCritic + BasicMAC(pi_logits) + soft_policies，
  PPO clip loss、n-step V、old policy 算 ratio、多 epoch 更新。
- 单文件包含：配置、环境封装、ReplayBuffer（直白实现，无 scheme/groups）、
  Agent、Critic、MAC、Learner、Runner、训练/评测循环、TensorBoard。
- 不使用 Sacred；TensorBoard 上报规则与项目一致：key 不含 "/" 时写 stats/<key>。

约定：Replay Buffer 与 VDN/COMA 一致：固定 8 字段，EpisodeBatch + ReplayBuffer 直白实现。

运行示例（项目根目录）：
  python one_file_done/MAPPO.py --map_name 2s3z --t_max 5050000

仅评测：
  python one_file_done/MAPPO.py --evaluate --checkpoint_path results/models/<token> --load_step 0 --test_nepisode 20
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import datetime
import os
import random
import time
from dataclasses import dataclass
from types import SimpleNamespace as SN
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch as th
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical


# -----------------------------
# Utils
# -----------------------------


def set_seed(seed: int) -> None:
    """设置 python/numpy/torch 随机种子。"""
    random.seed(seed)
    np.random.seed(seed)
    th.manual_seed(seed)
    if th.cuda.is_available():
        th.cuda.manual_seed_all(seed)


class Logger:
    """轻量 Logger：TensorBoard 写入语义与项目一致，key 不含 '/' 时写 stats/<key>。"""

    def __init__(self):
        self.use_tb = False
        self.stats: Dict[str, List[Tuple[int, Any]]] = {}

    def setup_tb(self, directory_name: str) -> None:
        """初始化 tensorboard_logger。"""
        from tensorboard_logger import configure, log_value
        os.makedirs(directory_name, exist_ok=True)
        configure(directory_name)
        self.tb_logger = log_value
        self.use_tb = True
        print("*******************\nTensorboard logging dir:\n" + directory_name + "\n*******************")

    def log_stat(self, key: str, value: float, t_env: int) -> None:
        """记录一条标量并写 TensorBoard（若启用）。"""
        self.stats.setdefault(key, []).append((int(t_env), value))
        if self.use_tb:
            tb_key = key if "/" in key else f"stats/{key}"
            self.tb_logger(tb_key, value, int(t_env))

    def print_recent_stats(self) -> None:
        """打印最近统计到控制台。"""
        if not self.stats:
            return
        keys = sorted(self.stats.keys())
        lines = []
        for k in keys:
            vals = [x[1] for x in self.stats[k][-5:]]
            mean = float(np.mean([v.item() if hasattr(v, "item") else v for v in vals]))
            lines.append(f"{k:<25}{mean:>10.4f}")
        print("Recent Stats | " + " | ".join(lines[:6]))


# -----------------------------
# Running mean/std
# -----------------------------


class RunningMeanStd:
    """Running mean/std，用于 reward/return 标准化。"""

    def __init__(self, epsilon: float = 1e-4, shape: Tuple[int, ...] = (1,), device: str = "cpu"):
        self.mean = th.zeros(shape, dtype=th.float32, device=device)
        self.var = th.ones(shape, dtype=th.float32, device=device)
        self.count = float(epsilon)

    def update(self, x: th.Tensor) -> None:
        x = x.reshape(-1, x.size(-1))
        batch_mean = x.mean(dim=0)
        batch_var = x.var(dim=0)
        batch_count = x.shape[0]
        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        self.mean = self.mean + delta * batch_count / tot_count
        m2 = self.var * self.count + batch_var * batch_count + delta.square() * self.count * batch_count / tot_count
        self.var = m2 / tot_count
        self.count = float(tot_count)


# -----------------------------
# Config（MAPPO + SMAC，每项注释）
# -----------------------------


@dataclass
class Config:
    # --- 实验 / 随机 ---
    seed: int = 42  # 随机种子
    use_cuda: bool = True  # 是否使用 GPU
    local_results_path: str = "results"  # 结果根目录

    # --- 环境 (SMAC) ---
    env: str = "sc2"  # 环境名
    common_reward: bool = True  # MAPPO 支持 common reward
    map_name: str = "2s3z"  # SMAC 地图
    difficulty: str = "7"  # 敌方难度 1-7
    step_mul: int = 8  # 每个 env step 对应的 game step 数
    replay_dir: str = ""  # replay 保存目录
    replay_prefix: str = ""  # replay 文件名前缀
    game_version: Optional[str] = None  # SC2 版本；None 用默认
    continuing_episode: bool = False  # 是否启用 continuing episode
    move_amount: int = 2  # 每步移动距离
    obs_all_health: bool = True  # obs 是否包含所有单位血量
    obs_instead_of_state: bool = False  # 是否用 obs 拼 state
    obs_last_action_env: bool = False  # env.get_obs() 是否包含上一拍动作
    obs_own_health: bool = True  # obs 是否包含己方血量
    obs_pathing_grid: bool = False  # 是否包含路径网格
    obs_terrain_height: bool = False  # 是否包含地形高度
    obs_timestep_number: bool = False  # obs 是否包含时间步数
    reward_death_value: float = 10.0  # 击杀奖励
    reward_defeat: float = 0.0  # 失败奖励
    reward_negative_scale: float = 0.5  # 负奖励缩放
    reward_only_positive: bool = True  # 是否只给正奖励
    reward_scale: bool = True  # 是否缩放 reward
    reward_scale_rate: float = 20.0  # 缩放系数
    reward_sparse: bool = False  # 是否稀疏奖励
    reward_win: float = 200.0  # 胜利奖励
    state_last_action: bool = False  # state 是否包含上一拍动作
    state_timestep_number: bool = False  # state 是否包含时间步数
    heuristic_ai: bool = False  # 是否启发式 AI
    heuristic_rest: bool = False  # 启发式 AI 是否休息
    debug: bool = False  # SMAC debug

    # --- Runner / 循环 ---
    batch_size_run: int = 1  # 本实现用 EpisodeRunner，固定 1
    t_max: int = 5_050_000  # 训练总环境步数
    test_nepisode: int = 100  # 每次评测 episode 数
    test_interval: int = 50_000  # 评测间隔（环境步）
    log_interval: int = 50_000  # 控制台打印间隔（环境步）
    runner_log_interval: int = 10_000  # runner stats 上报间隔（环境步）
    learner_log_interval: int = 10_000  # learner stats 上报间隔（环境步）

    # --- On-policy 每批条数（不用 replay buffer，攒满即训、训完即弃）---
    buffer_cpu_only: bool = True  # 合并 batch 时若 True 先在 CPU 再 to(device)，省显存
    batch_size: int = 10  # 每批收集的 episode 数，与项目 mappo.yaml 一致；攒满即合并训练并丢弃

    # --- MAPPO 算法（对齐 mappo.yaml）---
    name: str = "mappo"  # 算法名（用于输出目录名）
    gamma: float = 0.99  # 折扣因子
    lr: float = 0.0003  # actor 与 critic 共用学习率
    grad_norm_clip: float = 10.0  # 梯度裁剪
    target_update_interval_or_tau: float = 0.01  # <=1: soft update 的 tau；>1: 每 N 步硬更新
    standardise_rewards: bool = True  # reward 标准化
    standardise_returns: bool = False  # return 标准化
    add_value_last_step: bool = True  # n-step 最后一步是否加 V(s_T)

    # --- Agent（RNN 输出 logits，soft_policies 采样）---
    agent_output_type: str = "pi_logits"  # agent 输出未归一化 logits
    hidden_dim: int = 128  # agent 与 critic 隐藏层维度（mappo 用 128）
    obs_agent_id: bool = True  # agent 输入是否拼 agent id
    obs_last_action: bool = False  # agent 输入是否拼上一拍动作 one-hot（mappo 为 False）
    use_rnn: bool = True  # 是否使用 GRU
    mask_before_softmax: bool = True  # softmax 前 mask 不可用动作

    # --- Critic（集中式 V(s)，cv_critic）---
    obs_individual_obs: bool = False  # critic 是否用每个 agent 的 obs
    q_nstep: int = 5  # n-step return 的 n
    entropy_coef: float = 0.001  # 策略熵系数
    epochs: int = 4  # 每批数据 PPO 更新 epoch 数
    eps_clip: float = 0.2  # PPO clip 范围

    # --- Save/Load/Eval ---
    save_model: bool = True  # 是否保存模型
    save_model_interval: int = 50_000  # 保存间隔（环境步）
    checkpoint_path: str = ""  # 评测/恢复训练的模型目录
    load_step: int = 0  # 从 checkpoint 选哪个 step 子目录加载；0 表示选最大
    evaluate: bool = False  # 是否仅评测并退出
    render: bool = False  # 评测时是否 render
    save_replay: bool = False  # 评测时是否保存 replay


# -----------------------------
# Environment wrapper（SMAC，step 返回 5 元组）
# -----------------------------


class SMACWrapper:
    """SMAC 环境封装：reset/step/get_state/get_obs/get_avail_actions/get_env_info。"""

    def __init__(self, cfg: Config):
        try:
            from smac.env import StarCraft2Env
        except Exception as e:
            raise RuntimeError("无法 import SMAC。请安装 smac 并配置 SC2PATH。") from e
        self.env = StarCraft2Env(
            map_name=cfg.map_name,
            seed=cfg.seed,
            continuing_episode=cfg.continuing_episode,
            difficulty=cfg.difficulty,
            game_version=cfg.game_version,
            step_mul=cfg.step_mul,
            replay_dir=cfg.replay_dir,
            replay_prefix=cfg.replay_prefix,
            move_amount=cfg.move_amount,
            obs_all_health=cfg.obs_all_health,
            obs_instead_of_state=cfg.obs_instead_of_state,
            obs_last_action=cfg.obs_last_action_env,
            obs_own_health=cfg.obs_own_health,
            obs_pathing_grid=cfg.obs_pathing_grid,
            obs_terrain_height=cfg.obs_terrain_height,
            obs_timestep_number=cfg.obs_timestep_number,
            reward_death_value=cfg.reward_death_value,
            reward_defeat=cfg.reward_defeat,
            reward_negative_scale=cfg.reward_negative_scale,
            reward_only_positive=cfg.reward_only_positive,
            reward_scale=cfg.reward_scale,
            reward_scale_rate=cfg.reward_scale_rate,
            reward_sparse=cfg.reward_sparse,
            reward_win=cfg.reward_win,
            state_last_action=cfg.state_last_action,
            state_timestep_number=cfg.state_timestep_number,
            heuristic_ai=cfg.heuristic_ai,
            heuristic_rest=cfg.heuristic_rest,
            debug=cfg.debug,
        )
        self.episode_limit = int(self.env.episode_limit)

    def reset(self, seed: Optional[int] = None, options: Optional[dict] = None):
        if seed is not None:
            self.env.seed(seed)
        obss, _ = self.env.reset()
        return obss, {}

    def step(self, actions: List[int]):
        """返回 (obss, reward, terminated, truncated, info)。"""
        reward, terminated, info = self.env.step(actions)
        obss = self.get_obs()
        return obss, reward, terminated, False, info

    def get_obs(self):
        return self.env.get_obs()

    def get_state(self):
        return self.env.get_state()

    def get_avail_actions(self):
        return self.env.get_avail_actions()

    def get_env_info(self):
        return self.env.get_env_info()

    def render(self):
        self.env.render()

    def close(self):
        self.env.close()

    def save_replay(self):
        self.env.save_replay()


# -----------------------------
# Replay Buffer：直白实现，无 scheme/groups，固定 8 字段
# EpisodeBatch（容器 (B,T,...)）+ ReplayBuffer（insert/sample）
# -----------------------------


class OneHot:
    """离散动作 id -> one-hot。"""

    def __init__(self, out_dim: int):
        self.out_dim = int(out_dim)

    def transform(self, tensor: th.Tensor) -> th.Tensor:
        y = tensor.new(*tensor.shape[:-1], self.out_dim).zero_()
        y.scatter_(-1, tensor.long(), 1)
        return y.float()


class EpisodeBatch:
    """
    一批 transition 数据，形状 (B, T, ...)。固定字段：state, obs, actions, actions_onehot, avail_actions, terminated, reward, filled。
    支持：update_step、get_field、slice_view_range、slice_view_time、copy_from、max_t_filled、to(device)。
    """

    def __init__(
        self,
        batch_size: int,
        max_seq_length: int,
        n_agents: int,
        n_actions: int,
        obs_shape: int,
        state_shape: int,
        device: str = "cpu",
        data=None,
    ):
        self.batch_size = int(batch_size)
        self.max_seq_length = int(max_seq_length)
        self.n_agents = int(n_agents)
        self.n_actions = int(n_actions)
        self.obs_shape = int(obs_shape)
        self.state_shape = int(state_shape)
        self.device = device
        if data is not None:
            self.data = data
        else:
            self.data = SN()
            self.data.transition_data = {}
            self.data.episode_data = {}
            self._alloc()

    def _alloc(self):
        B, T = self.batch_size, self.max_seq_length
        n_a, o_dim, s_dim, n_act = self.n_agents, self.obs_shape, self.state_shape, self.n_actions
        d = self.data.transition_data
        dev = self.device
        d["state"] = th.zeros((B, T, s_dim), dtype=th.float32, device=dev)
        d["obs"] = th.zeros((B, T, n_a, o_dim), dtype=th.float32, device=dev)
        d["actions"] = th.zeros((B, T, n_a, 1), dtype=th.long, device=dev)
        d["actions_onehot"] = th.zeros((B, T, n_a, n_act), dtype=th.float32, device=dev)
        d["avail_actions"] = th.zeros((B, T, n_a, n_act), dtype=th.int, device=dev)
        d["terminated"] = th.zeros((B, T, 1), dtype=th.uint8, device=dev)
        d["reward"] = th.zeros((B, T, 1), dtype=th.float32, device=dev)
        d["filled"] = th.zeros((B, T, 1), dtype=th.long, device=dev)

    def to(self, device: str):
        for k in self.data.transition_data:
            self.data.transition_data[k] = self.data.transition_data[k].to(device)
        for k in self.data.episode_data:
            self.data.episode_data[k] = self.data.episode_data[k].to(device)
        self.device = device

    def update_step(
        self,
        t: int,
        *,
        mark_filled: bool = True,
        state=None,
        obs=None,
        avail_actions=None,
        actions=None,
        terminated=None,
        reward=None,
    ):
        """往第 t 步写数据；写 actions 时自动写 actions_onehot。"""
        d = self.data.transition_data
        dev = self.device
        if mark_filled:
            d["filled"][:, t : t + 1] = 1
        if state is not None:
            v = state if isinstance(state, th.Tensor) else th.tensor(np.array(state), dtype=th.float32, device=dev)
            d["state"][:, t : t + 1] = v.view_as(d["state"][:, t : t + 1])
        if obs is not None:
            v = obs if isinstance(obs, th.Tensor) else th.tensor(np.array(obs), dtype=th.float32, device=dev)
            d["obs"][:, t : t + 1] = v.view_as(d["obs"][:, t : t + 1])
        if avail_actions is not None:
            v = avail_actions if isinstance(avail_actions, th.Tensor) else th.tensor(np.array(avail_actions), dtype=th.int, device=dev)
            d["avail_actions"][:, t : t + 1] = v.view_as(d["avail_actions"][:, t : t + 1])
        if actions is not None:
            v = actions if isinstance(actions, th.Tensor) else th.tensor(np.array(actions), dtype=th.long, device=dev)
            d["actions"][:, t : t + 1] = v.view_as(d["actions"][:, t : t + 1])
            d["actions_onehot"][:, t : t + 1] = OneHot(self.n_actions).transform(d["actions"][:, t : t + 1]).view_as(d["actions_onehot"][:, t : t + 1])
        if terminated is not None:
            v = terminated if isinstance(terminated, th.Tensor) else th.tensor(np.array(terminated), dtype=th.uint8, device=dev)
            d["terminated"][:, t : t + 1] = v.view_as(d["terminated"][:, t : t + 1])
        if reward is not None:
            v = reward if isinstance(reward, th.Tensor) else th.tensor(np.array(reward), dtype=th.float32, device=dev)
            d["reward"][:, t : t + 1] = v.view_as(d["reward"][:, t : t + 1])

    def copy_from(self, other: "EpisodeBatch", to_batch_start: int, to_batch_end: int):
        """把 other 的数据拷到本 batch 的 [to_batch_start:to_batch_end, :T]。"""
        n = other.batch_size
        T = other.max_seq_length
        assert to_batch_end - to_batch_start == n
        for k in self.data.transition_data:
            self.data.transition_data[k][to_batch_start:to_batch_end, :T] = other.data.transition_data[k][:n, :T].to(self.device)
        for k in self.data.episode_data:
            self.data.episode_data[k][to_batch_start:to_batch_end] = other.data.episode_data[k][:n].to(self.device)

    def get_field(self, key: str) -> th.Tensor:
        """按字段名取张量。"""
        if key in self.data.episode_data:
            return self.data.episode_data[key]
        if key in self.data.transition_data:
            return self.data.transition_data[key]
        raise ValueError(key)

    def slice_view(self, batch_sl, time_sl=None):
        if time_sl is None:
            time_sl = slice(None)
        batch_sl = slice(batch_sl, batch_sl + 1) if isinstance(batch_sl, int) else batch_sl
        time_sl = slice(time_sl, time_sl + 1) if isinstance(time_sl, int) else time_sl
        new_data = SN()
        new_data.transition_data = {k: v[batch_sl, time_sl] for k, v in self.data.transition_data.items()}
        new_data.episode_data = {k: v[batch_sl] for k, v in self.data.episode_data.items()}
        new_batch_size = self._get_num_items(batch_sl, self.batch_size)
        new_max_t = self._get_num_items(time_sl, self.max_seq_length)
        return EpisodeBatch(new_batch_size, new_max_t, self.n_agents, self.n_actions, self.obs_shape, self.state_shape, self.device, data=new_data)

    def slice_view_range(self, batch_start: int, batch_end: int) -> "EpisodeBatch":
        return self.slice_view(slice(batch_start, batch_end), None)

    def slice_view_time(self, time_end: int) -> "EpisodeBatch":
        return self.slice_view(slice(None), slice(0, time_end))

    def _get_num_items(self, idx, max_size: int) -> int:
        if isinstance(idx, (list, np.ndarray)):
            return len(idx)
        if isinstance(idx, slice):
            start, stop, step = idx.indices(max_size)
            return max(0, (stop - start + step - 1) // step)
        if isinstance(idx, int):
            return 1
        raise ValueError(idx)

    def max_t_filled(self) -> int:
        return int(th.sum(self.data.transition_data["filled"], 1).max(0)[0].item())


class ReplayBuffer:
    """大 buffer：容量 capacity 条 episode，insert_episode_batch、can_sample(n)、sample(n)->EpisodeBatch。"""

    def __init__(self, capacity: int, max_seq_length: int, n_agents: int, n_actions: int, obs_shape: int, state_shape: int, device: str = "cpu"):
        self._storage = EpisodeBatch(capacity, max_seq_length, n_agents, n_actions, obs_shape, state_shape, device)
        self.buffer_index = 0
        self.episodes_in_buffer = 0

    def insert_episode_batch(self, batch: EpisodeBatch) -> None:
        n = batch.batch_size
        if self.buffer_index + n <= self._storage.batch_size:
            self._storage.copy_from(batch, self.buffer_index, self.buffer_index + n)
            self.buffer_index += n
            self.episodes_in_buffer = max(self.episodes_in_buffer, self.buffer_index)
            self.buffer_index %= self._storage.batch_size
        else:
            left = self._storage.batch_size - self.buffer_index
            self.insert_episode_batch(batch.slice_view_range(0, left))
            self.insert_episode_batch(batch.slice_view_range(left, n))

    def can_sample(self, n: int) -> bool:
        return self.episodes_in_buffer >= int(n)

    def clear(self) -> None:
        """清空 buffer（PPO 等 on-policy：训完当前批后清空，下一批为全新收集）。"""
        self.buffer_index = 0
        self.episodes_in_buffer = 0

    def sample(self, n: int) -> EpisodeBatch:
        assert self.can_sample(n)
        if self.episodes_in_buffer == n:
            return self._storage.slice_view_range(0, n)
        ep_ids = np.random.choice(self.episodes_in_buffer, n, replace=False)
        return self._storage.slice_view(ep_ids)


# -----------------------------
# Agent：RNN 输出 logits（MAPPO 用 soft_policies 采样，learner 里 mask+softmax 得 pi）
# -----------------------------


class RNNAgent(nn.Module):
    """RNN Agent，输出未归一化 logits。输入 (B*n_agents, input_dim)，输出 (B*n_agents, n_actions)。"""

    def __init__(self, input_shape: int, args: SN):
        super().__init__()
        self.args = args
        self.fc1 = nn.Linear(input_shape, args.hidden_dim)
        if getattr(args, "use_rnn", True):
            self.rnn = nn.GRUCell(args.hidden_dim, args.hidden_dim)
        else:
            self.rnn = nn.Linear(args.hidden_dim, args.hidden_dim)
        self.fc2 = nn.Linear(args.hidden_dim, args.n_actions)

    def init_hidden(self) -> th.Tensor:
        return self.fc1.weight.new(1, self.args.hidden_dim).zero_()

    def forward(self, inputs: th.Tensor, hidden_state: th.Tensor) -> Tuple[th.Tensor, th.Tensor]:
        """inputs (B*A, input_dim), hidden_state (B*A, hidden_dim) -> logits (B*A, n_actions), new_hidden。"""
        x = F.relu(self.fc1(inputs))
        h_in = hidden_state.reshape(-1, self.args.hidden_dim)
        if getattr(self.args, "use_rnn", True):
            h = self.rnn(x, h_in)
        else:
            h = F.relu(self.rnn(x))
        logits = self.fc2(h)
        return logits, h


class SoftPoliciesSelector:
    """按策略概率采样：logits mask 后 softmax 再 Categorical 采样。"""

    def __init__(self, args: SN):
        self.args = args

    @th.no_grad()
    def select_action(self, agent_inputs: th.Tensor, avail_actions: th.Tensor, t_env: int, test_mode: bool = False) -> th.Tensor:
        logits = agent_inputs.clone().float()
        if getattr(self.args, "mask_before_softmax", True):
            logits[avail_actions == 0] = -1e10
        probs = F.softmax(logits, dim=-1)
        probs = probs * avail_actions.float()
        probs = probs / (probs.sum(dim=-1, keepdim=True).clamp(min=1e-10))
        m = Categorical(probs=probs.view(-1, probs.size(-1)))
        picked = m.sample().view(agent_inputs.size(0), agent_inputs.size(1))
        return picked.long()


# -----------------------------
# MAC：BasicMAC，forward 返回 logits（与项目 pi_logits 一致；learner 内再 mask+softmax 得 pi）
# -----------------------------


class BasicMAC:
    """多 agent 控制器，参数共享；forward 返回 logits (B, n_agents, n_actions)，select_actions 用 SoftPolicies 采样。"""

    def __init__(self, n_agents: int, n_actions: int, obs_shape: int, args: SN):
        self.n_agents = int(n_agents)
        self.args = args
        input_shape = int(obs_shape)
        if getattr(args, "obs_last_action", False):
            input_shape += int(n_actions)
        if getattr(args, "obs_agent_id", False):
            input_shape += int(n_agents)
        self.agent = RNNAgent(input_shape, args)
        self.action_selector = SoftPoliciesSelector(args)
        self.hidden_states: Optional[th.Tensor] = None

    def select_actions(self, ep_batch: EpisodeBatch, t_ep: int, t_env: int, bs=slice(None), test_mode: bool = False) -> th.Tensor:
        """当前步 t_ep 选动作，返回 (B, n_agents) action id。"""
        avail_actions = ep_batch.get_field("avail_actions")[:, t_ep]
        agent_outputs = self.forward(ep_batch, t_ep, test_mode=test_mode)
        return self.action_selector.select_action(agent_outputs[bs], avail_actions[bs], t_env, test_mode=test_mode)

    def forward(self, ep_batch: EpisodeBatch, t: int, test_mode: bool = False) -> th.Tensor:
        """返回当前步每个 agent 的 logits (B, n_agents, n_actions)。不做 softmax。"""
        agent_inputs = self._build_inputs(ep_batch, t)
        agent_outs, self.hidden_states = self.agent(agent_inputs, self.hidden_states)
        return agent_outs.view(ep_batch.batch_size, self.n_agents, -1)

    def init_hidden(self, batch_size: int) -> None:
        self.hidden_states = self.agent.init_hidden().unsqueeze(0).expand(batch_size, self.n_agents, -1)

    def parameters(self):
        return self.agent.parameters()

    def load_state(self, other_mac: "BasicMAC") -> None:
        self.agent.load_state_dict(other_mac.agent.state_dict())

    def cuda(self):
        self.agent.cuda()

    def save_models(self, path: str):
        th.save(self.agent.state_dict(), f"{path}/agent.th")

    def load_models(self, path: str):
        self.agent.load_state_dict(th.load(f"{path}/agent.th", map_location=lambda storage, loc: storage))

    def _build_inputs(self, batch: EpisodeBatch, t: int) -> th.Tensor:
        """从 batch 取第 t 步的 obs（及可选 last_action、agent_id），拼成 (B*n_agents, input_dim)。"""
        bs = batch.batch_size
        inputs = [batch.get_field("obs")[:, t]]
        if getattr(self.args, "obs_last_action", False):
            if t == 0:
                inputs.append(th.zeros_like(batch.get_field("actions_onehot")[:, t]))
            else:
                inputs.append(batch.get_field("actions_onehot")[:, t - 1])
        if getattr(self.args, "obs_agent_id", False):
            inputs.append(th.eye(self.n_agents, device=batch.device).unsqueeze(0).expand(bs, -1, -1))
        return th.cat([x.reshape(bs * self.n_agents, -1) for x in inputs], dim=1)


# -----------------------------
# Critic：CentralVCritic，集中式 V(s)，MLP 无 RNN
# -----------------------------


class CentralVCritic(nn.Module):
    """
    集中式价值网络：输入 state（+ 可选 obs、last_actions）、agent_id，输出每 agent 的 V，形状 (B, T, n_agents, 1)。
    与项目 cv_critic 一致，无 RNN。
    """

    def __init__(self, n_agents: int, n_actions: int, state_shape: int, obs_shape: int, args: SN):
        super().__init__()
        self.n_agents = n_agents
        self.n_actions = n_actions
        self.args = args
        input_dim = self._get_input_shape(state_shape, obs_shape)
        self.fc1 = nn.Linear(input_dim, args.hidden_dim)
        self.fc2 = nn.Linear(args.hidden_dim, args.hidden_dim)
        self.fc3 = nn.Linear(args.hidden_dim, 1)

    def _get_input_shape(self, state_shape: int, obs_shape: int) -> int:
        dim = state_shape  # state 复制到每 agent
        if getattr(self.args, "obs_individual_obs", False):
            dim += obs_shape * self.n_agents
        if getattr(self.args, "obs_last_action", False):
            dim += self.n_agents * self.n_actions
        dim += self.n_agents  # agent id
        return dim

    def forward(self, batch: EpisodeBatch, t=None) -> th.Tensor:
        """返回 V，形状 (B, max_t, n_agents, 1)。t=None 表示整段；t 为 int 表示单步。"""
        inputs = self._build_inputs(batch, t)  # (B, max_t, n_agents, input_dim)
        B, max_t, n_a, _ = inputs.shape
        x = inputs.reshape(-1, inputs.size(-1))
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        v = self.fc3(x).view(B, max_t, n_a, 1)
        return v

    def _build_inputs(self, batch: EpisodeBatch, t=None) -> th.Tensor:
        """构建 critic 输入：state 复制到每 agent、可选 obs/last_actions、agent_id。"""
        bs = batch.batch_size
        max_t = batch.max_seq_length if t is None else 1
        ts = slice(None) if t is None else slice(t, t + 1)
        n_a = self.n_agents
        dev = batch.device

        state = batch.get_field("state")[:, ts].unsqueeze(2).repeat(1, 1, n_a, 1)
        inputs_list = [state.reshape(bs, max_t, n_a, -1)]

        if getattr(self.args, "obs_individual_obs", False):
            obs = batch.get_field("obs")[:, ts].view(bs, max_t, -1).unsqueeze(2).repeat(1, 1, n_a, 1)
            inputs_list.append(obs)

        if getattr(self.args, "obs_last_action", False):
            if t is not None and t == 0:
                last_onehot = th.zeros_like(batch.get_field("actions_onehot")[:, 0:1]).view(bs, 1, 1, -1).repeat(1, 1, n_a, 1)
            elif t is not None:
                last_onehot = batch.get_field("actions_onehot")[:, t - 1 : t].view(bs, 1, 1, -1).repeat(1, 1, n_a, 1)
            else:
                last_onehot = th.cat([
                    th.zeros_like(batch.get_field("actions_onehot")[:, 0:1]),
                    batch.get_field("actions_onehot")[:, :-1],
                ], dim=1).view(bs, max_t, 1, -1).repeat(1, 1, n_a, 1)
            inputs_list.append(last_onehot.reshape(bs, max_t, n_a, -1))

        inputs_list.append(th.eye(n_a, device=dev).unsqueeze(0).unsqueeze(0).expand(bs, max_t, -1, -1))
        return th.cat(inputs_list, dim=-1)


# -----------------------------
# PPOLearner：old_mac 算 old_log_pi，多 epoch PPO clip + 熵，n-step V 训练 critic
# -----------------------------


class PPOLearner:
    """
    与项目 ppo_learner 一致：old_mac 用于 ratio 分母；每批数据多 epoch 更新 policy；
    train_critic_sequential 用 n-step return 训练 V；target_critic 软更新。
    """

    def __init__(self, mac: BasicMAC, critic: CentralVCritic, logger: Logger, args: SN):
        self.args = args
        self.n_agents = int(args.n_agents)
        self.n_actions = int(args.n_actions)
        self.logger = logger
        # PPO 的 old_pi / current_pi 有两种等价实现：
        # (1) 单网络：update 一开始用当前策略算一把 log π_old 存起来，多 epoch 里复用，只更新当前策略；
        # (2) 双网络：此处做法，old_mac 固定一份旧参数，每 epoch 用 old_mac 算 old_pi、mac 算 pi，update 末 old_mac.load_state(mac) 同步。
        # 两种在一次 update 内都是「old 固定、只对 current 求梯度」，算法等价；双网络显式区分、多占一份参数显存。
        # MARL下的mac通常就是对应单agent下的策略网络
        self.mac = mac
        self.old_mac = copy.deepcopy(mac)
        self.critic = critic
        self.target_critic = copy.deepcopy(critic)
        self.agent_optimiser = th.optim.Adam(mac.parameters(), lr=float(args.lr))
        self.critic_optimiser = th.optim.Adam(critic.parameters(), lr=float(args.lr))
        self.last_target_update_step = 0
        self.critic_training_steps = 0
        self.log_stats_t = -int(getattr(args, "learner_log_interval", 2000)) - 1

        device = "cuda" if getattr(args, "use_cuda", False) and th.cuda.is_available() else "cpu"
        if getattr(args, "standardise_returns", False):
            self.ret_ms = RunningMeanStd(shape=(self.n_agents,), device=device)
        else:
            self.ret_ms = None
        if getattr(args, "standardise_rewards", True):
            self.rew_ms = RunningMeanStd(shape=(1,), device=device)
        else:
            self.rew_ms = None

    def train(self, batch: EpisodeBatch, t_env: int, episode_num: int) -> None:
        """
        与项目 ppo_learner.train 一致。

        Shape 注释（B=batch_size, T=max_seq_length-1）：
        - rewards = batch.get_field("reward")[:, :-1]           -> (B, T, 1)
        - actions = batch.get_field("actions")[:, :-1]         -> (B, T, n_agents, 1)
        - terminated = batch.get_field("terminated")[:, :-1]    -> (B, T, 1)
        - mask = filled[:, :-1]，mask[:,1:] *= (1-terminated[:,:-1]) -> (B, T, 1)，再 repeat 成 (B, T, n_agents)
        - old_mac forward 得 old_pi (B, T, n_agents, n_actions)；old_pi_taken = gather(old_pi, actions) -> (B, T, n_agents)
        - 每 epoch：mac forward 得 logits -> mask+softmax 得 pi；train_critic_sequential 得 advantages (B, T, n_agents)
        - ratio = exp(log_pi_taken - old_log_pi_taken)；surr1/surr2 = ratio * adv / clip(ratio) * adv
        - pg_loss = -mean(min(surr1,surr2) + entropy_coef * entropy)；然后 old_mac.load_state(mac)
        """
        rewards = batch.get_field("reward")[:, :-1]  # (B, T, 1)
        actions = batch.get_field("actions")[:, :-1]  # (B, T, n_agents, 1)
        terminated = batch.get_field("terminated")[:, :-1].float()  # (B, T, 1)
        mask = batch.get_field("filled")[:, :-1].float()  # (B, T, 1)
        mask[:, 1:] = mask[:, 1:] * (1 - terminated[:, :-1])
        avail_actions = batch.get_field("avail_actions")[:, :-1]  # (B, T, n_agents, n_actions)

        if self.rew_ms is not None:
            self.rew_ms.update(rewards)
            rewards = (rewards - self.rew_ms.mean) / th.sqrt(self.rew_ms.var + 1e-8)

        if getattr(self.args, "common_reward", True):
            rewards = rewards.expand(-1, -1, self.n_agents)  # (B, T, n_agents)

        mask = mask.repeat(1, 1, self.n_agents)  # (B, T, n_agents)
        critic_mask = mask.clone()

        # -----------------------------------------------------------------------------
        # PPO Loss Functions (for Code Comments)
        # -----------------------------------------------------------------------------

        # 1. Common Variables
        # -----------------------------------------------------------------------------
        # log_prob      : current policy log probability log(pi_theta(a|s))
        # old_log_prob  : old policy log probability log(pi_theta_old(a|s)) (from buffer)
        # advantage     : advantage estimate A_t (usually via GAE)
        # value_pred    : current value network output V_theta(s)
        # value_target  : target value (R_t or GAE + V(s)), often detached
        # epsilon       : clip range (e.g., 0.2)
        # c1, c2        : coefficient for value loss and entropy bonus

        # --------------1、先求old_log_prob， 分好几步---------------------
        # old_mac 得到 old_log_prob，也就是动作分布 pi_theta_old(.|s)
        old_mac_out = []
        self.old_mac.init_hidden(batch.batch_size)
        for t in range(batch.max_seq_length - 1): # 因为RNN，所以一步一步的计算action的logits
            logits_t = self.old_mac.forward(batch, t)  # (B, n_agents, n_actions)
            old_mac_out.append(logits_t)
        old_mac_out = th.stack(old_mac_out, dim=1)  # (B, T, n_agents, n_actions)
        old_mac_out_masked = old_mac_out.clone()
        old_mac_out_masked[avail_actions == 0] = -1e10 # 非法动作的logits值极小，选中概率极小
        old_pi = F.softmax(old_mac_out_masked, dim=-1)  # (B, T, n_agents, n_actions)
        # 取具体动作的 概率值 pi_theta_old(a|s)
        old_pi_safe = old_pi.clone()
        old_pi_safe[mask == 0] = 1.0  # 避免 inplace 破坏计算图；仅用于 gather 时 log(1)=0
        old_pi_taken = th.gather(old_pi_safe, dim=3, index=actions).squeeze(3)  # (B, T, n_agents)
        # 求对数 log(pi_theta_old(a|s))。这一段都不需要梯度，因为不直接更新target_pi，所以后面在计算loss的时候会detach
        old_log_pi_taken = th.log(old_pi_taken + 1e-10)

        # ---------- 多 epoch PPO 更新 ----------
        for k in range(int(getattr(self.args, "epochs", 4))):
            #------------- 求当前策略网络的log_prob的工程------------------------------
            # 先计算 logits
            mac_out = []
            self.mac.init_hidden(batch.batch_size)
            for t in range(batch.max_seq_length - 1):
                logits_t = self.mac.forward(batch, t)
                mac_out.append(logits_t)
            mac_out = th.stack(mac_out, dim=1)  # (B, T, n_agents, n_actions)
            mac_out_masked = mac_out.clone()
            mac_out_masked[avail_actions == 0] = -1e10
            # 用softmax转换为概率值pi_theta(.|s)
            pi = F.softmax(mac_out_masked, dim=-1)  # (B, T, n_agents, n_actions)，参与梯度
            pi_safe = pi.clone()
            pi_safe[mask == 0] = 1.0  # 副本上 mask，避免 inplace 破坏计算图

            # 训练 critic 并返回 advantages（此处为 n-step TD error，传统 PPO 常用 GAE，此处实现有差异）
            advantages, critic_train_stats = self._train_critic_sequential(
                self.critic, self.target_critic, batch, rewards, critic_mask
            )
            advantages = advantages.detach()  # (B, T, n_agents)
            # 按 batch 归一化 advantage，避免单批尺度过大导致策略崩溃（后期胜率陡跌的常见原因）
            adv_mean = (advantages * mask).sum() / mask.sum().clamp(min=1)
            adv_std = ((advantages - adv_mean).pow(2) * mask).sum().clamp(min=1e-8).sqrt() / mask.sum().clamp(min=1).sqrt()
            advantages = (advantages - adv_mean) / (adv_std + 1e-8)

            # 得到具体动作的概率值 pi_theta(a|s)
            pi_taken = th.gather(pi_safe, dim=3, index=actions).squeeze(3)  # (B, T, n_agents)
            # 求得log( pi_theta(a|s) ), 即log_prob
            log_pi_taken = th.log(pi_taken + 1e-10)

            #------------------ Calculate probability ratio and clip---------------
            ratios = th.exp(log_pi_taken - old_log_pi_taken.detach())
            surr1 = ratios * advantages
            surr2 = th.clamp(ratios, 1 - self.args.eps_clip, 1 + self.args.eps_clip) * advantages

            entropy = -th.sum(pi * th.log(pi + 1e-10), dim=-1)  # (B, T, n_agents)
            pg_loss = -(th.min(surr1, surr2) + float(self.args.entropy_coef) * entropy) * mask
            pg_loss = pg_loss.sum() / mask.sum().clamp(min=1)

            self.agent_optimiser.zero_grad()
            pg_loss.backward()
            grad_norm = th.nn.utils.clip_grad_norm_(self.mac.parameters(), float(self.args.grad_norm_clip))
            self.agent_optimiser.step()

        self.old_mac.load_state(self.mac) #及时更新old_pi

        self.critic_training_steps += 1
        # 标准 PPO / MAPPO 论文并未要求 target_critic；本实现与 epymarl 原项目 src/learners/ppo_learner.py 一致，
        # 都用了 target_critic：n-step return 的 bootstrap 用 V_target(s')，只对 online critic 做梯度更新，
        # target 周期性硬/软同步，相当于 DQN 的目标网络思路。
        tau_or_interval = float(getattr(self.args, "target_update_interval_or_tau", 0.01))
        if tau_or_interval > 1.0 and (self.critic_training_steps - self.last_target_update_step) / tau_or_interval >= 1.0:
            self._update_targets_hard()
            self.last_target_update_step = self.critic_training_steps
        elif tau_or_interval <= 1.0:
            self._update_targets_soft(tau_or_interval)

        if t_env - self.log_stats_t >= int(getattr(self.args, "learner_log_interval", 2000)):
            n_ts = len(critic_train_stats["critic_loss"])
            for key in ["critic_loss", "critic_grad_norm", "td_error_abs", "q_taken_mean", "target_mean"]:
                self.logger.log_stat(key, sum(critic_train_stats[key]) / n_ts, t_env)
            self.logger.log_stat("advantage_mean", (advantages * mask).sum().item() / mask.sum().clamp(min=1).item(), t_env)
            self.logger.log_stat("pg_loss", pg_loss.item(), t_env)
            self.logger.log_stat("agent_grad_norm", grad_norm.item() if isinstance(grad_norm, th.Tensor) else grad_norm, t_env)
            self.logger.log_stat("pi_max", (pi.max(dim=-1)[0] * mask).sum().item() / mask.sum().clamp(min=1).item(), t_env)
            self.log_stats_t = t_env

    def _train_critic_sequential(self, critic: CentralVCritic, target_critic: CentralVCritic, batch: EpisodeBatch, rewards: th.Tensor, mask: th.Tensor) -> Tuple[th.Tensor, Dict[str, List[float]]]:
        """用 n-step return 训练 V；返回 advantages (B, T, n_agents) 与 log 字典。"""
        with th.no_grad():
            target_vals = target_critic(batch)  # (B, T+1, n_agents, 1)
            target_vals = target_vals.squeeze(3)  # (B, T+1, n_agents)

        if self.ret_ms is not None:
            target_vals = target_vals * th.sqrt(self.ret_ms.var + 1e-8) + self.ret_ms.mean
        target_returns = self._nstep_returns(rewards, mask, target_vals, getattr(self.args, "q_nstep", 5))  # (B, T, n_agents)
        if self.ret_ms is not None:
            self.ret_ms.update(target_returns)
            target_returns = (target_returns - self.ret_ms.mean) / th.sqrt(self.ret_ms.var + 1e-8)

        v = critic(batch)[:, :-1].squeeze(3)  # (B, T, n_agents)
        td_error = target_returns.detach() - v
        masked_td_error = td_error * mask
        loss = (masked_td_error ** 2).sum() / mask.sum().clamp(min=1)

        self.critic_optimiser.zero_grad()
        loss.backward()
        grad_norm = th.nn.utils.clip_grad_norm_(self.critic.parameters(), float(self.args.grad_norm_clip))
        self.critic_optimiser.step()

        log = {
            "critic_loss": [loss.item()],
            "critic_grad_norm": [grad_norm.item() if isinstance(grad_norm, th.Tensor) else grad_norm],
            "td_error_abs": [(masked_td_error.abs().sum() / mask.sum().clamp(min=1)).item()],
            "q_taken_mean": [(v * mask).sum().item() / (mask.sum() * self.n_agents).clamp(min=1).item()],
            "target_mean": [(target_returns * mask).sum().item() / (mask.sum() * self.n_agents).clamp(min=1).item()],
        }
        return masked_td_error, log

    def _nstep_returns(self, rewards: th.Tensor, mask: th.Tensor, values: th.Tensor, nsteps: int) -> th.Tensor:
        """rewards (B, T, n_agents), mask (B, T, n_agents), values (B, T+1, n_agents)。返回 (B, T, n_agents)。"""
        T = rewards.size(1)
        nstep_values = th.zeros_like(values[:, :-1])
        for t_start in range(T):
            nstep_t = th.zeros_like(values[:, 0])
            for step in range(nsteps + 1):
                t = t_start + step
                if t >= T:
                    break
                if step == nsteps:
                    nstep_t += (self.args.gamma ** step) * values[:, t] * mask[:, t]
                elif t == T - 1 and getattr(self.args, "add_value_last_step", True):
                    nstep_t += (self.args.gamma ** step) * rewards[:, t] * mask[:, t]
                    nstep_t += (self.args.gamma ** (step + 1)) * values[:, t + 1]
                else:
                    nstep_t += (self.args.gamma ** step) * rewards[:, t] * mask[:, t]
            nstep_values[:, t_start, :] = nstep_t
        return nstep_values

    def _update_targets_hard(self):
        self.target_critic.load_state_dict(self.critic.state_dict())

    def _update_targets_soft(self, tau: float):
        for tp, p in zip(self.target_critic.parameters(), self.critic.parameters()):
            tp.data.copy_(tp.data * (1.0 - tau) + p.data * tau)

    def cuda(self):
        self.old_mac.cuda()
        self.mac.cuda()
        self.critic.cuda()
        self.target_critic.cuda()

    def save_models(self, path: str):
        os.makedirs(path, exist_ok=True)
        self.mac.save_models(path)
        th.save(self.critic.state_dict(), f"{path}/critic.th")
        th.save(self.agent_optimiser.state_dict(), f"{path}/agent_opt.th")
        th.save(self.critic_optimiser.state_dict(), f"{path}/critic_opt.th")

    def load_models(self, path: str):
        self.mac.load_models(path)
        self.old_mac.load_state(self.mac)  # 与项目一致：不单独存 old_mac，加载后与 mac 同步
        self.critic.load_state_dict(th.load(f"{path}/critic.th", map_location=lambda s, l: s))
        self.target_critic.load_state_dict(self.critic.state_dict())
        self.agent_optimiser.load_state_dict(th.load(f"{path}/agent_opt.th", map_location=lambda s, l: s))
        self.critic_optimiser.load_state_dict(th.load(f"{path}/critic_opt.th", map_location=lambda s, l: s))


# -----------------------------
# Episode Runner（收集一条 episode 到 EpisodeBatch，上报 runner 统计）
# -----------------------------


class EpisodeRunner:
    """收集一条 episode 到 EpisodeBatch，并上报 runner 统计。"""

    def __init__(self, args: SN, logger: Logger, env: SMACWrapper):
        self.args = args
        self.logger = logger
        self.batch_size = int(getattr(args, "batch_size_run", 1))
        assert self.batch_size == 1
        self.env = env
        self.episode_limit = int(self.env.episode_limit)
        self.t = 0
        self.t_env = 0
        self.train_returns: List[float] = []
        self.test_returns: List[float] = []
        self.train_stats: Dict[str, float] = {}
        self.test_stats: Dict[str, float] = {}
        self.log_train_stats_t = -1000000

    def setup(self, n_agents: int, n_actions: int, obs_shape: int, state_shape: int, mac: BasicMAC):
        """注入维度与 mac，构造 new_batch 工厂。"""
        self.new_batch = lambda: EpisodeBatch(
            1, self.episode_limit + 1,
            n_agents, n_actions, obs_shape, state_shape,
            device=getattr(self.args, "device", "cpu"),
        )
        self.mac = mac

    def get_env_info(self):
        return self.env.get_env_info()

    def save_replay(self):
        self.env.save_replay()

    def close_env(self):
        self.env.close()

    def reset(self):
        self.batch = self.new_batch()
        self.env.reset()
        self.t = 0

    def run(self, test_mode: bool = False) -> EpisodeBatch:
        """跑一条 episode，返回 EpisodeBatch（batch_size=1）。"""
        self.reset()
        terminated = False
        episode_return = 0.0
        self.mac.init_hidden(self.batch_size)
        # 游戏结束后再调用 get_state/get_obs/get_avail 可能触发 "Game has already ended"，故在终止当步立即缓存 s_T
        last_state = None
        last_obs = None
        last_avail = None

        while not terminated:
            self.batch.update_step(
                self.t,
                state=[self.env.get_state()],
                obs=[self.env.get_obs()],
                avail_actions=[self.env.get_avail_actions()],
            )
            actions = self.mac.select_actions(self.batch, t_ep=self.t, t_env=self.t_env, test_mode=test_mode)
            _, reward, terminated_env, truncated, env_info = self.env.step(actions[0].tolist())
            terminated = bool(terminated_env or truncated)
            if test_mode and getattr(self.args, "render", False):
                self.env.render()
            episode_return += float(reward)
            self.batch.update_step(
                self.t,
                mark_filled=False,
                actions=actions,
                terminated=[(terminated != bool(env_info.get("episode_limit", False)),)],
                reward=[(float(reward),)],
            )
            if terminated:
                try:
                    last_state = self.env.get_state()
                    last_obs = self.env.get_obs()
                    last_avail = self.env.get_avail_actions()
                except Exception:
                    last_state = np.zeros((self.batch.state_shape,), dtype=np.float32)
                    last_obs = np.zeros((self.batch.n_agents, self.batch.obs_shape), dtype=np.float32)
                    last_avail = np.zeros((self.batch.n_agents, self.batch.n_actions), dtype=np.int32)
            self.t += 1

        if last_state is not None:
            self.batch.update_step(
                self.t,
                mark_filled=False,
                state=[last_state],
                obs=[last_obs],
                avail_actions=[last_avail],
            )
        else:
            self.batch.update_step(
                self.t,
                mark_filled=False,
                state=[np.zeros((self.batch.state_shape,), dtype=np.float32)],
                obs=[np.zeros((self.batch.n_agents, self.batch.obs_shape), dtype=np.float32)],
                avail_actions=[np.zeros((self.batch.n_agents, self.batch.n_actions), dtype=np.int32)],
            )

        cur_stats = self.test_stats if test_mode else self.train_stats
        cur_returns = self.test_returns if test_mode else self.train_returns
        cur_stats.update({k: cur_stats.get(k, 0.0) + float(env_info.get(k, 0.0)) for k in set(cur_stats) | set(env_info)})
        cur_stats["n_episodes"] = 1 + cur_stats.get("n_episodes", 0)
        cur_stats["ep_length"] = self.t + cur_stats.get("ep_length", 0)
        if not test_mode:
            self.t_env += self.t
        cur_returns.append(episode_return)

        log_prefix = "test_" if test_mode else ""
        if test_mode and (len(self.test_returns) == int(getattr(self.args, "test_nepisode", 20))):
            self._log(cur_returns, cur_stats, log_prefix)
        elif self.t_env - self.log_train_stats_t >= int(getattr(self.args, "runner_log_interval", 2000)):
            self._log(cur_returns, cur_stats, log_prefix)
            self.log_train_stats_t = self.t_env

        return self.batch

    def _log(self, returns: List[float], stats: Dict[str, float], prefix: str) -> None:
        self.logger.log_stat(prefix + "return_mean", float(np.mean(returns)), self.t_env)
        self.logger.log_stat(prefix + "return_std", float(np.std(returns)), self.t_env)
        returns.clear()
        for k, v in list(stats.items()):
            if k == "n_episodes":
                continue
            self.logger.log_stat(prefix + k + "_mean", float(v) / float(stats["n_episodes"]), self.t_env)
        stats.clear()


# -----------------------------
# 训练 / 评测入口
# -----------------------------


def build_args_from_config(cfg: Config) -> SN:
    """把 Config 转成 SN，供 MAC/Learner/Runner 使用。"""
    d = dataclasses.asdict(cfg)
    d["use_cuda"] = bool(cfg.use_cuda and th.cuda.is_available())
    d["device"] = "cuda" if d["use_cuda"] else "cpu"
    return SN(**d)


def pick_checkpoint_subdir(checkpoint_root: str, load_step: int) -> Optional[str]:
    """从 checkpoint 目录中选取指定 step 的子目录；load_step=0 表示取最大 step。"""
    if not checkpoint_root or not os.path.isdir(checkpoint_root):
        return None
    timesteps = [int(n) for n in os.listdir(checkpoint_root) if n.isdigit() and os.path.isdir(os.path.join(checkpoint_root, n))]
    if not timesteps:
        return None
    if load_step == 0:
        return os.path.join(checkpoint_root, str(max(timesteps)))
    return os.path.join(checkpoint_root, str(min(timesteps, key=lambda x: abs(x - load_step))))


def evaluate_sequential(args: SN, runner: EpisodeRunner) -> None:
    """跑 test_nepisode 条 test episode，可选 save_replay。"""
    for _ in range(int(getattr(args, "test_nepisode", 20))):
        runner.run(test_mode=True)
    if getattr(args, "save_replay", False):
        runner.save_replay()
    runner.close_env()


def train_sequential(cfg: Config) -> None:
    """初始化 env/runner/buffer/mac/critic/learner，循环训练并定期评测/保存。"""
    args = build_args_from_config(cfg)
    set_seed(cfg.seed)

    logger = Logger()
    unique_token = f"{cfg.name}_seed{cfg.seed}_{cfg.map_name}_{datetime.datetime.now()}"
    args.unique_token = unique_token
    tb_exp_dir = os.path.join(cfg.local_results_path, "tb_logs", unique_token)
    logger.setup_tb(tb_exp_dir)

    env = SMACWrapper(cfg)
    runner = EpisodeRunner(args=args, logger=logger, env=env)
    env_info = runner.get_env_info()
    n_agents = int(env_info["n_agents"])
    n_actions = int(env_info["n_actions"])
    obs_shape = int(env_info["obs_shape"])
    state_shape = int(env_info["state_shape"])
    episode_limit = int(env_info["episode_limit"])
    args.n_agents = n_agents
    args.n_actions = n_actions
    args.state_shape = state_shape

    # 真 on-policy：不用 replay buffer，攒满 batch_size 条即合并成一批训练并丢弃
    onpolicy_list: List[EpisodeBatch] = []
    batch_size = int(args.batch_size)
    train_device = str(args.device)
    train_batch_device = "cpu" if getattr(args, "buffer_cpu_only", True) else train_device

    mac = BasicMAC(n_agents, n_actions, obs_shape, args)
    runner.setup(n_agents=n_agents, n_actions=n_actions, obs_shape=obs_shape, state_shape=state_shape, mac=mac)
    critic = CentralVCritic(n_agents, n_actions, state_shape, obs_shape, args)
    learner = PPOLearner(mac, critic, logger, args)

    if args.device == "cuda":
        learner.cuda()

    if cfg.checkpoint_path:
        model_path = pick_checkpoint_subdir(cfg.checkpoint_path, int(cfg.load_step))
        if model_path:
            print(f"[load] {model_path}")
            learner.load_models(model_path)
            runner.t_env = int(os.path.basename(model_path))
            if cfg.evaluate or getattr(cfg, "save_replay", False):
                runner.log_train_stats_t = runner.t_env
                evaluate_sequential(args, runner)
                logger.log_stat("episode", runner.t_env, runner.t_env)
                logger.print_recent_stats()
                print("[done] evaluation finished")
                return

    episode = 0
    last_test_T = -int(getattr(args, "test_interval", 50000)) - 1
    model_save_time = 0

    print(f"[start] device={args.device} map={cfg.map_name} n_agents={n_agents} n_actions={n_actions} t_max={cfg.t_max}")
    print(f"[tb] {tb_exp_dir}")

    while runner.t_env <= int(args.t_max):
        episode_batch = runner.run(test_mode=False)
        onpolicy_list.append(episode_batch)

        if len(onpolicy_list) == batch_size:
            # 把onpolicy_list里的多条EpisodeBatch合并成一个大的EpisodeBatch,即merged里
            # 并调用learner.train()进行训练
            merged = EpisodeBatch(
                batch_size, episode_limit + 1,
                n_agents, n_actions, obs_shape, state_shape,
                device=train_batch_device,
            )
            for i, one_ep in enumerate(onpolicy_list):
                merged.copy_from(one_ep, i, i + 1)
            max_ep_t = merged.max_t_filled()
            merged = merged.slice_view_time(int(max_ep_t))
            if merged.device != train_device:
                merged.to(train_device)
            learner.train(merged, runner.t_env, episode)
            onpolicy_list = []

        if (runner.t_env - last_test_T) / float(getattr(args, "test_interval", 50000)) >= 1.0:
            last_test_T = runner.t_env
            n_test = max(1, int(getattr(args, "test_nepisode", 20)) // runner.batch_size)
            for _ in range(n_test):
                runner.run(test_mode=True)

        if getattr(cfg, "save_model", True) and (runner.t_env - model_save_time >= int(getattr(args, "save_model_interval", 50000)) or model_save_time == 0):
            model_save_time = runner.t_env
            save_path = os.path.join(cfg.local_results_path, "models", unique_token, str(runner.t_env))
            print(f"[save] {save_path}")
            learner.save_models(save_path)

        if runner.t_env % int(getattr(args, "log_interval", 2000)) == 0:
            logger.print_recent_stats()

        episode += getattr(args, "batch_size_run", 1)

    runner.close_env()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--map_name", type=str, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--t_max", type=int, default=None)
    p.add_argument("--evaluate", action="store_true")
    p.add_argument("--checkpoint_path", type=str, default="")
    p.add_argument("--load_step", type=int, default=0)
    p.add_argument("--test_nepisode", type=int, default=None)
    p.add_argument("--render", action="store_true")
    p.add_argument("--save_replay", action="store_true")
    return p.parse_args()


def main() -> None:
    args_cli = parse_args()
    cfg = Config()
    if args_cli.map_name is not None:
        cfg.map_name = args_cli.map_name
    if args_cli.seed is not None:
        cfg.seed = args_cli.seed
    if args_cli.t_max is not None:
        cfg.t_max = args_cli.t_max
    if args_cli.test_nepisode is not None:
        cfg.test_nepisode = args_cli.test_nepisode
    cfg.evaluate = bool(args_cli.evaluate)
    cfg.checkpoint_path = str(args_cli.checkpoint_path or "")
    cfg.load_step = int(args_cli.load_step)
    cfg.render = bool(args_cli.render)
    cfg.save_replay = bool(args_cli.save_replay)
    train_sequential(cfg)


if __name__ == "__main__":
    main()
