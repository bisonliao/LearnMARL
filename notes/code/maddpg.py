#!/usr/bin/env python3
"""
MADDPG (single-file, no Sacred) for SMAC/SC2.

================================================================================
关键函数/类的调用关系（自上而下为「谁调谁」）
================================================================================

  main()
  ├── set_seed, Config
  ├── [若 --evaluate]
  │   ├── make_smac_env() -> env
  │   ├── MADDPGMAC(), MADDPGCritic(), MADDPGLearner()
  │   ├── load_checkpoint(learner)
  │   ├── EpisodeRunner()
  │   └── evaluate() -> stats
  │         └── runner.run_episode(mac, ...)  [循环 n_eval 次]
  │               ├── mac.init_hidden()
  │               ├── mac.select_actions() -> actions
  │               │     ├── mac.forward(batch, t) -> logits
  │               │     │     ├── _build_inputs()
  │               │     │     └── self.agent (ActorRNN)(x, h) -> logits, h
  │               │     └── gumbel_softmax(logits, hard=True)
  │               └── env.reset(), env.step(), env.get_obs(), get_state(), get_avail_actions()
  │
  └── train(cfg, args)
        ├── make_smac_env() -> env
        ├── MADDPGMAC(cfg, ...)        # 内部含 ActorRNN (self.agent)
        ├── MADDPGCritic(cfg, ...)
        ├── MADDPGLearner(cfg, mac, critic, ...)  # 含 target_mac, target_critic, rew_ms (RunningMeanStd)
        ├── EpisodeRunner(env, cfg, ...)
        ├── EpisodeReplayBuffer(...)
        ├── [可选] load_checkpoint(learner)
        └── while runner.t_env < t_max:
              ├── ep = runner.run_episode(mac, ...)   # 同上 run_episode 调用链
              ├── buffer.insert(ep)
              ├── batch = buffer.sample(...)
              ├── learner.train_batch(batch, ...) -> stats
              │     ├── rew_ms.update() / standardise rewards
              │     ├── _build_critic_inputs(batch) -> critic_inputs
              │     ├── critic(critic_inputs, actions), target_critic(...)
              │     ├── target_mac.init_hidden(); target_mac.target_actions(batch, t) -> onehot
              │     │     └── target_mac.forward() -> onehot_from_logits(logits)
              │     ├── mac.forward(batch, t) [循环 t]; gumbel_softmax(pi, hard=True)
              │     └── _update_targets_hard() / _update_targets_soft()
              ├── [周期] evaluate(); save_checkpoint(); tb.add_scalar(...)
              └── runner.close(), tb.close()

  数据/依赖：
  - Episode: 由 EpisodeRunner.run_episode 返回，供 buffer.insert
  - EpisodeReplayBuffer.sample -> batch (dict)，供 learner.train_batch
  - Config: 贯穿 env/mac/critic/learner/runner
  - to_device(): buffer.sample、train_batch 内对 tensor 上 device

================================================================================

目标：对齐本项目现有 `maddpg + sc2` 的**超参数**与**训练方式**，但去掉 Sacred 等“框架式胶水”，
让代码一眼能读懂、易维护、易改动。

本文件主要对齐的来源（仓库内）：
- `src/config/algs/maddpg.yaml`
- `src/config/envs/sc2.yaml`
- `src/controllers/maddpg_controller.py`
- `src/learners/maddpg_learner.py`
- `src/modules/critics/maddpg.py`

奖励说明（与 QMIX 的对比）：
  - 环境层：SMAC step() 只返回一个标量 r（团队奖励），无 per-agent 接口；QMIX 与 MADDPG 用的同一套 env。
  - QMIX：reward 始终为 (B,T,1)，直接用于 Q_tot 的 TD target，即“团队共同奖励”。
  - MADDPG：配置 common_reward=True 时，buffer 存 (1,) 同一份团队奖励，learner 里 expand 成 (B,T,A,1) 以适配 critic 的 (b,t,a) 维，数值仍是同一团队奖励；若 common_reward=False 则需环境提供 (n_agents,) 的 reward（SMAC 不提供，故 SC2 下用 True）。

运行示例（在项目根目录）：
  python one_file_done/maddpg.py --map_name 2s3z --t_max 2050000

仅评测（加载 checkpoint）：
  python one_file_done/maddpg.py --map_name 2s3z --evaluate \
      --checkpoint_path /abs/path/to/t_env_xxx.pt --test_nepisode 20 --render

说明：
- 环境依赖 SMAC: `from smac.env import StarCraft2Env`
- 训练会使用 GPU（若可用）
- TensorBoard 通过 `tensorboard_logger` 写入（与项目一致，避免额外安装 torch/tensorboard）
"""

from __future__ import annotations

import argparse
import dataclasses
import os
import random
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch as th
import torch.nn as nn
import torch.nn.functional as F


# -----------------------------
# Utils
# -----------------------------


def set_seed(seed: int) -> None:
    """设置 python / numpy / torch 的随机种子，保证可复现（尽量）。"""
    random.seed(seed)
    np.random.seed(seed)
    th.manual_seed(seed)
    if th.cuda.is_available():
        th.cuda.manual_seed_all(seed)


def now_str() -> str:
    """返回形如 20260303-160755 的时间戳字符串，用于输出目录命名。"""
    return time.strftime("%Y%m%d-%H%M%S")


def to_device(x: th.Tensor, device: th.device) -> th.Tensor:
    """把 tensor 移动到 device（保持非阻塞拷贝）。"""
    return x.to(device, non_blocking=True)


class RunningMeanStd:
    """
    Running mean/std，用于 reward/return 的标准化（对齐 `src/components/standarize_stream.py`）。

    MADDPG 配置中默认 `standardise_rewards: True`，因此会使用该类。
    """

    def __init__(self, shape: Tuple[int, ...] = (1,), device: str = "cpu", epsilon: float = 1e-4):
        self.mean = th.zeros(shape, dtype=th.float32, device=device)
        self.var = th.ones(shape, dtype=th.float32, device=device)
        self.count = float(epsilon)

    def update(self, x: th.Tensor) -> None:
        """用一批样本 x 更新 mean/var。x 最后一维应为 feature 维。"""
        x = x.reshape(-1, x.size(-1))
        batch_mean = x.mean(dim=0)
        batch_var = x.var(dim=0)
        n = x.shape[0]
        self._update_from_moments(batch_mean, batch_var, n)

    def _update_from_moments(self, batch_mean: th.Tensor, batch_var: th.Tensor, batch_count: int) -> None:
        """并行方差更新公式（Welford/parallel algorithm）。"""
        delta = batch_mean - self.mean
        tot = self.count + batch_count
        new_mean = self.mean + delta * batch_count / tot
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + delta.square() * self.count * batch_count / tot
        new_var = (m2 / tot).clamp(min=1e-8)
        self.mean = new_mean
        self.var = new_var
        self.count = float(tot)


# -----------------------------
# Config
# -----------------------------


@dataclass
class Config:
    # --- Experiment ---
    seed: int = 42  # 随机种子
    device: str = "cuda"  # "cuda" / "cpu"；cuda 不可用时会自动回退到 cpu

    # --- SMAC / SC2 env（对齐 src/config/envs/sc2.yaml）---
    map_name: str = "2s3z"  # SMAC 地图名；本任务默认 2s3z
    difficulty: str = "7"  # 敌方 AI 难度 1–7
    step_mul: int = 8  # 每一步对应游戏内多少 game step
    replay_dir: str = ""  # replay 保存目录；空则用默认
    replay_prefix: str = ""  # replay 前缀
    game_version: Optional[str] = None  # 指定 SC2 版本；None 用默认
    continuing_episode: bool = False  # 是否连续 episode
    # 观测开关（env 侧）
    obs_all_health: bool = True  # 是否包含视野内所有单位血量
    obs_own_health: bool = True  # 是否包含己方单位血量
    obs_last_action: bool = False  # env 是否在 obs 里包含上一拍动作（maddpg.yaml: False）
    obs_pathing_grid: bool = False  # 是否包含路径可行走格子信息
    obs_terrain_height: bool = False  # 是否包含地形高度
    obs_timestep_number: bool = False  # obs 是否包含当前步数
    obs_instead_of_state: bool = False  # 若 True，用 obs 拼成 state
    state_last_action: bool = False  # state 是否包含上一拍动作
    state_timestep_number: bool = False  # state 是否包含步数
    move_amount: int = 2  # 每步移动格子数
    heuristic_ai: bool = False  # 是否启用启发式 AI
    heuristic_rest: bool = False  # 启发式 AI 是否休息
    debug: bool = False  # SMAC debug 输出

    # 奖励 shaping（对齐 src/config/envs/sc2.yaml）
    reward_only_positive: bool = True  # 只给正奖励
    reward_negative_scale: float = 0.5  # 负奖励缩放
    reward_death_value: float = 10.0  # 击杀奖励
    reward_win: float = 200.0  # 胜利额外奖励
    reward_defeat: float = 0.0  # 失败额外奖励
    reward_sparse: bool = False  # 稀疏奖励开关
    reward_scale: bool = True  # reward 缩放开关
    reward_scale_rate: float = 20.0  # reward 缩放系数

    # --- Algorithm (对齐 src/config/algs/maddpg.yaml + default.yaml) ---
    # 奖励形态：SMAC 环境 step() 只返回一个标量（团队奖励），无 per-agent 接口。
    # common_reward=True：buffer 存 (1,) 一份奖励，learner 里 expand 成 (B,T,A,1) 供 critic 用，数值仍是同一团队奖励。
    # common_reward=False：需环境/包装层提供 (n_agents,) 的 reward，SMAC 默认不提供，故 SC2 下用 True。
    common_reward: bool = True  # 与 QMIX 一致：使用团队共同奖励（与 default.yaml 及项目 SC2 用法一致）
    gamma: float = 0.99  # 折扣因子（default.yaml）
    lr: float = 5e-4  # actor/critic 学习率（maddpg.yaml）
    grad_norm_clip: float = 10.0  # 梯度裁剪（default.yaml）
    reg: float = 1e-3  # MADDPG actor 正则项系数（maddpg.yaml）
    standardise_rewards: bool = True  # reward 标准化（maddpg.yaml）
    standardise_returns: bool = False  # return 标准化（maddpg.yaml）

    # --- Network (对齐 src/config/algs/maddpg.yaml) ---
    obs_agent_id: bool = True  # actor/critic 输入是否拼 agent_id
    obs_last_action_input: bool = False  # 是否在 actor 输入拼上一拍动作（maddpg.yaml: obs_last_action False）
    # 若为 False，critic 只使用全局 state（+ agent_id 等），不拼个体 obs，因此要求 env 返回的 state 信息足够全面。
    # SC2/SMAC 的 get_state()（smac/env/starcraft2/starcraft2.py）返回一维向量，由 get_state_dict() 展平得到：
    #   - 己方 n_agents 个单位：每单位 [health(归一化), energy/cooldown, rel_x, rel_y(相对地图中心), 可选 shield, 可选 unit_type one-hot]
    #   - 敌方 n_enemies 个单位：每单位 [health(归一化), rel_x, rel_y, 可选 shield, 可选 unit_type one-hot]
    #   - 若 state_last_action/state_timestep_number 开启，还会拼上 last_action、timestep。维度由 env_info["state_shape"] 给出（与地图相关）。
    obs_individual_obs: bool = False  # critic 输入是否拼个体 obs（maddpg.yaml: False）
    use_rnn: bool = True  # actor 是否用 GRU（maddpg.yaml: True）
    hidden_dim: int = 128  # actor/critic 隐层维度（maddpg.yaml）

    # --- Replay / batch (对齐 maddpg.yaml) ---
    buffer_size_episodes: int = 50_000  # replay buffer 容量（按 episode 计，maddpg.yaml），还是因为use rnn导致需要bptt，所以是按episode计
    batch_size: int = 32  # 每次训练采样 episode 数（maddpg.yaml）

    # --- Target update (对齐 maddpg.yaml) ---
    target_update_interval_or_tau: float = 200  # >1 时表示“每多少 episode 硬更新”，<=1 表示 soft tau（maddpg_learner.py）

    # --- Training loop / logging（对齐 sc2.yaml 的默认设置）---
    t_max: int = 2_050_000  # 总环境步数上限（sc2.yaml）
    log_interval: int = 50_000  # 训练统计上报间隔（sc2.yaml log_interval）
    test_interval: int = 50_000  # 评测间隔（sc2.yaml test_interval）
    test_nepisode: int = 10  # 每次评测 episode 数（sc2.yaml test_nepisode）
    save_interval: int = 50_000  # checkpoint 保存间隔（与 default.yaml 一致）

    # --- Output ---
    out_dir: str = "results/one_file_maddpg"  # 输出根目录（tb、checkpoints 在其下）
    run_name: str = ""  # 运行名；空则自动生成（含时间戳）


# -----------------------------
# Environment wrapper
# -----------------------------


def make_smac_env(cfg: Config, seed: int):
    """
    创建 SMAC StarCraft2Env（与 one_file_done/qmix.py 的 make_smac_env 一致）。

    SMAC 的 API（常用）：
    - reset()
    - step(actions) -> reward, terminated, info
    - get_obs() -> list/np (n_agents, obs_dim)
    - get_state() -> np (state_dim,)
    - get_avail_actions() -> list/np (n_agents, n_actions) 0/1
    - get_env_info() -> dict: n_agents, n_actions, obs_shape, state_shape, episode_limit
    - save_replay()
    """
    try:
        from smac.env import StarCraft2Env
    except Exception as e:
        raise RuntimeError(
            "无法 import SMAC。请确认已安装 smac，并且 SC2PATH/地图正确。\n"
            "常见安装：pip install git+https://github.com/oxwhirl/smac.git"
        ) from e

    env = StarCraft2Env(
        map_name=cfg.map_name,
        seed=seed,
        continuing_episode=cfg.continuing_episode,
        difficulty=cfg.difficulty,
        game_version=cfg.game_version,
        step_mul=cfg.step_mul,
        replay_dir=cfg.replay_dir,
        replay_prefix=cfg.replay_prefix,
        move_amount=cfg.move_amount,
        obs_all_health=cfg.obs_all_health,
        obs_instead_of_state=cfg.obs_instead_of_state,
        obs_last_action=cfg.obs_last_action,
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
    return env


# -----------------------------
# Gumbel-Softmax utilities (对齐 src/controllers/maddpg_controller.py)
# -----------------------------


def onehot_from_logits(logits: th.Tensor) -> th.Tensor:
    """
    给定 logits，返回 argmax 的 one-hot（无探索）。
    对齐 src/controllers/maddpg_controller.py 的 onehot_from_logits（其 eps 分支未使用）。
    """
    argmax_acs = (logits == logits.max(-1, keepdim=True)[0]).float()
    return argmax_acs


def _sample_gumbel(shape, eps: float = 1e-20, device: Optional[th.device] = None) -> th.Tensor:
    """从 Gumbel(0,1) 采样；对齐原实现的数值形式。"""
    U = th.rand(shape, device=device)
    return -th.log(-th.log(U + eps) + eps)


def gumbel_softmax_sample(logits: th.Tensor, temperature: float = 1.0) -> th.Tensor:
    """Gumbel-Softmax 的 soft sample。"""
    y = logits + _sample_gumbel(logits.shape, device=logits.device)
    return F.softmax(y / temperature, dim=-1)


def gumbel_softmax(logits: th.Tensor, temperature: float = 1.0, hard: bool = False) -> th.Tensor:
    """
    Sample from Gumbel-Softmax，并可选 hard one-hot（保持梯度）。
    对齐 src/controllers/maddpg_controller.py 的 gumbel_softmax。
    """
    y = gumbel_softmax_sample(logits, temperature)
    if hard:
        y_hard = onehot_from_logits(y)
        y = (y_hard - y).detach() + y
    return y


# -----------------------------
# Networks: Actor + Critic (对齐 src/modules/agents/rnn_agent.py + src/modules/critics/maddpg.py)
# -----------------------------


class ActorRNN(nn.Module):
    """
    MADDPG 的 actor（参数共享：所有 agent 共用一套网络；论文为每 agent 独立 π_i）。

    - 输入：每个 agent 的输入特征（obs + 可选 last_action_onehot + 可选 agent_id）
    - 输出：每个 agent 的动作 logits（用于 gumbel_softmax 采样）
    """

    def __init__(self, input_dim: int, n_actions: int, hidden_dim: int, use_rnn: bool):
        super().__init__()
        self.n_actions = n_actions
        self.hidden_dim = hidden_dim
        self.use_rnn = use_rnn

        self.fc1 = nn.Linear(input_dim, hidden_dim)
        if use_rnn:
            self.rnn = nn.GRUCell(hidden_dim, hidden_dim)
        else:
            self.rnn = nn.Linear(hidden_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, n_actions)

    def init_hidden(self, device: th.device) -> th.Tensor:
        """返回 shape=(1, hidden_dim) 的全零初始 hidden。用 fc1.weight 的 dtype/device 创建新张量，不修改任何参数。"""
        return th.zeros(1, self.hidden_dim, device=device, dtype=self.fc1.weight.dtype)

    def forward(self, inputs: th.Tensor, hidden_state: th.Tensor) -> Tuple[th.Tensor, th.Tensor]:
        """
        inputs: (B*A, input_dim)
        hidden_state: (B*A, hidden_dim)
        returns:
          logits: (B*A, n_actions)
          h:      (B*A, hidden_dim)
        """
        x = F.relu(self.fc1(inputs))
        if self.use_rnn:
            h = self.rnn(x, hidden_state)
        else:
            h = F.relu(self.rnn(x))
        logits = self.fc2(h)
        return logits, h


class MADDPGCritic(nn.Module):
    """
    Centralised critic：单网络、输出 1 个 Q（与项目 src/modules/critics/maddpg.py 一致）。
    论文 MADDPG 中每个 agent 有独立 critic Q_i，本实现采用「一个共享 critic」的简化，常用于 SMAC 等合作场景。

    对齐 `src/modules/critics/maddpg.py`：
    - critic 输入 = (state [+ obs_individual_obs?] [+ agent_id?] [+ last_action?]) + joint_actions_onehot
    - 两层 MLP hidden_dim=cfg.hidden_dim，输出 1 个 Q
    """

    def __init__(self, cfg: Config, state_dim: int, obs_dim: int, n_agents: int, n_actions: int):
        super().__init__()
        self.cfg = cfg
        self.n_agents = n_agents
        self.n_actions = n_actions

        input_shape = state_dim
        if cfg.obs_individual_obs:
            input_shape += obs_dim
        if cfg.obs_agent_id:
            input_shape += n_agents
        if cfg.obs_last_action_input:
            # 原仓库 critic 会在 obs_last_action=True 时额外 + n_actions
            input_shape += n_actions

        self.input_shape = input_shape + n_agents * n_actions  # concat joint action onehot

        self.fc1 = nn.Linear(self.input_shape, cfg.hidden_dim)
        self.fc2 = nn.Linear(cfg.hidden_dim, cfg.hidden_dim)
        self.fc3 = nn.Linear(cfg.hidden_dim, 1)

    def forward(self, inputs: th.Tensor, actions: th.Tensor) -> th.Tensor:
        """
        inputs:  (B, T, A, input_shape_without_actions)
        actions: (B, T, A, A*n_actions)  (每个 agent 一份 joint action 向量；通常是重复 expand 过来的)
        return:
          q:      (B, T, A, 1) 或可 reshape 成 (B, T, 1)（本项目的 learner 里会这么做）
        """
        x = th.cat([inputs, actions], dim=-1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        q = self.fc3(x)
        return q


# -----------------------------
# Replay data structures
# -----------------------------


@dataclass
class Episode:
    """
    存一条 episode（长度 T，T <= episode_limit），并保留到 T+1 的最后一个 state/obs。

    为了对齐项目的 EpisodeBatch 行为，这里把 reward/terminated 也存成 (T+1, ...)：
    - 前 T 个时间步是有效 transition 的 reward/terminated
    - 最后一个时间步 (t=T) 为 dummy 0（便于 learner 使用 [:, :-1] 与 [:, 1:] 对齐）
    """

    obs: np.ndarray  # (T+1, A, O)
    state: np.ndarray  # (T+1, S)
    avail: np.ndarray  # (T+1, A, U) 0/1
    actions: np.ndarray  # (T+1, A) 最后一拍 action 为 dummy（或最后一次选的 action）
    reward: np.ndarray  # (T+1, 1) 公共回报；最后一拍为 0
    terminated: np.ndarray  # (T+1, 1) 前 T 表示终止 transition；最后一拍为 0
    filled: np.ndarray  # (T+1, 1) 有效位置为 1，padding 为 0（用于 pad）
    win: float  # 该 episode 是否胜利（0/1）
    dead_allies: int = 0  # 我方伤亡（info["dead_allies"]）
    dead_enemies: int = 0  # 敌方伤亡（info["dead_enemies"]）


class EpisodeReplayBuffer:
    """
    按 episode 存储的 replay buffer（与项目 ReplayBuffer 概念一致，但实现更直接）。

    - 存：Episode（变长）
    - 采样：按 batch_size 随机采样 N 条 episode，并 pad 到 batch 内最大长度
    """

    def __init__(self, capacity_episodes: int):
        self.capacity = int(capacity_episodes)
        self.episodes: List[Episode] = []

    def __len__(self) -> int:
        return len(self.episodes)

    def insert(self, ep: Episode) -> None:
        if len(self.episodes) >= self.capacity:
            # FIFO：对齐常见 replay 行为（项目 buffer_index 环形写入，这里用 pop(0) 更直观）
            self.episodes.pop(0)
        self.episodes.append(ep)

    def can_sample(self, batch_size: int) -> bool:
        return len(self.episodes) >= int(batch_size)

    def sample(self, batch_size: int, n_actions: int, device: th.device) -> Dict[str, th.Tensor]:
        """
        返回 pad 后的 batch 张量（CPU 上构建，再 move 到 device）。

        返回键对齐 learner 需要：
        - obs: (B, T+1, A, O)
        - state: (B, T+1, S)
        - avail_actions: (B, T+1, A, U)
        - actions: (B, T+1, A) long
        - actions_onehot: (B, T+1, A, U)
        - reward: (B, T+1, 1)
        - terminated: (B, T+1, 1)
        - filled: (B, T+1, 1)
        """
        idx = np.random.choice(len(self.episodes), size=int(batch_size), replace=False)
        eps = [self.episodes[i] for i in idx]
        max_len = max(ep.obs.shape[0] for ep in eps)  # = max(T+1)
        B = len(eps)
        A = eps[0].obs.shape[1]
        O = eps[0].obs.shape[2]
        S = eps[0].state.shape[1]
        U = int(n_actions)

        def pad_arr(arr: np.ndarray, target_len: int, pad_value=0):
            t = arr.shape[0]
            if t == target_len:
                return arr
            pad_shape = (target_len - t,) + arr.shape[1:]
            pad = np.full(pad_shape, pad_value, dtype=arr.dtype)
            return np.concatenate([arr, pad], axis=0)

        obs = np.stack([pad_arr(ep.obs, max_len, 0.0) for ep in eps], axis=0)
        state = np.stack([pad_arr(ep.state, max_len, 0.0) for ep in eps], axis=0)
        avail = np.stack([pad_arr(ep.avail, max_len, 0) for ep in eps], axis=0)
        actions = np.stack([pad_arr(ep.actions, max_len, 0) for ep in eps], axis=0)
        reward = np.stack([pad_arr(ep.reward, max_len, 0.0) for ep in eps], axis=0)
        terminated = np.stack([pad_arr(ep.terminated, max_len, 1.0) for ep in eps], axis=0)
        filled = np.stack([pad_arr(ep.filled, max_len, 0.0) for ep in eps], axis=0)

        # 对 padding 位置：把 terminated=1，确保 learner 的 mask=1-terminated 可以忽略 padding（避免项目实现里的潜在 pad 问题）
        # 这不改变“训练方式”的核心逻辑，但能保证 pad 不参与 loss。
        terminated = np.maximum(terminated, 1.0 - filled)

        actions_t = th.from_numpy(actions).long()
        actions_onehot = F.one_hot(actions_t.clamp(0, U - 1), U).float()

        batch = {
            "obs": to_device(th.from_numpy(obs).float(), device),
            "state": to_device(th.from_numpy(state).float(), device),
            "avail_actions": to_device(th.from_numpy(avail).long(), device),
            "actions": to_device(actions_t, device),
            "actions_onehot": to_device(actions_onehot, device),
            "reward": to_device(th.from_numpy(reward).float(), device),
            "terminated": to_device(th.from_numpy(terminated).float(), device),
            "filled": to_device(th.from_numpy(filled).float(), device),
        }
        return batch


# -----------------------------
# MAC (MADDPGMAC) - 对齐 src/controllers/maddpg_controller.py
# -----------------------------


class MADDPGMAC:
    """
    MADDPG 的多智能体控制器（参数共享：所有 agent 共用一个 actor）。
    角色上等价于单 agent RL 里的「Agent」：都是决策模块，MAC 输出多份动作/logits。
    论文中每个 agent 有独立 actor π_i，本实现与项目一致采用参数共享，常用于 SMAC 等对称合作场景。

    - forward(): 输入 batch 的某个时间步，输出每个 agent 的 logits（mask 不可用动作）
    - select_actions(): rollout 时用 gumbel_softmax(hard=True) 采样动作（对齐项目）
    - target_actions(): target policy 用 onehot_from_logits（对齐项目）
    """

    def __init__(self, cfg: Config, n_agents: int, n_actions: int, obs_dim: int):
        self.cfg = cfg
        self.n_agents = n_agents
        self.n_actions = n_actions
        self.obs_dim = obs_dim

        input_dim = obs_dim
        if cfg.obs_last_action_input:
            input_dim += n_actions
        if cfg.obs_agent_id:
            input_dim += n_agents

        self.agent = ActorRNN(
            input_dim=input_dim,
            n_actions=n_actions,
            hidden_dim=cfg.hidden_dim,
            use_rnn=cfg.use_rnn,
        )

        self.hidden_states: Optional[th.Tensor] = None  # (B, A, H)

    def init_hidden(self, batch_size: int, device: th.device) -> None:
        """对齐项目：hidden shape 为 (B, A, H)。"""
        h0 = self.agent.init_hidden(device=device)  # (1, H)
        self.hidden_states = h0.unsqueeze(0).expand(batch_size, self.n_agents, -1).contiguous()

    def parameters(self):
        return self.agent.parameters()

    def _build_inputs(self, obs: th.Tensor, actions_onehot: Optional[th.Tensor], device: th.device) -> th.Tensor:
        """
        构造 actor 输入（对齐 maddpg_controller._build_inputs）：
        - obs: (B, A, O)
        - actions_onehot: (B, A, U) 表示上一拍动作 onehot（若启用 obs_last_action_input）
        返回： (B*A, input_dim)
        """
        B, A, _ = obs.shape
        xs = [obs.reshape(B * A, -1)]
        if self.cfg.obs_last_action_input:
            if actions_onehot is None:
                xs.append(th.zeros(B * A, self.n_actions, device=device))
            else:
                xs.append(actions_onehot.reshape(B * A, -1))
        if self.cfg.obs_agent_id:
            eye = th.eye(self.n_agents, device=device).unsqueeze(0).expand(B, -1, -1)  # (B, A, A)
            xs.append(eye.reshape(B * A, -1))
        return th.cat(xs, dim=1)

    def forward(self, batch: Dict[str, th.Tensor], t: int) -> th.Tensor:
        """
        前向输出 logits（mask unavailable actions 为 -1e10），并更新 hidden。

        batch 需要包含：
        - obs: (B, T+1, A, O)
        - avail_actions: (B, T+1, A, U)
        - actions_onehot: (B, T+1, A, U)（若启用 obs_last_action_input 才用）
        """
        assert self.hidden_states is not None
        obs_t = batch["obs"][:, t]  # (B, A, O)
        avail_t = batch["avail_actions"][:, t]  # (B, A, U)
        B = obs_t.shape[0]
        device = obs_t.device

        if self.cfg.obs_last_action_input:
            if t == 0:
                last_a = th.zeros(B, self.n_agents, self.n_actions, device=device)
            else:
                last_a = batch["actions_onehot"][:, t - 1]
        else:
            last_a = None

        x = self._build_inputs(obs_t, last_a, device=device)  # (B*A, input_dim)
        h_in = self.hidden_states.reshape(B * self.n_agents, -1)
        logits, h2 = self.agent(x, h_in)
        self.hidden_states = h2.view(B, self.n_agents, -1)

        logits = logits.view(B, self.n_agents, -1)
        logits = logits.clone()
        logits[avail_t == 0] = -1e10
        return logits

    def select_actions(self, obs: np.ndarray, avail: np.ndarray, device: th.device, test_mode: bool) -> np.ndarray:
        """
        rollout 用的动作选择（单条 episode，B=1）。

        对齐项目 maddpg_controller.select_actions：gumbel_softmax(hard=True).argmax。
        注：项目实现的 test_mode 参数未生效，这里也保持一致（评测仍是 stochastic）。
        """
        assert self.hidden_states is not None
        obs_t = th.from_numpy(obs).float().unsqueeze(0).to(device)  # (1, A, O)
        avail_t = th.from_numpy(avail).long().unsqueeze(0).to(device)  # (1, A, U)
        dummy_batch = {
            "obs": obs_t.unsqueeze(1),  # (1, 1, A, O)
            "avail_actions": avail_t.unsqueeze(1),  # (1, 1, A, U)
            "actions_onehot": th.zeros(1, 1, self.n_agents, self.n_actions, device=device),
        }
        logits = self.forward(dummy_batch, t=0).squeeze(0)  # (A, U)
        act = gumbel_softmax(logits, hard=True).argmax(dim=-1)  # (A,)
        return act.detach().cpu().numpy()

    def target_actions(self, batch: Dict[str, th.Tensor], t: int) -> th.Tensor:
        """target policy：对齐项目 maddpg_controller.target_actions -> onehot_from_logits。"""
        logits = self.forward(batch, t=t)  # (B, A, U)
        return onehot_from_logits(logits)

    def load_state(self, other: "MADDPGMAC") -> None:
        """复制参数（hard update 用）。"""
        self.agent.load_state_dict(other.agent.state_dict())


# -----------------------------
# Learner (对齐 src/learners/maddpg_learner.py)
# -----------------------------


class MADDPGLearner:
    """
    MADDPG Learner：包含 actor、critic、target 网络与优化器。

    训练方式严格对齐 `src/learners/maddpg_learner.py`：
    - critic: TD(0) 回归
    - actor: 通过 critic 的 policy gradient（用 gumbel_softmax(hard=True) 形成离散动作的可导近似）
    - target: hard update (interval) 或 soft update (tau<=1)
    - reward standardisation: RunningMeanStd（默认开启）
    """

    def __init__(self, cfg: Config, mac: MADDPGMAC, critic: MADDPGCritic, n_agents: int, n_actions: int, device: th.device):
        self.cfg = cfg
        self.n_agents = n_agents
        self.n_actions = n_actions
        self.device = device

        self.mac = mac
        import copy

        self.target_mac = copy.deepcopy(mac)
        self.critic = critic
        self.target_critic = copy.deepcopy(critic)

        self.agent_params = list(self.mac.parameters())
        self.critic_params = list(self.critic.parameters())

        self.agent_optim = th.optim.Adam(self.agent_params, lr=cfg.lr)
        self.critic_optim = th.optim.Adam(self.critic_params, lr=cfg.lr)

        self.episode_num = 0  # 用于 target hard update 的“episode 计数”（对齐原实现）
        self.last_target_update_episode = 0

        if cfg.standardise_rewards:
            # common_reward=True -> shape (1,)
            self.rew_ms = RunningMeanStd(shape=(1,), device=str(device))
        else:
            self.rew_ms = None

    def to(self, device: th.device) -> None:
        """把网络/统计量移动到 device。"""
        self.device = device
        self.mac.agent.to(device)
        self.target_mac.agent.to(device)
        self.critic.to(device)
        self.target_critic.to(device)
        if self.rew_ms is not None:
            self.rew_ms.mean = self.rew_ms.mean.to(device)
            self.rew_ms.var = self.rew_ms.var.to(device)

    def _build_critic_inputs(self, batch: Dict[str, th.Tensor], t: Optional[int] = None) -> th.Tensor:
        """
        对齐 maddpg_learner._build_inputs：
        - state: (B, T+1, S) -> expand to (B, T+1, A, S)
        - + obs (可选)
        - + last actions onehot (可选)
        - + agent_id (可选)

        返回 shape: (B, T', A, input_dim_without_joint_action)
        """
        state = batch["state"]
        obs = batch["obs"]
        actions_onehot = batch["actions_onehot"]
        B, TT, A, _ = obs.shape
        device = state.device

        if t is None:
            ts = slice(None)
            max_t = TT
        else:
            ts = slice(t, t + 1)
            max_t = 1

        xs = []
        xs.append(state[:, ts].unsqueeze(2).expand(-1, -1, self.n_agents, -1))  # (B, T', A, S)

        if self.cfg.obs_individual_obs:
            xs.append(obs[:, ts])  # (B, T', A, O)

        if self.cfg.obs_last_action_input:
            if t == 0:
                xs.append(th.zeros_like(actions_onehot[:, 0:1]))  # (B, 1, A, U)
            elif isinstance(t, int):
                xs.append(actions_onehot[:, slice(t - 1, t)])
            else:
                last_actions = th.cat([th.zeros_like(actions_onehot[:, 0:1]), actions_onehot[:, :-1]], dim=1)
                xs.append(last_actions[:, ts])

        if self.cfg.obs_agent_id:
            xs.append(
                th.eye(self.n_agents, device=device).unsqueeze(0).unsqueeze(0).expand(B, max_t, -1, -1)
            )  # (B, T', A, A)

        return th.cat(xs, dim=-1)

    def _update_targets_hard(self) -> None:
        """hard update：对齐原实现。"""
        self.target_mac.load_state(self.mac)
        self.target_critic.load_state_dict(self.critic.state_dict())

    def _update_targets_soft(self, tau: float) -> None:
        """soft update：对齐原实现。"""
        for tp, p in zip(self.target_mac.parameters(), self.mac.parameters()):
            tp.data.copy_(tp.data * (1.0 - tau) + p.data * tau)
        for tp, p in zip(self.target_critic.parameters(), self.critic.parameters()):
            tp.data.copy_(tp.data * (1.0 - tau) + p.data * tau)

    def train_batch(self, batch: Dict[str, th.Tensor], t_env: int, tb=None) -> Dict[str, float]:
        """
        用一个 episode batch 做一次 learner 更新（critic + actor）。

        batch 需要包含（pad 后）：
        - reward: (B, T+1, 1)
        - terminated: (B, T+1, 1)
        - actions_onehot: (B, T+1, A, U)
        - avail_actions: (B, T+1, A, U)
        - obs/state 等
        """
        device = self.device
        B = batch["obs"].shape[0]
        TT = batch["obs"].shape[1]  # = T+1

        rewards = batch["reward"][:, :-1]  # (B, T, 1)
        terminated = batch["terminated"][:, :-1].float()  # (B, T, 1)
        terminated = terminated.unsqueeze(2).expand(-1, -1, self.n_agents, -1)  # (B, T, A, 1)
        mask = 1.0 - terminated  # (B, T, A, 1)

        if self.cfg.standardise_rewards and self.rew_ms is not None:
            # 只用有效步的 reward 更新 running mean/std，避免 padding 的 0 污染统计
            valid_reward_mask = (mask[:, :, 0, 0] > 0.5).reshape(-1)  # (B*T,) 与 rewards (B,T,1) 对齐
            rewards_flat = rewards.reshape(-1, 1)
            if valid_reward_mask.any():
                self.rew_ms.update(rewards_flat[valid_reward_mask])
            var_safe = self.rew_ms.var.clamp(min=1e-2)  # 方差下界，避免 sqrt(var) 过小导致标准化后爆炸
            rewards = (rewards - self.rew_ms.mean) / th.sqrt(var_safe)
            rewards = th.clamp(rewards, -10.0, 10.0)  # 限制标准化奖励范围，防止单批极大值推高 target

        # common_reward=True：env 只给一份团队奖励 (B,T,1)，expand 成 (B,T,A,1) 以便与 critic 的 (B,T,A,1) 对齐；数值相同，仍是团队奖励
        rewards = rewards.expand(-1, -1, self.n_agents).unsqueeze(-1)  # (B, T, A, 1)

        # ---- train critic（整条 episode 的 transition 一起算 TD，等价 BPTT 按时间展开）----
        critic_inputs = self._build_critic_inputs(batch)  # (B, T+1, A, in_dim) 含 state/agent_id 等，供 critic 吃
        actions_onehot = batch["actions_onehot"]  # (B, T+1, A, U) 真实执行的动作为 one-hot
        # 把 joint action 变成 (B, T+1, 1, A*U) 再 expand 成 (B, T+1, A, A*U)：每个 agent 的 critic 输入都带「全员的 joint action」
        joint_actions = actions_onehot.view(B, TT, 1, self.n_agents * self.n_actions).expand(-1, -1, self.n_agents, -1)
        q_taken = self.critic(critic_inputs[:, :-1], joint_actions[:, :-1].detach())  # 用 t=0..T-1 的 (s,a) 估 Q；.detach() 不把 critic 梯度反传到 actor
        q_taken = q_taken.view(B, -1, 1)  # (B, T*A, 1) 压平方便后面和 targets 逐元素算 TD

        # 用 target 网络算「下一时刻」的 Q 作为 bootstrap（对应 TD 的 r + gamma * Q(s',a')）
        self.target_mac.init_hidden(B, device=device)  # 每条 episode 的 RNN 从零开始
        target_actions = []
        for t in range(1, TT):  # t=1..T：下一拍由 target policy 选出的 action（one-hot）
            target_actions.append(self.target_mac.target_actions(batch, t))  # (B, A, U)
        target_actions = th.stack(target_actions, dim=1)  # (B, T, A, U)
        target_joint = target_actions.view(B, -1, 1, self.n_agents * self.n_actions).expand(-1, -1, self.n_agents, -1)  # (B, T, A, A*U)
        target_vals = self.target_critic(critic_inputs[:, 1:], target_joint.detach())  # 用 t=1..T 的 (s', a') 得 Q_target；inputs[:,1:] 即下一状态
        target_vals = target_vals.view(B, -1, 1)  # (B, T*A, 1)

        # TD target: r + gamma * (1-done) * Q_target(s',a')；reshape 成 (-1,1) 与 q_taken 对齐
        targets = rewards.reshape(-1, 1) + self.cfg.gamma * (1.0 - terminated.reshape(-1, 1)) * target_vals.reshape(-1, 1).detach()
        # 限制 target 范围，防止 Q/target 互相推高导致爆炸（reward_win=200 时 episode return 量级约数百～数千）
        max_target = float(max(5000.0, self.cfg.reward_win * 50))
        targets = th.clamp(targets, -max_target, max_target)

        td_error = q_taken.view(-1, 1) - targets.detach()  # 当前 critic 的 Q 与 target 的差；targets.detach() 不反传
        mask_flat = mask.reshape(-1, 1)
        masked_td_error = td_error * mask_flat  # padding 与已终止步置 0，只保留有效步的误差（用于日志 td_error_abs 与后续 loss）
        mask_sum = mask_flat.sum().clamp(min=1.0)  # 只对有效步求平均，避免 padding 稀释梯度（原项目截断到 max_t_filled 且未用 filled mask，此处显式按有效步平均）
        # 基于 masked_td_error 裁剪：无效位已是 0，只对有效步的误差做 clamp，语义与「只对有效步算 loss」一致
        max_td_for_loss = 100.0
        td_for_loss = th.clamp(masked_td_error, -max_td_for_loss, max_td_for_loss)
        # Huber(td_for_loss)：|error|>max_td 的样本因 clamp 梯度为 0，不参与更新，避免把 Q 往极端推
        huber_delta = 10.0
        critic_loss = (F.smooth_l1_loss(td_for_loss, th.zeros_like(td_for_loss), beta=huber_delta, reduction="none") * mask_flat).sum() / mask_sum

        self.critic_optim.zero_grad(set_to_none=True)
        critic_loss.backward()
        critic_grad_norm = th.nn.utils.clip_grad_norm_(self.critic_params, self.cfg.grad_norm_clip)
        self.critic_optim.step()

        # ---- train actor（整条 episode 按 t 前向，用 gumbel_softmax 得到可导的离散动作，再通过 Q 反传）----
        self.mac.init_hidden(B, device=device)  # 每条 episode 的 actor RNN 从零开始
        pis = []
        sampled_actions = []
        for t in range(TT - 1):  # t=0..T-1，共 T 个 transition
            pi = self.mac.forward(batch, t=t).view(B, 1, self.n_agents, -1)  # (B, 1, A, U) 当前 policy 的 logits
            sampled_actions.append(gumbel_softmax(pi, hard=True))  # 可导的 one-hot 采样，用于喂给 critic 算 Q
            pis.append(pi)
        sampled_actions = th.cat(sampled_actions, dim=1)  # (B, T, A, U)
        # 拼成 joint：(B, T, 1, A*U) 再 expand 成 (B, T, A, A*U)，每个 agent 一份「全员 joint」
        sampled_joint = sampled_actions.view(B, -1, 1, self.n_agents * self.n_actions).expand(-1, -1, self.n_agents, -1)

        # 对 agent i 的 policy gradient：只让 i 的动作有梯度，其它 agent 的动作 detach，这样 grad 只更新 π_i
        new_actions = []
        for i in range(self.n_agents):
            temp_action = th.split(sampled_joint[:, :, i, :], self.n_actions, dim=2)  # (B,T,A*U) 按 dim=2 拆成 A 个 (B,T,U)
            actions_i = []
            for j in range(self.n_agents):
                actions_i.append(temp_action[j] if i == j else temp_action[j].detach())  # 仅 i=j 保留梯度
            actions_i = th.cat(actions_i, dim=-1)  # (B, T, A*U) 拼回 joint，供 critic
            new_actions.append(actions_i.unsqueeze(2))  # (B, T, 1, A*U) 为 cat 成 (B,T,A,A*U) 做准备
        new_actions = th.cat(new_actions, dim=2)  # (B, T, A, A*U) 每个 agent 一份 new_actions，i 位有梯度

        pis = th.cat(pis, dim=1)  # (B, T, A, U) 所有时间步的 logits，用于正则项
        pis = pis.clone()
        pis[pis == -1e10] = 0.0  # 不可用动作被 mask 成 -1e10，这里置 0 避免参与 reg 时数值爆炸

        q_pi = self.critic(critic_inputs[:, :-1], new_actions).reshape(-1, 1)  # 用「当前 policy 采样的 joint」得到的 Q，用于 policy gradient
        # 两项都只对有效步平均：Q 项用 mask_flat；正则项用 mask (B,T,A,1) 与 pis (B,T,A,U) 对齐，分母为有效 (b,t,a,u) 个数以保持与原先 .mean() 量级一致
        reg_denom = (mask_sum * self.n_actions).clamp(min=1.0)
        pg_loss = -(q_pi * mask_flat).sum() / mask_sum + self.cfg.reg * (pis ** 2 * mask).sum() / reg_denom

        self.agent_optim.zero_grad(set_to_none=True)
        pg_loss.backward()  # 梯度只通过 new_actions 里未 detach 的那一维反传到对应 agent 的 π
        agent_grad_norm = th.nn.utils.clip_grad_norm_(self.agent_params, self.cfg.grad_norm_clip)
        self.agent_optim.step()

        # ---- target update ----
        self.episode_num += 1
        tau_or_interval = float(self.cfg.target_update_interval_or_tau)
        if tau_or_interval > 1.0:
            if (self.episode_num - self.last_target_update_episode) / tau_or_interval >= 1.0:
                self._update_targets_hard()
                self.last_target_update_episode = self.episode_num
        else:
            self._update_targets_soft(tau_or_interval)

        stats = {
            "critic_loss": float(critic_loss.item()),
            "critic_grad_norm": float(critic_grad_norm.item() if isinstance(critic_grad_norm, th.Tensor) else critic_grad_norm),
            "agent_grad_norm": float(agent_grad_norm.item() if isinstance(agent_grad_norm, th.Tensor) else agent_grad_norm),
            "td_error_abs": float(masked_td_error.abs().sum().item() / mask_sum.item()),
            "q_taken_mean": float((q_taken.view(-1, 1) * mask_flat).sum().item() / mask_sum.item()),
            "target_mean": float((targets * mask_flat).sum().item() / mask_sum.item()),
            "pg_loss": float(pg_loss.item()),
        }

        if tb is not None:
            for k, v in stats.items():
                tb.add_scalar(f"train/{k}", v, t_env)

        return stats

    def state_dict(self) -> Dict:
        out = {
            "cfg": dataclasses.asdict(self.cfg),
            "actor": self.mac.agent.state_dict(),
            "target_actor": self.target_mac.agent.state_dict(),
            "critic": self.critic.state_dict(),
            "target_critic": self.target_critic.state_dict(),
            "actor_optim": self.agent_optim.state_dict(),
            "critic_optim": self.critic_optim.state_dict(),
            "episode_num": int(self.episode_num),
            "last_target_update_episode": int(self.last_target_update_episode),
        }
        if self.rew_ms is not None:
            out["rew_ms_mean"] = self.rew_ms.mean.detach().cpu()
            out["rew_ms_var"] = self.rew_ms.var.detach().cpu()
            out["rew_ms_count"] = float(self.rew_ms.count)
        return out

    def load_state_dict(self, sd: Dict) -> None:
        self.mac.agent.load_state_dict(sd["actor"])
        self.target_mac.agent.load_state_dict(sd.get("target_actor", sd["actor"]))
        self.critic.load_state_dict(sd["critic"])
        self.target_critic.load_state_dict(sd.get("target_critic", sd["critic"]))
        self.agent_optim.load_state_dict(sd["actor_optim"])
        self.critic_optim.load_state_dict(sd["critic_optim"])
        self.episode_num = int(sd.get("episode_num", 0))
        self.last_target_update_episode = int(sd.get("last_target_update_episode", 0))
        if self.rew_ms is not None and "rew_ms_mean" in sd:
            self.rew_ms.mean = sd["rew_ms_mean"].to(self.rew_ms.mean.device)
            self.rew_ms.var = sd["rew_ms_var"].to(self.rew_ms.var.device)
            self.rew_ms.count = float(sd.get("rew_ms_count", self.rew_ms.count))


# -----------------------------
# Runner
# -----------------------------


class EpisodeRunner:
    """
    负责与环境交互并收集一条 episode。

    这里不复刻项目 Runner/EpisodeBatch 的全部功能，只保留 maddpg 训练所需数据与统计：
    - obs/state/avail/actions/reward/terminated
    - win/dead_allies/dead_enemies（用于 TensorBoard）
    """

    def __init__(self, env, cfg: Config, n_agents: int, n_actions: int, obs_dim: int, state_dim: int, episode_limit: int):
        self.env = env
        self.cfg = cfg
        self.n_agents = n_agents
        self.n_actions = n_actions
        self.obs_dim = obs_dim
        self.state_dim = state_dim
        self.episode_limit = episode_limit
        self.t_env = 0

    def close(self) -> None:
        self.env.close()

    def run_episode(self, mac: MADDPGMAC, device: th.device, test_mode: bool, render: bool = False) -> Episode:
        """采样一个 episode，并返回 Episode（供 buffer 存储/统计/训练）。"""
        self.env.reset()
        terminated = False
        t = 0

        obs = np.zeros((self.episode_limit + 1, self.n_agents, self.obs_dim), dtype=np.float32)
        state = np.zeros((self.episode_limit + 1, self.state_dim), dtype=np.float32)
        avail = np.zeros((self.episode_limit + 1, self.n_agents, self.n_actions), dtype=np.int64)
        actions = np.zeros((self.episode_limit + 1, self.n_agents), dtype=np.int64)
        reward = np.zeros((self.episode_limit + 1, 1), dtype=np.float32)
        terminated_arr = np.zeros((self.episode_limit + 1, 1), dtype=np.float32)
        filled = np.zeros((self.episode_limit + 1, 1), dtype=np.float32)

        mac.init_hidden(batch_size=1, device=device)

        obs_t = np.array(self.env.get_obs(), dtype=np.float32)
        state_t = np.array(self.env.get_state(), dtype=np.float32)
        avail_t = np.array(self.env.get_avail_actions(), dtype=np.int64)
        obs[t] = obs_t
        state[t] = state_t
        avail[t] = avail_t
        filled[t, 0] = 1.0

        episode_win = 0.0
        last_info: Dict[str, int] = {}

        while not terminated and t < self.episode_limit:
            # select action (对齐项目：gumbel_softmax hard)
            act = mac.select_actions(obs_t, avail_t, device=device, test_mode=test_mode)
            actions[t] = act

            r, terminated, info = self.env.step(act.tolist())
            if isinstance(info, dict):
                last_info = info
            if render:
                self.env.render()

            reward[t, 0] = float(r)
            terminated_arr[t, 0] = 1.0 if terminated else 0.0
            filled[t, 0] = 1.0
            if isinstance(info, dict) and info.get("battle_won", False):
                episode_win = 1.0

            t += 1
            obs_t = np.array(self.env.get_obs(), dtype=np.float32)
            state_t = np.array(self.env.get_state(), dtype=np.float32)
            avail_t = np.array(self.env.get_avail_actions(), dtype=np.int64)
            obs[t] = obs_t
            state[t] = state_t
            avail[t] = avail_t
            filled[t, 0] = 1.0

        # 对齐项目 EpisodeRunner：最后一个 state 也存入，并在该 state 上再选一次 action 存入（dummy，不 step）
        # 这样 actions 的长度就是 T+1，便于 learner 使用 actions_onehot 的 [:, :-1] / [:, 1:] 对齐。
        act_last = mac.select_actions(obs_t, avail_t, device=device, test_mode=test_mode)
        actions[t] = act_last

        T = t
        dead_allies = int(last_info.get("dead_allies", 0)) if last_info else 0
        dead_enemies = int(last_info.get("dead_enemies", 0)) if last_info else 0

        ep = Episode(
            obs=obs[: T + 1],
            state=state[: T + 1],
            avail=avail[: T + 1],
            actions=actions[: T + 1],
            reward=reward[: T + 1],
            terminated=terminated_arr[: T + 1],
            filled=filled[: T + 1],
            win=episode_win,
            dead_allies=dead_allies,
            dead_enemies=dead_enemies,
        )

        if not test_mode:
            self.t_env += T
        return ep


# -----------------------------
# Checkpoint IO
# -----------------------------


def save_checkpoint(path: str, learner: MADDPGLearner, t_env: int) -> None:
    """保存 checkpoint（单文件 .pt）。"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = learner.state_dict()
    payload["t_env"] = int(t_env)
    th.save(payload, path)


def load_checkpoint(path: str, learner: MADDPGLearner) -> int:
    """加载 checkpoint，返回 t_env。"""
    sd = th.load(path, map_location="cpu")
    learner.load_state_dict(sd)
    return int(sd.get("t_env", 0))


# -----------------------------
# Eval
# -----------------------------


@th.no_grad()
def evaluate(cfg: Config, env, runner: EpisodeRunner, mac: MADDPGMAC, n_eval: int, device: th.device, render: bool, save_replay: bool) -> Dict[str, float]:
    """评测 n_eval 条 episode，返回均值指标（并可选 render/replay）。"""
    returns = []
    wins = []
    dead_allies = []
    dead_enemies = []
    for _ in range(int(n_eval)):
        ep = runner.run_episode(mac, device=device, test_mode=True, render=render)
        returns.append(float(ep.reward[:-1].sum()))
        wins.append(float(ep.win))
        dead_allies.append(int(ep.dead_allies))
        dead_enemies.append(int(ep.dead_enemies))
    if save_replay:
        env.save_replay()
    return {
        "test/return_mean": float(np.mean(returns)) if returns else 0.0,
        "test/return_std": float(np.std(returns)) if returns else 0.0,
        "test/battle_won_mean": float(np.mean(wins)) if wins else 0.0,
        "test/dead_allies_mean": float(np.mean(dead_allies)) if dead_allies else 0.0,
        "test/dead_enemies_mean": float(np.mean(dead_enemies)) if dead_enemies else 0.0,
    }


# -----------------------------
# Train loop
# -----------------------------


def train(cfg: Config, args: argparse.Namespace) -> None:
    """主训练循环：采样 episode -> 存 buffer -> 采样 batch -> learner 更新 -> 日志/评测/保存。"""
    device = th.device("cuda" if (cfg.device == "cuda" and th.cuda.is_available()) else "cpu")
    set_seed(cfg.seed)

    run_name = cfg.run_name or f"maddpg_{cfg.map_name}_seed{cfg.seed}_{now_str()}"
    out_dir = os.path.join(cfg.out_dir, run_name)
    tb_dir = os.path.join(out_dir, "tb")
    ckpt_dir = os.path.join(out_dir, "checkpoints")
    os.makedirs(out_dir, exist_ok=True)

    # tensorboard（与项目一致：tensorboard_logger）
    from tensorboard_logger import configure as tb_configure
    from tensorboard_logger import log_value as tb_log_value

    class TB:
        def __init__(self, logdir: str):
            tb_configure(logdir)

        def add_scalar(self, tag: str, value: float, step: int):
            tb_log_value(tag, value, step)

        def flush(self):
            return

        def close(self):
            return

    tb = TB(tb_dir)

    env = make_smac_env(cfg, seed=cfg.seed)
    env_info = env.get_env_info()
    n_agents = int(env_info["n_agents"])
    n_actions = int(env_info["n_actions"])
    obs_dim = int(env_info["obs_shape"])
    state_dim = int(env_info["state_shape"])
    episode_limit = int(env_info["episode_limit"])

    mac = MADDPGMAC(cfg, n_agents=n_agents, n_actions=n_actions, obs_dim=obs_dim)
    critic = MADDPGCritic(cfg, state_dim=state_dim, obs_dim=obs_dim, n_agents=n_agents, n_actions=n_actions)
    learner = MADDPGLearner(cfg, mac, critic, n_agents=n_agents, n_actions=n_actions, device=device)
    learner.to(device)

    runner = EpisodeRunner(env, cfg, n_agents, n_actions, obs_dim, state_dim, episode_limit)
    buffer = EpisodeReplayBuffer(capacity_episodes=cfg.buffer_size_episodes)

    t_env = 0
    if args.checkpoint_path:
        t_env = load_checkpoint(args.checkpoint_path, learner)
        runner.t_env = t_env
        print(f"[resume] loaded checkpoint {args.checkpoint_path}, t_env={t_env}")

    last_log = 0
    last_test = 0
    last_save = 0

    # 与项目 runner 的统计方式一致：在 log_interval 内累积，再上报均值
    log_n_episodes = 0
    log_returns_sum = 0.0
    log_wins_sum = 0.0
    log_dead_allies_sum = 0
    log_dead_enemies_sum = 0

    print(f"[start] device={device}, map={cfg.map_name}, n_agents={n_agents}, n_actions={n_actions}, obs_dim={obs_dim}, state_dim={state_dim}, episode_limit={episode_limit}")
    print(f"[output] {out_dir}")

    latest_train_stats: Optional[Dict[str, float]] = None

    while runner.t_env < cfg.t_max:
        ep = runner.run_episode(mac, device=device, test_mode=False, render=False)
        buffer.insert(ep)

        log_n_episodes += 1
        log_returns_sum += float(ep.reward[:-1].sum())
        log_wins_sum += float(ep.win)
        log_dead_allies_sum += int(ep.dead_allies)
        log_dead_enemies_sum += int(ep.dead_enemies)

        # train step
        if buffer.can_sample(cfg.batch_size):
            batch = buffer.sample(cfg.batch_size, n_actions=n_actions, device=device)
            # 仅在 log_interval 时让 learner 写 TB（对齐项目 learner_log_interval 思想：减少 IO）
            tb_for_step = tb if (runner.t_env - last_log >= cfg.log_interval) else None
            latest_train_stats = learner.train_batch(batch, t_env=runner.t_env, tb=tb_for_step)

        # periodic test
        if (runner.t_env - last_test) / float(cfg.test_interval) >= 1.0:
            last_test = runner.t_env
            eval_stats = evaluate(cfg, env, runner, mac, n_eval=cfg.test_nepisode, device=device, render=args.render, save_replay=args.save_replay)
            for k, v in eval_stats.items():
                tb.add_scalar(k, v, runner.t_env)
            print(f"[test t={runner.t_env}] win={eval_stats['test/battle_won_mean']:.3f} return={eval_stats['test/return_mean']:.1f}")

        # periodic save
        if runner.t_env - last_save >= cfg.save_interval or last_save == 0:
            last_save = runner.t_env
            ckpt_path = os.path.join(ckpt_dir, f"t_env_{runner.t_env}.pt")
            save_checkpoint(ckpt_path, learner, t_env=runner.t_env)
            print(f"[save] {ckpt_path}")

        # periodic log
        if runner.t_env - last_log >= cfg.log_interval:
            n = max(1, log_n_episodes)
            tb.add_scalar("train/return_mean", log_returns_sum / n, runner.t_env)
            tb.add_scalar("train/battle_won_mean", log_wins_sum / n, runner.t_env)
            tb.add_scalar("train/dead_allies_mean", log_dead_allies_sum / n, runner.t_env)
            tb.add_scalar("train/dead_enemies_mean", log_dead_enemies_sum / n, runner.t_env)

            # reset window
            log_n_episodes = 0
            log_returns_sum = 0.0
            log_wins_sum = 0.0
            log_dead_allies_sum = 0
            log_dead_enemies_sum = 0

            last_log = runner.t_env

            # learner stats：这里不做均值，保持“最近一次更新”的数值（对齐项目 logger 的用法）
            if latest_train_stats is not None:
                for k, v in latest_train_stats.items():
                    tb.add_scalar(f"train/{k}", float(v), runner.t_env)

    # final save
    ckpt_path = os.path.join(ckpt_dir, f"t_env_{runner.t_env}.pt")
    save_checkpoint(ckpt_path, learner, t_env=runner.t_env)
    print(f"[done] saved final ckpt: {ckpt_path}")
    runner.close()
    tb.flush()
    tb.close()


# -----------------------------
# CLI
# -----------------------------


def main() -> None:
    p = argparse.ArgumentParser()
    # core
    p.add_argument("--map_name", type=str, default=Config.map_name)
    p.add_argument("--seed", type=int, default=Config.seed)
    p.add_argument("--t_max", type=int, default=Config.t_max)
    p.add_argument("--device", type=str, default=Config.device, choices=["cuda", "cpu"])
    p.add_argument("--checkpoint_path", type=str, default="", help="训练 resume / 评测加载的 checkpoint .pt 路径")
    # save/log/eval
    p.add_argument("--out_dir", type=str, default=Config.out_dir)
    p.add_argument("--run_name", type=str, default="")
    p.add_argument("--log_interval", type=int, default=Config.log_interval)
    p.add_argument("--test_interval", type=int, default=Config.test_interval)
    p.add_argument("--test_nepisode", type=int, default=Config.test_nepisode)
    p.add_argument("--save_interval", type=int, default=Config.save_interval)
    # evaluate-only
    p.add_argument("--evaluate", action="store_true")
    p.add_argument("--render", action="store_true")
    p.add_argument("--save_replay", action="store_true")
    args = p.parse_args()

    cfg = Config()
    cfg.map_name = args.map_name
    cfg.seed = args.seed
    cfg.t_max = args.t_max
    cfg.device = args.device
    cfg.out_dir = args.out_dir
    cfg.run_name = args.run_name
    cfg.log_interval = args.log_interval
    cfg.test_interval = args.test_interval
    cfg.test_nepisode = args.test_nepisode
    cfg.save_interval = args.save_interval

    if args.evaluate:
        device = th.device("cuda" if (cfg.device == "cuda" and th.cuda.is_available()) else "cpu")
        set_seed(cfg.seed)
        env = make_smac_env(cfg, seed=cfg.seed)
        env_info = env.get_env_info()
        n_agents = int(env_info["n_agents"])
        n_actions = int(env_info["n_actions"])
        obs_dim = int(env_info["obs_shape"])
        state_dim = int(env_info["state_shape"])
        episode_limit = int(env_info["episode_limit"])

        mac = MADDPGMAC(cfg, n_agents=n_agents, n_actions=n_actions, obs_dim=obs_dim)
        critic = MADDPGCritic(cfg, state_dim=state_dim, obs_dim=obs_dim, n_agents=n_agents, n_actions=n_actions)
        learner = MADDPGLearner(cfg, mac, critic, n_agents=n_agents, n_actions=n_actions, device=device)
        learner.to(device)

        if not args.checkpoint_path:
            raise SystemExit("--evaluate 需要 --checkpoint_path 指向 .pt 文件")
        t_env = load_checkpoint(args.checkpoint_path, learner)

        runner = EpisodeRunner(env, cfg, n_agents, n_actions, obs_dim, state_dim, episode_limit)
        runner.t_env = t_env
        stats = evaluate(cfg, env, runner, mac, n_eval=cfg.test_nepisode, device=device, render=args.render, save_replay=args.save_replay)
        print(f"[eval ckpt t_env={t_env}] " + " ".join([f"{k}={v:.3f}" for k, v in stats.items()]))
        runner.close()
        return

    train(cfg, args)


if __name__ == "__main__":
    main()

