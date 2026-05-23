#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
clean_lica.py — LICA（Linearly Constrained Actor-Critic）的单文件可读实现
================================================================================

【算法简介】
LICA 是一种多智能体 Actor-Critic 算法，核心思想是：
  - 每个 agent 输出一个动作概率分布 π(u^a | τ^a)
  - 使用一个集中式 Critic（LICA-Critic）将各 agent 的概率分布混合成全局 Q 值
  - Critic 的结构与 QMIX 类似（超网络 + 单调性约束），但输入是动作概率而非动作价值
  - Actor 的优化目标是最大化 Critic 估计的 Q 值 + 熵正则化
  - Critic 使用 TD(λ) 进行训练

【与原 PyMARL2 项目的对应关系】
  - 配置     → src/config/algs/lica.yaml
  - Agent    → src/modules/agents/rnn_agent.py（复用 RNNAgent）
  - MAC      → src/controllers/lica_controller.py（LICAMAC）
  - Critic   → src/modules/critics/lica.py（LICACritic）
  - Learner  → src/learners/lica_learner.py（LICALearner）
  - 训练循环 → src/run/run.py + runners/parallel_runner.py

【运行示例】（在项目根目录 pymarl2/ 下）
  python clean/clean_lica.py --map 3m
  python clean/clean_lica.py --map 3s5z_vs_3s6z --t-max 50000 --device cuda

【依赖】PyTorch、SMAC/SC2（与主项目相同）。
"""

from __future__ import annotations

import argparse
import copy
import os
import random
import sys
import time
from dataclasses import dataclass, field
from functools import partial
from multiprocessing import Pipe, Process
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch as th
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical
from torch.optim import Adam
from torch.utils.tensorboard import SummaryWriter

# -----------------------------------------------------------------------------
# 0. 把 src/ 加入路径，以便复用 StarCraft 环境
# -----------------------------------------------------------------------------
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SRC_ROOT = os.path.join(_REPO_ROOT, "src")
if _SRC_ROOT not in sys.path:
    sys.path.insert(0, _SRC_ROOT)

from envs import REGISTRY as ENV_REGISTRY  # noqa: E402


# =============================================================================
# 1. 配置（对应 lica.yaml + default.yaml 中与 LICA 相关的项）
# =============================================================================

@dataclass
class LICAConfig:
    """
    LICA 所有超参数集中在此。
    字段名尽量与 PyMARL2 的 args 一致，便于和原仓库对照。
    """

    # --- 环境（对应 config/envs/sc2.yaml）---
    map_name: str = "2s3z"
    difficulty: str = "7"
    step_mul: int = 8
    obs_last_action: bool = True       # 观测里是否拼上一步动作
    state_last_action: bool = True      # 全局 state 是否拼 last action
    reward_only_positive: bool = True
    reward_scale: bool = True
    reward_scale_rate: float = 20.0

    # --- Agent 网络 ---
    rnn_hidden_dim: int = 64            # GRU 隐藏层维度
    agent_output_type: str = "pi_logits"  # agent 输出类型：策略 logits

    # --- LICA Critic（混合网络）---
    lica_mixing_embed_dim: int = 64     # 混合网络的嵌入维度（对应 QMIX 的 mixing_embed_dim）
    hypernet_layers: int = 2            # 超网络层数
    hypernet_embed_dim: int = 64        # 超网络隐藏层维度

    # --- 动作选择（Gumbel-Softmax 多项式采样）---
    mask_before_softmax: bool = True    # softmax 前是否 mask 非法动作
    obs_agent_id: bool = True           # 观测中是否拼接 agent ID（one-hot）
    epsilon_start: float = 0.0          # ε 探索起始值（LICA 中通常设为 0）
    epsilon_finish: float = 0.0         # ε 探索结束值
    epsilon_anneal_time: int = 100_000  # ε 退火时间步
    test_greedy: bool = True            # 测试时是否贪婪选择

    # --- 学习超参 ---
    lr: float = 0.0025                  # Actor 学习率
    critic_lr: float = 0.0005           # Critic 学习率
    gamma: float = 0.99                 # 折扣因子
    td_lambda: float = 0.6              # TD(λ) 的 λ 参数
    entropy_coef: float = 0.06          # 熵正则化系数（3s5z_vs_3s6z 用 0.03，其余用 0.06）
    grad_norm_clip: float = 10.0        # 梯度裁剪阈值

    # --- 训练日程 ---
    target_update_interval: int = 200   # 每多少步更新一次目标网络
    critics_update_num: int = 1         # 每次训练更新 Critic 的次数

    # --- 数据与并行 ---
    batch_size_run: int = 8              # 并行环境数（与原项目 lica.yaml 一致）
    buffer_size: int = 128              # 回放缓冲区容量（episode 数）
    batch_size: int = 32                # 每次训练采样的 episode 数
    t_max: int = 10_050_000             # 环境总步数上限

    # --- 日志与测试 ---
    test_interval: int = 20_000         # 每多少环境步测试一次
    test_nepisode: int = 32             # 每次测试跑多少局
    log_interval: int = 2_000           # 日志打印间隔
    learner_log_interval: int = 2_000   # Learner 内部日志间隔
    runner_log_interval: int = 2_000    # Runner 日志间隔

    # --- 其他 ---
    seed: int = 1
    device: str = "cuda"
    use_cuda: bool = True
    save_model: bool = False
    save_model_interval: int = 100_000  # 模型保存间隔


# =============================================================================
# 2. 小工具：TD(λ) 回报计算、ε 退火、熵
# =============================================================================

class EpsilonSchedule:
    """
    线性 ε 退火调度器。
    对应原项目 components/epsilon_schedules.DecayThenFlatSchedule。
    在 LICA 中 ε 通常设为 0（不使用 ε-探索），但保留此接口以兼容框架。
    """

    def __init__(self, start: float, finish: float, time_length: int):
        self.start = start
        self.finish = finish
        self.time_length = max(time_length, 1)
        self.delta = (start - finish) / self.time_length

    def value(self, t_env: int) -> float:
        """根据当前环境步数返回 ε 值。"""
        return max(self.finish, self.start - self.delta * t_env)


def build_td_lambda_targets(
    rewards: th.Tensor,       # [B, T-1, 1]       每步奖励
    terminated: th.Tensor,    # [B, T-1, 1]       是否终止（非 timeout）
    mask: th.Tensor,          # [B, T-1, 1]       有效时间步掩码
    target_qs: th.Tensor,     # [B, T, 1]         目标网络输出的 Q 值
    gamma: float,             # 折扣因子
    td_lambda: float,         # TD(λ) 参数
) -> th.Tensor:
    """
    计算 TD(λ) λ-return 目标值。
    与原项目 src/utils/rl_utils.build_td_lambda_targets 完全一致。

    算法思路（前向视角）：
      G^λ_t = r_t + γ[(1-λ)V(s_{t+1}) + λG^λ_{t+1}]
    从最后一步向前递归计算。

    参数说明：
      rewards:     [B, T-1, 1]  每步奖励
      terminated:  [B, T-1, 1]  episode 是否真正结束（非超时截断）
      mask:        [B, T-1, 1]  有效时间步（排除 padding 和结束后的步）
      target_qs:   [B, T, 1]    目标 Critic 输出的 Q 值（用于 bootstrap）
      gamma:       折扣因子
      td_lambda:   λ 参数，λ=0 时为单步 TD，λ=1 时为 Monte Carlo

    返回：
      targets: [B, T-1, 1]  λ-return 目标值
    """
    B, T = target_qs.shape[0], target_qs.shape[1]
    ret = th.zeros_like(target_qs)

    # 最后一个时间步：如果 episode 未终止，则用 target_qs bootstrap
    ret[:, -1] = target_qs[:, -1] * (1 - th.sum(terminated, dim=1))

    # 从后向前递归计算 λ-return
    for t in range(T - 2, -1, -1):
        ret[:, t] = (
            td_lambda * gamma * ret[:, t + 1]
            + mask[:, t] * (
                rewards[:, t]
                + (1 - td_lambda) * gamma * target_qs[:, t + 1] * (1 - terminated[:, t])
            )
        )

    # 返回 T-1 步的目标（最后一步没有 TD error）
    return ret[:, :-1]


def multinomial_entropy(logits: th.Tensor) -> th.Tensor:
    """
    计算多项式分布的熵。
    对应原项目 components/action_selectors.multinomial_entropy。
    使用 Gumbel-Softmax 分布的熵公式。

    参数：
      logits: [B, A, n_actions]  策略 logits（未 softmax）

    返回：
      entropy: [B, A]  每个 agent 的策略熵
    """
    assert logits.size(-1) > 1
    return GumbelSoftmax(logits=logits).entropy()


class GumbelSoftmax(Categorical):
    """
    Gumbel-Softmax 分布，用于可微分的离散动作采样。
    对应原项目 components/action_selectors.GumbelSoftmax。

    在 LICA 中，Gumbel-Softmax 主要用于：
      1. 计算策略熵（用于熵正则化）
      2. 训练时的动作采样（通过重参数化技巧）
    """

    def __init__(self, logits, probs=None, temperature=1):
        super(GumbelSoftmax, self).__init__(logits=logits, probs=probs)
        self.eps = 1e-20
        self.temperature = temperature

    def sample_gumbel(self):
        """采样 Gumbel 噪声。"""
        U = self.logits.clone()
        U.uniform_(0, 1)
        return -th.log(-th.log(U + self.eps))

    def gumbel_softmax_sample(self):
        """Gumbel-Softmax 采样（软采样，可微分）。"""
        y = self.logits + self.sample_gumbel()
        return th.softmax(y / self.temperature, dim=-1)

    def hard_gumbel_softmax_sample(self):
        """Gumbel-Softmax 硬采样（one-hot，前向离散/反向可微）。"""
        y = self.gumbel_softmax_sample()
        return (th.max(y, dim=-1, keepdim=True)[0] == y).float()

    def rsample(self):
        """可微分采样（重参数化）。"""
        return self.gumbel_softmax_sample()

    def sample(self):
        """采样（detach 后不可微）。"""
        return self.rsample().detach()

    def hard_sample(self):
        """硬采样（detach）。"""
        return self.hard_gumbel_softmax_sample()


def mask_logits_by_avail(logits: th.Tensor, avail: th.Tensor) -> th.Tensor:
    """
    将非法动作的 logits 设为很大的负值，使 softmax 后概率接近 0。
    对应原项目 LICAMAC.forward 中的 mask_before_softmax 逻辑。

    参数：
      logits: [B*A, n_actions]  展平后的策略 logits
      avail:  [B*A, n_actions]  展平后的可用动作掩码（0=不可用，1=可用）

    返回：
      masked_logits: [B*A, n_actions]  mask 后的 logits
    """
    logits = logits.clone()
    logits[avail == 0] = -1e5
    return logits


# =============================================================================
# 3. 神经网络：个体 Agent（RNN 策略网络）
# =============================================================================

class RNNAgent(nn.Module):
    """
    共享参数的 RNN 策略网络，输出动作 logits。
    对应原项目 src/modules/agents/rnn_agent.RNNAgent。

    网络结构：
      输入 (obs) → FC1 → ReLU → GRUCell → FC2 → 动作 logits

    参数说明：
      input_dim:   输入维度（obs 维度 + 可选的 agent_id one-hot）
      n_actions:   动作空间大小
      hidden_dim:  GRU 隐藏层维度

    返回：
      logits:        [B, A, n_actions]  动作 logits（未 softmax）
      hidden_state:  [B, A, hidden_dim] GRU 隐藏状态
    """

    def __init__(self, input_dim: int, n_actions: int, hidden_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.rnn = nn.GRUCell(hidden_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, n_actions)

    def init_hidden(self, batch_size: int = 1) -> th.Tensor:
        """初始化 GRU 隐藏状态。"""
        return self.fc1.weight.new(batch_size, self.rnn.hidden_size).zero_()

    def forward(
        self, inputs: th.Tensor, hidden_state: th.Tensor = None
    ) -> Tuple[th.Tensor, th.Tensor]:
        """
        前向传播。

        参数：
          inputs:        [B*A, input_dim]  所有 agent 的观测拼接
          hidden_state:  [B*A, hidden_dim] 上一步的 GRU 隐藏状态

        返回：
          logits:        [B, A, n_actions]  动作 logits
          hidden_state:  [B, A, hidden_dim] 新的 GRU 隐藏状态
        """
        b, a, e = inputs.size()

        # 第一层全连接 + ReLU
        x = F.relu(self.fc1(inputs.view(-1, e)))

        # GRU 单元
        if hidden_state is not None:
            hidden_state = hidden_state.reshape(-1, self.rnn.hidden_size)
        h = self.rnn(x, hidden_state)

        # 输出层：动作 logits
        logits = self.fc2(h)
        return logits.view(b, a, -1), h.view(b, a, -1)


# =============================================================================
# 4. LICA Critic（集中式混合网络）
# =============================================================================

class LICACritic(nn.Module):
    """
    LICA 的集中式 Critic 网络。
    对应原项目 src/modules/critics/lica.LICACritic。

    网络结构与 QMIX 的 Mixer 类似，但关键区别在于：
      - QMIX 输入：每个 agent 在已选动作上的 Q^a（标量）
      - LICA 输入：每个 agent 的完整动作概率分布 π(u^a)（|U| 维向量）

    网络结构（两层超网络）：
      1. 将动作概率 [1, n_agents * n_actions] 通过超网络权重 w1 映射到隐藏层
      2. 隐藏层通过超网络权重 w_final 映射到全局 Q 值
      3. 偏置 b1, b2 也由全局 state 通过超网络生成

    参数说明：
      n_agents:               agent 数量
      n_actions:              动作空间大小
      state_dim:              全局 state 维度
      mixing_embed_dim:       隐藏层维度（论文中的嵌入维度）
      hypernet_embed_dim:     超网络隐藏层维度

    输入：
      act:     [B, T, n_agents, n_actions]  各 agent 的动作概率分布
      states:  [B, T, state_dim]            全局状态

    返回：
      q:  [B, T, 1]  混合后的全局 Q 值
    """

    def __init__(
        self,
        n_agents: int,
        n_actions: int,
        state_dim: int,
        mixing_embed_dim: int = 64,
        hypernet_embed_dim: int = 64,
    ):
        super().__init__()
        self.n_agents = n_agents
        self.n_actions = n_actions
        self.state_dim = state_dim
        self.mixing_embed_dim = mixing_embed_dim

        # 超网络权重 w1：将动作概率映射到隐藏层
        # 输入维度：n_agents * n_actions（所有 agent 的动作概率拼接）
        # 输出维度：mixing_embed_dim * n_agents * n_actions（用于与动作概率做矩阵乘法）
        self.hyper_w_1 = nn.Sequential(
            nn.Linear(state_dim, hypernet_embed_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hypernet_embed_dim, mixing_embed_dim * n_agents * n_actions),
        )

        # 超网络权重 w_final：将隐藏层映射到全局 Q 值
        self.hyper_w_final = nn.Sequential(
            nn.Linear(state_dim, hypernet_embed_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hypernet_embed_dim, mixing_embed_dim),
        )

        # 第一层偏置 b1(s)：依赖于全局 state
        self.hyper_b_1 = nn.Linear(state_dim, mixing_embed_dim)

        # 第二层偏置 b2(s)：通过一个小型 MLP 生成
        self.hyper_b_2 = nn.Sequential(
            nn.Linear(state_dim, hypernet_embed_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hypernet_embed_dim, 1),
        )

    def forward(self, act: th.Tensor, states: th.Tensor) -> th.Tensor:
        """
        前向传播：将动作概率混合成全局 Q 值。

        参数：
          act:      [B, T, n_agents, n_actions]  各 agent 的动作概率分布
          states:   [B, T, state_dim]            全局状态

        返回：
          q:  [B, T, 1]  混合后的全局 Q 值
        """
        bs = states.size(0)
        states = states.reshape(-1, self.state_dim)

        # 将动作概率展平为 [B*T, 1, n_agents * n_actions]
        action_probs = act.reshape(-1, 1, self.n_agents * self.n_actions)

        # --- 第一层：超网络生成权重和偏置 ---
        w1 = self.hyper_w_1(states)  # [B*T, mixing_embed_dim * n_agents * n_actions]
        b1 = self.hyper_b_1(states)  # [B*T, mixing_embed_dim]

        # 重塑权重用于矩阵乘法
        w1 = w1.view(-1, self.n_agents * self.n_actions, self.mixing_embed_dim)
        b1 = b1.view(-1, 1, self.mixing_embed_dim)

        # 矩阵乘法 + 偏置 + ReLU
        # action_probs: [B*T, 1, n_agents*n_actions]
        # w1:           [B*T, n_agents*n_actions, mixing_embed_dim]
        # 结果:         [B*T, 1, mixing_embed_dim]
        h = th.relu(th.bmm(action_probs, w1) + b1)

        # --- 第二层：超网络生成最终权重 ---
        w_final = self.hyper_w_final(states)  # [B*T, mixing_embed_dim]
        w_final = w_final.view(-1, self.mixing_embed_dim, 1)
        b2 = self.hyper_b_2(states).view(-1, 1, 1)

        # 矩阵乘法得到全局 Q 值
        q = th.bmm(h, w_final) + b2  # [B*T, 1, 1]
        q = q.view(bs, -1, 1)        # [B, T, 1]

        return q


# =============================================================================
# 5. 轨迹容器（EpisodeBatch + ReplayBuffer）
# =============================================================================

class EpisodeBatch:
    """
    一条或多条 episode 的张量容器。
    对应原项目 components/episode_buffer.EpisodeBatch（精简版）。

    关键维度约定：
      B = batch_size    episode 数量
      T = max_seq_length = episode_limit + 1
      A = n_agents      agent 数量
    """

    def __init__(
        self,
        batch_size: int,
        max_seq_length: int,
        n_agents: int,
        n_actions: int,
        obs_shape: int,
        state_shape: int,
        device: th.device,
    ):
        self.batch_size = batch_size
        self.max_seq_length = max_seq_length
        self.device = device

        self.data = {
            "obs": th.zeros(batch_size, max_seq_length, n_agents, obs_shape, device=device),
            "state": th.zeros(batch_size, max_seq_length, state_shape, device=device),
            "avail_actions": th.zeros(batch_size, max_seq_length, n_agents, n_actions, device=device),
            "actions": th.zeros(batch_size, max_seq_length, n_agents, 1, dtype=th.long, device=device),
            "actions_onehot": th.zeros(batch_size, max_seq_length, n_agents, n_actions, device=device),
            "reward": th.zeros(batch_size, max_seq_length, 1, device=device),
            "terminated": th.zeros(batch_size, max_seq_length, 1, dtype=th.uint8, device=device),
            "filled": th.zeros(batch_size, max_seq_length, 1, dtype=th.long, device=device),
        }

    def __getitem__(self, key: str) -> th.Tensor:
        return self.data[key]

    def max_t_filled(self) -> int:
        """
        返回本 batch 中最长 episode 的有效时间步数。
        用于 [:, :max_t] 截断，排除 padding 部分。
        """
        filled = self.data["filled"]  # [B, T, 1]
        if filled.sum() == 0:
            return 0
        return int(th.sum(filled, dim=1).max().item())

    def to(self, device: th.device) -> "EpisodeBatch":
        for k in self.data:
            self.data[k] = self.data[k].to(device)
        self.device = device
        return self


class ReplayBuffer:
    """
    环形回放缓冲区，用于存储和采样 episode。
    对应原项目 components/episode_buffer.ReplayBuffer（精简版）。
    """

    def __init__(self, capacity: int):
        self.capacity = capacity
        self.episodes: List[EpisodeBatch] = []

    def insert(self, ep: EpisodeBatch) -> None:
        """插入一条 episode，超出容量则移除最旧的。"""
        self.episodes.append(ep)
        if len(self.episodes) > self.capacity:
            self.episodes.pop(0)

    def can_sample(self, batch_size: int) -> bool:
        """判断是否可以采样。"""
        return len(self.episodes) >= batch_size

    def sample(self, batch_size: int) -> EpisodeBatch:
        """随机采样 batch_size 条 episode 并在 batch 维拼接。"""
        chosen = random.sample(self.episodes, batch_size)
        return concat_episodes(chosen)


def concat_episodes(episodes: List[EpisodeBatch]) -> EpisodeBatch:
    """
    将多个 EpisodeBatch 在 batch_size 维度拼接。
    对应原项目 EpisodeBatch.concat_episodes。
    """
    if not episodes:
        raise ValueError("Cannot concat empty list of episodes")

    first = episodes[0]
    total_bs = sum(ep.batch_size for ep in episodes)
    max_t = max(ep.max_seq_length for ep in episodes)

    combined = EpisodeBatch(
        batch_size=total_bs,
        max_seq_length=max_t,
        n_agents=first.data["obs"].size(2),
        n_actions=first.data["avail_actions"].size(3),
        obs_shape=first.data["obs"].size(3),
        state_shape=first.data["state"].size(2),
        device=first.device,
    )

    offset = 0
    for ep in episodes:
        bs = ep.batch_size
        t = ep.max_seq_length
        for key in combined.data:
            combined.data[key][offset : offset + bs, :t] = ep.data[key][:, :t]
        offset += bs

    return combined


# =============================================================================
# 6. LICAMAC（多智能体控制器）
# =============================================================================

class LICAMAC:
    """
    多智能体控制器，负责：
      - 维护所有 agent 的隐藏状态
      - 构建输入观测（拼接 agent_id、last_action 等）
      - 前向传播得到动作概率
      - 动作选择（训练时用 Gumbel-Softmax 采样，测试时贪婪选择）

    对应原项目 src/controllers/lica_controller.LICAMAC。
    """

    def __init__(
        self,
        agent: RNNAgent,
        n_agents: int,
        n_actions: int,
        obs_shape: int,
        obs_agent_id: bool = True,
        obs_last_action: bool = False,
        mask_before_softmax: bool = True,
        device: th.device = th.device("cpu"),
    ):
        self.agent = agent
        self.n_agents = n_agents
        self.n_actions = n_actions
        self.obs_shape = obs_shape
        self.obs_agent_id = obs_agent_id
        self.obs_last_action = obs_last_action
        self.mask_before_softmax = mask_before_softmax
        self.device = device

        # 计算实际输入维度
        self.input_dim = self._calc_input_dim()

        # 隐藏状态（在每次 rollout 开始时初始化）
        self.hidden_states = None

    def _calc_input_dim(self) -> int:
        """计算 agent 观测的实际输入维度。"""
        dim = self.obs_shape
        if self.obs_agent_id:
            dim += self.n_agents  # agent_id one-hot
        if self.obs_last_action:
            dim += self.n_actions  # 上一步动作 one-hot
        return dim

    def init_hidden(self, batch_size: int) -> None:
        """
        初始化所有 agent 的隐藏状态。
        在每个 episode 开始时调用。

        参数：
          batch_size:  并行环境数（即 episode 数）
        """
        # 隐藏状态形状：[batch_size * n_agents, hidden_dim]
        self.hidden_states = self.agent.init_hidden(batch_size * self.n_agents).to(self.device)

    def _build_inputs(
        self,
        obs: th.Tensor,           # [B, A, obs_shape]
        avail_actions: th.Tensor, # [B, A, n_actions]
        last_actions: th.Tensor = None,  # [B, A, 1]
    ) -> th.Tensor:
        """
        构建 agent 网络的输入。

        参数：
          obs:           [B, A, obs_shape]      原始观测
          avail_actions: [B, A, n_actions]      可用动作掩码
          last_actions:  [B, A, 1]              上一步动作索引

        返回：
          inputs: [B, A, input_dim]  拼接后的输入
        """
        inputs = [obs]

        if self.obs_agent_id:
            # 拼接 agent_id one-hot
            agent_ids = th.eye(self.n_agents, device=self.device).unsqueeze(0).expand(obs.size(0), -1, -1)
            inputs.append(agent_ids)

        if self.obs_last_action and last_actions is not None:
            # 拼接上一步动作的 one-hot
            last_actions_onehot = F.one_hot(last_actions.squeeze(-1), self.n_actions).float()
            inputs.append(last_actions_onehot)

        return th.cat(inputs, dim=-1)

    def forward(
        self,
        obs: th.Tensor,
        avail_actions: th.Tensor,
        last_actions: th.Tensor = None,
        test_mode: bool = False,
        gumbel: bool = False,
    ) -> th.Tensor:
        """
        前向传播：计算所有 agent 的动作概率/ logits。

        参数：
          obs:           [B, A, obs_shape]      当前观测
          avail_actions: [B, A, n_actions]      可用动作掩码
          last_actions:  [B, A, 1]              上一步动作索引
          test_mode:     是否为测试模式（测试时不做 Gumbel 采样）
          gumbel:        是否使用 Gumbel-Softmax（训练时为 True）

        返回：
          agent_outs: [B, A, n_actions]  动作概率（或 logits，如果 gumbel=True）
        """
        # 构建输入
        inputs = self._build_inputs(obs, avail_actions, last_actions)

        # 通过 RNN agent
        agent_outs, self.hidden_states = self.agent(inputs, self.hidden_states)

        # 如果输出类型是 pi_logits，进行 softmax
        if self.agent_output_type == "pi_logits":
            if self.mask_before_softmax:
                # 将非法动作的 logits 设为很大的负值
                agent_outs = agent_outs.reshape(-1, self.n_actions)
                avail_flat = avail_actions.reshape(-1, self.n_actions)
                agent_outs = mask_logits_by_avail(agent_outs, avail_flat)
                agent_outs = agent_outs.reshape(obs.size(0), self.n_agents, self.n_actions)

            if gumbel:
                # 训练时返回 logits（后续用 Gumbel-Softmax 采样）
                return agent_outs

            # 测试时返回 softmax 概率
            agent_outs = F.softmax(agent_outs, dim=-1)

        return agent_outs

    def select_actions(
        self,
        batch: "EpisodeBatch",
        t: int,
        t_env: int,
        bs: List[int] = None,
        test_mode: bool = False,
        epsilon_schedule: EpsilonSchedule = None,
    ) -> th.Tensor:
        """
        选择动作（基于 batch 的方式，参考 clean_vmix.py）。

        参数：
          batch:             EpisodeBatch 对象（包含所有环境的完整数据）
          t:                 当前时间步索引
          t_env:             当前环境步数（用于 ε 退火）
          bs:                需要选择动作的环境索引列表（None 表示所有环境）
          test_mode:         是否为测试模式
          epsilon_schedule:  ε 调度器

        返回：
          actions: [B', A]  选择的动作索引（B' = len(bs) 或 B）
        """
        # 对所有环境执行前向传播（保持 hidden_states 一致）
        obs = batch["obs"][:, t]
        avail_actions = batch["avail_actions"][:, t]
        last_actions = batch["actions"][:, t - 1] if t > 0 else th.zeros(
            batch.batch_size, self.n_agents, 1, dtype=th.long, device=self.device
        )

        if test_mode:
            agent_outs = self.forward(obs, avail_actions, last_actions, test_mode=True, gumbel=False)
        else:
            agent_logits = self.forward(obs, avail_actions, last_actions, test_mode=False, gumbel=True)

        if test_mode:
            # 测试模式：贪婪选择（取概率最大的动作）
            all_actions = agent_outs.argmax(dim=-1, keepdim=True).squeeze(-1)  # [B, A]
        else:
            # 训练模式：使用 Gumbel-Softmax 采样
            gumbel_dist = GumbelSoftmax(logits=agent_logits.view(-1, self.n_actions))
            action_onehot = gumbel_dist.hard_sample()  # [B*A, n_actions, 1]
            all_actions = action_onehot.argmax(dim=-1, keepdim=True)  # [B*A, 1]
            all_actions = all_actions.view(obs.size(0), self.n_agents).squeeze(-1)  # [B, A]

        if bs is None:
            return all_actions
        else:
            # 只返回指定环境的动作
            return all_actions[bs]

    @property
    def agent_output_type(self) -> str:
        return "pi_logits"

    def parameters(self):
        """返回 agent 网络的所有参数。"""
        return self.agent.parameters()

    def cuda(self):
        """将网络移到 GPU。"""
        self.agent.cuda()

    def train(self):
        """设置为训练模式。"""
        self.agent.train()

    def eval(self):
        """设置为评估模式。"""
        self.agent.eval()

    def state_dict(self):
        return self.agent.state_dict()

    def load_state_dict(self, state_dict):
        self.agent.load_state_dict(state_dict)


# =============================================================================
# 7. LICALearner（训练器）
# =============================================================================

class LICALearner:
    """
    LICA 训练器，负责：
      1. 训练 Critic（TD(λ) 损失）
      2. 训练 Actor（最大化 Q 值 + 熵正则化）

    对应原项目 src/learners/lica_learner.LICALearner。

    训练流程：
      - 先从 replay buffer 采样一个 batch 的 episode
      - 先训练 Critic：用 TD(λ) 计算目标值，最小化 TD error
      - 再训练 Actor：用 Critic 估计的 Q 值作为奖励，最大化 Q + 熵
    """

    def __init__(
        self,
        mac: LICAMAC,
        critic: LICACritic,
        config: LICAConfig,
        device: th.device,
    ):
        self.mac = mac
        self.critic = critic
        self.config = config
        self.device = device

        # 目标 Critic 网络（用于计算 TD 目标）
        self.target_critic = copy.deepcopy(self.critic)

        # 优化器
        self.agent_optimizer = Adam(params=self.mac.parameters(), lr=config.lr)
        self.critic_optimizer = Adam(params=self.critic.parameters(), lr=config.critic_lr)

        # 训练统计
        self.critic_training_steps = 0
        self.last_target_update_step = 0
        self.log_stats_t = -config.learner_log_interval - 1
        self.log_stats_t_agent = -config.learner_log_interval - 1

        # NaN/Inf 梯度跳过统计
        self.critic_skip_count = 0
        self.actor_skip_count = 0
        self.critic_total_steps = 0
        self.actor_total_steps = 0

        # 日志缓存
        self.running_log: Dict[str, List[float]] = {
            "critic_loss": [],
            "critic_grad_norm": [],
            "td_error_abs": [],
            "target_mean": [],
            "q_t_mean": [],
            "mix_loss": [],
            "entropy": [],
            "agent_grad_norm": [],
        }

    def train(self, batch: EpisodeBatch, t_env: int) -> Dict[str, float]:
        """
        执行一次训练步骤。

        参数：
          batch:   采样的 episode batch
          t_env:   当前环境步数（用于日志）

        返回：
          log:  训练指标字典
        """
        # 先训练 Critic
        critic_log = self.train_critic_td(batch, t_env)

        # 再训练 Actor
        actor_log = self.train_actor(batch, t_env)

        # 合并日志
        return {**critic_log, **actor_log}

    def train_critic_td(self, batch: EpisodeBatch, t_env: int) -> Dict[str, float]:
        """
        训练 Critic 网络，使用 TD(λ) 损失。
        对应原项目 LICALearner.train_critic_td。

        损失函数：
          L = Σ (Q(s, π) - y)^2
        其中 y 是 TD(λ) 目标值。

        参数：
          batch:   episode batch
          t_env:   当前环境步数

        返回：
          log:  Critic 训练指标
        """
        self.critic_total_steps += 1

        # 提取 batch 数据
        rewards = batch["reward"]              # [B, T, 1]
        actions_onehot = batch["actions_onehot"]  # [B, T, A, n_actions]
        terminated = batch["terminated"].float()  # [B, T, 1]
        mask = batch["filled"].float()         # [B, T, 1]

        # 计算有效时间步掩码（排除 episode 结束后的步）
        mask[:, 1:] = mask[:, 1:] * (1 - terminated[:, :-1])

        with th.no_grad():
            # 用目标 Critic 计算 Q 值
            target_q_vals = self.target_critic(actions_onehot, batch["state"])

            # 计算 TD(λ) 目标值
            targets = build_td_lambda_targets(
                rewards=rewards[:, :-1],
                terminated=terminated[:, :-1],
                mask=mask[:, :-1],
                target_qs=target_q_vals,
                gamma=self.config.gamma,
                td_lambda=self.config.td_lambda,
            )

        # 用当前 Critic 计算 Q 值
        q_t = self.critic(actions_onehot[:, :-1], batch["state"][:, :-1])

        # 计算 TD error
        td_error = q_t - targets.detach()

        # 应用掩码
        masked_td_error = td_error * mask[:, :-1]

        # 计算损失（均方误差）
        loss = (masked_td_error ** 2).sum() / mask[:, :-1].sum()

        # 检查 loss 是否有限（NaN/Inf 保护）
        if not th.isfinite(loss):
            self.critic_skip_count += 1
            mask_elems = max(mask[:, :-1].sum().item(), 1e-8)
            return {
                "critic_loss": float("nan"),
                "critic_grad_norm": 0.0,
                "td_error_abs": 0.0,
                "q_t_mean": 0.0,
                "target_mean": 0.0,
                "critic_skipped": 1.0,
            }

        # 反向传播
        self.critic_optimizer.zero_grad()
        loss.backward()
        grad_norm = th.nn.utils.clip_grad_norm_(
            self.critic.parameters(), self.config.grad_norm_clip
        )

        # 检查梯度是否有限（NaN/Inf 保护，跳过本次更新避免污染参数）
        if not th.isfinite(grad_norm):
            self.critic_optimizer.zero_grad()  # 清除无效梯度
            self.critic_skip_count += 1
            mask_elems = max(mask[:, :-1].sum().item(), 1e-8)
            return {
                "critic_loss": loss.item(),
                "critic_grad_norm": 0.0,
                "td_error_abs": (masked_td_error.abs().sum().item() / mask_elems),
                "q_t_mean": (q_t * mask[:, :-1]).sum().item() / mask_elems,
                "target_mean": (targets * mask[:, :-1]).sum().item() / mask_elems,
                "critic_skipped": 1.0,
            }

        self.critic_optimizer.step()
        self.critic_training_steps += 1

        # 记录统计
        mask_elems = max(mask[:, :-1].sum().item(), 1e-8)
        log = {
            "critic_loss": loss.item(),
            "critic_grad_norm": grad_norm,
            "td_error_abs": (masked_td_error.abs().sum().item() / mask_elems),
            "q_t_mean": (q_t * mask[:, :-1]).sum().item() / mask_elems,
            "target_mean": (targets * mask[:, :-1]).sum().item() / mask_elems,
            "critic_skipped": 0.0,
        }

        # 定期更新目标网络
        if (
            self.critic_training_steps - self.last_target_update_step
        ) / self.config.target_update_interval >= 1.0:
            self._update_targets()
            self.last_target_update_step = self.critic_training_steps

        return log

    def train_actor(self, batch: EpisodeBatch, t_env: int) -> Dict[str, float]:
        """
        训练 Actor 网络，最大化 Critic 估计的 Q 值 + 熵正则化。
        对应原项目 LICALearner.train（Actor 部分）。

        损失函数：
          L_actor = -Q(s, π) - β * H(π)
        其中 β 是熵系数，H(π) 是策略熵。

        参数：
          batch:   episode batch
          t_env:   当前环境步数

        返回：
          log:  Actor 训练指标
        """
        self.actor_total_steps += 1

        bs = batch.batch_size
        max_t = batch.max_seq_length
        terminated = batch["terminated"][:, :-1].float()
        mask = batch["filled"][:, :-1].float()
        avail_actions = batch["avail_actions"][:, :-1]

        # 计算有效时间步掩码（与原项目一致：mask[:, 1:] = mask[:, 1:] * (1 - terminated[:, :-1])）
        mask[:, 1:] = mask[:, 1:] * (1 - terminated[:, :-1])

        # 用 Actor 网络计算策略输出和熵
        agent_probs_list = []
        agent_entropy_list = []

        # 初始化隐藏状态
        self.mac.init_hidden(bs)

        for t in range(max_t - 1):
            # 前向传播（使用 Gumbel-Softmax 模式）
            obs = batch["obs"][:, t]
            avail = avail_actions[:, t]
            # 原项目 _build_inputs 用 actions_onehot[:, t-1] 作为 last_action 输入
            # t=0 时用全零，t>0 时用 t-1 时刻的动作
            if t == 0:
                last_actions = th.zeros(bs, self.mac.n_agents, 1, dtype=th.long, device=self.device)
            else:
                last_actions = batch["actions"][:, t - 1]

            agent_logits = self.mac.forward(obs, avail, last_actions, test_mode=False, gumbel=True)

            # 计算策略熵
            agent_entropy = multinomial_entropy(agent_logits).mean(dim=-1, keepdim=True)

            # 计算动作概率（softmax）
            agent_probs = F.softmax(agent_logits, dim=-1)

            agent_probs_list.append(agent_probs)
            agent_entropy_list.append(agent_entropy)

        # 拼接时间维度
        mac_out = th.stack(agent_probs_list, dim=1)  # [B, T-1, A, n_actions]
        mac_out_entropy = th.stack(agent_entropy_list, dim=1)  # [B, T-1, A, 1]

        # Mask 不可用动作，重新归一化
        mac_out[avail_actions == 0] = 0
        mac_out = mac_out / mac_out.sum(dim=-1, keepdim=True)
        mac_out[avail_actions == 0] = 0

        # 用 Critic 计算全局 Q 值
        mix_loss = self.critic(mac_out, batch["state"][:, :-1])

        # 应用掩码
        mask_expanded = mask.expand_as(mix_loss)
        entropy_mask = mask.clone()

        # 计算平均 Q 值和熵
        mix_loss = (mix_loss * mask_expanded).sum() / mask_expanded.sum()
        entropy_loss = (mac_out_entropy * entropy_mask).sum() / entropy_mask.sum()

        # 动态调整熵系数
        entropy_ratio = self.config.entropy_coef / max(entropy_loss.item(), 1e-8)

        # Actor 损失：最大化 Q + 熵
        actor_loss = -mix_loss - entropy_ratio * entropy_loss

        # 检查 loss 是否有限（NaN/Inf 保护）
        if not th.isfinite(actor_loss):
            self.actor_skip_count += 1
            return {
                "mix_loss": float("nan"),
                "entropy": float("nan"),
                "agent_grad_norm": 0.0,
                "actor_skipped": 1.0,
            }

        # 反向传播
        self.agent_optimizer.zero_grad()
        actor_loss.backward()
        grad_norm = th.nn.utils.clip_grad_norm_(
            list(self.mac.parameters()), self.config.grad_norm_clip
        )

        # 检查梯度是否有限（NaN/Inf 保护，跳过本次更新避免污染参数）
        if not th.isfinite(grad_norm):
            self.agent_optimizer.zero_grad()  # 清除无效梯度
            self.actor_skip_count += 1
            return {
                "mix_loss": mix_loss.item(),
                "entropy": entropy_loss.item(),
                "agent_grad_norm": 0.0,
                "actor_skipped": 1.0,
            }

        self.agent_optimizer.step()

        return {
            "mix_loss": mix_loss.item(),
            "entropy": entropy_loss.item(),
            "agent_grad_norm": grad_norm,
            "actor_skipped": 0.0,
        }

    def _update_targets(self):
        """将当前 Critic 的参数复制到目标 Critic。"""
        self.target_critic.load_state_dict(self.critic.state_dict())

    def get_skip_stats(self) -> Dict[str, float]:
        """
        获取梯度跳过统计信息。

        返回：
          stats:  包含 Critic 和 Actor 的跳过次数和比例
        """
        critic_skip_rate = self.critic_skip_count / max(self.critic_total_steps, 1)
        actor_skip_rate = self.actor_skip_count / max(self.actor_total_steps, 1)
        return {
            "critic_skip_count": self.critic_skip_count,
            "critic_total_steps": self.critic_total_steps,
            "critic_skip_rate": critic_skip_rate,
            "actor_skip_count": self.actor_skip_count,
            "actor_total_steps": self.actor_total_steps,
            "actor_skip_rate": actor_skip_rate,
        }

    def cuda(self):
        """将所有网络移到 GPU。"""
        self.mac.cuda()
        self.critic.cuda()
        self.target_critic.cuda()

    def train_mode(self):
        """设置为训练模式。"""
        self.mac.train()
        self.critic.train()

    def eval_mode(self):
        """设置为评估模式。"""
        self.mac.eval()
        self.critic.eval()

    def save_models(self, path: str):
        """保存模型。"""
        os.makedirs(path, exist_ok=True)
        th.save(self.mac.state_dict(), f"{path}/agent.th")
        th.save(self.critic.state_dict(), f"{path}/critic.th")
        th.save(self.agent_optimizer.state_dict(), f"{path}/agent_opt.th")
        th.save(self.critic_optimizer.state_dict(), f"{path}/critic_opt.th")

    def load_models(self, path: str):
        """加载模型。"""
        self.mac.load_state_dict(th.load(f"{path}/agent.th", map_location=self.device))
        self.critic.load_state_dict(th.load(f"{path}/critic.th", map_location=self.device))
        self.target_critic.load_state_dict(self.critic.state_dict())
        self.agent_optimizer.load_state_dict(th.load(f"{path}/agent_opt.th", map_location=self.device))
        self.critic_optimizer.load_state_dict(th.load(f"{path}/critic_opt.th", map_location=self.device))


# =============================================================================
# 8. 并行环境 Worker 和 Pool（参考 clean_vmix.py）
# =============================================================================

class _CloudpickleWrapper:
    """使用 cloudpickle 序列化环境，避免多进程共享内存问题。"""

    def __init__(self, x):
        self.x = x

    def __getstate__(self):
        import cloudpickle

        return cloudpickle.dumps(self.x)

    def __setstate__(self, ob):
        import pickle

        self.x = pickle.loads(ob)


def env_worker(remote, env_fn_wrapped: _CloudpickleWrapper):
    """
    并行环境工作进程。

    每个 worker 进程独立运行一个环境实例，通过 Pipe 与主进程通信。
    返回字典格式的数据，更清晰易读。
    """
    env = env_fn_wrapped.x()

    while True:
        cmd, data = remote.recv()

        if cmd == "step":
            actions = data
            reward, terminated, env_info = env.step(actions)

            remote.send(
                {
                    "state": env.get_state(),
                    "avail_actions": env.get_avail_actions(),
                    "obs": env.get_obs(),
                    "reward": reward,
                    "terminated": terminated,
                    "info": env_info,
                }
            )

        elif cmd == "reset":
            env.reset()
            remote.send(
                {
                    "state": env.get_state(),
                    "avail_actions": env.get_avail_actions(),
                    "obs": env.get_obs(),
                }
            )

        elif cmd == "close":
            env.close()
            remote.close()
            break

        elif cmd == "get_env_info":
            env_info = {
                "episode_limit": env.episode_limit,
                "n_agents": env.n_agents,
                "n_actions": env.n_actions,
                "state_shape": env.get_state_size(),
                "obs_shape": env.get_obs_size(),
            }
            remote.send(env_info)

        else:
            raise NotImplementedError(cmd)


class ParallelSC2Pool:
    """
    多进程并行 SC2 环境池。

    参考 clean_vmix.py 的 ParallelSC2Pool 设计，只负责：
    1. 创建和管理并行环境进程
    2. 提供环境信息（n_agents, n_actions 等）
    3. 关闭环境

    数据收集逻辑在 collect_parallel_rollout 函数中实现。
    """

    def __init__(self, config: LICAConfig, env_fn, env_args):
        self.config = config
        self.n_run = config.batch_size_run

        # 创建并行环境
        self.parent_conns, self.worker_conns = zip(*[Pipe() for _ in range(self.n_run)])
        env_fn_wrapped = _CloudpickleWrapper(partial(env_fn, **env_args))
        self.ps = [
            Process(target=env_worker, args=(conn, env_fn_wrapped))
            for conn in self.worker_conns
        ]
        for p in self.ps:
            p.daemon = True
            p.start()

        # 获取环境信息
        self.parent_conns[0].send(("get_env_info", None))
        self.env_info = self.parent_conns[0].recv()

        self.n_agents = self.env_info["n_agents"]
        self.n_actions = self.env_info["n_actions"]
        self.obs_shape = self.env_info["obs_shape"]
        self.state_shape = self.env_info["state_shape"]
        self.episode_limit = self.env_info["episode_limit"]

    def close(self):
        """关闭所有环境。"""
        for conn in self.parent_conns:
            try:
                conn.send(("close", None))
            except (BrokenPipeError, OSError):
                pass
        for p in self.ps:
            p.join(timeout=5)


def _to_env_tensor(data, device: th.device) -> th.Tensor:
    """将环境返回的 numpy 数据转换为 PyTorch tensor。"""
    return th.tensor(np.array(data, dtype=np.float32), device=device)


def collect_parallel_rollout(
    mac: LICAMac,
    pool: ParallelSC2Pool,
    episode_limit: int,
    obs_shape: int,
    state_shape: int,
    n_agents: int,
    n_actions: int,
    device: th.device,
    t_env: int,
    epsilon_schedule: EpsilonSchedule,
    test_mode: bool = False,
) -> Tuple["EpisodeBatch", List[float], int, List[Dict]]:
    """
    一次并行 rollout，收集 batch_size_run 条 episode 的数据。

    参考 clean_vmix.py 的 collect_parallel_rollout 设计：
    - 使用 EpisodeBatch 对象管理数据
    - 环境终止后不再更新该环境的 obs/state/avail_actions
    - filled 在环境终止后自然停止增长（形成 padding）
    - select_actions 传入完整 batch，通过 bs 参数选择未终止环境

    返回：
      - batch: 所有 episode 的数据
      - episode_returns: 每个 episode 的 return
      - n_env_steps: 总环境步数
      - all_infos: 每个 episode 的 info 列表（用于统计胜率等）
    """
    n_run = pool.n_run
    batch = EpisodeBatch(
        n_run, episode_limit + 1, n_agents, n_actions, obs_shape, state_shape, device
    )
    mac.init_hidden(n_run)

    # 重置所有环境
    for conn in pool.parent_conns:
        conn.send(("reset", None))
    for i, conn in enumerate(pool.parent_conns):
        data = conn.recv()
        batch.data["obs"][i, 0] = _to_env_tensor(data["obs"], device)
        batch.data["state"][i, 0] = _to_env_tensor(data["state"], device)
        batch.data["avail_actions"][i, 0] = _to_env_tensor(data["avail_actions"], device)
        batch.data["filled"][i, 0, 0] = 1

    t = 0
    terminated = [False] * n_run
    episode_returns = [0.0] * n_run
    n_env_steps = 0
    all_infos: List[Dict] = [{} for _ in range(n_run)]

    while True:
        envs_alive = [i for i, term in enumerate(terminated) if not term]
        if not envs_alive:
            break

        # 选择动作（传入完整 batch，只返回未终止环境的动作）
        actions = mac.select_actions(batch, t, t_env, bs=envs_alive, test_mode=test_mode, epsilon_schedule=epsilon_schedule)

        # 将动作写入 batch
        for j, b_idx in enumerate(envs_alive):
            batch.data["actions"][b_idx, t] = actions[j].unsqueeze(-1)
            batch.data["actions_onehot"][b_idx, t] = F.one_hot(
                actions[j].long(), num_classes=n_actions
            ).float()

        # 发送动作到未终止的环境
        action_ptr = 0
        for b_idx in range(n_run):
            if not terminated[b_idx]:
                pool.parent_conns[b_idx].send(("step", actions[action_ptr].cpu().numpy()))
                action_ptr += 1

        # 接收结果
        for b_idx in envs_alive:
            data = pool.parent_conns[b_idx].recv()
            info = data["info"]
            all_infos[b_idx] = info

            batch.data["reward"][b_idx, t, 0] = data["reward"]
            episode_returns[b_idx] += data["reward"]
            n_env_steps += 1

            # 判断是否终止（episode_limit 超时不算真正的终止）
            term_flag = data["terminated"] and not info.get("episode_limit", False)
            batch.data["terminated"][b_idx, t, 0] = term_flag

            if data["terminated"]:
                terminated[b_idx] = True
            else:
                # 只有未终止的环境才更新下一时间步的观测
                batch.data["obs"][b_idx, t + 1] = _to_env_tensor(data["obs"], device)
                batch.data["state"][b_idx, t + 1] = _to_env_tensor(data["state"], device)
                batch.data["avail_actions"][b_idx, t + 1] = _to_env_tensor(
                    data["avail_actions"], device
                )
                batch.data["filled"][b_idx, t + 1, 0] = 1

        t += 1

    return batch, episode_returns, n_env_steps, all_infos


# =============================================================================
# 10. 评估函数
# =============================================================================

def evaluate(
    mac: LICAMAC,
    pool: ParallelSC2Pool,
    episode_limit: int,
    obs_shape: int,
    state_shape: int,
    n_agents: int,
    n_actions: int,
    n_episodes: int = 40,
    device: th.device = th.device("cpu"),
) -> Dict:
    """
    评估当前策略（使用并行环境池）。

    返回：
      stats:  评估统计
    """
    mac.eval()

    # 每次评估使用一个并行 rollout
    batch, episode_returns, n_env_steps, all_infos = collect_parallel_rollout(
        mac=mac,
        pool=pool,
        episode_limit=episode_limit,
        obs_shape=obs_shape,
        state_shape=state_shape,
        n_agents=n_agents,
        n_actions=n_actions,
        device=device,
        t_env=0,  # 评估时不使用 ε 探索
        epsilon_schedule=None,
        test_mode=True,
    )

    # 计算胜率
    wins = sum(1 for info in all_infos if info.get("battle_won", False))

    mac.train()  # 恢复训练模式

    return {
        "test_win_rate": wins / max(len(all_infos), 1),
        "test_return_mean": np.mean(episode_returns),
        "test_return_std": np.std(episode_returns),
    }


# =============================================================================
# 11. 训练主循环
# =============================================================================

def train(config: LICAConfig):
    """
    LICA 训练主循环。

    流程：
      1. 初始化环境、网络、优化器
      2. 循环：
         a. 用并行环境收集数据
         b. 存入 replay buffer
         c. 从 buffer 采样 batch 训练
         d. 定期评估和记录日志
    """
    # 设置随机种子
    random.seed(config.seed)
    np.random.seed(config.seed)
    th.manual_seed(config.seed)

    # 设置设备
    device = th.device("cuda" if th.cuda.is_available() and config.use_cuda else "cpu")
    config.device = device

    # 创建 tensorboard writer
    log_dir = os.path.join(_REPO_ROOT, "results", "tb_logs", f"lica_{config.map_name}_seed{config.seed}_{int(time.time())}")
    os.makedirs(log_dir, exist_ok=True)
    writer = SummaryWriter(log_dir)

    # 初始化环境
    env_fn = ENV_REGISTRY["sc2"]
    env_args = {
        "map_name": config.map_name,
        "difficulty": config.difficulty,
        "step_mul": config.step_mul,
        "seed": config.seed,
    }

    # 获取环境信息（用一个临时环境）
    temp_env = env_fn(**env_args)
    n_agents = temp_env.n_agents
    n_actions = temp_env.n_actions
    obs_shape = temp_env.get_obs_size()
    state_shape = temp_env.get_state_size()
    episode_limit = temp_env.episode_limit
    temp_env.close()

    print(f"[clean_lica] 环境: {config.map_name}")
    print(f"  n_agents={n_agents}, n_actions={n_actions}")
    print(f"  obs_shape={obs_shape}, state_shape={state_shape}")
    print(f"  episode_limit={episode_limit}")

    # 创建 Agent 网络
    agent_input_dim = obs_shape
    if config.obs_agent_id:
        agent_input_dim += n_agents
    if config.obs_last_action:
        agent_input_dim += n_actions

    agent = RNNAgent(
        input_dim=agent_input_dim,
        n_actions=n_actions,
        hidden_dim=config.rnn_hidden_dim,
    ).to(device)

    # 创建 MAC
    mac = LICAMAC(
        agent=agent,
        n_agents=n_agents,
        n_actions=n_actions,
        obs_shape=obs_shape,
        obs_agent_id=config.obs_agent_id,
        obs_last_action=config.obs_last_action,
        mask_before_softmax=config.mask_before_softmax,
        device=device,
    )

    # 创建 Critic
    critic = LICACritic(
        n_agents=n_agents,
        n_actions=n_actions,
        state_dim=state_shape,
        mixing_embed_dim=config.lica_mixing_embed_dim,
        hypernet_embed_dim=config.hypernet_embed_dim,
    ).to(device)

    # 创建 Learner
    learner = LICALearner(
        mac=mac,
        critic=critic,
        config=config,
        device=device,
    )
    learner.train_mode()

    # 创建并行环境池
    pool = ParallelSC2Pool(config, env_fn, env_args)

    # 创建 Replay Buffer
    buffer = ReplayBuffer(capacity=config.buffer_size)

    # ε 调度器
    eps_schedule = EpsilonSchedule(
        start=config.epsilon_start,
        finish=config.epsilon_finish,
        time_length=config.epsilon_anneal_time,
    )

    # 训练循环
    t_env = 0
    episode_num = 0
    last_test_t = 0
    last_log_t = 0
    last_save_t = 0

    print(f"[clean_lica] 开始训练，t_max={config.t_max}")

    while t_env < config.t_max:
        # 使用 collect_parallel_rollout 收集数据
        batch, episode_returns, n_env_steps, all_infos = collect_parallel_rollout(
            mac=mac,
            pool=pool,
            episode_limit=episode_limit,
            obs_shape=obs_shape,
            state_shape=state_shape,
            n_agents=n_agents,
            n_actions=n_actions,
            device=device,
            t_env=t_env,
            epsilon_schedule=eps_schedule,
        )
        t_env += n_env_steps
        episode_num += 1

        # 存入 buffer
        buffer.insert(batch)

        # 计算训练回合回报均值
        valid_returns = [r for r in episode_returns if r > 0]
        if valid_returns:
            train_return_mean = np.mean(valid_returns)
            train_return_std = np.std(valid_returns)
        else:
            train_return_mean = np.mean(episode_returns)
            train_return_std = np.std(episode_returns)

        # 训练
        if buffer.can_sample(config.batch_size):
            sample = buffer.sample(config.batch_size)

            # 训练 Critic 多次
            for _ in range(config.critics_update_num):
                log = learner.train(sample, t_env)

            # 记录训练指标到 tensorboard
            if t_env - last_log_t >= config.log_interval:
                # 上报回合回报到 tensorboard
                writer.add_scalar("train/return_mean", train_return_mean, t_env)
                writer.add_scalar("train/return_std", train_return_std, t_env)

                writer.add_scalar("train/critic_loss", log.get("critic_loss", 0), t_env)
                writer.add_scalar("train/mix_loss", log.get("mix_loss", 0), t_env)
                writer.add_scalar("train/entropy", log.get("entropy", 0), t_env)
                writer.add_scalar("train/critic_grad_norm", log.get("critic_grad_norm", 0), t_env)
                writer.add_scalar("train/agent_grad_norm", log.get("agent_grad_norm", 0), t_env)
                writer.add_scalar("train/td_error_abs", log.get("td_error_abs", 0), t_env)
                writer.add_scalar("train/q_t_mean", log.get("q_t_mean", 0), t_env)
                writer.add_scalar("train/target_mean", log.get("target_mean", 0), t_env)

                # 上报梯度跳过统计到 tensorboard
                skip_stats = learner.get_skip_stats()
                writer.add_scalar("train/critic_skip_count", skip_stats["critic_skip_count"], t_env)
                writer.add_scalar("train/critic_skip_rate", skip_stats["critic_skip_rate"], t_env)
                writer.add_scalar("train/actor_skip_count", skip_stats["actor_skip_count"], t_env)
                writer.add_scalar("train/actor_skip_rate", skip_stats["actor_skip_rate"], t_env)

                last_log_t = t_env

        # 定期评估
        if t_env - last_test_t >= config.test_interval:
            test_stats = evaluate(
                mac=mac,
                pool=pool,
                episode_limit=episode_limit,
                obs_shape=obs_shape,
                state_shape=state_shape,
                n_agents=n_agents,
                n_actions=n_actions,
                n_episodes=config.test_nepisode,
                device=device,
            )

            # 记录评估指标到 tensorboard
            writer.add_scalar("test/win_rate", test_stats["test_win_rate"], t_env)
            writer.add_scalar("test/return_mean", test_stats["test_return_mean"], t_env)
            writer.add_scalar("test/return_std", test_stats["test_return_std"], t_env)

            # 打印统计
            skip_stats = learner.get_skip_stats()
            print(
                f"[t={t_env}] "
                f"win_rate={test_stats['test_win_rate']:.3f} | "
                f"test_return={test_stats['test_return_mean']:.2f} | "
                f"train_return={train_return_mean:.2f} | "
                f"episodes={episode_num} | "
                f"critic_skip={skip_stats['critic_skip_count']}/{skip_stats['critic_total_steps']}({skip_stats['critic_skip_rate']:.2%}) | "
                f"actor_skip={skip_stats['actor_skip_count']}/{skip_stats['actor_total_steps']}({skip_stats['actor_skip_rate']:.2%})"
            )

            last_test_t = t_env

        # 定期保存模型
        if config.save_model and t_env - last_save_t >= config.save_model_interval:
            save_dir = os.path.join(log_dir, "models", f"t_{t_env}")
            learner.save_models(save_dir)
            print(f"[clean_lica] 模型已保存到 {save_dir}")
            last_save_t = t_env

    # 训练结束
    if config.save_model:
        save_dir = os.path.join(log_dir, "models", "final")
        learner.save_models(save_dir)
        print(f"[clean_lica] 最终模型已保存到 {save_dir}")

    # 关闭资源
    pool.close()
    writer.close()
    print("[clean_lica] 训练完成。")


# =============================================================================
# 12. 命令行入口
# =============================================================================

def parse_args() -> LICAConfig:
    """解析命令行参数。"""
    p = argparse.ArgumentParser(description="Clean LICA on SMAC (StarCraft II)")
    p.add_argument("--map", default="2s3z", help="SMAC 地图名，如 3m / 3s5z_vs_3s6z")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--t-max", type=int, default=None, help="总环境步数上限")
    p.add_argument("--buffer-size", type=int, default=None, help="回放缓冲区容量")
    p.add_argument("--batch-size", type=int, default=None, help="训练 batch size")
    p.add_argument("--batch-size-run", type=int, default=None,
                   help="并行环境数（默认 8，与 lica.yaml 一致；设为 1 则单环境）")
    p.add_argument("--lr", type=float, default=None, help="Actor 学习率")
    p.add_argument("--critic-lr", type=float, default=None, help="Critic 学习率")
    p.add_argument("--entropy-coef", type=float, default=None,
                   help="熵正则化系数（3s5z_vs_3s6z 建议 0.03，其余 0.06）")
    p.add_argument("--device", choices=["cuda", "cpu"], default=None)
    p.add_argument("--no-cuda", action="store_true")
    p.add_argument("--save-model", action="store_true", help="是否保存模型")
    args = p.parse_args()

    cfg = LICAConfig(map_name=args.map, seed=args.seed)

    if args.t_max is not None:
        cfg.t_max = args.t_max
    if args.buffer_size is not None:
        cfg.buffer_size = args.buffer_size
    if args.batch_size is not None:
        cfg.batch_size = args.batch_size
    if args.batch_size_run is not None:
        cfg.batch_size_run = args.batch_size_run
    if args.lr is not None:
        cfg.lr = args.lr
    if args.critic_lr is not None:
        cfg.critic_lr = args.critic_lr
    if args.entropy_coef is not None:
        cfg.entropy_coef = args.entropy_coef
    if args.device is not None:
        cfg.device = args.device
    if args.no_cuda:
        cfg.use_cuda = False
    if args.save_model:
        cfg.save_model = True

    return cfg


if __name__ == "__main__":
    config = parse_args()
    train(config)
