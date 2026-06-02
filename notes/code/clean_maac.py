#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
clean_maac.py - readable single-file MAAC implementation for PyMARL2 SMAC.

MAAC reference:
  Shariq Iqbal and Fei Sha, "Actor-Attention-Critic for Multi-Agent
  Reinforcement Learning" (ICML 2019), and the official MAAC/ directory.

What this file keeps from the paper / official implementation:
  - decentralized discrete actors;
  - a centralized attention critic with one Q head per agent;
  - multi-head dot-product attention over other agents' (observation, action)
    encodings;
  - soft actor-critic style target and policy updates;
  - the discrete-action baseline b_i = sum_a pi_i(a|o_i) Q_i(o, (a, a_-i)).

What is adapted for SMAC:
  - the environment is the current project's SMAC wrapper, as in clean_vmix.py;
  - actors are recurrent by default because SMAC is partially observable;
  - actors are shared across homogeneous SMAC agents and receive one-hot agent id;
  - SMAC's global team reward is used as each MAAC critic head's reward;
  - all action sampling and policy probabilities are masked by avail_actions.

Run from the repository root:
  python clean/clean_maac.py --map 3m
  python clean/clean_maac.py --map 2s3z --t-max 50000 --device cuda
"""

from __future__ import annotations

import argparse
import inspect
import os
import random
import sys
import time
from dataclasses import dataclass
from itertools import chain
from multiprocessing import Pipe, Process
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch as th
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical
from torch.optim import Adam
from torch.utils.tensorboard import SummaryWriter


_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SRC_ROOT = os.path.join(_REPO_ROOT, "src")
if _SRC_ROOT not in sys.path:
    sys.path.insert(0, _SRC_ROOT)

from envs import REGISTRY as ENV_REGISTRY  # noqa: E402


@dataclass
class MAACConfig:
    """MAAC 训练配置。

    参数说明：
      map_name/difficulty/step_mul: SMAC 地图、难度和每个决策动作对应的游戏帧数。
      env_obs_last_action/state_last_action: 是否让 SMAC wrapper 在观测/全局状态里拼接上一动作。
      obs_agent_id/policy_obs_last_action: 本文件的 MAC 额外给 actor 拼接 agent id / 上一动作。
      actor_* / critic_* / attend_heads: actor RNN 与 attention critic 的网络规模。
      gamma/tau/alpha: 折扣因子、target network 软更新系数、SAC 熵温度。
      use_expected_*: 离散动作下用精确期望替代采样估计；默认关闭以贴近原 MAAC。
      critic_team_q_loss: True 时用 VDN-style Q_tot loss；False 时用 MAAC per-agent loss。通常取决于环境的奖励是全局的还是个体的
      epsilon_*: 训练采样时的合法动作概率平滑探索；默认关闭，主要靠策略随机性探索。
      store_winning_eval_episodes: 是否把 greedy 评估中胜利的 episode 写入 replay。
      winning_eval_replay_copies: 每条胜利评估轨迹写入 replay 的份数。
      batch_size_run/buffer_size/batch_size/train_steps_per_rollout: 并行采样、回放和更新节奏。
      test_interval/test_nepisode/log_interval: 评估与 TensorBoard 记录频率。
    """

    # SMAC environment. These names mirror src/config/envs/sc2.yaml where useful.
    map_name: str = "2s3z"
    difficulty: str = "7"
    step_mul: int = 8
    env_obs_last_action: bool = False
    state_last_action: bool = True
    reward_only_positive: bool = True
    reward_scale: bool = True
    reward_scale_rate: float = 20.0

    # Actor inputs. policy_obs_last_action is appended by this MAC, not by SMAC.
    obs_agent_id: bool = True
    policy_obs_last_action: bool = True

    # Networks.
    actor_hidden_dim: int = 128
    actor_rnn_hidden_dim: int = 128
    critic_hidden_dim: int = 128
    attend_heads: int = 4
    norm_critic_inputs: bool = True

    # Soft actor-critic parameters. alpha is the entropy temperature.
    gamma: float = 0.99
    tau: float = 0.005
    alpha: float = 0.01
    pi_lr: float = 5e-4
    q_lr: float = 5e-4
    critic_weight_decay: float = 1e-4
    attention_reg_coef: float = 1e-4
    policy_reg_coef: float = 1e-3
    grad_norm_clip: float = 10.0

    # Critic target 的两种估计方式：
    #
    #   False（默认，MAAC/SAC 采样式）：
    #     对下一状态的 target actor 策略 pi'(a'|o') 采样一组 joint action a'，
    #     然后用 target_critic(next_obs, sampled_a') 得到 target Q。
    #     这更接近 MAAC 官方实现和连续动作 SAC 的“采样估计”思想；
    #     缺点是 target 方差更大，优点是 critic 看到的是一组真实 joint action 上下文。
    #
    #   True（离散动作期望式）：
    #     因为 SMAC 是离散动作，可以对 agent i 自己的动作精确求和：
    #       V_i(o') = sum_a pi_i(a|o'_i) [Q_i(o', a, a'_-i) - alpha log pi_i(a|o'_i)]
    #     这样能降低 Bellman target 的采样方差。
    #     但注意：其他 agent 的 a'_-i 仍来自采样，否则联合动作全枚举会指数爆炸；
    #     而且之前实验里这个低方差 target 容易让 critic 过快自洽到低价值平台，
    #     所以当前默认保持 False，作为消融/调参开关使用。
    use_expected_critic_target: bool = False

    # Actor loss 的两种形式：
    #   False（默认）：使用 MAAC/COMA 风格 score-function 更新，并显式计算反事实基线
    #     b_i = sum_a pi_i(a|o_i) Q_i(o, (a, a_-i))，再用 A_i = Q_i - b_i 更新 actor。
    #   True：使用离散 SAC 风格期望 loss E_a[alpha log pi(a|o_i) - Q_i(o,a)]，
    #     方差更低，但不再是 MAAC 论文强调的反事实优势形式。
    use_expected_policy_loss: bool = False

    # Critic loss 的 reward 口径：
    #   False（默认）：每个 Q_i 各自拟合同一个 Bellman target，这是 MAAC 论文和
    #     MAAC/ 子目录官方代码的形式；在 SMAC team reward 下等价于把 team reward
    #     作为每个 agent head 的共同学习信号。最近的 tensorboard 对比里，这条路径
    #     比硬改成 VDN-style 更能保持已学到的胜率。
    #   True：把 per-agent Q_i 汇总成 VDN-style Q_tot=sum_i Q_i，再拟合团队 reward；
    #     这是面向纯团队 reward 的可选适配，但必须注意 actor advantage 也要使用
    #     Q_tot 口径，否则 critic 监督和 actor 信号会错配。
    critic_team_q_loss: bool = True

    # 仅当 critic_team_q_loss=True 且 use_expected_policy_loss=False 时生效。
    #   True：actor 的反事实 baseline 改用 team-Q counterfactual：
    #     A_i = Q_tot(o, a_i, a_-i) - sum_a pi_i(a|o_i) Q_tot(o, a, a_-i)。
    #     这和 VDN-style critic loss 口径一致，但需要为每个 agent 的每个候选动作
    #     额外前向 critic，训练会慢一些。
    #   False：即使 critic 用 Q_tot loss，actor 仍使用 MAAC 默认的单 head Q_i baseline；
    #     计算便宜，但 Q_i 分解欠约束时容易出现优势函数噪声。
    use_team_counterfactual_policy: bool = True
    epsilon_start: float = 0.0
    epsilon_finish: float = 0.0
    epsilon_anneal_time: int = 500_000
    store_winning_eval_episodes: bool = False
    winning_eval_replay_copies: int = 1

    # Rollout / replay schedule.
    batch_size_run: int = 8
    buffer_size: int = 5000
    batch_size: int = 32
    train_steps_per_rollout: int = 8
    t_max: int = 2_050_000

    # Logging / evaluation.
    test_interval: int = 20_000
    test_nepisode: int = 32
    log_interval: int = 2_000
    save_model: bool = False
    save_model_interval: int = 100_000

    seed: int = 1
    device: str = "cuda"
    use_cuda: bool = True
    test_greedy: bool = True


def hard_update(target: nn.Module, source: nn.Module) -> None:
    """把 source 网络参数完整复制到 target。

    参数：
      target: 被覆盖的目标网络，常用于 target_actor/target_critic 初始化。
      source: 参数来源网络，通常是当前在线网络。
    """
    target.load_state_dict(source.state_dict())


def soft_update(target: nn.Module, source: nn.Module, tau: float) -> None:
    """Polyak/soft update：target = (1 - tau) * target + tau * source。

    参数：
      target: 慢速移动的目标网络。
      source: 在线网络。
      tau: 软更新系数，越小 target 越平滑，越大跟随越快。
    """
    with th.no_grad():
        for target_param, source_param in zip(target.parameters(), source.parameters()):
            target_param.data.mul_(1.0 - tau).add_(source_param.data, alpha=tau)


def disable_gradients(module: nn.Module) -> None:
    """临时关闭 module 的梯度。

    参数：
      module: 需要冻结的网络；这里主要在 actor 更新时冻结 critic。
    """
    for p in module.parameters():
        p.requires_grad_(False)


def enable_gradients(module: nn.Module) -> None:
    """恢复 module 的梯度开关。

    参数：
      module: 之前通过 disable_gradients 冻结过的网络。
    """
    for p in module.parameters():
        p.requires_grad_(True)


def _safe_action_probs(logits: th.Tensor, avail_actions: th.Tensor) -> th.Tensor:
    """对 logits 做合法动作 masked softmax，并处理阵亡单位全 0 availability。

    参数：
      logits: shape [..., n_actions]，actor 输出的未归一化动作分数。
      avail_actions: 与 logits 同 shape，1 表示合法动作，0 表示非法动作。

    返回：
      shape [..., n_actions] 的概率分布；非法动作概率为 0，全 0 行用均匀分布兜底。
    """
    logits = logits.clone()
    # SMAC 中死亡单位可能没有合法动作；先把非法动作压到极小，避免被采样。
    avail = avail_actions.float()
    logits[avail == 0] = -1e10
    # 如果一整行都没有合法动作，直接把 logits 置 0，避免 softmax(-inf) 产生 NaN。
    dead = avail.sum(dim=-1, keepdim=True) <= 0
    if dead.any():
        logits = th.where(dead.expand_as(logits), th.zeros_like(logits), logits)
    probs = F.softmax(logits, dim=-1) * avail
    denom = probs.sum(dim=-1, keepdim=True)
    # 正常单位在合法动作上重新归一化；阵亡单位后面再用完整均匀分布兜底。
    uniform = avail / avail.sum(dim=-1, keepdim=True).clamp_min(1.0)
    probs = th.where(denom > 0, probs / denom.clamp_min(1e-8), uniform)
    dead_uniform = th.ones_like(probs) / probs.shape[-1]
    probs = th.where(dead.expand_as(probs), dead_uniform, probs)
    return th.nan_to_num(probs, nan=0.0, posinf=0.0, neginf=0.0)


def _epsilon_by_t(cfg: MAACConfig, t_env: int) -> float:
    """计算当前环境步的线性退火探索强度。

    参数：
      cfg: 包含 epsilon_start/epsilon_finish/epsilon_anneal_time 的配置。
      t_env: 已交互的环境步数。

    返回：
      当前用于 rollout 采样的概率平滑系数 epsilon。
    """
    frac = min(max(float(t_env) / max(float(cfg.epsilon_anneal_time), 1.0), 0.0), 1.0)
    return cfg.epsilon_start + frac * (cfg.epsilon_finish - cfg.epsilon_start)


def _smooth_action_probs(probs: th.Tensor, avail_actions: th.Tensor, eps: float) -> th.Tensor:
    """把策略概率与合法动作均匀分布混合，用于训练期探索。

    参数：
      probs: 已经 mask 并归一化的策略概率。
      avail_actions: 合法动作 mask，保证探索不会选非法动作。
      eps: 混合强度，0 表示完全使用策略，1 表示完全均匀探索。

    返回：
      平滑后的合法动作概率分布。
    """
    if eps <= 0.0:
        return probs
    avail = avail_actions.float()
    n_avail = avail.sum(dim=-1, keepdim=True)
    dead = n_avail <= 0
    # 只在合法动作集合上加均匀探索；这比传统 epsilon-greedy 更适合 stochastic actor。
    uniform = avail / n_avail.clamp_min(1.0)
    smoothed = (1.0 - eps) * probs + eps * uniform
    smoothed = smoothed * avail
    denom = smoothed.sum(dim=-1, keepdim=True)
    smoothed = th.where(denom > 0, smoothed / denom.clamp_min(1e-8), uniform)
    dead_uniform = th.ones_like(probs) / probs.shape[-1]
    smoothed = th.where(dead.expand_as(smoothed), dead_uniform, smoothed)
    return th.nan_to_num(smoothed, nan=0.0, posinf=0.0, neginf=0.0)


def _sample_from_probs(probs: th.Tensor) -> Tuple[th.Tensor, th.Tensor, th.Tensor]:
    """从离散概率分布采样动作。

    参数：
      probs: shape [..., n_actions]，每行是一个 categorical 分布。

    返回：
      actions: shape [...] 的 int64 动作索引。
      onehot: shape [..., n_actions] 的 one-hot 动作。
      log_pi: shape [..., 1]，采样动作对应的 log 概率。
    """
    flat = probs.reshape(-1, probs.shape[-1])
    dist = Categorical(probs=flat)
    act = dist.sample()
    log_pi = dist.log_prob(act).view(*probs.shape[:-1], 1)
    onehot = F.one_hot(act, num_classes=probs.shape[-1]).float().view_as(probs)
    return act.view(*probs.shape[:-1]), onehot, log_pi


def _greedy_from_probs(probs: th.Tensor) -> th.Tensor:
    """返回每个概率分布的 argmax 动作。

    参数：
      probs: shape [..., n_actions] 的动作概率。

    返回：
      shape [...] 的 greedy 动作索引。
    """
    return probs.argmax(dim=-1).long()


class RecurrentDiscreteActor(nn.Module):
    """共享的 SMAC 离散 actor：局部观测 -> 动作 logits。

    参数说明：
      input_dim: 单个 agent 的 actor 输入维度，通常是 obs + last_action + agent_id。
      n_actions: SMAC 离散动作数。
      hidden_dim: 前馈层隐藏维度。
      rnn_hidden_dim: GRUCell 隐状态维度。

    共享说明：
      这里实例化的是一个 actor 网络，所有 agent 共用同一套参数。
      为了让共享网络仍能区分不同智能体，输入里默认拼接 one-hot agent id。
      共享 actor 是 SMAC 同质 agent 的常见做法，可减少参数量并提高样本效率。
    """

    def __init__(self, input_dim: int, n_actions: int, hidden_dim: int, rnn_hidden_dim: int):
        """初始化共享 actor 的 MLP-GRU-MLP 结构。

        参数：
          input_dim: 单个 agent 输入特征维度。
          n_actions: 离散动作数。
          hidden_dim: MLP 隐藏层维度。
          rnn_hidden_dim: GRUCell 隐状态维度。
        """
        super().__init__()
        self.input_dim = input_dim
        self.n_actions = n_actions
        self.rnn_hidden_dim = rnn_hidden_dim
        # fc1 先编码单步输入；GRUCell 跨时间维护每个 agent 的局部历史。
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.rnn = nn.GRUCell(hidden_dim, rnn_hidden_dim)
        # fc2/out 把 recurrent hidden 映射成每个离散动作的 logits。
        self.fc2 = nn.Linear(rnn_hidden_dim, hidden_dim)
        self.out = nn.Linear(hidden_dim, n_actions)

    def init_hidden(self, batch_size: int, n_agents: int, device: th.device) -> th.Tensor:
        """创建 actor RNN 初始隐状态。

        参数：
          batch_size: 并行 episode 数或训练 batch episode 数。
          n_agents: 每个环境里的 agent 数。
          device: 隐状态所在设备。

        返回：
          shape [B, A, rnn_hidden_dim] 的零隐状态。
        """
        return th.zeros(batch_size, n_agents, self.rnn_hidden_dim, device=device)

    def forward_step(self, inputs: th.Tensor, hidden: th.Tensor) -> Tuple[th.Tensor, th.Tensor]:
        """前向推进一个时间步。

        参数：
          inputs: shape [B, A, input_dim]，每个 agent 当前步输入。
          hidden: shape [B, A, rnn_hidden_dim]，上一时间步隐状态。

        返回：
          logits: shape [B, A, n_actions]，未 mask 的动作 logits。
          h: shape [B, A, rnn_hidden_dim]，更新后的隐状态。
        """
        B, A, _ = inputs.shape
        # 网络参数共享，因此把 batch 和 agent 维合并后一次性过同一个 MLP/GRU。
        x = F.leaky_relu(self.fc1(inputs.reshape(B * A, -1)))
        h = self.rnn(x, hidden.reshape(B * A, -1)).view(B, A, self.rnn_hidden_dim)
        logits = self.out(F.leaky_relu(self.fc2(h)))
        return logits.view(B, A, self.n_actions), h

    def forward_sequence(self, inputs: th.Tensor, hidden: Optional[th.Tensor] = None) -> th.Tensor:
        """前向推进完整序列，训练时用于重算整条 episode 的策略。

        参数：
          inputs: shape [B, T, A, input_dim]。
          hidden: 可选初始隐状态；不传则使用全 0。

        返回：
          shape [B, T, A, n_actions] 的 logits 序列。
        """
        B, T, A, _ = inputs.shape
        if hidden is None:
            hidden = self.init_hidden(B, A, inputs.device)
        logits = []
        h = hidden
        for t in range(T):
            logit_t, h = self.forward_step(inputs[:, t], h)
            logits.append(logit_t)
        return th.stack(logits, dim=1)


class AttentionCritic(nn.Module):
    """
    Official MAAC-style attention critic.

    For each agent i, Q_i(o, a) is produced from:
      - agent i's own observation encoding (without its current action);
      - attention-weighted encodings of every other agent's (observation, action).
    The final head outputs Q_i for all possible actions of agent i; gathering by
    the sampled/executed action gives the scalar Q used in critic and policy loss.

    参数说明：
      n_agents: agent 数。
      obs_dim: critic 看到的单 agent 输入维度，此处是 obs 或 obs + agent_id。
      n_actions: 离散动作数。
      hidden_dim: attention 编码维度。
      attend_heads: 多头注意力头数。
      norm_in: 是否对 critic 输入做 BatchNorm1d。

    共享说明：
      MAAC 的 critic 是 centralized critic，但输出是每个 agent 一个 Q_i。
      本实现中 state/action encoders 和最终 Q head 是按 agent 分开的 ModuleList；
      key/query/value 的 attention 投影在所有 agent 间共享，用 shared_parameters()
      和 scale_shared_grads() 模仿官方实现的共享梯度缩放。

    MAAC 设计点：
      critic 不把所有其他 agent 信息简单拼接，而是让 agent i 用自身状态作为 query，
      对其他 agent 的 (obs, action) 编码做注意力聚合。这是 MAAC 的核心创新：
      critic 可学习“当前 agent 应该关注哪些队友/敌人相关 agent 的动作信息”。
    """

    def __init__(
        self,
        n_agents: int,
        obs_dim: int,
        n_actions: int,
        hidden_dim: int = 128,
        attend_heads: int = 4,
        norm_in: bool = True,
    ):
        """构造多头 attention critic。

        参数：
          n_agents: agent 数。
          obs_dim: critic 使用的单 agent observation 维度。
          n_actions: 离散动作数。
          hidden_dim: 编码和 Q head 隐藏维度。
          attend_heads: attention 头数。
          norm_in: 是否在输入 encoder 前使用 BatchNorm1d。
        """
        super().__init__()
        if hidden_dim % attend_heads != 0:
            raise ValueError("critic_hidden_dim must be divisible by attend_heads")
        self.n_agents = n_agents
        self.obs_dim = obs_dim
        self.n_actions = n_actions
        self.hidden_dim = hidden_dim
        self.attend_heads = attend_heads

        self.critic_encoders = nn.ModuleList()
        self.state_encoders = nn.ModuleList()
        self.critics = nn.ModuleList()
        for _ in range(n_agents):
            # 每个 agent 有自己的 (obs_i, action_i) encoder。
            # 这部分不共享，因为不同 agent 的 critic head 可以学习不同信用分配模式。
            sa_encoder = nn.Sequential()
            if norm_in:
                sa_encoder.add_module("bn", nn.BatchNorm1d(obs_dim + n_actions, affine=False))
            sa_encoder.add_module("fc", nn.Linear(obs_dim + n_actions, hidden_dim))
            sa_encoder.add_module("act", nn.LeakyReLU())
            self.critic_encoders.append(sa_encoder)

            # state_encoder 只编码 agent i 自己的 observation，用来产生 selector/query。
            #
            # 这里刻意没有把 agent i 的当前动作 a_i 放进 selector/query。论文公式里
            # query/key 都可以理解为来自 g(o, a)，但 MAAC 官方代码采用了这个工程化
            # 变体：
            #   Query_i / selector_i <- obs_i
            #   Key_j, Value_j       <- obs_j + action_j
            #
            # 这种 Q 与 K/V 来源不对称不是 attention 的数学错误；它类似 cross-attention，
            # 只要求二者投影到同一 attention 维度，不要求原始输入完全相同。语义上等价于：
            # agent i 根据“我当前看到什么”，去关注“其他 agent 看到什么且做了什么”。
            #
            # 这样做的主要收益是高效计算 MAAC/COMA 风格反事实 baseline。最终 Q head 会
            # 一次性输出 all_q_i = Q_i(o, a_i, a_-i) for all a_i，因此 baseline
            #   b_i = sum_a pi_i(a|o_i) Q_i(o, (a, a_-i))
            # 可以单次 forward 精确计算。如果 selector/query 也依赖 a_i，那么不同候选
            # 动作会产生不同 attention 权重，baseline 就必须枚举每个 a_i 重新 forward
            # critic，表达力更强但训练更慢、实现也更复杂。
            #
            # 因此当前实现和 MAAC/ 子目录官方代码一致：其他 agent 的动作通过 K/V 影响
            # attention context，当前 agent 自己的动作则通过最终 all_q_i 的动作维体现。
            s_encoder = nn.Sequential()
            if norm_in:
                s_encoder.add_module("bn", nn.BatchNorm1d(obs_dim, affine=False))
            s_encoder.add_module("fc", nn.Linear(obs_dim, hidden_dim))
            s_encoder.add_module("act", nn.LeakyReLU())
            self.state_encoders.append(s_encoder)

            # 每个 agent 一个最终 Q head，输出该 agent 对所有可选动作的 Q_i(o, a_i, a_-i)。
            self.critics.append(
                nn.Sequential(
                    nn.Linear(2 * hidden_dim, hidden_dim),
                    nn.LeakyReLU(),
                    nn.Linear(hidden_dim, n_actions),
                )
            )

        head_dim = hidden_dim // attend_heads
        # 以下三组 extractor 是 attention 的共享投影：
        # key/value 来自其他 agent 的 (obs, action) 编码，selector/query 来自自身 obs 编码。
        self.key_extractors = nn.ModuleList(
            [nn.Linear(hidden_dim, head_dim, bias=False) for _ in range(attend_heads)]
        )
        self.selector_extractors = nn.ModuleList(
            [nn.Linear(hidden_dim, head_dim, bias=False) for _ in range(attend_heads)]
        )
        self.value_extractors = nn.ModuleList(
            [
                nn.Sequential(nn.Linear(hidden_dim, head_dim), nn.LeakyReLU())
                for _ in range(attend_heads)
            ]
        )
        self.shared_modules = [
            self.key_extractors,
            self.selector_extractors,
            self.value_extractors,
            self.critic_encoders,
        ]

    def shared_parameters(self) -> Iterable[nn.Parameter]:
        """返回官方 MAAC 中应视作共享模块的参数。

        返回：
          attention 投影和 critic_encoders 的参数迭代器。
        """
        return chain(*[m.parameters() for m in self.shared_modules])

    def scale_shared_grads(self) -> None:
        """缩放共享模块梯度，避免按 agent 累加后梯度量级放大 n_agents 倍。"""
        for p in self.shared_parameters():
            if p.grad is not None:
                p.grad.data.mul_(1.0 / self.n_agents)

    def forward(
        self,
        obs: th.Tensor,                 # [N, A, obs_dim]
        actions_onehot: th.Tensor,      # [N, A, n_actions]
        return_all_q: bool = False,
        regularize: bool = False,
        return_attend: bool = False,
    ):
        """计算每个 agent 的集中式 Q。

        参数：
          obs: shape [N, A, obs_dim]，N 通常是 B*T 展平后的样本数。
          actions_onehot: shape [N, A, n_actions]，所有 agent 的动作 one-hot。
          return_all_q: True 时额外返回每个 agent 对全部动作的 Q 向量。
          regularize: True 时返回 attention logits 的 L2 正则项。
          return_attend: True 时返回 attention 权重，便于可视化/诊断。

        返回：
          长度为 n_agents 的 list；每项通常是 q_i，或包含 q_i/all_q/reg/attend 的 tuple。
        """
        N, A, _ = obs.shape
        if A != self.n_agents:
            raise ValueError(f"Expected {self.n_agents} agents, got {A}")

        sa_encodings = []
        s_encodings = []
        for a_i in range(self.n_agents):
            # MAAC critic 的输入包含所有 agent 的动作；但 agent i 的最终 head 会输出所有 a_i 的 Q。
            sa_in = th.cat([obs[:, a_i], actions_onehot[:, a_i]], dim=-1)
            sa_encodings.append(self.critic_encoders[a_i](sa_in))
            s_encodings.append(self.state_encoders[a_i](obs[:, a_i]))

        # 多头注意力：每个 head 都对所有 agent 编码生成 key/value/query。
        all_head_keys = [[extractor(enc) for enc in sa_encodings] for extractor in self.key_extractors]
        all_head_values = [[extractor(enc) for enc in sa_encodings] for extractor in self.value_extractors]
        all_head_selectors = [
            [extractor(enc) for enc in s_encodings] for extractor in self.selector_extractors
        ]

        other_values_by_agent: List[List[th.Tensor]] = [[] for _ in range(self.n_agents)]
        attend_logits_by_agent: List[List[th.Tensor]] = [[] for _ in range(self.n_agents)]
        attend_probs_by_agent: List[List[th.Tensor]] = [[] for _ in range(self.n_agents)]

        for keys, values, selectors in zip(all_head_keys, all_head_values, all_head_selectors):
            for a_i, selector in enumerate(selectors):
                # agent i 不 attend 自己；自己的信息由 s_encodings[a_i] 直接进入最终 Q head。
                other_keys = [k for j, k in enumerate(keys) if j != a_i]
                other_vals = [v for j, v in enumerate(values) if j != a_i]
                if not other_keys:
                    other_values_by_agent[a_i].append(th.zeros_like(selector))
                    continue
                key_stack = th.stack(other_keys).permute(1, 2, 0)      # [N, head_dim, A-1]
                value_stack = th.stack(other_vals).permute(1, 2, 0)    # [N, head_dim, A-1]
                # scaled dot-product attention：query(selector) 与其他 agent keys 做匹配。
                logits = th.matmul(selector.view(N, 1, -1), key_stack) / np.sqrt(selector.shape[-1])
                weights = F.softmax(logits, dim=-1)
                # 聚合后的 other_values 表示“对 agent i 当前决策最相关的其他 agent 信息”。
                other_values = (value_stack * weights).sum(dim=2)
                other_values_by_agent[a_i].append(other_values)
                attend_logits_by_agent[a_i].append(logits)
                attend_probs_by_agent[a_i].append(weights)

        results = []
        for a_i in range(self.n_agents):
            # 最终 critic 输入 = 自身 obs 编码 + 每个 attention head 汇总的其他 agent 信息。
            critic_in = th.cat([s_encodings[a_i], *other_values_by_agent[a_i]], dim=-1)
            all_q = self.critics[a_i](critic_in)
            act_idx = actions_onehot[:, a_i].argmax(dim=-1, keepdim=True)
            # critic loss 用已执行动作的 Q；policy loss/期望 target 可要求返回 all_q。
            q = all_q.gather(1, act_idx)

            ret = [q]
            if return_all_q:
                ret.append(all_q)
            if regularize:
                if attend_logits_by_agent[a_i]:
                    reg = sum((logit ** 2).mean() for logit in attend_logits_by_agent[a_i])
                else:
                    reg = th.tensor(0.0, device=obs.device)
                ret.append((reg,))
            if return_attend:
                ret.append(attend_probs_by_agent[a_i])
            results.append(ret[0] if len(ret) == 1 else tuple(ret))
        return results


class EpisodeBatch:
    """单个并行 rollout batch 的张量容器。

    参数说明：
      batch_size: 并行 episode 数。
      max_seq_length: episode_limit + 1；多 1 步用于存 next_obs/next_avail。
      n_agents/n_actions: agent 数和离散动作数。
      obs_shape/state_shape: SMAC 局部观测和全局状态维度。
      device: 张量所在设备。

    字段说明：
      obs/state/avail_actions 在 t 和 t+1 都会存；actions/reward/terminated 只在前 T 步使用。
      filled 标记真实时间步，padding 或 episode 结束后的空位不会参与训练。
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
        """预分配一个 episode batch 的所有张量。

        参数：
          batch_size: episode batch 大小。
          max_seq_length: 序列长度，通常是 episode_limit + 1。
          n_agents: agent 数。
          n_actions: 离散动作数。
          obs_shape: 单 agent 局部观测维度。
          state_shape: 全局状态维度。
          device: 张量所在设备。
        """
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
            "terminated": th.zeros(batch_size, max_seq_length, 1, device=device),
            "filled": th.zeros(batch_size, max_seq_length, 1, device=device),
        }

    def __getitem__(self, key: str) -> th.Tensor:
        """按字段名取张量。

        参数：
          key: data 字典中的字段名，如 "obs"、"actions_onehot"。

        返回：
          对应字段的 torch.Tensor。
        """
        return self.data[key]


class ReplayBuffer:
    """按 episode 存储的回放池，默认放 CPU 以节省 GPU 显存。

    参数说明：
      capacity: 最多保留的 episode 数。
    """

    def __init__(self, capacity: int):
        """初始化空回放池。

        参数：
          capacity: 最多保留的 episode 数，超过后丢弃最旧 episode。
        """
        self.capacity = int(capacity)
        self.episodes: List[EpisodeBatch] = []

    def insert(self, batch: EpisodeBatch, indices: Optional[Sequence[int]] = None) -> None:
        """把并行采样得到的 batch 拆成单条 episode 后写入 buffer。

        参数：
          batch: shape [batch_size_run, T, ...] 的采样结果。
          indices: 可选 episode 下标；不传则插入 batch 中全部 episode。
        """
        selected = range(batch.batch_size) if indices is None else indices
        for b in selected:
            # 每条 episode 单独拷到 CPU，sample 时再搬回训练 device。
            one = EpisodeBatch(
                1,
                batch.max_seq_length,
                batch["obs"].shape[2],
                batch["avail_actions"].shape[3],
                batch["obs"].shape[3],
                batch["state"].shape[2],
                th.device("cpu"),
            )
            for k, v in batch.data.items():
                one.data[k][0].copy_(v[b].detach().cpu())
            self.episodes.append(one)
        if len(self.episodes) > self.capacity:
            self.episodes = self.episodes[-self.capacity :]

    def can_sample(self, batch_size: int) -> bool:
        """判断当前 buffer 是否足够采样一个训练 batch。

        参数：
          batch_size: 需要采样的 episode 数。
        """
        return len(self.episodes) >= batch_size

    def sample(self, batch_size: int, device: th.device) -> EpisodeBatch:
        """随机采样若干完整 episode 并拷贝到目标设备。

        参数：
          batch_size: 采样 episode 数。
          device: 输出 batch 的设备，通常是 cuda 或 cpu。

        返回：
          EpisodeBatch，shape [batch_size, T, ...]。
        """
        episodes = random.sample(self.episodes, batch_size)
        first = episodes[0]
        out = EpisodeBatch(
            batch_size,
            first.max_seq_length,
            first["obs"].shape[2],
            first["avail_actions"].shape[3],
            first["obs"].shape[3],
            first["state"].shape[2],
            device,
        )
        for i, ep in enumerate(episodes):
            for k, v in ep.data.items():
                out.data[k][i].copy_(v[0].to(device))
        return out


class MAACMAC:
    """围绕共享 recurrent actor 的 multi-agent controller。

    参数说明：
      actor: 所有 agent 共享的 RecurrentDiscreteActor。
      cfg: MAACConfig。
      n_agents/n_actions: agent 数与动作数。
      device: 采样和推理所在设备。

    共享说明：
      MAC 不为每个 agent 创建 actor 副本；它持有一个共享 actor，并维护
      shape [B, A, hidden_dim] 的 per-agent RNN hidden state。
    """

    def __init__(
        self,
        actor: RecurrentDiscreteActor,
        cfg: MAACConfig,
        n_agents: int,
        n_actions: int,
        device: th.device,
    ):
        """初始化 controller，并记录共享 actor 与环境维度。

        参数：
          actor: 所有 agent 共享的 recurrent actor。
          cfg: MAACConfig。
          n_agents: agent 数。
          n_actions: 离散动作数。
          device: 推理/采样设备。
        """
        self.actor = actor
        self.cfg = cfg
        self.n_agents = n_agents
        self.n_actions = n_actions
        self.device = device
        self.hidden_states: Optional[th.Tensor] = None

    def init_hidden(self, batch_size: int) -> None:
        """为当前并行环境/训练 batch 重置 actor 隐状态。

        参数：
          batch_size: 并行 episode 数。
        """
        self.hidden_states = self.actor.init_hidden(batch_size, self.n_agents, self.device)

    def build_actor_inputs_seq(self, batch: EpisodeBatch) -> th.Tensor:
        """构造完整序列的 actor 输入。

        参数：
          batch: 包含 obs/actions_onehot 的 EpisodeBatch。

        返回：
          shape [B, T, A, actor_input_dim]，用于训练时重放整条序列。
        """
        obs = batch["obs"]
        B, T, A, _ = obs.shape
        parts = [obs]
        if self.cfg.policy_obs_last_action:
            # t=0 没有上一动作，用全 0；t>0 使用实际执行动作。
            last_actions = th.zeros(B, T, A, self.n_actions, device=obs.device)
            last_actions[:, 1:] = batch["actions_onehot"][:, :-1]
            parts.append(last_actions)
        if self.cfg.obs_agent_id:
            # 共享 actor 通过 one-hot agent id 区分不同 agent 的角色。
            eye = th.eye(A, device=obs.device).view(1, 1, A, A).expand(B, T, -1, -1)
            parts.append(eye)
        return th.cat(parts, dim=-1)

    def build_actor_inputs_step(self, batch: EpisodeBatch, t: int, bs: Sequence[int]) -> th.Tensor:
        """构造采样时单个时间步的 actor 输入。

        参数：
          batch: 当前 rollout 正在填充的 EpisodeBatch。
          t: episode 内时间步。
          bs: 当前还未结束的环境下标。

        返回：
          shape [len(bs), A, actor_input_dim]。
        """
        obs = batch["obs"][bs, t]
        parts = [obs]
        if self.cfg.policy_obs_last_action:
            if t == 0:
                last_actions = th.zeros(len(bs), self.n_agents, self.n_actions, device=self.device)
            else:
                last_actions = batch["actions_onehot"][bs, t - 1]
            parts.append(last_actions)
        if self.cfg.obs_agent_id:
            eye = th.eye(self.n_agents, device=self.device).view(1, self.n_agents, self.n_agents)
            parts.append(eye.expand(len(bs), -1, -1))
        return th.cat(parts, dim=-1)

    def select_actions(
        self, batch: EpisodeBatch, t: int, bs: Sequence[int], test_mode: bool, t_env: int
    ) -> th.Tensor:
        """根据当前 actor 选择动作。

        参数：
          batch: 当前 rollout batch，提供 obs/avail_actions/last_action。
          t: episode 内时间步。
          bs: 仍存活的并行环境下标。
          test_mode: True 时按 greedy 测试，不加探索平滑。
          t_env: 全局环境步，用于计算训练期 epsilon 退火。

        返回：
          shape [len(bs), A] 的动作索引。
        """
        if self.hidden_states is None or self.hidden_states.shape[0] != batch.batch_size:
            self.init_hidden(batch.batch_size)
        inputs = self.build_actor_inputs_step(batch, t, bs)
        hidden = self.hidden_states[bs]
        with th.no_grad():
            logits, next_hidden = self.actor.forward_step(inputs, hidden)
            # 隐状态按环境下标写回；结束的环境不再被 bs 选中。
            self.hidden_states[bs] = next_hidden.detach()
            probs = _safe_action_probs(logits, batch["avail_actions"][bs, t])
            if not test_mode:
                # 训练采样保留少量合法动作探索，评估时关闭以反映 greedy 策略能力。
                probs = _smooth_action_probs(
                    probs, batch["avail_actions"][bs, t], _epsilon_by_t(self.cfg, t_env)
                )
            if test_mode and self.cfg.test_greedy:
                return _greedy_from_probs(probs)
            actions, _, _ = _sample_from_probs(probs)
            return actions.long()


class MAACLearner:
    """MAAC 的学习器：负责 critic 更新、actor 更新和 target network 更新。

    参数说明：
      mac: 持有共享 actor 的 controller。
      target_actor: actor 的 target network，用于构造 bootstrap target。
      critic: 在线 attention critic。
      target_critic: critic 的 target network。
      cfg: 训练配置。
      n_agents/n_actions: agent 数和动作数。
      device: 训练设备。

    共享说明：
      actor 是共享参数；critic 内部是每 agent 独立 Q head + 部分 attention 投影共享。
      actor_optimizer 只优化共享 actor；critic_optimizer 优化 attention critic 全部参数。
    """

    def __init__(
        self,
        mac: MAACMAC,
        target_actor: RecurrentDiscreteActor,
        critic: AttentionCritic,
        target_critic: AttentionCritic,
        cfg: MAACConfig,
        n_agents: int,
        n_actions: int,
        device: th.device,
    ):
        """初始化 learner、优化器和训练步计数器。

        参数：
          mac: 持有共享 actor 的 controller。
          target_actor: actor target network。
          critic: 在线 attention critic。
          target_critic: critic target network。
          cfg: MAACConfig。
          n_agents: agent 数。
          n_actions: 离散动作数。
          device: 训练设备。
        """
        self.mac = mac
        self.target_actor = target_actor
        self.critic = critic
        self.target_critic = target_critic
        self.cfg = cfg
        self.n_agents = n_agents
        self.n_actions = n_actions
        self.device = device
        self.actor_optimizer = Adam(self.mac.actor.parameters(), lr=cfg.pi_lr)
        self.critic_optimizer = Adam(
            self.critic.parameters(), lr=cfg.q_lr, weight_decay=cfg.critic_weight_decay
        )
        self.train_steps = 0

    def _critic_obs(self, batch: EpisodeBatch) -> th.Tensor:
        """构造 critic 使用的 per-agent observation。

        参数：
          batch: EpisodeBatch，至少包含 obs。

        返回：
          shape [B, T, A, obs_dim(+A)]；默认拼接 agent id。
        """
        obs = batch["obs"]
        B, T, A, _ = obs.shape
        if not self.cfg.obs_agent_id:
            return obs
        # critic 也拿到 agent id，方便每个 Q head 识别实体身份。
        eye = th.eye(A, device=obs.device).view(1, 1, A, A).expand(B, T, -1, -1)
        return th.cat([obs, eye], dim=-1)

    def _masked_policy_sequence(self, actor: RecurrentDiscreteActor, batch: EpisodeBatch) -> th.Tensor:
        """重算某个 actor 在整条 episode 上的 masked policy。

        参数：
          actor: 在线 actor 或 target actor。
          batch: EpisodeBatch，提供 obs、last action 和 avail_actions。

        返回：
          shape [B, T, A, n_actions] 的合法动作概率。
        """
        inputs = self.mac.build_actor_inputs_seq(batch)
        logits = actor.forward_sequence(inputs)
        return _safe_action_probs(logits, batch["avail_actions"])

    def _flatten_time(self, x: th.Tensor) -> th.Tensor:
        """把 batch 和时间维合并，便于 critic 按 [N, A, ...] 前向。

        参数：
          x: shape [B, T, ...]。

        返回：
          shape [B*T, ...]。
        """
        return x.reshape(x.shape[0] * x.shape[1], *x.shape[2:])

    def _team_counterfactual_q_values(
        self,
        obs_flat: th.Tensor,
        sampled_actions_flat: th.Tensor,
        agent_i: int,
    ) -> th.Tensor:
        """计算 agent_i 每个候选动作对应的团队 Q_tot。

        参数：
          obs_flat: shape [B*T, A, critic_obs_dim]。
          sampled_actions_flat: shape [B*T, A, n_actions]，当前策略采样出的 joint action。
          agent_i: 正在计算反事实优势的 agent 下标。

        返回：
          shape [B*T, n_actions]，第 a 列是把 agent_i 动作替换为 a 后的
          Q_tot(o, (a, a_-i))。

        背景：
          MAAC 论文的反事实 baseline 对单个 Q_i 可以一次 forward 得到 all_q_i。
          但如果 critic 用 VDN-style Q_tot=sum_i Q_i 监督，改变 agent_i 的动作不仅
          改变 Q_i 的动作维，也会通过 attention key/value 影响其他 Q_j。为了让
          actor advantage 和 Q_tot critic loss 口径一致，这里显式枚举 agent_i 的
          每个动作并重新前向 critic。
        """
        q_tot_by_action: List[th.Tensor] = []
        was_training = self.critic.training
        self.critic.eval()
        try:
            with th.no_grad():
                for action_i in range(self.n_actions):
                    counterfactual_actions = sampled_actions_flat.clone()
                    counterfactual_actions[:, agent_i].zero_()
                    counterfactual_actions[:, agent_i, action_i] = 1.0
                    q_parts = self.critic(obs_flat, counterfactual_actions)
                    q_tot_by_action.append(sum(q_parts))
        finally:
            if was_training:
                self.critic.train()
        return th.cat(q_tot_by_action, dim=1)

    def train(self, batch: EpisodeBatch, t_env: int) -> Dict[str, float]:
        """对一个 replay batch 做一次 MAAC 更新。

        参数：
          batch: 从 ReplayBuffer 采样的完整 episode batch。
          t_env: 当前全局环境步，仅用于日志/未来扩展。

        返回：
          critic 和 actor 的训练统计，用于 TensorBoard。
        """
        # All episode-limit padding stays in the tensors; masks decide what trains.
        B, Tp1, A, _ = batch["obs"].shape
        # Tp1 = T + 1，因为第 T+1 个 observation 用来 bootstrap next state。
        T = Tp1 - 1
        # reward/terminated/fill 只对前 T 个 transition 有意义。
        rewards = batch["reward"][:, :T]
        terminated = batch["terminated"][:, :T].float()
        filled = batch["filled"][:, :T].float()
        # mask 去掉 padding；同时去掉真实终止后的后续 transition。
        mask = filled.clone()
        mask[:, 1:] = mask[:, 1:] * (1.0 - terminated[:, :-1])
        # critic/policy 损失在 [B*T, 1] 上累计，mask_flat 与之对齐。
        mask_flat = mask.reshape(B * T, 1)
        # 预留的 per-agent mask；当前实现各 agent 共享同一时间步 mask。
        agent_mask_flat = mask_flat.expand(-1, A).reshape(B * T, A, 1)

        # critic_obs_seq 默认把 agent id 拼进每个 agent 的 observation。
        critic_obs_seq = self._critic_obs(batch)
        # 当前 obs、下一步 obs、当前执行动作全部展平为 [B*T, A, ...]。
        obs_flat = self._flatten_time(critic_obs_seq[:, :T])
        next_obs_flat = self._flatten_time(critic_obs_seq[:, 1 : T + 1])
        act_flat = self._flatten_time(batch["actions_onehot"][:, :T])

        # 先更新 critic，actor 更新会读取最新 critic 作为 advantage/Q 指导。
        critic_stats = self._update_critic(
            batch, obs_flat, next_obs_flat, act_flat, rewards, terminated, mask_flat
        )
        # 再更新共享 actor；critic 参数在 actor loss 反传期间会被临时冻结。
        policy_stats = self._update_policy(batch, obs_flat, mask_flat)
        # MAAC/SAC 风格使用 target networks 来稳定 bootstrap 目标。
        soft_update(self.target_actor, self.mac.actor, self.cfg.tau)
        soft_update(self.target_critic, self.critic, self.cfg.tau)
        self.train_steps += 1
        return {**critic_stats, **policy_stats}

    def _update_critic(
        self,
        batch: EpisodeBatch,
        obs_flat: th.Tensor,
        next_obs_flat: th.Tensor,
        act_flat: th.Tensor,
        rewards: th.Tensor,
        terminated: th.Tensor,
        mask_flat: th.Tensor,
    ) -> Dict[str, float]:
        """更新 centralized attention critic。

        重要背景：
          原 MAAC 论文通常允许每个 agent 有自己的 reward，因此每个 critic head
          Q_i 可以自然地拟合 agent i 的 individual return。SMAC/2s3z 是纯合作任务，
          环境只给一个团队总体 reward。如果让每个 Q_i 都单独拟合同一个团队 reward，
          等价于把同一个 Bellman 监督复制 n_agents 次，容易让每个 head 都学成
          “完整团队价值”，而不是团队价值的分解贡献。

          因此默认采用 VDN-style 的 critic loss：attention critic 仍输出每个 agent
          的 Q_i，但训练目标先汇总出一个虚拟团队 Q_tot = sum_i Q_i，再用团队 reward
          计算一次 Bellman TD loss：

              Q_tot(o, a) = sum_i Q_i(o, a_i, a_-i)
              y_tot = r_team + gamma * (1 - done) * sum_i target_i(o')
              loss = (Q_tot - y_tot)^2

          这样 critic 的监督口径与 SMAC 团队 reward 一致，同时 actor 更新仍然可以
          使用每个 agent 的 attention Q_i 和 MAAC 反事实基线做信用分配。

          如果 cfg.critic_team_q_loss=False，则切回 MAAC 默认形式：每个 agent
          的 Q_i 都分别计算一条 TD loss。这适合环境提供 per-agent reward 的情况，
          或者用于复现实验/消融。但在当前文件的 SMAC 团队 reward 设置下，该分支
          实际上会让每个 Q_i 都拟合同一个团队 reward。

        参数：
          batch: 当前训练 batch，用于重算 target actor 的下一步策略。
          obs_flat: shape [B*T, A, critic_obs_dim]，当前 observation。
          next_obs_flat: shape [B*T, A, critic_obs_dim]，下一步 observation。
          act_flat: shape [B*T, A, n_actions]，实际执行动作 one-hot。
          rewards: shape [B, T, 1]，SMAC 团队 reward。
          terminated: shape [B, T, 1]，真实终止标记，不含 episode_limit timeout。
          mask_flat: shape [B*T, 1]，有效 transition mask。

        返回：
          critic_loss、梯度范数、Q/target/TD 绝对值均值。
        """
        B, T = rewards.shape[0], rewards.shape[1]
        with th.no_grad():
            # target actor 给出下一步策略 pi'(a'|o')，用 target 网络降低 bootstrap 震荡。
            next_probs = self._masked_policy_sequence(self.target_actor, batch)[:, 1 : T + 1]
            # 仍采样一组 next action，是为了给 attention critic 提供其他 agent 的 a' 上下文。
            _, next_actions_onehot, next_log_pi = _sample_from_probs(next_probs)
            next_actions_flat = self._flatten_time(next_actions_onehot)
            if self.cfg.use_expected_critic_target:
                # 离散动作空间可对 agent i 的动作精确求期望，避免单样本 target 高方差。
                next_probs_flat = self._flatten_time(next_probs)
                next_log_probs_flat = th.log(next_probs_flat.clamp_min(1e-8))
                # return_all_q=True 返回 Q_i 对所有 a_i 的值，用于 sum_a pi(a) Q(a)。
                target_qs = self.target_critic(
                    next_obs_flat, next_actions_flat, return_all_q=True
                )
            else:
                # 兼容原始 MAAC/SAC 采样式 target：只用采样动作的 Q 和 log pi。
                next_log_pi_flat = self._flatten_time(next_log_pi)  # [B*T, A, 1]
                target_qs = self.target_critic(next_obs_flat, next_actions_flat)
            # 展平 reward/done，与每个 agent 的 Q_i target 对齐。
            reward_flat = rewards.reshape(B * T, 1)
            done_flat = terminated.reshape(B * T, 1)

        # 在线 critic 预测当前真实执行 joint action 下的每个 Q_i。
        critic_returns = self.critic(obs_flat, act_flat, regularize=True)
        q_loss = th.tensor(0.0, device=self.device)
        pred_q_parts: List[th.Tensor] = []
        target_v_parts: List[th.Tensor] = []
        q_abs = th.tensor(0.0, device=self.device)
        target_abs = th.tensor(0.0, device=self.device)
        td_abs = th.tensor(0.0, device=self.device)

        for a_i, target_q_ret, (pred_q, regs) in zip(
            range(self.n_agents), target_qs, critic_returns
        ):
            # 每个 agent 仍保留自己的 Q_i head；这些 head 之后会被 sum 成 Q_tot。
            pred_q_parts.append(pred_q)
            if self.cfg.use_expected_critic_target:
                _, target_all_q = target_q_ret
                pi_i = next_probs_flat[:, a_i]
                log_pi_i = next_log_probs_flat[:, a_i]
                # soft value 分量: V_i(o') = E_{a_i~pi}[Q_i(o', a_i, a'_-i) - alpha log pi(a_i)]。
                target_v = (pi_i * (target_all_q - self.cfg.alpha * log_pi_i)).sum(
                    dim=1, keepdim=True
                )
            else:
                target_v = target_q_ret - self.cfg.alpha * next_log_pi_flat[:, a_i]
            target_v_parts.append(target_v)
            for reg in regs:
                # attention logits 正则抑制注意力分数过大，减少 critic 过拟合/不稳定。
                q_loss = q_loss + self.cfg.attention_reg_coef * reg

        if self.cfg.critic_team_q_loss:
            # VDN-style team loss 只对团队 Q_tot 做一次 TD 误差，因此 denom 只按有效 transition 归一化。
            denom = mask_flat.sum().clamp_min(1.0)
            # VDN-style 汇总：每个 agent head 输出一个分解项，sum 后得到虚拟团队 Q_tot。
            pred_q_tot = th.stack(pred_q_parts, dim=0).sum(dim=0)
            # target_v_tot 是下一状态团队 soft value 的可加分解；团队 reward 只加一次，不能乘 n_agents。
            target_v_tot = th.stack(target_v_parts, dim=0).sum(dim=0)
            target_tot = reward_flat + self.cfg.gamma * (1.0 - done_flat) * target_v_tot
            # detach target，critic 只拟合固定 Bellman 目标，不反传进 target networks。
            td_tot = pred_q_tot - target_tot.detach()
            # mask_flat 去掉 padding/终止后 transition。
            q_loss = q_loss + ((td_tot * mask_flat) ** 2).sum() / denom

            # 团队 loss 分支的统计也使用 Q_tot 口径，用于判断团队 Q 值尺度和 TD error 是否发散。
            q_abs = (pred_q_tot.detach().abs() * mask_flat).sum()
            target_abs = (target_tot.detach().abs() * mask_flat).sum()
            td_abs = (td_tot.detach().abs() * mask_flat).sum()
        else:
            # MAAC 默认 critic loss：每个 agent head 各自拟合自己的 Bellman target。
            # 如果环境提供 individual reward，这里应传入对应 agent 的 reward；当前 SMAC 包装只有团队 reward，
            # 因而这个分支会把同一个 r_team 复制给每个 Q_i，主要用于复现/消融。
            denom = (mask_flat.sum() * self.n_agents).clamp_min(1.0)
            for pred_q, target_v in zip(pred_q_parts, target_v_parts):
                target = reward_flat + self.cfg.gamma * (1.0 - done_flat) * target_v
                td = pred_q - target.detach()
                q_loss = q_loss + ((td * mask_flat) ** 2).sum() / denom
                q_abs = q_abs + (pred_q.detach().abs() * mask_flat).sum()
                target_abs = target_abs + (target.detach().abs() * mask_flat).sum()
                td_abs = td_abs + (td.detach().abs() * mask_flat).sum()

        self.critic_optimizer.zero_grad()
        q_loss.backward()
        # attention/shared encoder 参数被多个 agent 的 loss 累加，按 agent 数缩放回合理量级。
        self.critic.scale_shared_grads()
        grad_norm = th.nn.utils.clip_grad_norm_(self.critic.parameters(), self.cfg.grad_norm_clip)
        self.critic_optimizer.step()

        return {
            "critic_loss": float(q_loss.item()),
            "critic_grad_norm": float(grad_norm.item() if isinstance(grad_norm, th.Tensor) else grad_norm),
            "q_abs_mean": float((q_abs / denom).item()),
            "target_abs_mean": float((target_abs / denom).item()),
            "td_abs_mean": float((td_abs / denom).item()),
        }

    def _update_policy(
        self,
        batch: EpisodeBatch,
        obs_flat: th.Tensor,
        mask_flat: th.Tensor,
    ) -> Dict[str, float]:
        """更新共享 actor。

        参数：
          batch: 当前训练 batch，用于重算在线 actor 的整条序列策略。
          obs_flat: shape [B*T, A, critic_obs_dim]，给 critic 评估策略动作。
          mask_flat: shape [B*T, 1]，有效 transition mask。

        返回：
          policy_loss、梯度范数、策略熵和 critic 估计 Q 均值。
        """
        B, Tp1, _, _ = batch["obs"].shape
        T = Tp1 - 1
        # 用在线 actor 重算每个历史 observation 下的当前策略。
        probs = self._masked_policy_sequence(self.mac.actor, batch)[:, :T]
        curr_probs_flat = self._flatten_time(probs)
        # 采样 joint action 作为 critic attention 的其他 agent 动作上下文。
        _, sampled_actions_flat, log_pi_flat = _sample_from_probs(curr_probs_flat)
        log_probs_flat = th.log(curr_probs_flat.clamp_min(1e-8))

        # 更新 actor 时 critic 只作为可微 Q 函数的读数，不更新 critic 参数。
        disable_gradients(self.critic)
        critic_returns = self.critic(
            obs_flat, sampled_actions_flat, return_all_q=True, regularize=False
        )

        policy_loss = th.tensor(0.0, device=self.device)
        entropy_sum = th.tensor(0.0, device=self.device)
        q_sum = th.tensor(0.0, device=self.device)
        # 对有效 transition 和所有 agent 平均，避免 agent 数改变时 loss 尺度变化。
        denom = (mask_flat.sum() * self.n_agents).clamp_min(1.0)

        for a_i, (q_i, all_q_i) in enumerate(critic_returns):
            pi_i = curr_probs_flat[:, a_i]
            if self.cfg.use_expected_policy_loss:
                log_pi_i_all = log_probs_flat[:, a_i]
                # 期望 Q 用于日志；actor loss 使用所有动作的 Q，方差低于 score-function 采样。
                expected_q_i = (all_q_i * pi_i).sum(dim=1, keepdim=True)
                # 离散 SAC actor 目标：min E_a[alpha log pi(a|o) - Q_i(o,a)]。
                # all_q_i.detach() 阻断 actor loss 对 critic 参数的梯度需求。
                loss_i = (
                    pi_i * (self.cfg.alpha * log_pi_i_all - all_q_i.detach())
                ).sum(dim=1, keepdim=True) * mask_flat
                q_sum = q_sum + (expected_q_i.detach() * mask_flat).sum()
            else:
                # 原 MAAC 论文/官方实现的 score-function 形式，保留用于消融。
                log_pi_i = log_pi_flat[:, a_i]
                if self.cfg.critic_team_q_loss and self.cfg.use_team_counterfactual_policy:
                    # 如果 critic 用 VDN-style Q_tot loss，单个 Q_i 的分解并不唯一；
                    # 此时 actor 也应使用 team-Q 口径的反事实优势，避免训练信号错配。
                    q_tot_all_i = self._team_counterfactual_q_values(
                        obs_flat, sampled_actions_flat, a_i
                    )
                    sampled_i = sampled_actions_flat[:, a_i].argmax(dim=-1, keepdim=True)
                    q_for_log = q_tot_all_i.gather(1, sampled_i)
                    baseline = (q_tot_all_i * pi_i).sum(dim=1, keepdim=True)
                    advantage = q_for_log - baseline
                    q_sum = q_sum + (q_for_log.detach() * mask_flat).sum()
                else:
                    # MAAC 论文中的 counterfactual baseline:
                    # b_i = sum_a pi_i(a|o_i) Q_i(o, (a, a_-i))。
                    baseline = (all_q_i * pi_i).sum(dim=1, keepdim=True)
                    advantage = q_i - baseline
                    q_sum = q_sum + (q_i.detach() * mask_flat).sum()
                # Score-function form used by the official MAAC implementation.
                term = self.cfg.alpha * log_pi_i - advantage
                loss_i = (log_pi_i * term.detach()) * mask_flat
            policy_loss = policy_loss + loss_i.sum() / denom
            # 熵是诊断策略是否过早确定化的重要指标；训练日志中会记录。
            entropy_i = Categorical(probs=pi_i).entropy().view(-1, 1)
            entropy_sum = entropy_sum + (entropy_i.detach() * mask_flat).sum()

        # 小的 L2 policy 概率正则，避免分布过尖。
        policy_reg = self.cfg.policy_reg_coef * (curr_probs_flat ** 2).mean()
        policy_loss = policy_loss + policy_reg

        self.actor_optimizer.zero_grad()
        policy_loss.backward()
        # 共享 actor 的所有 agent 梯度汇总在同一套参数上，clip 防止偶发大梯度。
        grad_norm = th.nn.utils.clip_grad_norm_(self.mac.actor.parameters(), self.cfg.grad_norm_clip)
        self.actor_optimizer.step()
        # actor 更新结束后恢复 critic 梯度，下一次 critic update 需要正常反传。
        enable_gradients(self.critic)

        return {
            "policy_loss": float(policy_loss.item()),
            "policy_grad_norm": float(grad_norm.item() if isinstance(grad_norm, th.Tensor) else grad_norm),
            "policy_entropy": float((entropy_sum / denom).item()),
            "policy_q_mean": float((q_sum / denom).item()),
        }


class _CloudpickleWrapper:
    """让 env_fn 可以被 multiprocessing Process 传递。

    参数说明：
      x: 需要跨进程序列化的对象，通常是环境构造函数。
    """

    def __init__(self, x):
        """保存待序列化对象。

        参数：
          x: 需要跨进程序列化的对象。
        """
        self.x = x

    def __getstate__(self):
        """使用 cloudpickle 序列化普通 pickle 处理不了的函数/闭包。

        返回：
          bytes，表示序列化后的 x。
        """
        import cloudpickle

        return cloudpickle.dumps(self.x)

    def __setstate__(self, ob):
        """在子进程中反序列化对象。

        参数：
          ob: __getstate__ 返回的序列化 bytes。
        """
        import pickle

        self.x = pickle.loads(ob)


def _safe_make_env(env_fn, env_args: Dict):
    """兼容不同 SMAC wrapper 签名的环境构造。

    参数：
      env_fn: 环境构造函数。
      env_args: 希望传入的环境参数。

    返回：
      构造好的环境对象；如果部分参数不被支持，会自动过滤。
    """
    try:
        return env_fn(**env_args)
    except TypeError:
        sig = inspect.signature(env_fn)
        allowed = {k: v for k, v in env_args.items() if k in sig.parameters}
        return env_fn(**allowed)


def _sc2_env_worker(remote, env_fn_wrapped: _CloudpickleWrapper, env_args: Dict) -> None:
    """并行 SMAC 子进程 worker。

    参数：
      remote: multiprocessing Pipe 的子进程端。
      env_fn_wrapped: 包装后的环境构造函数。
      env_args: 环境参数。

    功能：
      响应主进程的 reset/step/get_env_info/close 命令，避免单进程采样太慢。
    """
    env = _safe_make_env(env_fn_wrapped.x, env_args)
    while True:
        cmd, data = remote.recv()
        if cmd == "step":
            # data 是所有 agent 的动作列表；返回下一观测、奖励和 info。
            reward, terminated, info = env.step(data)
            remote.send(
                {
                    "obs": env.get_obs(),
                    "state": env.get_state(),
                    "avail_actions": env.get_avail_actions(),
                    "reward": reward,
                    "terminated": terminated,
                    "info": info,
                }
            )
        elif cmd == "reset":
            # reset 后立即返回 t=0 的 obs/state/avail_actions，用于初始化 EpisodeBatch。
            env.reset()
            remote.send(
                {
                    "obs": env.get_obs(),
                    "state": env.get_state(),
                    "avail_actions": env.get_avail_actions(),
                }
            )
        elif cmd == "get_env_info":
            # 主进程只需要问一个 worker，即可拿到 map 的维度信息。
            remote.send(env.get_env_info())
        elif cmd == "close":
            # 训练结束时显式关闭 SC2 环境和 Pipe。
            env.close()
            remote.close()
            break
        else:
            raise NotImplementedError(cmd)


class ParallelSC2Pool:
    """一组并行 SMAC 环境进程。

    参数说明：
      cfg: 包含 batch_size_run 的配置。
      env_fn: SMAC 环境构造函数。
      env_args: 传给环境的参数。
    """

    def __init__(self, cfg: MAACConfig, env_fn, env_args: Dict):
        """创建 batch_size_run 个 worker 进程并读取环境信息。

        参数：
          cfg: MAACConfig，主要使用 batch_size_run。
          env_fn: 环境构造函数。
          env_args: 环境构造参数。
        """
        self.n_run = cfg.batch_size_run
        self.parent_conns, self.worker_conns = zip(*[Pipe() for _ in range(self.n_run)])
        wrapped_env_fn = _CloudpickleWrapper(env_fn)
        self.ps = [
            Process(target=_sc2_env_worker, args=(conn, wrapped_env_fn, env_args))
            for conn in self.worker_conns
        ]
        for p in self.ps:
            p.daemon = True
            p.start()
        self.parent_conns[0].send(("get_env_info", None))
        self.env_info = self.parent_conns[0].recv()

    def close(self) -> None:
        """关闭所有 worker 进程。"""
        for conn in self.parent_conns:
            try:
                conn.send(("close", None))
            except Exception:
                pass
        for p in self.ps:
            p.join(timeout=2)


def _to_tensor(data, device: th.device) -> th.Tensor:
    """把环境返回的 list/ndarray 转成 float32 Tensor。

    参数：
      data: 环境返回的 Python list、tuple 或 numpy array。
      device: 输出 tensor 所在设备。

    返回：
      dtype=float32 的 torch.Tensor。
    """
    if isinstance(data, (list, tuple)):
        arr = np.stack(data, axis=0)
    else:
        arr = np.asarray(data)
    return th.as_tensor(arr, dtype=th.float32, device=device)


def collect_parallel_rollout(
    mac: MAACMAC,
    pool: ParallelSC2Pool,
    episode_limit: int,
    obs_shape: int,
    state_shape: int,
    n_agents: int,
    n_actions: int,
    device: th.device,
    t_env: int,
    test_mode: bool = False,
) -> Tuple[EpisodeBatch, List[float], int, List[Dict]]:
    """从并行环境采样一批 episode。

    参数：
      mac: 用于选择动作的 multi-agent controller。
      pool: 并行 SMAC 环境池。
      episode_limit: 地图最大 episode 长度。
      obs_shape/state_shape/n_agents/n_actions: batch 预分配所需维度。
      device: rollout batch 存放设备。
      t_env: 当前全局环境步，用于训练采样 epsilon 退火。
      test_mode: True 时 greedy 评估，不写入 replay。

    返回：
      batch: EpisodeBatch，包含 obs/action/reward/terminated/filled。
      returns: 每个并行 episode 的累计回报。
      n_env_steps: 本次 rollout 实际推进的环境步数。
      infos: 每个 episode 最后一次 info，含 battle_won 等字段。
    """
    n_run = pool.n_run
    batch = EpisodeBatch(n_run, episode_limit + 1, n_agents, n_actions, obs_shape, state_shape, device)
    # 每次采样新 episode 都要清空 actor RNN hidden。
    mac.init_hidden(n_run)

    # 先向所有 worker 广播 reset。
    for conn in pool.parent_conns:
        conn.send(("reset", None))
    # 再收集初始观测，写入 t=0；filled=1 表示这个时间点有效。
    for i, conn in enumerate(pool.parent_conns):
        data = conn.recv()
        batch.data["obs"][i, 0] = _to_tensor(data["obs"], device)
        batch.data["state"][i, 0] = _to_tensor(data["state"], device)
        batch.data["avail_actions"][i, 0] = _to_tensor(data["avail_actions"], device)
        batch.data["filled"][i, 0, 0] = 1.0

    terminated = [False] * n_run
    returns = [0.0] * n_run
    infos: List[Dict] = [{} for _ in range(n_run)]
    n_env_steps = 0
    t = 0

    while t < episode_limit:
        # 只对尚未结束的环境选择动作；结束环境后续保持 padding。
        alive_envs = [i for i, done in enumerate(terminated) if not done]
        if not alive_envs:
            break

        # actor 根据当前 obs、上一动作、agent id 和 avail_actions 采样/贪心动作。
        actions = mac.select_actions(batch, t, alive_envs, test_mode=test_mode, t_env=t_env + n_env_steps)
        for j, b in enumerate(alive_envs):
            # 保存动作索引和 one-hot，one-hot 后续供 actor last_action 与 critic 使用。
            batch.data["actions"][b, t] = actions[j].view(n_agents, 1)
            batch.data["actions_onehot"][b, t] = F.one_hot(actions[j].long(), num_classes=n_actions).float()

        # 把动作发给每个仍在运行的 worker。
        for j, b in enumerate(alive_envs):
            pool.parent_conns[b].send(("step", actions[j].detach().cpu().numpy().astype(np.int64).tolist()))

        for b in alive_envs:
            # 收集环境返回，并把 transition 写入 EpisodeBatch。
            data = pool.parent_conns[b].recv()
            info = data.get("info", {}) or {}
            env_terminated = bool(data["terminated"])
            timeout = bool(info.get("episode_limit", False))
            reward = float(data["reward"])

            # episode_limit timeout 不作为真实 terminated；否则会错误截断 bootstrap。
            batch.data["reward"][b, t, 0] = reward
            batch.data["terminated"][b, t, 0] = 1.0 if (env_terminated and not timeout) else 0.0
            returns[b] += reward
            infos[b] = info
            n_env_steps += 1

            if t + 1 <= episode_limit:
                # 写入下一时刻 obs/state/avail_actions，供 bootstrap target 使用。
                batch.data["obs"][b, t + 1] = _to_tensor(data["obs"], device)
                batch.data["state"][b, t + 1] = _to_tensor(data["state"], device)
                batch.data["avail_actions"][b, t + 1] = _to_tensor(data["avail_actions"], device)
                if not env_terminated:
                    # 只有未结束的下一时间点才是有效时间点。
                    batch.data["filled"][b, t + 1, 0] = 1.0

            if env_terminated:
                terminated[b] = True

        t += 1

    return batch, returns, n_env_steps, infos


def make_env_args(cfg: MAACConfig) -> Dict:
    """从 MAACConfig 生成 SMAC wrapper 参数。

    参数：
      cfg: 训练配置。

    返回：
      可传给 ENV_REGISTRY["sc2"] 的参数字典。
    """
    return {
        "map_name": cfg.map_name,
        "difficulty": cfg.difficulty,
        "step_mul": cfg.step_mul,
        "obs_last_action": cfg.env_obs_last_action,
        "state_last_action": cfg.state_last_action,
        "reward_only_positive": cfg.reward_only_positive,
        "reward_scale": cfg.reward_scale,
        "reward_scale_rate": cfg.reward_scale_rate,
        "seed": cfg.seed,
    }


def evaluate(
    mac: MAACMAC,
    pool: ParallelSC2Pool,
    episode_limit: int,
    obs_shape: int,
    state_shape: int,
    n_agents: int,
    n_actions: int,
    n_episodes: int,
    device: th.device,
    replay_buffer: Optional[ReplayBuffer] = None,
    store_winning_episodes: bool = False,
    winning_replay_copies: int = 1,
) -> Dict[str, float]:
    """运行若干测试 episode 并统计胜率/回报。

    参数：
      mac: 当前策略 controller。
      pool: 并行环境池。
      episode_limit/obs_shape/state_shape/n_agents/n_actions: rollout 维度。
      n_episodes: 需要评估的 episode 数。
      device: rollout tensor 设备。
      replay_buffer: 可选 replay buffer；传入后可保存评估中胜利 episode。
      store_winning_episodes: True 时将 greedy 评估胜利轨迹写入 replay。
      winning_replay_copies: 每条胜利轨迹写入 replay 的份数。

    返回：
      test_win_rate/test_return_mean/test_return_std/eval_replay_wins。
    """
    # 评估时关闭 dropout/bn 训练行为；actor 当前没有 dropout，但保持规范。
    mac.actor.eval()
    all_returns: List[float] = []
    all_infos: List[Dict] = []
    eval_replay_wins = 0
    with th.no_grad():
        while len(all_returns) < n_episodes:
            # test_mode=True 会走 greedy，并且不加训练期 epsilon 平滑。
            batch, returns, _, infos = collect_parallel_rollout(
                mac,
                pool,
                episode_limit,
                obs_shape,
                state_shape,
                n_agents,
                n_actions,
                device,
                t_env=0,
                test_mode=True,
            )
            # 调优关键：如果 greedy 评估已经能赢，把胜利轨迹写入 replay。
            # 之前最新 run 的问题是 test 早期能赢，但训练采样全输，成功样本没有被 learner 看见。
            if replay_buffer is not None and store_winning_episodes:
                remaining = n_episodes - len(all_returns)
                usable_infos = infos[:remaining]
                winning_indices = [
                    i for i, info in enumerate(usable_infos) if bool(info.get("battle_won", False))
                ]
                if winning_indices:
                    copies = max(1, winning_replay_copies)
                    for _ in range(copies):
                        replay_buffer.insert(batch, indices=winning_indices)
                    eval_replay_wins += len(winning_indices) * copies
            all_returns.extend(returns)
            all_infos.extend(infos)
    # 恢复训练模式，后续 rollout/training 正常进行。
    mac.actor.train()
    all_returns = all_returns[:n_episodes]
    all_infos = all_infos[:n_episodes]
    # SMAC wrapper 在 info["battle_won"] 中给出胜负。
    wins = sum(1 for info in all_infos if bool(info.get("battle_won", False)))
    return {
        "test_win_rate": wins / max(len(all_infos), 1),
        "test_return_mean": float(np.mean(all_returns)),
        "test_return_std": float(np.std(all_returns)),
        "eval_replay_wins": float(eval_replay_wins),
    }


def train(cfg: MAACConfig) -> None:
    """训练入口：创建环境、网络、buffer，并执行采样/更新/评估主循环。

    参数：
      cfg: MAACConfig，包含环境、网络、优化和日志配置。

    功能：
      1. 固定随机种子；
      2. 构建 SMAC 环境和网络；
      3. 循环执行 parallel rollout -> replay insert -> learner update；
      4. 定期评估、记录 TensorBoard、保存模型。
    """
    # 固定 Python/NumPy/PyTorch 随机种子，便于复现实验曲线。
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    th.manual_seed(cfg.seed)
    if th.cuda.is_available():
        th.cuda.manual_seed_all(cfg.seed)

    # 如果命令行要求 cuda 但本机不可用，会自动退回 CPU。
    device = th.device("cuda" if cfg.use_cuda and cfg.device == "cuda" and th.cuda.is_available() else "cpu")
    print(f"[clean_maac] device={device}")

    # 从 PyMARL2 注册表取 SMAC 环境构造函数。
    env_fn = ENV_REGISTRY["sc2"]
    env_args = make_env_args(cfg)
    # 先创建一个临时环境读取维度信息，之后立即关闭，真正采样用并行 pool。
    temp_env = _safe_make_env(env_fn, env_args)
    env_info = temp_env.get_env_info()
    temp_env.close()

    # env_info 决定网络输入输出维度和 EpisodeBatch 预分配大小。
    n_agents = env_info["n_agents"]
    n_actions = env_info["n_actions"]
    obs_shape = env_info["obs_shape"]
    state_shape = env_info["state_shape"]
    episode_limit = env_info["episode_limit"]

    # actor 输入从局部 obs 开始，按配置额外拼接 last_action 和 agent_id。
    actor_input_dim = obs_shape
    if cfg.policy_obs_last_action:
        actor_input_dim += n_actions
    if cfg.obs_agent_id:
        actor_input_dim += n_agents
    # critic 是 per-agent attention critic，因此单 agent obs 默认也拼 agent_id。
    critic_obs_dim = obs_shape + (n_agents if cfg.obs_agent_id else 0)

    # 共享 actor：这里只创建一个 RecurrentDiscreteActor，所有 agent 复用它的参数。
    actor = RecurrentDiscreteActor(
        actor_input_dim, n_actions, cfg.actor_hidden_dim, cfg.actor_rnn_hidden_dim
    ).to(device)
    # target_actor 结构相同但参数独立，用于 bootstrap target；初始化时硬拷贝 actor。
    target_actor = RecurrentDiscreteActor(
        actor_input_dim, n_actions, cfg.actor_hidden_dim, cfg.actor_rnn_hidden_dim
    ).to(device)
    hard_update(target_actor, actor)

    # centralized attention critic：内部每个 agent 有独立 Q head，同时部分 attention 投影共享。
    critic = AttentionCritic(
        n_agents,
        critic_obs_dim,
        n_actions,
        hidden_dim=cfg.critic_hidden_dim,
        attend_heads=cfg.attend_heads,
        norm_in=cfg.norm_critic_inputs,
    ).to(device)
    # target_critic 与 online critic 独立，软更新跟随 online critic。
    target_critic = AttentionCritic(
        n_agents,
        critic_obs_dim,
        n_actions,
        hidden_dim=cfg.critic_hidden_dim,
        attend_heads=cfg.attend_heads,
        norm_in=cfg.norm_critic_inputs,
    ).to(device)
    hard_update(target_critic, critic)

    # MAC 负责用共享 actor 与 RNN hidden state 在环境中选动作。
    mac = MAACMAC(actor, cfg, n_agents, n_actions, device)
    # learner 负责 critic/actor 梯度更新；pool 负责并行环境；buffer 负责 off-policy replay。
    learner = MAACLearner(mac, target_actor, critic, target_critic, cfg, n_agents, n_actions, device)
    pool = ParallelSC2Pool(cfg, env_fn, env_args)
    buffer = ReplayBuffer(cfg.buffer_size)

    # 打印环境维度，方便确认当前 map 是否与预期一致。
    print(
        f"[clean_maac] map={cfg.map_name}, agents={n_agents}, actions={n_actions}, "
        f"obs={obs_shape}, state={state_shape}, limit={episode_limit}"
    )
    # 打印关键 MAAC 结构开关：共享 recurrent actor、last_action、agent_id 和 attention heads。
    print(
        f"[clean_maac] recurrent_actor=True, shared_actor=True, "
        f"last_action={cfg.policy_obs_last_action}, agent_id={cfg.obs_agent_id}, "
        f"heads={cfg.attend_heads}, alpha={cfg.alpha}"
    )
    # 打印关键优化超参，训练日志排查时先看这些是否与实验记录一致。
    print(
        f"[clean_maac] pi_lr={cfg.pi_lr}, q_lr={cfg.q_lr}, batch={cfg.batch_size}, "
        f"updates_per_rollout={cfg.train_steps_per_rollout}, tau={cfg.tau}, "
        f"expected_target={cfg.use_expected_critic_target}, "
        f"expected_policy={cfg.use_expected_policy_loss}, "
        f"critic_team_q_loss={cfg.critic_team_q_loss}, "
        f"team_cf_policy={cfg.use_team_counterfactual_policy}, "
        f"epsilon={cfg.epsilon_start}->{cfg.epsilon_finish}/{cfg.epsilon_anneal_time}, "
        f"store_eval_wins={cfg.store_winning_eval_episodes}, "
        f"win_copies={cfg.winning_eval_replay_copies}"
    )

    # 每次运行生成一个独立 TensorBoard 目录，时间戳用于区分不同实验。
    log_dir = os.path.join(
        _REPO_ROOT, "results", "tb_logs", f"maac_{cfg.map_name}_seed{cfg.seed}_{int(time.time())}"
    )
    os.makedirs(log_dir, exist_ok=True)
    writer = SummaryWriter(log_dir)
    print(f"[clean_maac] tensorboard log dir: {log_dir}")

    # t_env 是累计环境 step；episode_num 是累计采样 episode 数。
    t_env = 0
    episode_num = 0
    # 让第一次循环立刻触发 test，便于记录初始策略表现。
    last_test_t = -cfg.test_interval
    last_log_t = 0
    last_save_t = 0
    # learner 只有 buffer 足够后才更新；在此之前日志里训练项为空。
    last_train_log: Dict[str, float] = {}

    try:
        while t_env < cfg.t_max:
            # 1. 并行采样一批 episode。训练模式下会采样随机动作，并加 epsilon 概率平滑。
            batch, returns, n_steps, infos = collect_parallel_rollout(
                mac,
                pool,
                episode_limit,
                obs_shape,
                state_shape,
                n_agents,
                n_actions,
                device,
                t_env=t_env,
                test_mode=False,
            )
            # 2. 根据实际还存活的环境推进步数更新全局计数。
            t_env += n_steps
            episode_num += len(returns)
            # 3. 把这批 episode 拆开存到 CPU replay buffer。
            buffer.insert(batch)

            # 4. buffer 够大以后才开始 off-policy 更新，避免早期 sample 不足。
            if buffer.can_sample(cfg.batch_size):
                for _ in range(cfg.train_steps_per_rollout):
                    # 每次更新随机取完整 episode batch，保留 RNN 序列训练所需的时间结构。
                    sample = buffer.sample(cfg.batch_size, device)
                    last_train_log = learner.train(sample, t_env)

            # 5. 定期记录训练 rollout 表现和最近一次 learner update 的统计。
            if t_env - last_log_t >= cfg.log_interval:
                # train_ret/train_win 是刚采样这一批 episode 的均值，波动会比 test 更大。
                train_ret = float(np.mean(returns))
                train_win = float(np.mean([1.0 if info.get("battle_won", False) else 0.0 for info in infos]))
                writer.add_scalar("train/return_mean", train_ret, t_env)
                writer.add_scalar("train/win_rate", train_win, t_env)
                writer.add_scalar("train/episodes", episode_num, t_env)
                # epsilon 单独记录，便于判断探索退火和胜率变化的关系。
                writer.add_scalar("train/epsilon", _epsilon_by_t(cfg, t_env), t_env)
                for k, v in last_train_log.items():
                    writer.add_scalar(f"train/{k}", v, t_env)
                print(
                    f"[t={t_env:8d}] train_ret={train_ret:.2f} train_win={train_win:.3f} "
                    f"eps={_epsilon_by_t(cfg, t_env):.3f} episodes={episode_num} "
                    f"critic_loss={last_train_log.get('critic_loss', 0.0):.4f} "
                    f"policy_loss={last_train_log.get('policy_loss', 0.0):.4f}"
                )
                last_log_t = t_env

            # 6. 定期 greedy 评估。test_mode=True 不加探索平滑，反映当前策略真实执行能力。
            if t_env - last_test_t >= cfg.test_interval:
                stats = evaluate(
                    mac,
                    pool,
                    episode_limit,
                    obs_shape,
                    state_shape,
                    n_agents,
                    n_actions,
                    cfg.test_nepisode,
                    device,
                    replay_buffer=buffer,
                    store_winning_episodes=cfg.store_winning_eval_episodes,
                    winning_replay_copies=cfg.winning_eval_replay_copies,
                )
                writer.add_scalar("test/win_rate", stats["test_win_rate"], t_env)
                writer.add_scalar("test/return_mean", stats["test_return_mean"], t_env)
                writer.add_scalar("test/return_std", stats["test_return_std"], t_env)
                writer.add_scalar("train/eval_replay_wins", stats["eval_replay_wins"], t_env)
                print(
                    f"  [TEST] win={stats['test_win_rate']:.3f} "
                    f"ret={stats['test_return_mean']:.2f} +/- {stats['test_return_std']:.2f} "
                    f"stored_wins={int(stats['eval_replay_wins'])}"
                )
                last_test_t = t_env

            # 7. 可选保存模型，默认关闭以减少磁盘写入。
            if cfg.save_model and t_env - last_save_t >= cfg.save_model_interval:
                save_dir = os.path.join(log_dir, "models", f"t_{t_env}")
                os.makedirs(save_dir, exist_ok=True)
                # 保存 online 网络即可；target 网络可由 online 网络重新初始化/软更新得到。
                th.save(actor.state_dict(), os.path.join(save_dir, "actor.pt"))
                th.save(critic.state_dict(), os.path.join(save_dir, "critic.pt"))
                last_save_t = t_env
    finally:
        # finally 确保 Ctrl-C 或异常退出时也能关闭子进程和 TensorBoard writer。
        if cfg.save_model:
            save_dir = os.path.join(log_dir, "models", "final")
            os.makedirs(save_dir, exist_ok=True)
            th.save(actor.state_dict(), os.path.join(save_dir, "actor.pt"))
            th.save(critic.state_dict(), os.path.join(save_dir, "critic.pt"))
        pool.close()
        writer.close()
        print("[clean_maac] finished")


def parse_args() -> MAACConfig:
    """解析命令行参数并覆盖默认 MAACConfig。

    返回：
      MAACConfig，默认值来自 dataclass，命令行显式传入的值会覆盖默认值。
    """
    p = argparse.ArgumentParser(description="Clean MAAC on SMAC")
    p.add_argument("--map", default="2s3z")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--t-max", type=int, default=None)
    p.add_argument("--buffer-size", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--batch-size-run", type=int, default=None)
    p.add_argument("--train-steps-per-rollout", type=int, default=None)
    p.add_argument("--pi-lr", type=float, default=None)
    p.add_argument("--q-lr", type=float, default=None)
    p.add_argument("--alpha", type=float, default=None, help="SAC entropy temperature")
    p.add_argument("--tau", type=float, default=None)
    p.add_argument("--gamma", type=float, default=None)
    p.add_argument("--critic-weight-decay", type=float, default=None)
    p.add_argument("--attention-reg-coef", type=float, default=None)
    p.add_argument("--policy-reg-coef", type=float, default=None)
    p.add_argument("--epsilon-start", type=float, default=None)
    p.add_argument("--epsilon-finish", type=float, default=None)
    p.add_argument("--epsilon-anneal-time", type=int, default=None)
    p.add_argument("--attend-heads", type=int, default=None)
    p.add_argument("--critic-hidden-dim", type=int, default=None)
    p.add_argument("--actor-hidden-dim", type=int, default=None)
    p.add_argument("--actor-rnn-hidden-dim", type=int, default=None)
    p.add_argument("--use-sampled-critic-target", action="store_true", help="兼容旧参数；当前已是默认")
    p.add_argument("--use-score-function-policy", action="store_true", help="兼容旧参数；当前已是默认")
    p.add_argument("--use-expected-critic-target", action="store_true")
    p.add_argument("--use-expected-policy-loss", action="store_true")
    p.add_argument("--critic-team-q-loss", action="store_true", help="使用 VDN-style Q_tot critic loss")
    p.add_argument("--maac-agent-critic-loss", action="store_true", help="切回 MAAC 默认的逐 agent critic loss")
    p.add_argument("--no-team-counterfactual-policy", action="store_true")
    p.add_argument("--store-winning-eval-episodes", action="store_true")
    p.add_argument("--no-store-winning-eval-episodes", action="store_true")
    p.add_argument("--winning-eval-replay-copies", type=int, default=None)
    p.add_argument("--no-policy-last-action", action="store_true")
    p.add_argument("--no-agent-id", action="store_true")
    p.add_argument("--env-obs-last-action", action="store_true")
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--no-cuda", action="store_true")
    p.add_argument("--save-model", action="store_true")
    args = p.parse_args()

    # 从 dataclass 默认值开始，只覆盖命令行显式传入的参数。
    cfg = MAACConfig(map_name=args.map, seed=args.seed, device=args.device)
    if args.t_max is not None:
        cfg.t_max = args.t_max
    if args.buffer_size is not None:
        cfg.buffer_size = args.buffer_size
    if args.batch_size is not None:
        cfg.batch_size = args.batch_size
    if args.batch_size_run is not None:
        cfg.batch_size_run = args.batch_size_run
    if args.train_steps_per_rollout is not None:
        cfg.train_steps_per_rollout = args.train_steps_per_rollout
    if args.pi_lr is not None:
        cfg.pi_lr = args.pi_lr
    if args.q_lr is not None:
        cfg.q_lr = args.q_lr
    if args.alpha is not None:
        cfg.alpha = args.alpha
    if args.tau is not None:
        cfg.tau = args.tau
    if args.gamma is not None:
        cfg.gamma = args.gamma
    if args.critic_weight_decay is not None:
        cfg.critic_weight_decay = args.critic_weight_decay
    if args.attention_reg_coef is not None:
        cfg.attention_reg_coef = args.attention_reg_coef
    if args.policy_reg_coef is not None:
        cfg.policy_reg_coef = args.policy_reg_coef
    if args.epsilon_start is not None:
        cfg.epsilon_start = args.epsilon_start
    if args.epsilon_finish is not None:
        cfg.epsilon_finish = args.epsilon_finish
    if args.epsilon_anneal_time is not None:
        cfg.epsilon_anneal_time = args.epsilon_anneal_time
    if args.attend_heads is not None:
        cfg.attend_heads = args.attend_heads
    if args.critic_hidden_dim is not None:
        cfg.critic_hidden_dim = args.critic_hidden_dim
    if args.actor_hidden_dim is not None:
        cfg.actor_hidden_dim = args.actor_hidden_dim
    if args.actor_rnn_hidden_dim is not None:
        cfg.actor_rnn_hidden_dim = args.actor_rnn_hidden_dim
    if args.use_sampled_critic_target:
        cfg.use_expected_critic_target = False
    if args.use_score_function_policy:
        cfg.use_expected_policy_loss = False
    if args.use_expected_critic_target:
        cfg.use_expected_critic_target = True
    if args.use_expected_policy_loss:
        cfg.use_expected_policy_loss = True
    if args.critic_team_q_loss:
        cfg.critic_team_q_loss = True
    if args.maac_agent_critic_loss:
        cfg.critic_team_q_loss = False
    if args.no_team_counterfactual_policy:
        cfg.use_team_counterfactual_policy = False
    if args.store_winning_eval_episodes:
        cfg.store_winning_eval_episodes = True
    if args.no_store_winning_eval_episodes:
        cfg.store_winning_eval_episodes = False
    if args.winning_eval_replay_copies is not None:
        cfg.winning_eval_replay_copies = max(1, args.winning_eval_replay_copies)
    if args.no_policy_last_action:
        cfg.policy_obs_last_action = False
    if args.no_agent_id:
        cfg.obs_agent_id = False
    if args.env_obs_last_action:
        cfg.env_obs_last_action = True
    if args.no_cuda:
        cfg.use_cuda = False
    if args.save_model:
        cfg.save_model = True
    return cfg


if __name__ == "__main__":
    train(parse_args())
