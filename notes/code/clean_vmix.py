#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
clean_vmix.py — VDAC-mix（论文）/ PyMARL2「vmix」配置的「单文件」可读实现
================================================================================

【命名说明 — 必读】
  论文题目是 Value-Decomposition Multi-Agent Actor-Critics，方法常称 VDAC；
  VDAC-mix 用 mixing network 把各 agent 的 **局部状态价值 V^a(τ^a)** 混合成
  **全局状态价值 V_tot(s)**，约束 ∂V_tot/∂V^a ≥ 0（与 QMIX 的 ∂Q_tot/∂Q^a ≥ 0 类似，
  但分解对象是 **V 而不是 Q**）。

  PyMARL2 README 把同一论文标为「VMIX」；配置 vmix.yaml + mixer:qmix 表示：
    - **复用 QMIX 的混合网络结构**（超网络 + 非负权重）；
    - **输入却是每个 agent 一个标量局部 V**，不是 |A| 维动作价值。

  原仓库 rnn_ppo_agent 里变量名叫 q / fc3，policy_gradient_v2 里叫 q_outs、
  targets_taken —— 这是历史命名，容易误解。本文件在注释里统一写成 V。

本文件把 PyMARL2 里分散在 yaml / REGISTRY / learner / mac / agent 中的实现
逻辑集中在一处。环境仍使用仓库自带的 StarCraft II（SMAC）封装。

与原项目的对应关系（读原代码时可按此跳转）：
  - 配置     → src/config/algs/vmix.yaml
  - Agent    → src/modules/agents/rnn_ppo_agent.py
  - MAC      → src/controllers/ppo_controller.py
  - Mixer    → src/modules/mixers/qmix.py
  - Learner  → src/learners/policy_gradient_v2.py
  - 训练循环 → src/run/run.py + runners/

运行示例（在项目根目录 pymarl2/ 下）：
  python clean/clean_vmix.py --map 3m
  python clean/clean_vmix.py --map 3s_vs_5z --t-max 50000 --device cuda

依赖：PyTorch、SMAC/SC2（与主项目相同）。
"""

from __future__ import annotations

import argparse
import os
import random
import sys
import time
from dataclasses import dataclass, field
from functools import partial
from multiprocessing import Pipe, Process
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import torch as th
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical
from torch.optim import Adam, RMSprop
from torch.utils.tensorboard import SummaryWriter

# -----------------------------------------------------------------------------
# 0. 把 src/ 加入路径，以便复用 StarCraft 环境（不复用 REGISTRY 框架）
# -----------------------------------------------------------------------------
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SRC_ROOT = os.path.join(_REPO_ROOT, "src")
if _SRC_ROOT not in sys.path:
    sys.path.insert(0, _SRC_ROOT)

from envs import REGISTRY as ENV_REGISTRY  # noqa: E402


# =============================================================================
# 1. 配置（对应 vmix.yaml + default.yaml 中与 VMIX 相关的项）
# =============================================================================

@dataclass
class VMIXConfig:
    """
    所有超参集中在此。字段名尽量与 PyMARL 的 args 一致，便于和原仓库对照。
    """

    # --- 环境（对应 config/envs/sc2.yaml，可在命令行覆盖 map）---
    map_name: str = "2s3z"
    difficulty: str = "7"
    step_mul: int = 8
    obs_last_action: bool = False       # 观测里是否拼上一步动作（VMIX env_args 为 False）
    state_last_action: bool = False     # vmix.yaml 显式关闭；全局 state 不拼 last action
    reward_only_positive: bool = True
    reward_scale: bool = True
    reward_scale_rate: float = 20.0

    # --- 网络 ---
    rnn_hidden_dim: int = 64
    mixing_embed_dim: int = 32
    hypernet_layers: int = 2
    hypernet_embed: int = 64
    mixer_abs: bool = True              # 原仓库 args.abs

    # --- MAC / 动作选择 ---
    mask_before_softmax: bool = True
    obs_agent_id: bool = True           # default.yaml
    epsilon_start: float = 0.5
    epsilon_finish: float = 0.0
    epsilon_anneal_time: int = 100_000
    test_greedy: bool = True

    # --- 学习 ---
    lr: float = 1e-3
    optim: str = "rmsprop"              # vmix.yaml: rmsprop
    gamma: float = 0.99
    td_lambda: float = 0.8
    ent_coef: float = 0.01
    vf_coef: float = 0.1
    grad_norm_clip: float = 10.0

    # --- 数据与训练日程 ---
    batch_size_run: int = 8             # 并行环境数（对应 vmix.yaml / ParallelRunner）
    buffer_size: int = 8                # 回放里最多存多少条 episode
    batch_size: int = 8                 # 每次更新采样几条 episode（原 VMIX 为 8）
    t_max: int = 10_050_000             # 环境总步数上限
    test_interval: int = 10_000
    test_nepisode: int = 40
    log_interval: int = 2_000

    seed: int = 1
    device: str = "cuda"                # 无 GPU 时在 main 里会改成 cpu
    use_cuda: bool = True


# =============================================================================
# 2. 小工具：TD(λ)、ε 退火、熵（原 utils/rl_utils + action_selectors）
# =============================================================================

class EpsilonSchedule:
    """线性 ε 退火，对应 components/epsilon_schedules.DecayThenFlatSchedule(linear)。"""

    def __init__(self, start: float, finish: float, time_length: int):
        self.start = start
        self.finish = finish
        self.time_length = time_length
        self.delta = (start - finish) / max(time_length, 1)

    def value(self, t_env: int) -> float:
        return max(self.finish, self.start - self.delta * t_env)


def build_td_lambda_targets(
    rewards: th.Tensor,       # [B, T-1, 1]
    terminated: th.Tensor,    # [B, T-1, 1]
    mask: th.Tensor,          # [B, T-1, 1] 有效时间步
    target_qs: th.Tensor,     # [B, T, 1]    混合后的 V_tot（勿传 v_seq / v_local）
    gamma: float,
    td_lambda: float,
) -> th.Tensor:
    """
    从 V_tot 序列反向构造 λ-return，返回 [B, T-1, 1]。
    与 src/utils/rl_utils.build_td_lambda_targets 一致（混合后无 agent 维）。

    注意：必须传入 mixer 后的 [B, T, 1]。若误传 v_seq [B,T,A,1]，
    则 target_qs[:, -1] 会变成 [B,T,1] 导致与 ret[:, -1,0] 的 [B,1] 无法赋值。
    """
    if target_qs.dim() != 3 or target_qs.size(-1) != 1:
        raise ValueError(
            f"V_tot 应为 [B, T, 1]，当前为 {tuple(target_qs.shape)}。"
            f"请确认传入的是 mixer 输出而非 v_seq / v_local。"
        )
    B, T = target_qs.shape[0], target_qs.shape[1]
    target_qs = target_qs.reshape(B, T, 1)
    ret = th.zeros_like(target_qs)

    # 与 PyMARL rl_utils 相同：对 terminated 在时间维求和 → [B, 1]
    boot_mask = 1.0 - th.sum(terminated, dim=1)
    ret[:, -1, 0] = target_qs[:, -1, 0] * boot_mask.reshape(B)

    for t in range(T - 2, -1, -1):
        ret[:, t, 0] = (
            td_lambda * gamma * ret[:, t + 1, 0]
            + mask[:, t, 0]
            * (
                rewards[:, t, 0]
                + (1 - td_lambda) * gamma * target_qs[:, t + 1, 0] * (1 - terminated[:, t, 0])
            )
        )
    return ret[:, :-1]


def policy_entropy(probs: th.Tensor) -> th.Tensor:
    """Categorical 熵，输入为概率（MAC forward 已 softmax）。"""
    return Categorical(probs=probs).entropy()


def _mask_logits_by_avail(logits: th.Tensor, avail: th.Tensor) -> th.Tensor:
    """非法动作置为大负值；若某 agent 无任何合法动作（阵亡），避免 softmax 全 -inf → NaN。"""
    logits = logits.clone()
    flat_avail = avail.reshape(-1, avail.shape[-1])
    flat_logits = logits.reshape(-1, logits.shape[-1])
    flat_logits[flat_avail == 0] = -1e5
    dead = flat_avail.sum(dim=-1) == 0
    if dead.any():
        flat_logits[dead] = 0.0
    return flat_logits.view_as(logits)


def _safe_action_probs(
    pi: th.Tensor, avail: th.Tensor, eps: float, test_mode: bool, test_greedy: bool
) -> th.Tensor:
    """
    在合法动作上归一化 + ε 探索；处理 NaN 与「无合法动作」的 agent（SMAC 单位死亡）。
    pi: [B, A, n_actions] 已为 softmax 输出

    【关于 ε 探索的说明 — 必读】
    VMIX/VDAC 是 Actor-Critic 范式，理论上探索应依赖：
      1. 策略随机采样（Categorical(pi).sample()）
      2. 熵正则化（ent_coef）鼓励探索
    这里的 ε 是 PyMARL2 框架的历史遗留设计（原为 QMIX 等 value-based 方法设计）。
    实现上并非传统 epsilon-greedy（argmax + random），而是在策略概率分布上叠加均匀噪声：
      pi_new = (1 - eps) * pi + eps * uniform
    这相当于对策略做平滑，在训练早期策略未收敛时有辅助探索作用，但不是算法必需。
    可通过设置 epsilon_start=0.0, epsilon_finish=0.0 完全关闭，仅依赖熵正则化。
    """
    pi = th.nan_to_num(pi, nan=0.0, posinf=0.0, neginf=0.0)
    avail_f = avail.float()
    pi = pi * avail_f
    n_avail = avail_f.sum(dim=-1, keepdim=True)
    dead = n_avail <= 0
    uniform = avail_f / n_avail.clamp(min=1.0)
    pi = pi / pi.sum(dim=-1, keepdim=True).clamp(min=1e-8)
    pi = th.where(dead.expand_as(pi), uniform, pi)

    if test_mode and test_greedy:
        return pi

    pi = (1.0 - eps) * pi + avail_f * (eps / n_avail.clamp(min=1.0))
    pi = pi * avail_f
    pi = pi / pi.sum(dim=-1, keepdim=True).clamp(min=1e-8)
    pi = th.where(dead.expand_as(pi), uniform, pi)
    return th.nan_to_num(pi, nan=0.0).clamp(min=0.0)


# =============================================================================
# 3. 神经网络：个体 Agent（RNN 双头 π + 局部状态价值 V）
# =============================================================================

class RNNPPOAgent(nn.Module):
    """
    共享参数的局部 Actor-Critic 网络（VDAC 论文结构）。
    对应 src/modules/agents/rnn_ppo_agent.RNNPPOAgent

    输入：单个 agent 在某时刻的局部观测/轨迹编码（τ^a，实现里即 obs [+ id]）
    输出：
      - pi_logits: 策略 logits → π(u^a|τ^a)
      - v_local:   **标量**局部状态价值 V^a(τ^a) —— 注意不是 Q^a(s,u^a)！
                   原代码里叫 q = self.fc3(h)，维度为 1，与动作无关。

    与 QMIX 的 rnn agent 对比：
      QMIX agent 的 fc2 输出 n_actions 维，是 Q^a(o^a, ·) 再对动作做 argmax/混合；
      VDAC  agent 的 fc3 输出 1 维，是 V^a，再对 **标量** 做 VDAC-mix。
    """

    def __init__(self, input_dim: int, n_actions: int, hidden_dim: int):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.rnn = nn.GRUCell(hidden_dim, hidden_dim)
        self.fc_policy = nn.Linear(hidden_dim, n_actions)
        self.fc_v = nn.Linear(hidden_dim, 1)  # 论文中的 V^a；原仓库命名为 fc3

    def init_hidden(self) -> th.Tensor:
        return self.fc1.weight.new(1, self.rnn.hidden_size).zero_()

    def forward(
        self, inputs: th.Tensor, hidden: th.Tensor
    ) -> Tuple[th.Tensor, th.Tensor, th.Tensor]:
        """
        inputs:  [B*n_agents, input_dim]
        hidden:  [B*n_agents, hidden_dim]
        返回 pi_logits, v_local, new_hidden
        """
        x = F.relu(self.fc1(inputs))
        h = self.rnn(x, hidden.reshape(-1, self.rnn.hidden_size))
        pi = self.fc_policy(h)
        v_local = self.fc_v(h)
        return pi, v_local, h


# =============================================================================
# 4. 混合网络（VDAC-mix：复用 QMIX 结构，混合的是 V 不是 Q）
# =============================================================================

class QMixer(nn.Module):
    """
    网络结构与 src/modules/mixers/qmix.QMixer **相同**（类名因此也叫 QMixer）。

    在 VDAC-mix / 本仓库 vmix 中的语义是：
      输入 agent_vs: [B, T, n_agents] — 每个 agent 的局部状态价值 V^a
      输出 v_tot:    [B, T, 1]       — V_tot(s) = 单调混合(V^1,…,V^n|W(s)) + b2(s)
      b1(s): hyper_b_1；b2(s): hyper_b2（论文 Figure 2 最后一层偏置，勿与局部 V^a 混淆）

    在 QMIX 中的语义则是：
      输入 agent_qs — 每个 agent 在 **已选动作上** 的 Q^a（或 max Q），再得 Q_tot。

    参数名 forward(agent_qs, ...) 沿用原仓库，读代码时请按 VDAC 理解输入。
    """

    def __init__(
        self,
        n_agents: int,
        state_dim: int,
        embed_dim: int = 32,
        hypernet_embed: int = 64,
        abs_weights: bool = True,
    ):
        super().__init__()
        self.n_agents = n_agents
        self.state_dim = state_dim
        self.embed_dim = embed_dim
        self.abs_weights = abs_weights

        self.hyper_w_1 = nn.Sequential(
            nn.Linear(state_dim, hypernet_embed),
            nn.ReLU(inplace=True),
            nn.Linear(hypernet_embed, embed_dim * n_agents), # w1与n_agents个V值相乘，输出embed_dim个标量，所以w1有embed_dim * n_agents个参数
        )
        self.hyper_w_final = nn.Sequential(
            nn.Linear(state_dim, hypernet_embed),
            nn.ReLU(inplace=True),
            nn.Linear(hypernet_embed, embed_dim),# w2与embed_dim个中间标量相乘，输出1个V_tot，所以有embed_dim个参数
        )
        # 第一层 bias b1(s)（超网络，权重可不取 abs）
        self.hyper_b_1 = nn.Linear(state_dim, embed_dim)
        # 最后一层 bias b2(s)：论文 Figure 2 / 原文 2-layer hypernetwork + ReLU
        self.hyper_b2 = nn.Sequential(
            nn.Linear(state_dim, embed_dim),
            nn.ReLU(inplace=True),
            nn.Linear(embed_dim, 1),
        )

    def forward(self, agent_vs: th.Tensor, states: th.Tensor) -> th.Tensor:
        """agent_vs: 局部 V^a；states: 全局 state（CTDE）。"""
        bs, ts, _ = agent_vs.shape
        states = states.reshape(-1, self.state_dim)
        agent_qs = agent_vs.reshape(-1, 1, self.n_agents)  # 与 QMIX 实现保持同一变量名

        w1 = self.hyper_w_1(states)
        if self.abs_weights:
            w1 = w1.abs()
        b1 = self.hyper_b_1(states)
        w1 = w1.view(-1, self.n_agents, self.embed_dim)
        b1 = b1.view(-1, 1, self.embed_dim)
        hidden = F.elu(th.bmm(agent_qs, w1) + b1)

        w_final = self.hyper_w_final(states)
        if self.abs_weights:
            w_final = w_final.abs()
        w_final = w_final.view(-1, self.embed_dim, 1)
        b2 = self.hyper_b2(states).view(-1, 1, 1)  # 论文 Figure 2 的 final bias，只依赖全局 state
        v_tot = th.bmm(hidden, w_final) + b2
        return v_tot.view(bs, ts, 1)


# =============================================================================
# 5. 轨迹容器（精简版 EpisodeBatch，避免引入 components/episode_buffer）
# =============================================================================

class EpisodeBatch:
    """
    一条或多条 episode 的张量字典，形状约定与 PyMARL EpisodeBatch 一致。

    关键维度：
      B = batch_size（几条 episode 拼在一起）
      T = max_seq_length = episode_limit + 1
      A = n_agents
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
            "terminated": th.zeros(batch_size, max_seq_length, 1, device=device),
            "filled": th.zeros(batch_size, max_seq_length, 1, device=device),
        }

    def __getitem__(self, key: str) -> th.Tensor:
        return self.data[key]

    def max_t_filled(self) -> int:
        """
        本 batch 中最长 episode 的有效时间步数（用于 [:, :max_t] 截断）。
        与 PyMARL EpisodeBatch.max_t_filled 一致：对 filled 在时间维求和，再对 batch 取 max。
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
    """环形缓冲区，存 EpisodeBatch（batch_size=1），满则采样训练。"""

    def __init__(self, capacity: int):
        self.capacity = capacity
        self.episodes: List[EpisodeBatch] = []

    def insert(self, ep: EpisodeBatch) -> None:
        self.episodes.append(ep)
        if len(self.episodes) > self.capacity:
            self.episodes.pop(0)

    def can_sample(self, batch_size: int) -> bool:
        return len(self.episodes) >= batch_size

    def sample(self, batch_size: int) -> EpisodeBatch:
        """把 batch_size 条 episode 在 batch 维拼接。"""
        chosen = random.sample(self.episodes, batch_size)
        return concat_episodes(chosen)


def concat_episodes(episodes: List[EpisodeBatch]) -> EpisodeBatch:
    """沿 batch 维 cat。"""
    b0 = episodes[0]
    out = EpisodeBatch(
        batch_size=len(episodes),
        max_seq_length=b0.max_seq_length,
        n_agents=b0.data["obs"].shape[2],
        n_actions=b0.data["avail_actions"].shape[3],
        obs_shape=b0.data["obs"].shape[3],
        state_shape=b0.data["state"].shape[2],
        device=b0.device,
    )
    for i, ep in enumerate(episodes):
        for k, v in ep.data.items():
            out.data[k][i] = v[0]
    return out


def split_episode_batch(batch: EpisodeBatch) -> List[EpisodeBatch]:
    """把 batch_size>1 的并行轨迹拆成多条单 episode，便于现有 ReplayBuffer 采样。"""
    if batch.batch_size == 1:
        return [batch]
    episodes = []
    n_agents = batch.data["obs"].shape[2]
    n_actions = batch.data["avail_actions"].shape[3]
    obs_shape = batch.data["obs"].shape[3]
    state_shape = batch.data["state"].shape[2]
    for i in range(batch.batch_size):
        ep = EpisodeBatch(
            1,
            batch.max_seq_length,
            n_agents,
            n_actions,
            obs_shape,
            state_shape,
            batch.device,
        )
        for k in ep.data:
            ep.data[k][0] = batch.data[k][i]
        episodes.append(ep)
    return episodes


# =============================================================================
# 5b. 并行 SMAC 采样（对应 runners/parallel_runner.py）
# =============================================================================

class _CloudpickleWrapper:
    def __init__(self, x):
        self.x = x

    def __getstate__(self):
        import cloudpickle

        return cloudpickle.dumps(self.x)

    def __setstate__(self, ob):
        import pickle

        self.x = pickle.loads(ob)


def _sc2_env_worker(remote, env_fn_wrapped: _CloudpickleWrapper) -> None:
    env = env_fn_wrapped.x()
    while True:
        cmd, data = remote.recv()
        if cmd == "step":
            reward, terminated, info = env.step(data)
            remote.send(
                {
                    "state": env.get_state(),
                    "avail_actions": env.get_avail_actions(),
                    "obs": env.get_obs(),
                    "reward": reward,
                    "terminated": terminated,
                    "info": info,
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
            remote.send(env.get_env_info())
        else:
            raise NotImplementedError(cmd)


class ParallelSC2Pool:
    """多进程并行 SC2 环境，逻辑与 PyMARL ParallelRunner 一致。"""

    def __init__(self, cfg: VMIXConfig):
        self.cfg = cfg
        self.n_run = cfg.batch_size_run
        self.parent_conns, self.worker_conns = zip(*[Pipe() for _ in range(self.n_run)])
        env_fn = partial(make_sc2_env, cfg)
        self.ps = [
            Process(target=_sc2_env_worker, args=(conn, _CloudpickleWrapper(env_fn)))
            for conn in self.worker_conns
        ]
        for p in self.ps:
            p.daemon = True
            p.start()
        self.parent_conns[0].send(("get_env_info", None))
        self.env_info = self.parent_conns[0].recv()

    def close(self) -> None:
        for conn in self.parent_conns:
            try:
                conn.send(("close", None))
            except (BrokenPipeError, OSError):
                pass
        for p in self.ps:
            p.join(timeout=5)


def collect_parallel_rollout(
    mac: VMIXMac,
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
    """
    一次并行 rollout，返回 batch_size_run 条 episode 拼成的 EpisodeBatch。
    对应 ParallelRunner.run() 写入 buffer 的一条 batch。
    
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
    for conn in pool.parent_conns:
        conn.send(("reset", None))
    for i, conn in enumerate(pool.parent_conns):
        data = conn.recv()
        batch.data["obs"][i, 0] = _to_env_tensor(data["obs"], device)
        batch.data["state"][i, 0] = _to_env_tensor(data["state"], device)
        batch.data["avail_actions"][i, 0] = _to_env_tensor(data["avail_actions"], device)
        batch.data["filled"][i, 0, 0] = 1.0

    t = 0
    terminated = [False] * n_run
    episode_returns = [0.0] * n_run
    n_env_steps = 0
    all_infos: List[Dict] = [{} for _ in range(n_run)]

    while True:
        envs_alive = [i for i, term in enumerate(terminated) if not term]
        if not envs_alive:
            break

        actions = mac.select_actions(batch, t, t_env, bs=envs_alive, test_mode=test_mode)
        for j, b_idx in enumerate(envs_alive):
            batch.data["actions"][b_idx, t] = actions[j].unsqueeze(-1)
            batch.data["actions_onehot"][b_idx, t] = F.one_hot(
                actions[j].long(), num_classes=n_actions
            ).float()

        action_ptr = 0
        for b_idx in range(n_run):
            if not terminated[b_idx]:
                pool.parent_conns[b_idx].send(("step", actions[action_ptr].cpu().numpy()))
                action_ptr += 1

        for b_idx in envs_alive:
            data = pool.parent_conns[b_idx].recv()
            info = data["info"]
            all_infos[b_idx] = info
            batch.data["reward"][b_idx, t, 0] = data["reward"]
            episode_returns[b_idx] += data["reward"]
            n_env_steps += 1
            term_flag = float(
                data["terminated"] and not info.get("episode_limit", False)
            )
            batch.data["terminated"][b_idx, t, 0] = term_flag
            if data["terminated"]:
                terminated[b_idx] = True
            else:
                batch.data["obs"][b_idx, t + 1] = _to_env_tensor(data["obs"], device)
                batch.data["state"][b_idx, t + 1] = _to_env_tensor(data["state"], device)
                batch.data["avail_actions"][b_idx, t + 1] = _to_env_tensor(
                    data["avail_actions"], device
                )
                batch.data["filled"][b_idx, t + 1, 0] = 1.0
        t += 1

    return batch, episode_returns, n_env_steps, all_infos


# =============================================================================
# 6. MAC：多智能体控制器（连接环境张量 ↔ 网络 ↔ 动作采样）
# =============================================================================

class VMIXMac:
    """
    对应 src/controllers/ppo_controller.PPOMAC。

    职责：
      1. 把 [B,A,obs] 拼成网络输入（可选 agent_id）
      2. 调用 RNNPPOAgent，维护每条 episode 的 GRU hidden
      3. mask 非法动作 + softmax 得到 π
      4. ε-混合 + 多项式采样得到离散动作
    """

    def __init__(
        self,
        cfg: VMIXConfig,
        n_agents: int,
        n_actions: int,
        obs_shape: int,
        device: th.device,
    ):
        self.cfg = cfg
        self.n_agents = n_agents
        self.n_actions = n_actions
        self.device = device

        input_dim = obs_shape
        if cfg.obs_agent_id:
            input_dim += n_agents

        self.agent = RNNPPOAgent(input_dim, n_actions, cfg.rnn_hidden_dim).to(device)
        self.epsilon_schedule = EpsilonSchedule(
            cfg.epsilon_start, cfg.epsilon_finish, cfg.epsilon_anneal_time
        )
        self.hidden: Optional[th.Tensor] = None  # [B, A, hidden]

    def init_hidden(self, batch_size: int) -> None:
        h = self.agent.init_hidden().to(self.device)
        self.hidden = h.unsqueeze(0).expand(batch_size, self.n_agents, -1).contiguous()

    def _build_inputs(self, batch: EpisodeBatch, t: int) -> th.Tensor:
        """[B, A, obs_dim(+id)] → [B*A, input_dim]"""
        bs = batch.batch_size
        obs = batch["obs"][:, t]  # [B, A, obs_dim]
        parts = [obs.reshape(bs * self.n_agents, -1)]
        if self.cfg.obs_agent_id:
            eye = th.eye(self.n_agents, device=self.device)
            parts.append(eye.unsqueeze(0).expand(bs, -1, -1).reshape(bs * self.n_agents, -1))
        return th.cat(parts, dim=-1)

    def forward(self, batch: EpisodeBatch, t: int) -> Tuple[th.Tensor, th.Tensor]:
        """
        返回：
          pi: [B, A, n_actions]  概率（已 softmax）
          v_local: [B, A, 1]     局部状态价值 V^a（非动作价值）
        """
        assert self.hidden is not None
        inputs = self._build_inputs(batch, t)
        avail = batch["avail_actions"][:, t]  # [B, A, n_actions]

        pi_logits, v_local, self.hidden = self.agent(inputs, self.hidden)

        if self.cfg.mask_before_softmax:
            pi_logits = _mask_logits_by_avail(pi_logits, avail)

        pi = F.softmax(pi_logits, dim=-1)
        pi = th.nan_to_num(pi, nan=0.0)
        v_local = v_local.view(batch.batch_size, self.n_agents, 1)
        pi = pi.view(batch.batch_size, self.n_agents, self.n_actions)
        return pi, v_local

    def select_actions(
        self,
        batch: EpisodeBatch,
        t: int,
        t_env: int,
        bs: Union[slice, List[int], th.Tensor] = slice(None),
        test_mode: bool = False,
    ) -> th.Tensor:
        """返回 [B', A] 的 long 动作索引；bs 可为未结束环境的下标列表（并行采样）。"""
        pi, _ = self.forward(batch, t)
        avail = batch["avail_actions"][:, t]
        pi = pi[bs]
        avail = avail[bs]

        eps = 0.0 if test_mode else self.epsilon_schedule.value(t_env)
        pi = _safe_action_probs(pi, avail, eps, test_mode, self.cfg.test_greedy)

        if test_mode and self.cfg.test_greedy:
            return pi.max(dim=-1)[1]

        if not th.isfinite(pi).all() or (pi.sum(dim=-1) <= 0).any():
            raise RuntimeError(
                "动作概率仍含 NaN/全零（常见于单位阵亡且 avail_actions 全 0）。"
                f" pi_sum={pi.sum(-1)}, avail_sum={avail.sum(-1)}"
            )
        return Categorical(pi).sample().long()

    def parameters(self):
        return self.agent.parameters()


# =============================================================================
# 7. Learner：VDAC TD 优势 + 策略梯度（policy_gradient_v2 / PGLearner_v2）
# =============================================================================

class VMIXLearner:
    """
    对应 src/learners/policy_gradient_v2.PGLearner_v2（实现的是 VDAC 论文算法，不是 QMIX）。

    算法要点（与 COMA / QMIX 的区别）：
      1. Critic 侧：局部 **V^a**，经 mixing 得 **V_tot(s)**（不是 Q_tot(s,u)）
      2. 用 TD(λ) 在 **V_tot** 上构造 λ-return 作为目标（build_td_lambda_targets）
      3. TD 优势（论文式 7 附近）：A ≈ G^λ - V_tot，广播到各 agent 做 policy gradient
      4. 价值损失：拟合 V_tot 与 λ-return（原代码变量名 td_error / vf_loss）
      5. Actor：π(u^a|τ^a)；与 COMA 的反事实 Q 基线不同

    COMA 用独立 critic 输出 Q^a(s,u^a) 并做 counterfactual baseline；
    QMIX 混合的是动作价值；VDAC-mix 混合的是状态价值 —— 本 Learner 属于后者。
    """

    def __init__(
        self,
        mac: VMIXMac,
        mixer: QMixer,
        cfg: VMIXConfig,
        n_agents: int,
        device: th.device,
    ):
        self.mac = mac
        self.mixer = mixer
        self.cfg = cfg
        self.n_agents = n_agents
        self.device = device

        params = list(mac.parameters()) + list(mixer.parameters())
        if cfg.optim == "adam":
            self.optimiser = Adam(params, lr=cfg.lr)
        else:
            self.optimiser = RMSprop(params, lr=cfg.lr)
        self.params = params

    def train(self, batch: EpisodeBatch, t_env: int) -> Dict[str, float]:
        """对一个 batch 的 episode 做一次梯度更新，返回标量日志。"""
        seq_len = batch.data["obs"].shape[1]
        rewards = batch["reward"][:, : seq_len - 1]  # 取前 T-1 步：最后一步用于 bootstrap，无法计算 TD error
        actions = batch["actions"]
        terminated = batch["terminated"][:, : seq_len - 1].float()  # 同上，只到 T-1
        mask = batch["filled"][:, : seq_len - 1].float()  # 有效时间步 mask（排除 padding），长度 T-1
        mask[:, 1:] = mask[:, 1:] * (1 - terminated[:, :-1])  # episode 结束后的步标记为无效（不再参与 loss 计算）
        critic_mask = mask.clone()  # 用于 value function loss 的 mask（当前与 mask 相同）
        agent_mask = mask.repeat(1, 1, self.n_agents).reshape(-1)  # 扩展到 [B, T-1, A] 再展平，用于对每个 agent 的 loss 做平均

        adv, td_err, log_pi, entropy = self._compute_advantages(
            batch, rewards, terminated, actions, critic_mask
        )

        pg_loss = -((adv.detach() * log_pi) * agent_mask).sum() / agent_mask.sum()
        vf_loss = ((td_err ** 2) * agent_mask).sum() / agent_mask.sum()
        entropy[agent_mask == 0] = 0
        ent_loss = (entropy * agent_mask).sum() / agent_mask.sum()

        loss = pg_loss + self.cfg.vf_coef * vf_loss
        if self.cfg.ent_coef:
            loss = loss - self.cfg.ent_coef * ent_loss

        if not th.isfinite(loss):
            return {
                "loss": float("nan"),
                "pg_loss": float("nan"),
                "vf_loss": float("nan"),
                "ent_loss": float("nan"),
                "grad_norm": 0.0,
                "skipped": 1.0,
            }

        self.optimiser.zero_grad()
        loss.backward()
        grad_norm = th.nn.utils.clip_grad_norm_(self.params, self.cfg.grad_norm_clip)  # 梯度裁剪，防止梯度爆炸
        if not th.isfinite(grad_norm):  # 如果梯度包含 NaN/Inf（常见于训练不稳定时），跳过本次更新，避免污染参数
            self.optimiser.zero_grad()  # 清除梯度，防止无效梯度累积
            return {
                "loss": loss.item(),
                "pg_loss": pg_loss.item(),
                "vf_loss": vf_loss.item(),
                "ent_loss": ent_loss.item(),
                "grad_norm": 0.0,
                "skipped": 1.0,  # 标记本次更新被跳过
            }
        self.optimiser.step()

        return {
            "loss": loss.item(),
            "pg_loss": pg_loss.item(),
            "vf_loss": vf_loss.item(),
            "ent_loss": ent_loss.item(),
            "grad_norm": float(grad_norm),
            "skipped": 0.0,
        }

    def _compute_advantages(
        self,
        batch: EpisodeBatch,
        rewards: th.Tensor,
        terminated: th.Tensor,
        actions: th.Tensor,
        mask: th.Tensor,
    ) -> Tuple[th.Tensor, th.Tensor, th.Tensor, th.Tensor]:
        """与 policy_gradient_v2._calculate_advs 对齐。"""
        self.mac.init_hidden(batch.batch_size)
        # 训练前可能已 [:, :max_t] 截断，必须以实际 T 为准（勿用未更新的 max_seq_length）
        seq_len = batch.data["obs"].shape[1]
        pi_list, v_list = [], []
        for t in range(seq_len):
            pi_t, v_t = self.mac.forward(batch, t)
            pi_list.append(pi_t)
            v_list.append(v_t)
        pi_seq = th.stack(pi_list, dim=1)   # [B, T, A, |U|]
        v_seq = th.stack(v_list, dim=1)     # [B, T, A, 1]  局部 V^a

        # 已执行动作上的 log π
        pi = pi_seq[:, :-1]
        pi_taken = th.gather(pi, dim=-1, index=actions[:, :-1]).squeeze(-1)
        step_mask = mask.repeat(1, 1, self.n_agents)
        pi_taken = pi_taken.clone()
        pi_taken[step_mask == 0] = 1.0
        log_pi = th.log(pi_taken).reshape(-1)
        entropy = policy_entropy(pi).reshape(-1)

        # 局部 V^a → VDAC-mix（QMIX 结构）→ V_tot(s)
        v_local = v_seq.squeeze(-1)  # [B, T, A]
        v_tot = self.mixer(v_local, batch["state"]).view(batch.batch_size, seq_len, 1)

        # λ-return 目标 G^λ，在 V_tot 上 bootstrap（论文 TD 优势）
        targets = build_td_lambda_targets(
            rewards, terminated, mask, v_tot, self.cfg.gamma, self.cfg.td_lambda
        )

        advantages = (targets - v_tot[:, :-1]).unsqueeze(2).expand(-1, -1, self.n_agents, -1)
        advantages = advantages.reshape(-1)

        td_error = (v_tot[:, :-1] - targets.detach()).unsqueeze(2).expand(
            -1, -1, self.n_agents, -1
        ).reshape(-1)

        return advantages, td_error, log_pi, entropy


# =============================================================================
# 8. 与环境交互：采集一条 episode（对应 EpisodeRunner.run 的核心逻辑）
# =============================================================================

def make_sc2_env(cfg: VMIXConfig):
    """使用项目 env REGISTRY['sc2'] 创建 StarCraft2Env。"""
    env_args = {
        "map_name": cfg.map_name,
        "difficulty": cfg.difficulty,
        "step_mul": cfg.step_mul,
        "obs_last_action": cfg.obs_last_action,
        "state_last_action": cfg.state_last_action,
        "reward_only_positive": cfg.reward_only_positive,
        "reward_scale": cfg.reward_scale,
        "reward_scale_rate": cfg.reward_scale_rate,
        "seed": cfg.seed,
    }
    return ENV_REGISTRY["sc2"](**env_args)


def _to_env_tensor(data, device: th.device) -> th.Tensor:
    """
    SMAC 的 get_obs / get_avail_actions 返回 list[np.ndarray]。
    先 np.stack 再 as_tensor，避免 PyTorch 对 list 逐元素转换的慢路径警告。
    """
    if isinstance(data, (list, tuple)):
        arr = np.stack(data, axis=0)
    else:
        arr = np.asarray(data)
    return th.as_tensor(arr, dtype=th.float32, device=device)


def collect_episode(
    env,
    mac: VMIXMac,
    episode_limit: int,
    obs_shape: int,
    state_shape: int,
    n_agents: int,
    n_actions: int,
    device: th.device,
    t_env: int,
    test_mode: bool = False,
) -> Tuple[EpisodeBatch, float, Dict, int]:
    """
    跑完一局，填充 EpisodeBatch（batch_size=1）。

    时间步 t 的顺序与 PyMARL EpisodeRunner 相同：
      update(obs, state, avail) → select_actions → env.step → update(reward, action, terminated)
    """
    env.reset()
    batch = EpisodeBatch(
        1, episode_limit + 1, n_agents, n_actions, obs_shape, state_shape, device
    )
    mac.init_hidden(1)
    ep_return = 0.0
    t = 0  # 当前episode中第几步， t_env 从训练开始累计了多少步，主要是用来更新 epsilon
    n_env_steps = 0
    terminated = False
    last_info = {}

    while not terminated:
        pre = {
            "obs": _to_env_tensor(env.get_obs(), device).unsqueeze(0),
            "state": _to_env_tensor(env.get_state(), device).unsqueeze(0),
            "avail_actions": _to_env_tensor(env.get_avail_actions(), device).unsqueeze(0),
        }
        for k, v in pre.items():
            batch.data[k][0, t] = v[0]
        batch.data["filled"][0, t] = 1

        actions = mac.select_actions(batch, t, t_env, test_mode=test_mode)  # [1, A]
        cpu_a = actions[0].cpu().numpy()
        reward, terminated, info = env.step(cpu_a)
        n_env_steps += 1
        ep_return += reward
        last_info = info

        batch.data["actions"][0, t] = actions[0].unsqueeze(-1)
        batch.data["actions_onehot"][0, t] = F.one_hot(
            actions[0].long(), num_classes=n_actions
        ).float()
        batch.data["reward"][0, t, 0] = reward
        # terminated 为 True 且非 timeout 时，标记 episode 结束（与 PyMARL 一致）
        # 「环境说本步 episode 结束了」且「不是因为 episode_limit 超时截断」 时才记为 1.0
        batch.data["terminated"][0, t, 0] = float(
            terminated and not info.get("episode_limit", False)
        ) 
        t += 1

    # 最后一个时间步的状态（用于 bootstrap Q）
    if t < episode_limit + 1:
        batch.data["obs"][0, t] = _to_env_tensor(env.get_obs(), device)
        batch.data["state"][0, t] = _to_env_tensor(env.get_state(), device)
        batch.data["avail_actions"][0, t] = _to_env_tensor(env.get_avail_actions(), device)
        batch.data["filled"][0, t] = 1
        # 与 PyMARL 一样，在终止态再记一次 action（训练时主要用 :-1）
        actions = mac.select_actions(batch, t, t_env, test_mode=test_mode)
        batch.data["actions"][0, t] = actions[0].unsqueeze(-1)
        batch.data["actions_onehot"][0, t] = F.one_hot(
            actions[0].long(), num_classes=n_actions
        ).float()

    return batch, ep_return, last_info, n_env_steps


# =============================================================================
# 9. 主训练循环（对应 run.run_sequential，去掉 Sacred / 并行子进程）
# =============================================================================

def train(cfg: VMIXConfig) -> None:
    """VMIX 训练入口：采样 → 回放 → learner.train。"""

    if cfg.use_cuda and th.cuda.is_available():
        device = th.device("cuda")
    else:
        device = th.device("cpu")
    print(f"[clean_vmix] device={device}, map={cfg.map_name}")

    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    th.manual_seed(cfg.seed)

    use_parallel = cfg.batch_size_run > 1
    pool: Optional[ParallelSC2Pool] = None
    env = None
    if use_parallel:
        pool = ParallelSC2Pool(cfg)
        env_info = pool.env_info
        print(f"[clean_vmix] parallel envs={cfg.batch_size_run}")
    else:
        env = make_sc2_env(cfg)
        env_info = env.get_env_info()
        print("[clean_vmix] single env (batch_size_run=1)")

    n_agents = env_info["n_agents"]
    n_actions = env_info["n_actions"]
    obs_shape = env_info["obs_shape"]
    state_shape = env_info["state_shape"]
    episode_limit = env_info["episode_limit"]

    mac = VMIXMac(cfg, n_agents, n_actions, obs_shape, device)
    mixer = QMixer(
        n_agents=n_agents,
        state_dim=state_shape,
        embed_dim=cfg.mixing_embed_dim,
        hypernet_embed=cfg.hypernet_embed,
        abs_weights=cfg.mixer_abs,
    ).to(device)
    learner = VMIXLearner(mac, mixer, cfg, n_agents, device)

    buffer = ReplayBuffer(cfg.buffer_size)
    t_env = 0
    episode_idx = 0
    returns_window: List[float] = []
    last_test_t = -cfg.test_interval
    last_log_t = 0
    start = time.time()

    total_train_steps = 0
    total_skipped_steps = 0

    log_dir = os.path.join(_REPO_ROOT, "results/tb_logs", f"vmix_{cfg.map_name}_{cfg.seed}_{int(time.time())}")
    os.makedirs(log_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=log_dir)
    print(f"[clean_vmix] tensorboard log dir: {log_dir}")

    try:
        while t_env < cfg.t_max:
            # --- 采样 ---
            if use_parallel:
                assert pool is not None
                ep_batch, ep_rets, n_steps, _ = collect_parallel_rollout(
                    mac,
                    pool,
                    episode_limit,
                    obs_shape,
                    state_shape,
                    n_agents,
                    n_actions,
                    device,
                    t_env,
                    test_mode=False,
                )
                for ep in split_episode_batch(ep_batch):
                    buffer.insert(ep)
                ep_ret = float(np.mean(ep_rets))
            else:
                assert env is not None
                ep_batch, ep_ret, _, n_steps = collect_episode(
                    env,
                    mac,
                    episode_limit,
                    obs_shape,
                    state_shape,
                    n_agents,
                    n_actions,
                    device,
                    t_env,
                    test_mode=False,
                )
                buffer.insert(ep_batch)
            t_env += n_steps
            episode_idx += 1 if not use_parallel else cfg.batch_size_run
            returns_window.append(ep_ret)
            if len(returns_window) > 100:
                returns_window.pop(0)

            stats: Optional[Dict[str, float]] = None
            # --- 学习 ---
            if buffer.can_sample(cfg.batch_size):
                sample = buffer.sample(cfg.batch_size)
                max_t = sample.max_t_filled()
                if max_t > 0:
                    for k in sample.data:
                        sample.data[k] = sample.data[k][:, :max_t] # 按取样中的最大有效轨迹的长度截断
                    sample.max_seq_length = max_t
                stats = learner.train(sample, t_env)
                total_train_steps += 1
                if stats.get("skipped", 0) > 0:
                    total_skipped_steps += 1

            # --- 日志 ---
            if t_env - last_log_t >= cfg.log_interval:
                mean_ret = np.mean(returns_window) if returns_window else 0.0
                elapsed = time.time() - start
                print(
                    f"t_env={t_env}/{cfg.t_max}  episodes={episode_idx}  "
                    f"return_mean(100)={mean_ret:.2f}  "
                    f"eps={mac.epsilon_schedule.value(t_env):.3f}  "
                    f"time={elapsed:.0f}s"
                )
                if stats is not None:
                    skip = stats.get("skipped", 0)
                    extra = " (grad skipped: NaN)" if skip else ""
                    print(f"  last_train: {stats}{extra}")
                last_log_t = t_env

                writer.add_scalar("train/episode_return", mean_ret, t_env)
                writer.add_scalar("train/epsilon", mac.epsilon_schedule.value(t_env), t_env)
                writer.add_scalar("train/episodes", episode_idx, t_env)
                if stats is not None:
                    writer.add_scalar("train/loss", stats.get("loss", 0.0), t_env)
                    writer.add_scalar("train/pg_loss", stats.get("pg_loss", 0.0), t_env)
                    writer.add_scalar("train/vf_loss", stats.get("vf_loss", 0.0), t_env)
                    writer.add_scalar("train/ent_loss", stats.get("ent_loss", 0.0), t_env)
                    writer.add_scalar("train/grad_norm", stats.get("grad_norm", 0.0), t_env)
                writer.add_scalar("train/total_train_steps", total_train_steps, t_env)
                writer.add_scalar("train/total_skipped_steps", total_skipped_steps, t_env)
                if total_train_steps > 0:
                    writer.add_scalar("train/skip_ratio", total_skipped_steps / total_train_steps, t_env)

            # --- 测试 ---
            if t_env - last_test_t >= cfg.test_interval:
                test_rets = []
                n_test = max(1, cfg.test_nepisode // cfg.batch_size_run)
                battle_won_count = 0
                total_episodes = 0
                for _ in range(n_test):
                    if use_parallel:
                        assert pool is not None
                        _, rets, _, all_infos = collect_parallel_rollout(
                            mac,
                            pool,
                            episode_limit,
                            obs_shape,
                            state_shape,
                            n_agents,
                            n_actions,
                            device,
                            t_env,
                            test_mode=True,
                        )
                        test_rets.extend(rets)
                        for info in all_infos:
                            battle_won_count += info.get("battle_won", 0.0)
                            total_episodes += 1
                    else:
                        assert env is not None
                        _, r, info, _ = collect_episode(
                            env,
                            mac,
                            episode_limit,
                            obs_shape,
                            state_shape,
                            n_agents,
                            n_actions,
                            device,
                            t_env,
                            test_mode=True,
                        )
                        test_rets.append(r)
                        battle_won_count += info.get("battle_won", 0.0)
                        total_episodes += 1
                test_mean_ret = np.mean(test_rets)
                battle_won_rate = battle_won_count / max(total_episodes, 1)
                print(
                    f"  [TEST] return_mean={test_mean_ret:.2f}  "
                    f"battle_won={battle_won_rate:.2f} ({int(battle_won_count)}/{total_episodes})"
                )
                writer.add_scalar("test/episode_return", test_mean_ret, t_env)
                writer.add_scalar("test/battle_won", battle_won_rate, t_env)
                last_test_t = t_env

    finally:
        if pool is not None:
            pool.close()
        if env is not None:
            env.close()
        writer.close()
        print("[clean_vmix] done.")


# =============================================================================
# 10. 命令行入口
# =============================================================================

def parse_args() -> VMIXConfig:
    p = argparse.ArgumentParser(description="Clean VMIX on SMAC (StarCraft II)")
    p.add_argument("--map", default="2s3z", help="SMAC 地图名，如 3m / 3s_vs_5z")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--t-max", type=int, default=None, help="总环境步数")
    p.add_argument("--buffer-size", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument(
        "--batch-size-run",
        type=int,
        default=None,
        help="并行 SC2 进程数（默认 8，与 vmix.yaml 一致；设为 1 则单环境）",
    )
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--ent-coef", type=float, default=None, help="熵系数，对难图很敏感")
    p.add_argument("--device", choices=["cuda", "cpu"], default=None)
    p.add_argument("--no-cuda", action="store_true")
    args = p.parse_args()

    cfg = VMIXConfig(map_name=args.map, seed=args.seed)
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
    if args.ent_coef is not None:
        cfg.ent_coef = args.ent_coef
    if args.no_cuda:
        cfg.use_cuda = False
    if args.device is not None:
        cfg.device = args.device
        cfg.use_cuda = args.device == "cuda"
    return cfg


if __name__ == "__main__":
    train(parse_args())
