#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
clean_KAN-QMIX.py - single-file clean QMIX / KAN-QMIX for PyMARL2 SMAC tasks.

This file keeps the experiment readable on purpose:
  - it reuses this repository's StarCraft/SMAC environment wrapper;
  - it implements the RNN agent, MAC, replay buffer, KAN mixer, learner, rollout,
    evaluation, TensorBoard logging, and method hyperparameters in one place;
  - dimensions are read from env.get_env_info() / env attributes, so maps with
    different agent counts, state sizes, action sizes, rewards, and episode limits
    do not require code edits.

Important honesty note about SMACv2:
  This checkout registers only ENV_REGISTRY["sc2"] in src/envs/__init__.py. There
  is no separate "smacv2" registry entry in the local code. The script therefore
  uses the same sc2 wrapper and exposes --env-arg key=value for extra wrapper
  arguments. If your local SMACv2 installation is compatible with that wrapper
  or uses SMACv2 maps through map_name, those arguments are passed through.

Why this mixer is monotonic:
  A naive KAN does not guarantee dQ_tot/dQ_i >= 0. Here each KAN edge
  phi_{i,h}(Q_i) is a learnable monotone piecewise-linear spline whose segment
  slopes are softplus-positive. State-conditioned edge gates alpha_{i,h}(s) and
  output weights w_h(s) are also positive. Since ELU is monotone increasing,

      Q_tot = sum_h w_h(s) * ELU(sum_i alpha_{i,h}(s) * phi_{i,h}(Q_i) + b_h(s)) + V(s)

  satisfies the QMIX monotonicity constraint almost everywhere:
      dQ_tot / dQ_i >= 0.

The exported edge curves are the spline phi_{i,h}(Q_i). They are deliberately
state-independent so that the learned one-dimensional credit curves can be
plotted and compared across tasks; the state-dependent gates explain when each
curve is used more strongly.

Example:
  python clean/clean_KAN-QMIX.py --map 3m --mixer-type qmix
  python clean/clean_KAN-QMIX.py --map 2s3z --mixer-type kan --save-edge-curves --device cuda
  python clean/clean_KAN-QMIX.py --map 10gen_terran --env-arg capability_config='{"n_units": 5}'
"""

from __future__ import annotations

import argparse
import ast
import copy
import inspect
import json
import os
import random
import sys
import time
from dataclasses import dataclass, field
from multiprocessing import Pipe, Process
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch as th
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical
from torch.optim import Adam, RMSprop
from torch.utils.tensorboard import SummaryWriter

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SRC_ROOT = os.path.join(_REPO_ROOT, "src")
if _SRC_ROOT not in sys.path:
    sys.path.insert(0, _SRC_ROOT)

from envs import REGISTRY as ENV_REGISTRY  # noqa: E402


@dataclass
class KANQMIXConfig:
    # Environment. Names mirror src/config/envs/sc2.yaml where possible.
    map_name: str = "3m"
    difficulty: str = "7"
    step_mul: int = 8
    env_obs_last_action: bool = False
    env_state_last_action: bool = True
    reward_only_positive: bool = True
    reward_scale: bool = True
    reward_scale_rate: float = 20.0
    env_extra_args: Dict = field(default_factory=dict)

    # Agent/MAC.
    rnn_hidden_dim: int = 64
    mac_obs_last_action: bool = True
    obs_agent_id: bool = True
    use_layer_norm: bool = False

    # Mixer. Defaults intentionally match the original PyMARL2 QMIX baseline.
    mixer_type: str = "qmix"  # qmix | kan
    mixing_embed_dim: int = 32
    hypernet_embed: int = 64
    kan_grid_size: int = 17
    kan_q_min: float = -10.0
    kan_q_max: float = 10.0
    kan_slope_beta: float = 1.0
    positive_func: str = "softplus"  # softplus | abs | quadratic
    qmix_pos_func: str = "abs"  # abs | softplus | quadratic; only used by --mixer-type qmix
    qmix_pos_func_beta: float = 1.0
    edge_init_scale: float = 0.02
    kan_edge_scale: float = 1.0
    gate_eps: float = 1e-4
    monotonicity_probe_interval: int = 1000

    # Q-learning.
    gamma: float = 0.99
    td_lambda: float = 0.6
    double_q: bool = True
    lr: float = 0.001
    optim: str = "adam"
    optim_alpha: float = 0.99
    optim_eps: float = 1e-5
    grad_norm_clip: float = 10.0
    target_update_interval: int = 200
    train_steps_per_rollout: int = 2

    # Epsilon-greedy action selection.
    epsilon_start: float = 1.0
    epsilon_finish: float = 0.05
    epsilon_anneal_time: int = 100_000
    test_greedy: bool = True
    test_noise: float = 0.0

    # Run schedule.
    batch_size_run: int = 8
    buffer_size: int = 5000
    batch_size: int = 128
    t_max: int = 10_050_000
    test_interval: int = 100_000
    test_nepisode: int = 40
    log_interval: int = 10_000
    seed: int = 1
    device: str = "cuda"
    use_cuda: bool = True

    # Output.
    save_model: bool = False
    save_model_interval: int = 2_000_000
    save_edge_curves: bool = False
    edge_curve_interval: int = 50_000
    task_hyperparams: bool = False
    task_override_notes: List[str] = field(default_factory=list)


def _override_if_not_cli(
    cfg: KANQMIXConfig,
    cli_overrides: set,
    field_name: str,
    value,
    reason: str,
) -> None:
    """任务插件只覆盖命令行没有显式指定的字段。"""
    if field_name in cli_overrides:
        return
    old = getattr(cfg, field_name)
    if old != value:
        setattr(cfg, field_name, value)
        cfg.task_override_notes.append(f"{field_name}: {old} -> {value} ({reason})")


def apply_task_hyperparameter_overrides(cfg: KANQMIXConfig, cli_overrides: set) -> KANQMIXConfig:
    """
    按 map_name 注入任务特定超参。

    设计原则：
      1. dataclass 默认值保持通用配置，不把某个地图的经验写死到全局默认；
      2. 用户命令行显式传入的参数优先级最高；
      3. 覆盖值尽量来自本项目已有 QMIX 配置/README 注释；
      4. KAN 额外只调数值尺度，避免把方法本身改成另一个算法。
    """
    if not cfg.task_hyperparams:
        return cfg

    task = cfg.map_name.lower()
    if task == "5m_vs_6m":
        # README 将 5m_vs_6m 标为 hard map；qmix_high_sample_efficiency.yaml 注释建议
        # td_lambda=0.3 for 6h_vs_8z and 5m_vs_6m。较小 lambda 能减少早期错误 bootstrap
        # 在长 horizon hard map 中的累积污染。
        _override_if_not_cli(cfg, cli_overrides, "td_lambda", 0.3, "PyMARL2 hard-map note for 5m_vs_6m")
        # high_sample_efficiency 配置用更少并行环境和更小 batch/buffer，样本效率更高，速度慢一些。
        _override_if_not_cli(cfg, cli_overrides, "batch_size_run", 4, "qmix_high_sample_efficiency schedule")
        _override_if_not_cli(cfg, cli_overrides, "buffer_size", 2500, "qmix_high_sample_efficiency schedule")
        _override_if_not_cli(cfg, cli_overrides, "batch_size", 64, "qmix_high_sample_efficiency schedule")
        # 5m_vs_6m 早期胜率为 0 很常见，延长探索期通常比快速降到 0.05 更稳。
        _override_if_not_cli(cfg, cli_overrides, "epsilon_anneal_time", 500_000, "longer exploration for hard SMAC map")
        if cfg.mixer_type == "kan":
            # KAN 专用数值控制。普通 qmix 对照不使用这些覆盖，否则就无法判断 clean
            # runner/learner/MAC 与项目原始 QMIX 的差异。
            _override_if_not_cli(cfg, cli_overrides, "mixing_embed_dim", 16, "KAN scale control for hard map")
            _override_if_not_cli(cfg, cli_overrides, "kan_q_min", -5.0, "KAN scale control for hard map")
            _override_if_not_cli(cfg, cli_overrides, "kan_q_max", 5.0, "KAN scale control for hard map")
            _override_if_not_cli(cfg, cli_overrides, "edge_init_scale", 0.05, "smoother initial KAN edge diversity")
            _override_if_not_cli(cfg, cli_overrides, "kan_edge_scale", 0.05, "keep initial KAN mixer output near QMIX scale")
            _override_if_not_cli(cfg, cli_overrides, "lr", 5e-4, "slower KAN mixer optimization on hard map")

    elif task == "6h_vs_8z":
        _override_if_not_cli(cfg, cli_overrides, "td_lambda", 0.3, "PyMARL2 qmix.yaml note for 6h_vs_8z")
        _override_if_not_cli(cfg, cli_overrides, "epsilon_anneal_time", 500_000, "PyMARL2 qmix.yaml note for 6h_vs_8z")

    elif task == "3s5z_vs_3s6z":
        _override_if_not_cli(cfg, cli_overrides, "batch_size_run", 4, "PyMARL2 qmix.yaml note for 3s5z_vs_3s6z")
        _override_if_not_cli(cfg, cli_overrides, "buffer_size", 2500, "PyMARL2 qmix.yaml note for 3s5z_vs_3s6z")
        _override_if_not_cli(cfg, cli_overrides, "batch_size", 64, "PyMARL2 qmix.yaml note for 3s5z_vs_3s6z")

    return cfg


class EpsilonSchedule:
    def __init__(self, start: float, finish: float, time_length: int):
        self.start = float(start)
        self.finish = float(finish)
        self.time_length = max(int(time_length), 1)
        self.delta = (self.start - self.finish) / self.time_length

    def value(self, t_env: int) -> float:
        return max(self.finish, self.start - self.delta * t_env)


def build_td_lambda_targets(
    rewards: th.Tensor,
    terminated: th.Tensor,
    mask: th.Tensor,
    target_qs: th.Tensor,
    gamma: float,
    td_lambda: float,
) -> th.Tensor:
    """PyMARL-style lambda returns for mixed joint values [B, T, 1]."""
    if target_qs.dim() != 3 or target_qs.size(-1) != 1:
        raise ValueError(f"target_qs must be [B, T, 1], got {tuple(target_qs.shape)}")
    ret = target_qs.new_zeros(*target_qs.shape)
    boot_mask = 1.0 - th.sum(terminated, dim=1)
    ret[:, -1] = target_qs[:, -1] * boot_mask
    for t in range(ret.shape[1] - 2, -1, -1):
        ret[:, t] = (
            td_lambda * gamma * ret[:, t + 1]
            + mask[:, t]
            * (
                rewards[:, t]
                + (1 - td_lambda)
                * gamma
                * target_qs[:, t + 1]
                * (1 - terminated[:, t])
            )
        )
    return ret[:, :-1]


def _to_tensor(data, device: th.device) -> th.Tensor:
    if isinstance(data, (list, tuple)):
        arr = np.stack(data, axis=0)
    else:
        arr = np.asarray(data)
    return th.as_tensor(arr, dtype=th.float32, device=device)


def _pos(x: th.Tensor, kind: str, eps: float = 0.0) -> th.Tensor:
    if kind == "softplus":
        return F.softplus(x) + eps
    if kind == "quadratic":
        return 0.5 * x.pow(2) + eps
    if kind == "abs":
        return x.abs() + eps
    raise ValueError(f"Unknown positive_func={kind}")


def _safe_random_actions(avail: th.Tensor) -> th.Tensor:
    """Sample legal actions; if an agent has no legal action, fall back to 0."""
    probs = avail.float()
    dead = probs.sum(dim=-1, keepdim=True) <= 0
    probs = th.where(dead, th.zeros_like(probs), probs)
    if dead.any():
        probs = probs.clone()
        probs[..., 0:1] = th.where(dead, th.ones_like(probs[..., 0:1]), probs[..., 0:1])
    probs = probs / probs.sum(dim=-1, keepdim=True).clamp_min(1.0)
    return Categorical(probs=probs).sample().long()


class MonotonePWLEdges(nn.Module):
    """
    可学习的“单调分段线性”KAN 边函数模块。

    对每个 (agent i, hidden h) 都学习一条一维边函数 phi_{i,h}(Q_i)。
    这条边函数用 piecewise-linear spline 表示；每段斜率经过 softplus 后为正，
    再积分成 knot value，因此 phi_{i,h} 对 Q_i 单调不减。
    """

    def __init__(
        self,
        n_agents: int,       # agent 数量；每个 agent 都有自己的 KAN 边函数族
        embed_dim: int,      # mixer hidden 维度；每个 hidden 通道对应一条边函数
        grid_size: int,      # spline knot 数量；越大越细，但参数和计算也更多
        q_min: float,        # Q_i 曲线可解释/插值区间下界
        q_max: float,        # Q_i 曲线可解释/插值区间上界
        slope_beta: float,   # softplus beta；控制正斜率参数化的陡峭程度
        init_scale: float,   # raw slope 初始化尺度；小尺度让初始曲线更平滑
    ):
        super().__init__()  # 初始化 nn.Module 的参数/子模块注册机制
        if grid_size < 3:  # 至少需要 3 个 knot，才能形成不止一段的可解释曲线
            raise ValueError("kan_grid_size must be >= 3")  # 配置错误直接报错，避免静默训练
        if q_max <= q_min:  # 插值区间必须有正长度
            raise ValueError("kan_q_max must be larger than kan_q_min")  # 保证后续缩放分母合法
        self.n_agents = n_agents  # 保存 agent 数，forward 时用于 shape 对齐
        self.embed_dim = embed_dim  # 保存 hidden 维度，决定每个 agent 有多少条边函数
        self.grid_size = grid_size  # 保存 knot 数，决定 spline 参数数量
        self.q_min = float(q_min)  # 转为 Python float，避免后面和 Tensor 标量混用
        self.q_max = float(q_max)  # 同上，作为固定插值边界
        self.slope_beta = float(slope_beta)  # softplus 的 beta 超参，影响正斜率映射
        # base 是每条边函数最左端 knot 的自由偏移，shape: [n_agents, embed_dim]
        self.base = nn.Parameter(th.zeros(n_agents, embed_dim))
        # raw_slopes 是每条线段的未约束斜率参数，shape: [n_agents, embed_dim, grid_size - 1]
        self.raw_slopes = nn.Parameter(
            th.randn(n_agents, embed_dim, grid_size - 1) * init_scale  # 小随机数初始化，避免初始曲线过陡
        )

    def knot_values(self) -> th.Tensor:
        """把“正斜率参数”积分成每个 knot 上的函数值。"""
        # softplus(raw_slopes) > 0，因此每段线性函数斜率非负，这是单调性的第一层来源
        slopes = F.softplus(self.raw_slopes, beta=self.slope_beta)
        # dx 是相邻 knot 在 Q 轴上的距离；均匀网格下所有线段长度相同
        dx = (self.q_max - self.q_min) / (self.grid_size - 1)
        # 每段函数值增量 = 斜率 * 横轴长度，shape 仍为 [n_agents, embed_dim, grid_size - 1]
        increments = slopes * dx
        # zero 表示最左端 knot 的函数值；unsqueeze 后 shape: [n_agents, embed_dim, 1]
        zero = self.base.unsqueeze(-1)
        # 对增量做 cumulative sum，相当于从左到右积分出所有 knot value
        values = th.cat([zero, zero + increments.cumsum(dim=-1)], dim=-1)
        # 去中心化只改变整体偏置，不改变斜率；这样可减少和 mixer bias/V(s) 的冗余
        center = values.mean(dim=-1, keepdim=True)
        # 返回 shape: [n_agents, embed_dim, grid_size]，每条边函数在所有 knot 上的值
        return values - center

    def forward(self, qvals: th.Tensor) -> th.Tensor:
        """
        qvals:   [N, n_agents]，N 通常等于 batch_size * time_steps。
        returns: [N, n_agents, embed_dim]，即每个 Q_i 经过每条 phi_{i,h} 后的值。
        """
        # clamp 到可解释曲线区间内；区间外采用边界值，避免 extrapolation 破坏稳定性
        q = qvals.clamp(self.q_min, self.q_max)
        # 把真实 Q 值线性映射到 knot 坐标系，例如 [q_min,q_max] -> [0,grid_size-1]
        scaled = (q - self.q_min) / (self.q_max - self.q_min) * (self.grid_size - 1)
        # left 是每个 Q 所在分段的左 knot 下标；最大只能到 grid_size-2，因为还要取 left+1
        left = th.floor(scaled).long().clamp(0, self.grid_size - 2)
        # frac 是 Q 在当前分段内的相对位置，用于线性插值；shape: [N, n_agents, 1]
        frac = (scaled - left.float()).unsqueeze(-1)

        # 取出所有边函数的 knot value，shape: [n_agents, embed_dim, grid_size]
        values = self.knot_values()
        # gather 需要 index 和被 gather tensor 维度对齐；扩展到 [N, n_agents, embed_dim, 1]
        left_idx = left.unsqueeze(-1).expand(-1, -1, self.embed_dim).unsqueeze(-1)
        # 给 values 补 batch 维并复制视图，shape: [N, n_agents, embed_dim, grid_size]
        v = values.unsqueeze(0).expand(q.shape[0], -1, -1, -1)
        # v0 是左 knot 的函数值，shape: [N, n_agents, embed_dim]
        v0 = th.gather(v, 3, left_idx).squeeze(-1)
        # v1 是右 knot 的函数值，shape: [N, n_agents, embed_dim]
        v1 = th.gather(v, 3, left_idx + 1).squeeze(-1)
        # 线性插值得到 phi_{i,h}(Q_i)；正斜率 knot 保证插值曲线也单调
        return v0 * (1.0 - frac) + v1 * frac

    @th.no_grad()
    def min_slope(self) -> float:
        # 监控所有 spline 分段中最小的正斜率；用于 TensorBoard 检查单调参数是否健康
        return float(F.softplus(self.raw_slopes, beta=self.slope_beta).min().item())

    @th.no_grad()
    def curves(self, points: int = 201) -> Tuple[np.ndarray, np.ndarray]:
        # 在固定 Q 网格上采样曲线，方便论文里画每个 agent 的贡献边函数
        q_grid = th.linspace(self.q_min, self.q_max, points, device=self.raw_slopes.device)
        # 每个采样点复制到所有 agent；shape: [points, n_agents]
        q = q_grid[:, None].expand(points, self.n_agents)
        # forward 后得到 [points, n_agents, embed_dim]，即所有 phi_{i,h}(Q) 曲线
        vals = self.forward(q).detach().cpu().numpy()
        # 返回 numpy，便于 np.savez / matplotlib 后处理
        return q_grid.cpu().numpy(), vals


class KANQMixer(nn.Module):
    """
    单调 KAN-QMIX mixer。

    edges 里的 spline 是可解释的 KAN 部分；
    state hypernetwork 只负责生成非负 gate/weight 与 bias，用于保留 CTDE 的状态条件化。
    """

    def __init__(
        self,
        n_agents: int,          # agent 数量，决定 mixer 输入 Q_i 个数
        state_dim: int,         # 全局状态维度，CTDE 中 mixer 可访问
        embed_dim: int,         # mixer hidden 维度，对应 h=1..embed_dim
        hypernet_embed: int,    # state hypernetwork 的中间层宽度
        grid_size: int,         # KAN spline knot 数量
        q_min: float,           # KAN 曲线 Q 轴下界
        q_max: float,           # KAN 曲线 Q 轴上界
        slope_beta: float,      # KAN 边函数 softplus 斜率参数
        positive_func: str,     # hypernet 输出转非负的方式: softplus/abs/quadratic
        edge_init_scale: float, # KAN raw slope 初始化尺度
        edge_scale: float,      # KAN 边函数输出缩放，控制 mixer 初始数值尺度
        gate_eps: float,        # 非负 gate/weight 的下界，避免全零通道
    ):
        super().__init__()  # 初始化 nn.Module
        self.n_agents = n_agents  # 保存 agent 数，用于 reshape 和输入检查
        self.state_dim = int(state_dim)  # 保存全局 state 展平后的维度
        self.embed_dim = embed_dim  # 保存 hidden 通道数
        self.positive_func = positive_func  # 保存正值映射策略，保证 QMIX 单调约束
        self.edge_scale = edge_scale  # 保存边函数输出缩放；正数缩放不改变单调性
        self.gate_eps = gate_eps  # 给正值映射加一个小下界，提升训练初期稳定性

        # KAN 边函数 phi_{i,h}(Q_i)：输入每个 agent 的标量 Q_i，输出每个 hidden 通道的贡献
        self.edges = MonotonePWLEdges(
            n_agents=n_agents,          # 每个 agent 一组边函数
            embed_dim=embed_dim,        # 每个 hidden 通道一条边
            grid_size=grid_size,        # 分段线性 spline 的 knot 数
            q_min=q_min,                # 曲线输入下界
            q_max=q_max,                # 曲线输入上界
            slope_beta=slope_beta,      # 正斜率 softplus 参数
            init_scale=edge_init_scale, # 初始曲线平滑程度
        )
        # hyper_alpha(s) 生成 agent-to-hidden 的非负 gate，shape 最终为 [N, n_agents, embed_dim]
        self.hyper_alpha = nn.Sequential(
            nn.Linear(self.state_dim, hypernet_embed),  # 输入全局 state
            nn.ReLU(inplace=True),                      # 给 hypernetwork 非线性表达能力
            nn.Linear(hypernet_embed, n_agents * embed_dim),  # 输出每条 edge 的状态相关 gate
        )
        # hyper_b(s) 是 hidden 层偏置，不依赖 Q_i；偏置不影响 dQ_tot/dQ_i 的符号
        self.hyper_b = nn.Linear(self.state_dim, embed_dim)
        # hyper_w(s) 生成 hidden-to-output 的非负权重，shape 最终为 [N, embed_dim, 1]
        self.hyper_w = nn.Sequential(
            nn.Linear(self.state_dim, hypernet_embed),  # 输入全局 state
            nn.ReLU(inplace=True),                      # 状态条件化的非线性
            nn.Linear(hypernet_embed, embed_dim),       # 输出每个 hidden 通道到 Q_tot 的权重
        )
        # V(s) 是 QMIX 中常见的 state-dependent bias；只依赖 state，不影响对 Q_i 的单调性
        self.v = nn.Sequential(
            nn.Linear(self.state_dim, embed_dim),  # 从 state 提取偏置特征
            nn.ReLU(inplace=True),                 # 非线性偏置项
            nn.Linear(embed_dim, 1),               # 输出标量 V(s)
        )
        self._last_alpha_mean = 0.0  # 记录最近一次 forward 的 gate 均值，用于日志诊断
        self._last_w_mean = 0.0  # 记录最近一次 forward 的输出权重均值，用于日志诊断

    def forward(self, agent_qs: th.Tensor, states: th.Tensor) -> th.Tensor:
        # agent_qs: [B, T, n_agents]，每个 agent 在已选动作上的 Q_i
        # states:   [B, T, state_dim]，CTDE 下 mixer 可见的全局状态
        bs, ts, _ = agent_qs.shape  # 取 batch_size 和时间长度，最后还原输出 shape
        flat_q = agent_qs.reshape(bs * ts, self.n_agents)  # 合并 B/T，方便按 [N, n_agents] 送入 KAN
        flat_s = states.reshape(bs * ts, self.state_dim)  # 合并 B/T，方便 hypernetwork 批处理

        # edge_vals[j,i,h] = phi_{i,h}(Q_i)，shape: [N, n_agents, embed_dim]
        edge_vals = self.edges(flat_q) * self.edge_scale
        # alpha 是 state-conditioned 非负 gate；非负性是 dQ_tot/dQ_i >= 0 的第二层来源
        alpha = _pos(
            self.hyper_alpha(flat_s).view(-1, self.n_agents, self.embed_dim),  # raw gate
            self.positive_func,  # softplus/abs/quadratic，把 raw gate 映射为非负
            self.gate_eps,       # 加小正数，避免 gate 全关
        )
        # 对 agent 维求和，得到每个 hidden 通道的混合输入；shape: [N, embed_dim]
        hidden_pre = (alpha * edge_vals).sum(dim=1) + self.hyper_b(flat_s)
        # ELU 是单调递增激活；它不会破坏对 Q_i 的单调性
        hidden = F.elu(hidden_pre)

        # w 是 hidden-to-output 的非负权重；非负性是 dQ_tot/dQ_i >= 0 的第三层来源
        w = _pos(self.hyper_w(flat_s), self.positive_func, self.gate_eps).view(-1, self.embed_dim, 1)
        # hidden.unsqueeze(1): [N,1,embed_dim]；bmm 后得到 [N,1,1]，再 squeeze 为 [N,1]
        y = th.bmm(hidden.unsqueeze(1), w).squeeze(1) + self.v(flat_s)
        # detach 后记录诊断值，避免日志变量参与反向传播图
        self._last_alpha_mean = float(alpha.detach().mean().item())
        self._last_w_mean = float(w.detach().mean().item())
        # 还原为 PyMARL/QMIX learner 期望的 [B,T,1] joint action-value
        return y.view(bs, ts, 1)

    def monotonicity_probe(self, states: th.Tensor, q_min: float, q_max: float) -> Dict[str, float]:
        """用 autograd 抽样检查 dQ_tot/dQ_i 的最小值，作为实现层面的单调性 sanity check。"""
        # 这里显式 enable_grad，因为训练日志可能在 no_grad/eval 上下文附近调用
        with th.enable_grad():
            b = min(states.shape[0], 16)  # 只取少量 state，避免日志检查太慢
            # 每个 state 复制 n_agents+1 份，用不同 Q 网格点做梯度探针
            s = states[:b].detach().unsqueeze(1).expand(-1, self.n_agents + 1, -1)
            # mixer forward 需要 [B,T,state_dim]，这里把探针样本放到 B 维，T=1
            s = s.reshape(b * (self.n_agents + 1), 1, self.state_dim)
            # 在 Q 轴上取几个代表性点；数量用 n_agents+1 只是为了轻量覆盖区间
            base = th.linspace(q_min, q_max, self.n_agents + 1, device=states.device)
            # 每个探针点给所有 agent 同一个 Q 值，shape 临时为 [b, points, n_agents]
            q = base.view(1, -1, 1).expand(b, -1, self.n_agents).clone()
            # 转成 mixer 输入 [N,1,n_agents] 并打开 requires_grad，用于求 dQ_tot/dQ_i
            q = q.reshape(b * (self.n_agents + 1), 1, self.n_agents).requires_grad_(True)
            # 对所有输出求和，autograd 会得到每个输入 Q_i 对总输出的偏导
            out = self.forward(q, s).sum()
            # grad shape: [N,1,n_agents]；理论上所有元素都应 >= 0
            grad = th.autograd.grad(out, q, retain_graph=False, create_graph=False)[0]
        return {
            "monotone_grad_min": float(grad.min().item()),   # 最小偏导，核心单调性指标
            "monotone_grad_mean": float(grad.mean().item()), # 平均偏导，观察 credit sensitivity
            "kan_slope_min": self.edges.min_slope(),         # KAN 边函数最小分段斜率
            "alpha_mean": self._last_alpha_mean,             # 最近 gate 平均值
            "w_mean": self._last_w_mean,                     # 最近输出权重平均值
        }

    @th.no_grad()
    def save_edge_curves(self, path: str, points: int = 201) -> None:
        # 保存目录不存在时自动创建，方便训练过程中周期性导出曲线
        os.makedirs(os.path.dirname(path), exist_ok=True)
        # q_grid: [points]；vals: [points, n_agents, embed_dim]
        q_grid, vals = self.edges.curves(points)
        # edge_values 可直接用于画 phi_{i,h}(Q_i)，这是论文解释信用分配的主要材料
        np.savez(path, q_grid=q_grid, edge_values=vals)


class CleanQMixer(nn.Module):
    """
    普通 QMIX mixer 的单文件实现，用于和 KAN-QMIX 在同一 runner/learner/MAC 下对照。

    结构对齐 src/modules/mixers/nmix.py：
      Q_tot = hyper_w2(s)^+ * ELU(Q_i * hyper_w1(s)^+ + b1(s)) + b2(s)
    其中 ^+ 表示 abs/softplus/quadratic 正值化，用来保证 dQ_tot/dQ_i >= 0。
    """

    def __init__(
        self,
        n_agents: int,
        state_dim: int,
        embed_dim: int,
        hypernet_embed: int,
        positive_func: str = "abs",
        positive_beta: float = 1.0,
    ):
        super().__init__()
        self.n_agents = n_agents
        self.state_dim = int(state_dim)
        self.embed_dim = embed_dim
        self.positive_func = positive_func
        self.positive_beta = positive_beta

        self.hyper_w1 = nn.Sequential(
            nn.Linear(self.state_dim, hypernet_embed),
            nn.ReLU(inplace=True),
            nn.Linear(hypernet_embed, n_agents * embed_dim),
        )
        self.hyper_b1 = nn.Sequential(nn.Linear(self.state_dim, embed_dim))
        self.hyper_w2 = nn.Sequential(
            nn.Linear(self.state_dim, hypernet_embed),
            nn.ReLU(inplace=True),
            nn.Linear(hypernet_embed, embed_dim),
        )
        self.hyper_b2 = nn.Sequential(
            nn.Linear(self.state_dim, embed_dim),
            nn.ReLU(inplace=True),
            nn.Linear(embed_dim, 1),
        )

    def pos_func(self, x: th.Tensor) -> th.Tensor:
        if self.positive_func == "softplus":
            return F.softplus(x, beta=self.positive_beta)
        if self.positive_func == "quadratic":
            return 0.5 * x.pow(2)
        if self.positive_func == "abs":
            return x.abs()
        raise ValueError(f"Unknown qmix_pos_func={self.positive_func}")

    def forward(self, agent_qs: th.Tensor, states: th.Tensor) -> th.Tensor:
        b, t, _ = agent_qs.shape
        qvals = agent_qs.reshape(b * t, 1, self.n_agents)
        states = states.reshape(b * t, self.state_dim)

        w1 = self.pos_func(self.hyper_w1(states)).view(-1, self.n_agents, self.embed_dim)
        b1 = self.hyper_b1(states).view(-1, 1, self.embed_dim)
        hidden = F.elu(th.bmm(qvals, w1) + b1)

        w2 = self.pos_func(self.hyper_w2(states)).view(-1, self.embed_dim, 1)
        b2 = self.hyper_b2(states).view(-1, 1, 1)
        y = th.bmm(hidden, w2) + b2
        return y.view(b, t, 1)


class RNNQAgent(nn.Module):
    def __init__(self, input_dim: int, n_actions: int, hidden_dim: int, use_layer_norm: bool):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.rnn = nn.GRUCell(hidden_dim, hidden_dim)
        self.layer_norm = nn.LayerNorm(hidden_dim) if use_layer_norm else None
        self.fc2 = nn.Linear(hidden_dim, n_actions)

    def init_hidden(self, batch_size: int, n_agents: int, device: th.device) -> th.Tensor:
        return self.fc1.weight.new_zeros(batch_size, n_agents, self.hidden_dim).to(device)

    def forward(self, inputs: th.Tensor, hidden: th.Tensor) -> Tuple[th.Tensor, th.Tensor]:
        b, a, e = inputs.shape
        x = F.relu(self.fc1(inputs.reshape(b * a, e)), inplace=True)
        h = self.rnn(x, hidden.reshape(b * a, self.hidden_dim))
        out_h = self.layer_norm(h) if self.layer_norm is not None else h
        q = self.fc2(out_h).view(b, a, -1)
        return q, h.view(b, a, self.hidden_dim)


class EpisodeBatch:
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
        filled = self.data["filled"]
        if filled.sum() == 0:
            return 0
        return int(th.sum(filled, dim=1).max().item())


class ReplayBuffer:
    def __init__(self, capacity: int):
        self.capacity = int(capacity)
        self.episodes: List[EpisodeBatch] = []

    def insert(self, ep: EpisodeBatch) -> None:
        for b in range(ep.batch_size):
            one = EpisodeBatch(
                1,
                ep.max_seq_length,
                ep.data["obs"].shape[2],
                ep.data["avail_actions"].shape[3],
                ep.data["obs"].shape[3],
                ep.data["state"].shape[2],
                th.device("cpu"),
            )
            for k, v in ep.data.items():
                one.data[k][0].copy_(v[b].detach().cpu())
            self.episodes.append(one)
        if len(self.episodes) > self.capacity:
            self.episodes = self.episodes[-self.capacity :]

    def can_sample(self, batch_size: int) -> bool:
        return len(self.episodes) >= batch_size

    def sample(self, batch_size: int, device: th.device) -> EpisodeBatch:
        eps = random.sample(self.episodes, batch_size)
        b0 = eps[0]
        out = EpisodeBatch(
            batch_size,
            b0.max_seq_length,
            b0.data["obs"].shape[2],
            b0.data["avail_actions"].shape[3],
            b0.data["obs"].shape[3],
            b0.data["state"].shape[2],
            device,
        )
        for i, ep in enumerate(eps):
            for k, v in ep.data.items():
                out.data[k][i].copy_(v[0].to(device))
        max_t = min(out.max_t_filled(), out.max_seq_length)
        if max_t > 1:
            for k in out.data:
                out.data[k] = out.data[k][:, :max_t]
            out.max_seq_length = max_t
        return out


class KANQMIXMac:
    def __init__(
        self,
        agent: RNNQAgent,
        cfg: KANQMIXConfig,
        n_agents: int,
        n_actions: int,
        obs_shape: int,
        device: th.device,
    ):
        self.agent = agent
        self.cfg = cfg
        self.n_agents = n_agents
        self.n_actions = n_actions
        self.obs_shape = obs_shape
        self.device = device
        self.hidden_states: Optional[th.Tensor] = None

    def init_hidden(self, batch_size: int) -> None:
        self.hidden_states = self.agent.init_hidden(batch_size, self.n_agents, self.device)

    def build_inputs_seq(self, batch: EpisodeBatch) -> th.Tensor:
        obs = batch["obs"]
        b, t, a, _ = obs.shape
        parts = [obs]
        if self.cfg.mac_obs_last_action:
            last_actions = th.zeros(b, t, a, self.n_actions, device=obs.device)
            last_actions[:, 1:] = batch["actions_onehot"][:, :-1]
            parts.append(last_actions)
        if self.cfg.obs_agent_id:
            eye = th.eye(a, device=obs.device).view(1, 1, a, a).expand(b, t, -1, -1)
            parts.append(eye)
        return th.cat(parts, dim=-1)

    def _build_inputs_step(self, batch: EpisodeBatch, t: int, bs: Sequence[int]) -> th.Tensor:
        obs = batch["obs"][bs, t]
        parts = [obs]
        if self.cfg.mac_obs_last_action:
            if t == 0:
                last_actions = th.zeros(len(bs), self.n_agents, self.n_actions, device=self.device)
            else:
                last_actions = batch["actions_onehot"][bs, t - 1]
            parts.append(last_actions)
        if self.cfg.obs_agent_id:
            eye = th.eye(self.n_agents, device=self.device).unsqueeze(0).expand(len(bs), -1, -1)
            parts.append(eye)
        return th.cat(parts, dim=-1)

    def forward(self, batch: EpisodeBatch, t: int) -> th.Tensor:
        if self.hidden_states is None or self.hidden_states.shape[0] != batch.batch_size:
            self.init_hidden(batch.batch_size)
        inputs = self._build_inputs_step(batch, t, list(range(batch.batch_size)))
        q, self.hidden_states = self.agent(inputs, self.hidden_states)
        return q

    def forward_sequence(self, batch: EpisodeBatch, agent: Optional[RNNQAgent] = None) -> th.Tensor:
        net = agent if agent is not None else self.agent
        inputs = self.build_inputs_seq(batch)
        h = net.init_hidden(batch.batch_size, self.n_agents, self.device)
        outs = []
        for t in range(batch.max_seq_length):
            q, h = net(inputs[:, t], h)
            outs.append(q)
        return th.stack(outs, dim=1)

    def select_actions(
        self,
        batch: EpisodeBatch,
        t: int,
        t_env: int,
        bs: Sequence[int],
        eps_schedule: EpsilonSchedule,
        test_mode: bool = False,
    ) -> th.Tensor:
        if self.hidden_states is None or self.hidden_states.shape[0] != batch.batch_size:
            self.init_hidden(batch.batch_size)
        bs_list = list(bs)
        inputs = self._build_inputs_step(batch, t, bs_list)
        hidden = self.hidden_states[bs_list]
        q, new_hidden = self.agent(inputs, hidden)
        self.hidden_states[bs_list] = new_hidden

        avail = batch["avail_actions"][bs_list, t]
        masked_q = q.clone()
        masked_q[avail == 0] = -1e9
        no_avail = avail.sum(dim=-1) <= 0
        if no_avail.any():
            masked_q[no_avail] = 0.0

        eps = self.cfg.test_noise if test_mode else eps_schedule.value(t_env)
        if test_mode and self.cfg.test_greedy and eps <= 0:
            return masked_q.max(dim=-1)[1].long()
        greedy = masked_q.max(dim=-1)[1]
        random_actions = _safe_random_actions(avail)
        pick_random = (th.rand_like(greedy.float()) < eps).long()
        return (pick_random * random_actions + (1 - pick_random) * greedy).long()

    def parameters(self):
        return self.agent.parameters()

    def load_state(self, other: "KANQMIXMac") -> None:
        self.agent.load_state_dict(other.agent.state_dict())


class _CloudpickleWrapper:
    def __init__(self, x):
        self.x = x

    def __getstate__(self):
        import cloudpickle

        return cloudpickle.dumps(self.x)

    def __setstate__(self, ob):
        import pickle

        self.x = pickle.loads(ob)


def _safe_make_env(env_fn, env_args: Dict):
    try:
        return env_fn(**env_args)
    except TypeError:
        sig = inspect.signature(env_fn)
        allowed = {k: v for k, v in env_args.items() if k in sig.parameters}
        return env_fn(**allowed)


def make_env_args(cfg: KANQMIXConfig) -> Dict:
    args = {
        "map_name": cfg.map_name,
        "difficulty": cfg.difficulty,
        "step_mul": cfg.step_mul,
        "obs_last_action": cfg.env_obs_last_action,
        "state_last_action": cfg.env_state_last_action,
        "reward_only_positive": cfg.reward_only_positive,
        "reward_scale": cfg.reward_scale,
        "reward_scale_rate": cfg.reward_scale_rate,
        "seed": cfg.seed,
    }
    args.update(cfg.env_extra_args)
    return args


def _sc2_env_worker(remote, env_fn_wrapped: _CloudpickleWrapper, env_args: Dict) -> None:
    env = _safe_make_env(env_fn_wrapped.x, env_args)
    while True:
        cmd, data = remote.recv()
        if cmd == "step":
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
            env.reset()
            remote.send(
                {
                    "obs": env.get_obs(),
                    "state": env.get_state(),
                    "avail_actions": env.get_avail_actions(),
                }
            )
        elif cmd == "get_env_info":
            remote.send(
                {
                    "n_agents": env.n_agents,
                    "n_actions": env.n_actions,
                    "obs_shape": env.get_obs_size(),
                    "state_shape": env.get_state_size(),
                    "episode_limit": env.episode_limit,
                }
            )
        elif cmd == "close":
            env.close()
            remote.close()
            break
        else:
            raise NotImplementedError(cmd)


class ParallelSC2Pool:
    def __init__(self, cfg: KANQMIXConfig, env_fn, env_args: Dict):
        self.cfg = cfg
        self.n_run = cfg.batch_size_run
        self.parent_conns, self.worker_conns = zip(*[Pipe() for _ in range(self.n_run)])
        env_fn_wrapped = _CloudpickleWrapper(env_fn)
        self.ps = [
            Process(target=_sc2_env_worker, args=(conn, env_fn_wrapped, env_args))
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
            except Exception:
                pass
        for p in self.ps:
            p.join(timeout=2)


def collect_parallel_rollout(
    mac: KANQMIXMac,
    pool: ParallelSC2Pool,
    episode_limit: int,
    obs_shape: int,
    state_shape: int,
    n_agents: int,
    n_actions: int,
    device: th.device,
    t_env: int,
    eps_schedule: EpsilonSchedule,
    test_mode: bool = False,
) -> Tuple[EpisodeBatch, List[float], int, List[Dict]]:
    n_run = pool.n_run
    batch = EpisodeBatch(n_run, episode_limit + 1, n_agents, n_actions, obs_shape, state_shape, device)
    mac.init_hidden(n_run)
    for conn in pool.parent_conns:
        conn.send(("reset", None))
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
        alive = [i for i, done in enumerate(terminated) if not done]
        if not alive:
            break
        actions = mac.select_actions(batch, t, t_env, alive, eps_schedule, test_mode)
        for j, b in enumerate(alive):
            batch.data["actions"][b, t] = actions[j].view(n_agents, 1)
            batch.data["actions_onehot"][b, t] = F.one_hot(actions[j].long(), n_actions).float()
            pool.parent_conns[b].send(("step", actions[j].detach().cpu().numpy().astype(np.int64).tolist()))
        for b in alive:
            data = pool.parent_conns[b].recv()
            info = data.get("info", {}) or {}
            reward = float(data["reward"])
            env_done = bool(data["terminated"])
            timeout = bool(info.get("episode_limit", False))
            infos[b] = info
            returns[b] += reward
            n_env_steps += 1
            batch.data["reward"][b, t, 0] = reward
            batch.data["terminated"][b, t, 0] = 1.0 if (env_done and not timeout) else 0.0
            if t + 1 <= episode_limit:
                batch.data["obs"][b, t + 1] = _to_tensor(data["obs"], device)
                batch.data["state"][b, t + 1] = _to_tensor(data["state"], device)
                batch.data["avail_actions"][b, t + 1] = _to_tensor(data["avail_actions"], device)
                batch.data["filled"][b, t + 1, 0] = 1.0
            if env_done:
                terminated[b] = True
        t += 1
    return batch, returns, n_env_steps, infos


class KANQMIXLearner:
    def __init__(self, mac: KANQMIXMac, mixer: KANQMixer, cfg: KANQMIXConfig, device: th.device):
        self.mac = mac
        self.mixer = mixer
        self.cfg = cfg
        self.device = device
        self.target_mac = copy.deepcopy(mac)
        self.target_mixer = copy.deepcopy(mixer)
        self.params = list(mac.parameters()) + list(mixer.parameters())
        if cfg.optim.lower() == "adam":
            self.optimiser = Adam(self.params, lr=cfg.lr)
        elif cfg.optim.lower() == "rmsprop":
            self.optimiser = RMSprop(self.params, lr=cfg.lr, alpha=cfg.optim_alpha, eps=cfg.optim_eps)
        else:
            raise ValueError(f"Unknown optimizer {cfg.optim}")
        self.train_steps = 0
        self.last_target_update = 0

    def train(self, batch: EpisodeBatch, t_env: int, episode_num: int) -> Dict[str, float]:
        rewards = batch["reward"][:, :-1]
        actions = batch["actions"][:, :-1]
        terminated = batch["terminated"][:, :-1].float()
        mask = batch["filled"][:, :-1].float()
        mask[:, 1:] = mask[:, 1:] * (1 - terminated[:, :-1])
        avail_actions = batch["avail_actions"]

        self.mac.agent.train()
        mac_out = self.mac.forward_sequence(batch)
        chosen_q = th.gather(mac_out[:, :-1], dim=3, index=actions).squeeze(3)

        with th.no_grad():
            self.target_mac.agent.train()
            target_mac_out = self.target_mac.forward_sequence(batch, self.target_mac.agent)
            target_mac_out = target_mac_out.clone()
            target_mac_out[avail_actions == 0] = -1e9
            dead = avail_actions.sum(dim=-1) <= 0
            if dead.any():
                target_mac_out[dead] = 0.0

            if self.cfg.double_q:
                live_q = mac_out.detach().clone()
                live_q[avail_actions == 0] = -1e9
                if dead.any():
                    live_q[dead] = 0.0
                max_actions = live_q.max(dim=3, keepdim=True)[1]
                target_max_q = th.gather(target_mac_out, dim=3, index=max_actions).squeeze(3)
            else:
                target_max_q = target_mac_out.max(dim=3)[0]
            target_tot = self.target_mixer(target_max_q, batch["state"])
            targets = build_td_lambda_targets(
                rewards, terminated, mask, target_tot, self.cfg.gamma, self.cfg.td_lambda
            )

        chosen_tot = self.mixer(chosen_q, batch["state"][:, :-1])
        td_error = chosen_tot - targets.detach()
        loss_mask = mask.expand_as(td_error)
        masked_td_error = td_error * loss_mask
        loss = 0.5 * masked_td_error.pow(2).sum() / loss_mask.sum().clamp_min(1.0)

        if not th.isfinite(loss):
            return {"loss": float("nan"), "skipped": 1.0}

        self.optimiser.zero_grad()
        loss.backward()
        grad_norm = th.nn.utils.clip_grad_norm_(self.params, self.cfg.grad_norm_clip)
        if not th.isfinite(grad_norm):
            self.optimiser.zero_grad()
            return {"loss": float(loss.item()), "grad_norm": 0.0, "skipped": 1.0}
        self.optimiser.step()

        self.train_steps += 1
        updated = 0.0
        if episode_num - self.last_target_update >= self.cfg.target_update_interval:
            self._update_targets()
            self.last_target_update = episode_num
            updated = 1.0

        denom = loss_mask.sum().clamp_min(1.0)
        stats = {
            "loss": float(loss.item()),
            "grad_norm": float(grad_norm.item() if isinstance(grad_norm, th.Tensor) else grad_norm),
            "td_error_abs": float((masked_td_error.abs().sum() / denom).item()),
            "q_taken_mean": float((chosen_tot * loss_mask).sum().item() / denom.item()),
            "target_mean": float((targets * loss_mask).sum().item() / denom.item()),
            "target_updated": updated,
            "skipped": 0.0,
        }
        if (
            self.cfg.monotonicity_probe_interval > 0
            and hasattr(self.mixer, "monotonicity_probe")
            and self.train_steps % self.cfg.monotonicity_probe_interval == 0
        ):
            try:
                probe = self.mixer.monotonicity_probe(
                    batch["state"][:, 0].detach(), self.cfg.kan_q_min, self.cfg.kan_q_max
                )
                stats.update(probe)
            except RuntimeError:
                pass
        return stats

    def _update_targets(self) -> None:
        self.target_mac.load_state(self.mac)
        self.target_mixer.load_state_dict(self.mixer.state_dict())


def evaluate(
    mac: KANQMIXMac,
    pool: ParallelSC2Pool,
    episode_limit: int,
    obs_shape: int,
    state_shape: int,
    n_agents: int,
    n_actions: int,
    n_episodes: int,
    device: th.device,
    eps_schedule: EpsilonSchedule,
) -> Dict[str, float]:
    mac.agent.eval()
    all_returns: List[float] = []
    all_infos: List[Dict] = []
    with th.no_grad():
        while len(all_returns) < n_episodes:
            _, returns, _, infos = collect_parallel_rollout(
                mac,
                pool,
                episode_limit,
                obs_shape,
                state_shape,
                n_agents,
                n_actions,
                device,
                t_env=0,
                eps_schedule=eps_schedule,
                test_mode=True,
            )
            all_returns.extend(returns)
            all_infos.extend(infos)
    mac.agent.train()
    all_returns = all_returns[:n_episodes]
    all_infos = all_infos[:n_episodes]
    wins = sum(1 for info in all_infos if bool(info.get("battle_won", False)))
    return {
        "test_win_rate": wins / max(len(all_infos), 1),
        "test_return_mean": float(np.mean(all_returns)),
        "test_return_std": float(np.std(all_returns)),
    }


def train(cfg: KANQMIXConfig) -> None:
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    th.manual_seed(cfg.seed)
    if th.cuda.is_available():
        th.cuda.manual_seed_all(cfg.seed)
    device = th.device("cuda" if th.cuda.is_available() and cfg.use_cuda and cfg.device == "cuda" else "cpu")

    env_fn = ENV_REGISTRY["sc2"]
    env_args = make_env_args(cfg)
    temp_env = _safe_make_env(env_fn, env_args)
    n_agents = temp_env.n_agents
    n_actions = temp_env.n_actions
    obs_shape = temp_env.get_obs_size()
    state_shape = temp_env.get_state_size()
    episode_limit = temp_env.episode_limit
    temp_env.close()

    input_dim = obs_shape
    if cfg.mac_obs_last_action:
        input_dim += n_actions
    if cfg.obs_agent_id:
        input_dim += n_agents

    agent = RNNQAgent(input_dim, n_actions, cfg.rnn_hidden_dim, cfg.use_layer_norm).to(device)
    mac = KANQMIXMac(agent, cfg, n_agents, n_actions, obs_shape, device)
    if cfg.mixer_type == "kan":
        mixer = KANQMixer(
            n_agents=n_agents,
            state_dim=state_shape,
            embed_dim=cfg.mixing_embed_dim,
            hypernet_embed=cfg.hypernet_embed,
            grid_size=cfg.kan_grid_size,
            q_min=cfg.kan_q_min,
            q_max=cfg.kan_q_max,
            slope_beta=cfg.kan_slope_beta,
            positive_func=cfg.positive_func,
            edge_init_scale=cfg.edge_init_scale,
            edge_scale=cfg.kan_edge_scale,
            gate_eps=cfg.gate_eps,
        ).to(device)
    elif cfg.mixer_type == "qmix":
        mixer = CleanQMixer(
            n_agents=n_agents,
            state_dim=state_shape,
            embed_dim=cfg.mixing_embed_dim,
            hypernet_embed=cfg.hypernet_embed,
            positive_func=cfg.qmix_pos_func,
            positive_beta=cfg.qmix_pos_func_beta,
        ).to(device)
    else:
        raise ValueError(f"Unknown mixer_type={cfg.mixer_type}")
    learner = KANQMIXLearner(mac, mixer, cfg, device)
    pool = ParallelSC2Pool(cfg, env_fn, env_args)
    buffer = ReplayBuffer(cfg.buffer_size)
    eps_schedule = EpsilonSchedule(cfg.epsilon_start, cfg.epsilon_finish, cfg.epsilon_anneal_time)

    run_name = f"{cfg.mixer_type}_clean_qmix_{cfg.map_name}_seed{cfg.seed}_{int(time.time())}"
    log_dir = os.path.join(_REPO_ROOT, "results", "tb_logs", run_name)
    os.makedirs(log_dir, exist_ok=True)
    writer = SummaryWriter(log_dir)

    print(f"[clean_KAN-QMIX] device={device}, map={cfg.map_name}, env=sc2 wrapper")
    print(
        f"[clean_KAN-QMIX] agents={n_agents}, actions={n_actions}, obs={obs_shape}, "
        f"state={state_shape}, limit={episode_limit}"
    )
    if cfg.mixer_type == "kan":
        print(
            f"[clean_KAN-QMIX] KAN mixer: embed={cfg.mixing_embed_dim}, grid={cfg.kan_grid_size}, "
            f"q_range=[{cfg.kan_q_min}, {cfg.kan_q_max}], edge_scale={cfg.kan_edge_scale}, "
            f"positive={cfg.positive_func}"
        )
    else:
        print(
            f"[clean_KAN-QMIX] QMIX mixer: embed={cfg.mixing_embed_dim}, "
            f"hypernet_embed={cfg.hypernet_embed}, pos={cfg.qmix_pos_func}"
        )
    if cfg.task_override_notes:
        print("[clean_KAN-QMIX] task hyperparameter overrides:")
        for note in cfg.task_override_notes:
            print(f"  - {note}")
    print(f"[clean_KAN-QMIX] tensorboard log dir: {log_dir}")

    t_env = 0
    episode_num = 0
    last_test_t = -cfg.test_interval - 1
    last_log_t = 0
    last_save_t = 0
    last_curve_t = -cfg.edge_curve_interval
    last_train_log: Dict[str, float] = {}
    last_returns: List[float] = []
    last_infos: List[Dict] = []

    try:
        while t_env < cfg.t_max:
            with th.no_grad():
                batch, returns, n_steps, infos = collect_parallel_rollout(
                    mac,
                    pool,
                    episode_limit,
                    obs_shape,
                    state_shape,
                    n_agents,
                    n_actions,
                    device,
                    t_env,
                    eps_schedule,
                    test_mode=False,
                )
            train_episode_num = episode_num
            t_env += n_steps
            episode_num += len(returns)
            last_returns = returns
            last_infos = infos
            buffer.insert(batch)

            if buffer.can_sample(cfg.batch_size):
                for _ in range(cfg.train_steps_per_rollout):
                    sample = buffer.sample(cfg.batch_size, device)
                    last_train_log = learner.train(sample, t_env, train_episode_num)

            if t_env - last_log_t >= cfg.log_interval:
                train_return = float(np.mean(last_returns)) if last_returns else 0.0
                train_win = float(np.mean([1.0 if info.get("battle_won", False) else 0.0 for info in last_infos]))
                writer.add_scalar("train/return_mean", train_return, t_env)
                writer.add_scalar("train/win_rate", train_win, t_env)
                writer.add_scalar("train/epsilon", eps_schedule.value(t_env), t_env)
                writer.add_scalar("train/episodes", episode_num, t_env)
                for k, v in last_train_log.items():
                    writer.add_scalar(f"train/{k}", v, t_env)
                print(
                    f"[t={t_env:8d}/{cfg.t_max}] eps={eps_schedule.value(t_env):.3f} "
                    f"ret={train_return:.2f} win={train_win:.3f} "
                    f"episodes={episode_num} loss={last_train_log.get('loss', 0.0):.4f}"
                )
                last_log_t = t_env

            if cfg.mixer_type == "kan" and cfg.save_edge_curves and t_env - last_curve_t >= cfg.edge_curve_interval:
                curve_path = os.path.join(log_dir, "edge_curves", f"t_{t_env}.npz")
                mixer.save_edge_curves(curve_path)
                last_curve_t = t_env

            if (t_env - last_test_t) / cfg.test_interval >= 1.0:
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
                    eps_schedule,
                )
                writer.add_scalar("test/win_rate", stats["test_win_rate"], t_env)
                writer.add_scalar("test/return_mean", stats["test_return_mean"], t_env)
                writer.add_scalar("test/return_std", stats["test_return_std"], t_env)
                print(
                    f"  [TEST] win={stats['test_win_rate']:.3f} "
                    f"return={stats['test_return_mean']:.2f}+/-{stats['test_return_std']:.2f}"
                )
                last_test_t = t_env

            if cfg.save_model and t_env - last_save_t >= cfg.save_model_interval:
                save_dir = os.path.join(log_dir, "models", f"t_{t_env}")
                os.makedirs(save_dir, exist_ok=True)
                th.save(mac.agent.state_dict(), os.path.join(save_dir, "agent.pt"))
                th.save(mixer.state_dict(), os.path.join(save_dir, "mixer.pt"))
                last_save_t = t_env

    finally:
        if cfg.save_model:
            save_dir = os.path.join(log_dir, "models", "final")
            os.makedirs(save_dir, exist_ok=True)
            th.save(mac.agent.state_dict(), os.path.join(save_dir, "agent.pt"))
            th.save(mixer.state_dict(), os.path.join(save_dir, "mixer.pt"))
        if cfg.mixer_type == "kan" and cfg.save_edge_curves:
            mixer.save_edge_curves(os.path.join(log_dir, "edge_curves", "final.npz"))
        pool.close()
        writer.close()
        print("[clean_KAN-QMIX] finished")


def _parse_env_arg(item: str) -> Tuple[str, object]:
    if "=" not in item:
        raise argparse.ArgumentTypeError("--env-arg must be key=value")
    key, value = item.split("=", 1)
    value = value.strip()
    lowered = value.lower()
    if lowered in {"true", "false"}:
        parsed = lowered == "true"
    elif lowered in {"none", "null"}:
        parsed = None
    else:
        try:
            parsed = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            parsed = value
    return key.strip(), parsed


def parse_args() -> KANQMIXConfig:
    p = argparse.ArgumentParser(description="Clean KAN-QMIX on PyMARL2 SMAC/SMACv2-style maps")
    p.add_argument("--map", default="3m")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--no-cuda", action="store_true")
    p.add_argument("--t-max", type=int, default=None)
    p.add_argument("--batch-size-run", type=int, default=None)
    p.add_argument("--buffer-size", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--train-steps-per-rollout", type=int, default=None)
    p.add_argument("--test-nepisode", type=int, default=None)
    p.add_argument("--test-interval", type=int, default=None)
    p.add_argument("--log-interval", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--optim", choices=["adam", "rmsprop"], default=None)
    p.add_argument("--gamma", type=float, default=None)
    p.add_argument("--td-lambda", type=float, default=None)
    p.add_argument("--target-update-interval", type=int, default=None)
    p.add_argument("--epsilon-anneal-time", type=int, default=None)
    p.add_argument("--epsilon-finish", type=float, default=None)
    p.add_argument("--mixer-type", choices=["kan", "qmix"], default=None)
    p.add_argument("--mixing-embed-dim", type=int, default=None)
    p.add_argument("--hypernet-embed", type=int, default=None)
    p.add_argument("--kan-grid-size", type=int, default=None)
    p.add_argument("--kan-q-min", type=float, default=None)
    p.add_argument("--kan-q-max", type=float, default=None)
    p.add_argument("--edge-init-scale", type=float, default=None)
    p.add_argument("--kan-edge-scale", type=float, default=None)
    p.add_argument("--monotonicity-probe-interval", type=int, default=None)
    p.add_argument("--positive-func", choices=["softplus", "abs", "quadratic"], default=None)
    p.add_argument("--qmix-pos-func", choices=["abs", "softplus", "quadratic"], default=None)
    p.add_argument("--qmix-pos-func-beta", type=float, default=None)
    p.add_argument("--mac-obs-last-action", action="store_true")
    p.add_argument("--no-mac-obs-last-action", action="store_true")
    p.add_argument("--env-obs-last-action", action="store_true")
    p.add_argument("--no-env-state-last-action", action="store_true")
    p.add_argument("--env-arg", action="append", default=[], type=_parse_env_arg, help="extra env kwarg, key=value")
    p.add_argument("--save-model", action="store_true")
    p.add_argument("--save-edge-curves", action="store_true")
    p.add_argument("--edge-curve-interval", type=int, default=None)
    p.add_argument("--task-hyperparams", action="store_true", help="enable map-name based hyperparameter overrides")
    p.add_argument("--no-task-hyperparams", action="store_true", help="disable map-name based hyperparameter overrides")
    args = p.parse_args()

    cfg = KANQMIXConfig(map_name=args.map, seed=args.seed, device=args.device)
    cfg.use_cuda = (args.device == "cuda") and not args.no_cuda
    cfg.env_extra_args = dict(args.env_arg)
    cfg.task_hyperparams = bool(args.task_hyperparams and not args.no_task_hyperparams)
    cli_overrides = set()

    for arg_name, field_name in [
        ("t_max", "t_max"),
        ("batch_size_run", "batch_size_run"),
        ("buffer_size", "buffer_size"),
        ("batch_size", "batch_size"),
        ("train_steps_per_rollout", "train_steps_per_rollout"),
        ("test_nepisode", "test_nepisode"),
        ("test_interval", "test_interval"),
        ("log_interval", "log_interval"),
        ("lr", "lr"),
        ("optim", "optim"),
        ("gamma", "gamma"),
        ("td_lambda", "td_lambda"),
        ("target_update_interval", "target_update_interval"),
        ("epsilon_anneal_time", "epsilon_anneal_time"),
        ("epsilon_finish", "epsilon_finish"),
        ("mixer_type", "mixer_type"),
        ("mixing_embed_dim", "mixing_embed_dim"),
        ("hypernet_embed", "hypernet_embed"),
        ("kan_grid_size", "kan_grid_size"),
        ("kan_q_min", "kan_q_min"),
        ("kan_q_max", "kan_q_max"),
        ("edge_init_scale", "edge_init_scale"),
        ("kan_edge_scale", "kan_edge_scale"),
        ("monotonicity_probe_interval", "monotonicity_probe_interval"),
        ("positive_func", "positive_func"),
        ("qmix_pos_func", "qmix_pos_func"),
        ("qmix_pos_func_beta", "qmix_pos_func_beta"),
        ("edge_curve_interval", "edge_curve_interval"),
    ]:
        value = getattr(args, arg_name)
        if value is not None:
            setattr(cfg, field_name, value)
            cli_overrides.add(field_name)
    if args.mac_obs_last_action:
        cfg.mac_obs_last_action = True
        cli_overrides.add("mac_obs_last_action")
    if args.no_mac_obs_last_action:
        cfg.mac_obs_last_action = False
        cli_overrides.add("mac_obs_last_action")
    if args.env_obs_last_action:
        cfg.env_obs_last_action = True
        cli_overrides.add("env_obs_last_action")
    if args.no_env_state_last_action:
        cfg.env_state_last_action = False
        cli_overrides.add("env_state_last_action")
    if args.save_model:
        cfg.save_model = True
    if args.save_edge_curves:
        cfg.save_edge_curves = True
    return apply_task_hyperparameter_overrides(cfg, cli_overrides)


if __name__ == "__main__":
    train(parse_args())
