#!/usr/bin/env python3
"""
QMIX (one-file, no Sacred) for SMAC/SC2.

我觉得Sacred等机制把项目搞复杂了，反而不利于理解qmix这样的算法的精艺。 我创建了one_file_done目录，我要求你根据现有的qmix + sc2的实现，
在one_file_done/qmix.py一个文件里把qmix的训练和评测完整的实现出来。
目标：
- 一个文件包含：配置、网络、agent、mixer、replay buffer、训练循环、评测循环、tensorboard 监控、checkpoint 保存/加载
- 尽量简单、模块化、注释清晰

运行示例（在项目根目录）：
  python one_file_done/qmix.py --map_name 2s3z --t_max 2000000 --save_interval 50000

仅评测（加载 checkpoint）：
  python one_file_done/qmix.py --map_name 2s3z --evaluate --checkpoint_path /abs/path/to/ckpt.pt --test_nepisode 20 --render

说明：
- 环境依赖 SMAC: from smac.env import StarCraft2Env
- 本脚本使用 torch.cuda（若可用）并写 TensorBoard（torch.utils.tensorboard）
"""

from __future__ import annotations

import argparse
import dataclasses
import os
import random
import time
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import torch as th
import torch.nn as nn
import torch.nn.functional as F


# -----------------------------
# Utils
# -----------------------------


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    th.manual_seed(seed)
    if th.cuda.is_available():
        th.cuda.manual_seed_all(seed)


def now_str() -> str:
    return time.strftime("%Y%m%d-%H%M%S")


def to_device(x: th.Tensor, device: th.device) -> th.Tensor:
    return x.to(device, non_blocking=True)


def masked_mean(x: th.Tensor, mask: th.Tensor, eps: float = 1e-8) -> th.Tensor:
    """
    在「有效位置」上求均值，忽略 padding / 无效步。

    - x: 任意形状的数值张量（如 Q 值、TD error）。
    - mask: 与 x 可广播的 0/1 掩码，1 表示该位置有效、参与计算。
    - 返回：标量，等于 sum(x * mask) / sum(mask)，只对 mask=1 的元素求平均。
    """
    m = mask.float()
    return (x * m).sum() / (m.sum() + eps)


def masked_var(x: th.Tensor, mask: th.Tensor, eps: float = 1e-8) -> th.Tensor:
    """
    在「有效位置」上求方差，忽略 padding / 无效步。

    - 用 masked_mean 先算 mean 和 mean(x^2)，再 var = E[x^2] - E[x]^2。
    - 返回标量方差，clamp(min=0) 防止浮点误差导致负值。
    """
    mean = masked_mean(x, mask, eps=eps)
    mean2 = masked_mean(x * x, mask, eps=eps)
    return (mean2 - mean * mean).clamp(min=0.0)


class RunningMeanStd:
    """Running mean/std for reward standardisation (align with src/components/standarize_stream.py)."""

    def __init__(self, shape: Tuple[int, ...] = (1,), device: str = "cpu", epsilon: float = 1e-4):
        self.mean = th.zeros(shape, dtype=th.float32, device=device)
        self.var = th.ones(shape, dtype=th.float32, device=device)
        self.count = epsilon

    def update(self, x: th.Tensor) -> None:
        x_flat = x.reshape(-1, x.size(-1))
        batch_mean = x_flat.mean(dim=0)
        batch_var = x_flat.var(dim=0)
        n = x_flat.shape[0]
        tot = self.count + n
        delta = batch_mean - self.mean
        self.mean = self.mean + delta * n / tot
        m2 = self.var * self.count + batch_var * n + delta.square() * self.count * n / tot
        self.var = (m2 / tot).clamp(min=1e-8)
        self.count = tot


# -----------------------------
# Config
# -----------------------------


@dataclass
class Config:
    # --- Experiment ---
    seed: int = 42  # 随机种子，控制 env / np / th 的随机性
    device: str = "cuda"  # "cuda" 或 "cpu"；无 GPU 时会自动回退到 cpu
    use_amp: bool = False  # 是否用混合精度（FP16）加速训练，可选

    # --- SMAC / SC2 env ---
    map_name: str = "2s3z"  # SMAC 地图名，如 3m / 8m / 2s3z / 3s5z
    difficulty: str = "7"  # 敌方内置 AI 难度，1–7，7 最难
    step_mul: int = 8  # 每步对应游戏内多少 game step，越大步数越粗、越快
    replay_dir: str = ""  # 录像保存目录，空则用 SC2 默认
    replay_prefix: str = ""  # 录像文件名前缀
    game_version: Optional[str] = None  # 指定 SC2 版本，None 用默认
    continuing_episode: bool = False  # 是否连续 episode（一般不开启）
    # 观测开关：控制 env 返回的 obs/state 里包含哪些特征
    obs_all_health: bool = True  # obs 中是否包含视野内所有单位血量
    obs_own_health: bool = True  # obs 中是否包含己方单位血量
    obs_last_action: bool = False  # 若 True，SMAC 会在 get_obs() 返回的 obs 里包含上一拍动作（obs_shape 会更大）；与下面 obs_last_action_input 二选一，避免重复
    obs_pathing_grid: bool = False  # 是否包含路径可行走格子信息
    obs_terrain_height: bool = False  # 是否包含地形高度
    obs_timestep_number: bool = False  # 是否包含当前步数
    obs_instead_of_state: bool = False  # 若 True，用 obs 拼成 state，一般不开
    state_last_action: bool = False  # 全局 state 是否包含所有 agent 上一拍动作
    state_timestep_number: bool = False  # state 是否包含步数
    move_amount: int = 2  # 每步移动的格子数
    heuristic_ai: bool = False  # 是否用启发式 AI 辅助（一般不开）
    heuristic_rest: bool = False  # 启发式 AI 是否休息（一般不开）
    debug: bool = False  # 是否开启 SMAC 调试输出

    # 奖励 shaping：控制 env 返回的 reward 形式
    reward_only_positive: bool = True  # 是否只给正奖励（击杀/胜利）
    reward_negative_scale: float = 0.5  # 负奖励（己方受伤/死亡）的缩放
    reward_death_value: float = 10.0  # 击杀一个敌方单位给的奖励
    reward_win: float = 200.0  # 胜利时的额外奖励
    reward_defeat: float = 0.0  # 失败时的额外奖励（常为 0）
    reward_sparse: bool = False  # True 时仅胜负 ±1，无 shaping
    reward_scale: bool = True  # 是否对 reward 做缩放
    reward_scale_rate: float = 20.0  # 缩放系数

    # --- Training ---
    t_max: int = 2_050_000  # 总环境步数上限，达到后结束训练
    batch_size_run: int = 1  # 并行跑的 env 数，SMAC 通常为 1
    buffer_size: int = 5000  # replay buffer 容量（按 episode 计）
    batch_size: int = 32  # 每次训练从 buffer 采样的 episode 数
    gamma: float = 0.99  # 折扣因子
    lr: float = 5e-4  # Adam 学习率（与 default.yaml / qmix 一致）
    grad_norm_clip: float = 10.0  # 梯度裁剪的 L2 范数上限
    standardise_rewards: bool = True  # 是否对 reward 做 running 标准化（与 qmix.yaml 一致，利于收敛）
    target_update_interval: int = 200  # 每多少 train step 硬更新 target 网络（与 qmix target_update_interval_or_tau 一致）

    # --- Epsilon-greedy 探索 ---
    epsilon_start: float = 1.0  # 初始探索率
    epsilon_finish: float = 0.05  # 探索率下限
    epsilon_anneal_time: int = 50_000  # 多少步内从 start 线性降到 finish
    evaluation_epsilon: float = 0.0  # 评测时的探索率（通常为 0，纯贪心）

    # --- 网络结构 ---
    # agent（每个单位共用一个网络）
    hidden_dim: int = 64  # 隐层维度
    use_rnn: bool = False  # 论文用 GRU（DRQN）；False 时用线性层（项目 qmix.yaml 默认 False，可改为 True 对齐论文）
    obs_agent_id: bool = True  # 是否在 agent 输入里加 agent 的 one-hot id
    obs_last_action_input: bool = False  # 论文 Q_a(τ_a, u_a)：在 MAC 输入里显式拼上一拍动作 one-hot。若上面 obs_last_action=True（env 已在 obs 里含上一拍），则此处应 False 避免重复
    # mixer（QMIX 超网络）
    mixing_embed_dim: int = 32  # 混合层隐层维度
    hypernet_layers: int = 2  # 超网络层数（1 或 2）
    hypernet_embed: int = 64  # 超网络中间层维度（当 hypernet_layers=2 时）
    double_q: bool = True  # 是否用 Double DQN 选 target 动作

    # --- 日志 / 评测 / 保存 ---
    log_interval: int = 5000  # 每隔多少 env 步打一次训练日志并写 TensorBoard
    test_interval: int = 50_000  # 每隔多少步做一次评测（跑 test_nepisode 个 episode）
    test_nepisode: int = 20  # 每次评测跑的 episode 数
    save_interval: int = 50_000  # 每隔多少步保存一次 checkpoint

    out_dir: str = "results/one_file_qmix"  # 输出根目录（tb、checkpoints 在其下）
    run_name: str = ""  # 本次运行子目录名，空则自动生成（含时间戳）


# -----------------------------
# Environment wrapper (minimal)
# -----------------------------


def make_smac_env(cfg: Config, seed: int):
    """
    返回 SMAC StarCraft2Env。
    注意：这是外部库（smac），这里不再封装成 MultiAgentEnv，直接用其 API：
      reset(), step(actions), get_obs(), get_state(), get_avail_actions(), get_env_info(), save_replay()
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
# Networks: Agent + Mixer
# -----------------------------


class RNNAgent(nn.Module):
    """
    单个 agent 的 Q 网络（参数共享：同一网络对所有 agent 复用）。
    输入：每个 agent 的输入特征（obs + 可选 agent_id + 可选 last_action）
    输出：Q(s, a) for all discrete actions
    """

    def __init__(self, input_dim: int, n_actions: int, hidden_dim: int, use_rnn: bool):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.use_rnn = use_rnn
        if use_rnn:
            self.rnn = nn.GRUCell(hidden_dim, hidden_dim)
        else:
            self.rnn = nn.Linear(hidden_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, n_actions)

    def init_hidden(self, batch_nagents: int, device: th.device) -> th.Tensor:
        return th.zeros(batch_nagents, self.fc1.out_features, device=device)

    def forward(self, x: th.Tensor, h: th.Tensor) -> Tuple[th.Tensor, th.Tensor]:
        """
        x: (batch*n_agents, input_dim)
        h: (batch*n_agents, hidden_dim)
        return:
          q: (batch*n_agents, n_actions)
          h2: (batch*n_agents, hidden_dim)
        """
        x = F.relu(self.fc1(x))
        if self.use_rnn:
            h2 = self.rnn(x, h)
        else:
            h2 = F.relu(self.rnn(x))
        q = self.fc2(h2)
        return q, h2


class QMixer(nn.Module):
    """
    QMIX Mixer：论文里分为（1）超网络 Hypernetwork：输入 state s，输出 mixer 的 w、b；
    （2）Mixing 网络：用 w、b 对各 agent 的 Q 做线性组合得到 Q_tot。
    本实现把两者写在一个 Module 里：forward 里先由 state 算出 w/b，再用它们与 agent_qs 做乘加。

    单调性：对 w 取 abs，保证 ∂Q_tot/∂Q_i ≥ 0，满足 IGM 条件。

    输入：
      agent_qs: (bs, T, n_agents)  或 (bs*T, n_agents)
      states:   (bs, T, state_dim) 或 (bs*T, state_dim)
    输出：
      q_tot:    (bs, T, 1) 或 (bs*T, 1)
    """

    def __init__(self, n_agents: int, state_dim: int, embed_dim: int, hypernet_layers: int, hypernet_embed: int):
        super().__init__()
        self.n_agents = n_agents
        self.state_dim = state_dim
        self.embed_dim = embed_dim

        # 超网络：state -> 第一层权重 w1（取 abs 保证单调）
        if hypernet_layers == 1:
            self.hyper_w_1 = nn.Linear(state_dim, embed_dim * n_agents)
            self.hyper_w_final = nn.Linear(state_dim, embed_dim)
        elif hypernet_layers == 2:
            self.hyper_w_1 = nn.Sequential(
                nn.Linear(state_dim, hypernet_embed),
                nn.ReLU(),
                nn.Linear(hypernet_embed, embed_dim * n_agents),
            )
            self.hyper_w_final = nn.Sequential(
                nn.Linear(state_dim, hypernet_embed),
                nn.ReLU(),
                nn.Linear(hypernet_embed, embed_dim),
            )
        else:
            raise ValueError("hypernet_layers 只支持 1 或 2")

        # 超网络：state -> 第一层偏置 b1；state -> 最后一层偏置 V(s)（不取 abs）
        self.hyper_b_1 = nn.Linear(state_dim, embed_dim)
        self.V = nn.Sequential(
            nn.Linear(state_dim, embed_dim),
            nn.ReLU(),
            nn.Linear(embed_dim, 1),
        )

    def forward(self, agent_qs: th.Tensor, states: th.Tensor, return_aux: bool = False):
        # ---------- 1. 展平为 (N, ...)，方便按“样本”统一算超网络输出 ----------
        orig_shape = agent_qs.shape
        if agent_qs.dim() == 3:
            bs, T, _ = agent_qs.shape
            agent_qs_f = agent_qs.reshape(bs * T, 1, self.n_agents)  # (N, 1, n_agents)
            states_f = states.reshape(bs * T, self.state_dim)  # (N, state_dim)
        elif agent_qs.dim() == 2:
            bs = agent_qs.shape[0]
            T = 1
            agent_qs_f = agent_qs.reshape(bs, 1, self.n_agents)
            states_f = states.reshape(bs, self.state_dim)
        else:
            raise ValueError(f"agent_qs shape 不支持: {orig_shape}")

        # ---------- 2. 超网络：用 state 生成第一层的 w1、b1 ----------
        w1 = th.abs(self.hyper_w_1(states_f)).view(-1, self.n_agents, self.embed_dim)  # (N, n_agents, embed_dim)，abs 保证单调
        b1 = self.hyper_b_1(states_f).view(-1, 1, self.embed_dim)  # (N, 1, embed_dim)

        # ---------- 3. Mixing 第一层：agent_qs 与 w1、b1 做线性变换 + ELU ----------
        # (N, 1, n_agents) @ (N, n_agents, embed_dim) + (N, 1, embed_dim) -> (N, 1, embed_dim)
        hidden = F.elu(th.bmm(agent_qs_f, w1) + b1)

        # ---------- 4. 超网络：用 state 生成第二层权重 w_final 和偏置 V(s) ----------
        w_final = th.abs(self.hyper_w_final(states_f)).view(-1, self.embed_dim, 1)  # (N, embed_dim, 1)，abs 保证单调
        v = self.V(states_f).view(-1, 1, 1)  # (N, 1, 1)，state 相关的标量偏置

        # ---------- 5. Mixing 第二层：hidden @ w_final + v 得到标量 Q_tot ----------
        # (N, 1, embed_dim) @ (N, embed_dim, 1) + (N, 1, 1) -> (N, 1, 1)
        y = th.bmm(hidden, w_final) + v

        # ---------- 6. 恢复成输入的时间维形状 ----------
        if agent_qs.dim() == 3:
            q_tot = y.view(bs, T, 1)
        else:
            q_tot = y.view(bs, 1)

        if return_aux:
            return q_tot, {"w1": w1, "w_final": w_final, "v": v}
        return q_tot


# -----------------------------
# Action selection
# -----------------------------


class EpsilonSchedule:
    def __init__(self, start: float, finish: float, anneal_time: int):
        self.start = start
        self.finish = finish
        self.anneal_time = anneal_time

    def value(self, t_env: int) -> float:
        if self.anneal_time <= 0:
            return self.finish
        frac = min(1.0, t_env / float(self.anneal_time))
        return self.start + frac * (self.finish - self.start)


@th.no_grad()
def select_actions_epsilon_greedy(
    q_values: th.Tensor,
    avail_actions: th.Tensor,
    epsilon: float,
) -> th.Tensor:
    """
    q_values: (n_agents, n_actions)
    avail_actions: (n_agents, n_actions) 0/1
    return actions: (n_agents,) long
    """
    n_agents, n_actions = q_values.shape
    masked_q = q_values.clone()
    masked_q[avail_actions == 0] = -1e10

    greedy_actions = masked_q.max(dim=1)[1]

    # 探索时：在「当前可执行的动作」上均匀随机选一个（不可用的动作不参与抽样）
    # 1) 把 0/1 mask 转成 float，得到 (n_agents, n_actions)，1 表示该动作可用
    probs = avail_actions.float()
    # 2) 按行归一化：每行除以该行之和，得到「在可用动作上的均匀分布」
    #    sum(dim=1, keepdim=True) 为 (n_agents, 1)，即每个 agent 的可用动作个数；clamp(min=1.0) 避免除零（若无可用动作则和=0）
    #    归一化后：可用位置为 1/count，不可用位置为 0，每行和为 1，满足概率分布
    probs = probs / probs.sum(dim=1, keepdim=True).clamp(min=1.0)
    # 3) 按行从该分布中抽样一个动作下标：multinomial(..., num_samples=1) 得 (n_agents, 1)，squeeze(1) 得 (n_agents,)
    random_actions = th.multinomial(probs, num_samples=1).squeeze(1)

    pick_random = th.rand(n_agents, device=q_values.device) < epsilon
    actions = th.where(pick_random, random_actions, greedy_actions)
    return actions.long()


# -----------------------------
# Replay Buffer (episode-based)
# -----------------------------


@dataclass
class Episode:
    """
    存一整个 episode（长度 T，T <= episode_limit）。
    所有数组都是 numpy，训练时再转 torch。
    单个 Episode 不做 padding，长度就是实际步数 T。
    """

    obs: np.ndarray  # (T+1, n_agents, obs_dim)
    state: np.ndarray  # (T+1, state_dim)
    avail: np.ndarray  # (T+1, n_agents, n_actions)
    actions: np.ndarray  # (T, n_agents)
    rewards: np.ndarray  # (T, 1) common reward
    terminated: np.ndarray  # (T, 1) 1 if terminal transition
    filled: np.ndarray  # (T, 1) 本 episode 内全 1，表示“这 T 步都是有效步”；拼 batch 时会被 pad 到 max_T，多出来的位置为 0，训练时用 mask 只对 filled=1 的位置算 loss
    win: float  # episode win flag (0/1) if available
    dead_allies: int = 0  # 本 episode 我方阵亡人数（SMAC info["dead_allies"]，用于 stats 上报）
    dead_enemies: int = 0  # 本 episode 敌方阵亡人数（SMAC info["dead_enemies"]）


class EpisodeReplayBuffer:
    """
    按「整条 episode」存、按「整条 episode」抽样的 replay buffer，而不是按单步 transition 抽样。

    常见 replay 有两种单位：

    1) 按时间步（transition）抽样
       - 例如 DQN：buffer 里存的是 (s, a, r, s', done)，每次 sample 一坨这样的 transition。
       - 适合单步 TD：target = r + gamma * max_a' Q(s', a')，只需要一步转移，不需要整条轨迹。
       - 容量常说「多少万步」。

    2) 按 episode 抽样（本实现）
       - buffer 里存的是「一条条完整 episode」，每次 sample 若干条 episode（每条长度 T 可能不同）。
       - 根本原因：若用 DRQN（RNN/GRU），hidden 必须沿同一 episode 按时间顺序传递，不能把不同
         episode 的步混在一起，否则 hidden 的递推关系就错了，所以最小抽样单位只能是整条 episode。
         用 GRU/DRQN 时，这里就是按 episode 展开 RNN + 对整条轨迹算 loss + 一次 backward，即 BPTT；
       - 即便 use_rnn=False（用线性层代替 GRU），本实现仍按「整条轨迹」组织：对每条 episode 从
         t=0 到 t=T 算 Q_t、target Q_t，并用 terminated/filled 做 mask；这样 batch 维是 episode、
         时间维是步，逻辑统一，且 (s_t, a_t, r_t, s_{t+1}) 的连续性自然满足。不用 RNN 时就是逐步前馈 + 普通反传。
       - 容量是「多少条 episode」，例如 5000 条。
       - PTT的一个弊端是，会导致计算图巨大、显存开销不起：整条 episode 都展开再 backward，
         计算图长度 = 时间步数 T，显存和 T 成正比。T 到几百、上千步时，显存会涨得很快。所以会引出TBPTT。


    因此这里 insert 的是 Episode，sample 的是 batch_size 条 episode，再在时间维上 pad 成 (B, max_T, ...)
    后送入 train_batch。
    """

    def __init__(self, capacity_episodes: int):
        self.capacity = capacity_episodes
        self.episodes = []
        self.pos = 0

    def __len__(self) -> int:
        return len(self.episodes)

    def insert(self, ep: Episode) -> None:
        if len(self.episodes) < self.capacity:
            self.episodes.append(ep)
        else:
            self.episodes[self.pos] = ep
        self.pos = (self.pos + 1) % self.capacity

    def can_sample(self, batch_size: int) -> bool:
        return len(self.episodes) >= batch_size

    def sample(self, batch_size: int) -> Dict[str, th.Tensor]:
        """
        采样 batch_size 个 episode，并 pad 到 max_T。
        返回 torch Tensor（在 CPU 上，后续可搬到 GPU）。
        """
        idxs = np.random.choice(len(self.episodes), size=batch_size, replace=False)
        eps = [self.episodes[i] for i in idxs]

        # episode lengths
        T_list = [e.actions.shape[0] for e in eps]
        max_T = max(T_list)

        # infer dims from first episode
        n_agents = eps[0].obs.shape[1]
        obs_dim = eps[0].obs.shape[2]
        state_dim = eps[0].state.shape[1]
        n_actions = eps[0].avail.shape[2]

        def pad(arr, target_len, pad_value=0.0):
            # arr time-first
            t = arr.shape[0]
            if t == target_len:
                return arr
            pad_shape = (target_len - t,) + arr.shape[1:]
            pad_arr = np.full(pad_shape, pad_value, dtype=arr.dtype)
            return np.concatenate([arr, pad_arr], axis=0)

        # 将各 episode pad 到 max_T（短的在后面补 0）；filled 补 0 后表示“1=真实步，0=padding”，供 train_batch 做 mask
        obs = np.stack([pad(e.obs, max_T + 1) for e in eps], axis=0)  # (B, T+1, A, O)
        state = np.stack([pad(e.state, max_T + 1) for e in eps], axis=0)  # (B, T+1, S)
        avail = np.stack([pad(e.avail, max_T + 1) for e in eps], axis=0)  # (B, T+1, A, U)
        actions = np.stack([pad(e.actions, max_T, pad_value=0) for e in eps], axis=0)  # (B, T, A)
        rewards = np.stack([pad(e.rewards, max_T) for e in eps], axis=0)  # (B, T, 1)
        terminated = np.stack([pad(e.terminated, max_T) for e in eps], axis=0)  # (B, T, 1)
        filled = np.stack([pad(e.filled, max_T, pad_value=0.0) for e in eps], axis=0)  # (B, T, 1)，pad 位置为 0

        batch = {
            "obs": th.from_numpy(obs).float(),
            "state": th.from_numpy(state).float(),
            "avail": th.from_numpy(avail).long(),
            "actions": th.from_numpy(actions).long(),
            "rewards": th.from_numpy(rewards).float(),
            "terminated": th.from_numpy(terminated).float(),
            "filled": th.from_numpy(filled).float(),
        }
        return batch


# -----------------------------
# Runner: collect episodes
# -----------------------------


class EpisodeRunner:
    def __init__(self, env, cfg: Config, n_agents: int, n_actions: int, obs_dim: int, state_dim: int, episode_limit: int):
        self.env = env
        self.cfg = cfg
        self.n_agents = n_agents
        self.n_actions = n_actions
        self.obs_dim = obs_dim
        self.state_dim = state_dim
        self.episode_limit = episode_limit
        self.t_env = 0

    def close(self):
        self.env.close()

    def run_episode(
        self,
        mac:BasicMAC,
        epsilon: float,
        test_mode: bool,
        device: th.device,
        render: bool = False,
    ) -> Episode:
        """
        采样一个 episode，并返回 Episode（用于存 buffer 或统计）。
        """
        self.env.reset()
        terminated = False
        t = 0

        # allocate arrays (time-first)
        obs = np.zeros((self.episode_limit + 1, self.n_agents, self.obs_dim), dtype=np.float32)
        state = np.zeros((self.episode_limit + 1, self.state_dim), dtype=np.float32)
        avail = np.zeros((self.episode_limit + 1, self.n_agents, self.n_actions), dtype=np.int64)
        actions = np.zeros((self.episode_limit, self.n_agents), dtype=np.int64)
        rewards = np.zeros((self.episode_limit, 1), dtype=np.float32)
        terminated_arr = np.zeros((self.episode_limit, 1), dtype=np.float32)
        filled = np.zeros((self.episode_limit, 1), dtype=np.float32)

        # init hidden state
        mac.init_hidden(device=device)

        # first obs/state/avail
        obs_t = np.array(self.env.get_obs(), dtype=np.float32)  # (A, O)
        state_t = np.array(self.env.get_state(), dtype=np.float32)  # (S,)
        avail_t = np.array(self.env.get_avail_actions(), dtype=np.int64)  # (A, U)

        obs[t] = obs_t
        state[t] = state_t
        avail[t] = avail_t

        episode_win = 0.0
        last_info: Dict[str, int] = {}
        last_act: Optional[np.ndarray] = None  # (n_agents,) 上一拍动作索引，供 obs_last_action_input

        while not terminated and t < self.episode_limit:
            last_actions_onehot = np.eye(self.n_actions, dtype=np.float32)[last_act] if last_act is not None else None  # (A, U)
            q = mac.forward(obs_t, avail_t, t=t, test_mode=test_mode, device=device, last_actions_onehot=last_actions_onehot)  # (A, U)
            if test_mode:
                eps = self.cfg.evaluation_epsilon
            else:
                eps = epsilon
            act = select_actions_epsilon_greedy(q, th.from_numpy(avail_t).to(q.device), eps).cpu().numpy()

            # env step: SMAC returns (reward, terminated, info)；info 含 dead_allies, dead_enemies 等
            reward, terminated, info = self.env.step(act.tolist())
            if isinstance(info, dict):
                last_info = info
            if render:
                self.env.render()

            rewards[t, 0] = float(reward)
            terminated_arr[t, 0] = 1.0 if terminated else 0.0
            filled[t, 0] = 1.0
            actions[t] = act
            last_act = act

            if isinstance(info, dict) and info.get("battle_won", False):
                episode_win = 1.0

            t += 1

            # next obs/state/avail
            obs_t = np.array(self.env.get_obs(), dtype=np.float32)
            state_t = np.array(self.env.get_state(), dtype=np.float32)
            avail_t = np.array(self.env.get_avail_actions(), dtype=np.int64)
            obs[t] = obs_t
            state[t] = state_t
            avail[t] = avail_t

        # pad to actual length (keep arrays full length but mark filled=0 for padding)
        T = t
        dead_allies = int(last_info.get("dead_allies", 0)) if last_info else 0
        dead_enemies = int(last_info.get("dead_enemies", 0)) if last_info else 0
        ep = Episode(
            obs=obs[: T + 1],
            state=state[: T + 1],
            avail=avail[: T + 1],
            actions=actions[:T],
            rewards=rewards[:T],
            terminated=terminated_arr[:T],
            filled=filled[:T],
            win=episode_win,
            dead_allies=dead_allies,
            dead_enemies=dead_enemies,
        )

        if not test_mode:
            self.t_env += T
        return ep


# -----------------------------
# MAC (parameter sharing)
# -----------------------------


class BasicMAC:
    """
    MAC = Multi-Agent Controller（多智能体控制器）。

    从单 agent RL 过来的理解方式：单 agent 里「一个 env、一个 policy 出动作」；多 agent 里
    有 n 个单位，每个单位每步要一个动作，若为「去中心化执行」则每个单位只能用自己的局部 obs。
    MAC 的职责就是：在**一个模块**里统一管理「所有 agent 的决策网络」，给定当前各 agent 的
    obs 和可用动作，输出各 agent 的 Q(s,a)（或策略的 logits），供上层做动作选择或训练。

    **工作/功能边界**
    - 只负责「给定 obs/avail，输出每个 agent 的 Q（或 logits）」。
    - 内部：维护**一套**共享参数的网络（本实现里是 RNNAgent），按 agent 维复制输入（obs、
      agent_id、last_action 等），一次前向得到所有 agent 的 Q；若用 RNN 则维护并更新 hidden。
    - 不负责：动作选择（如 epsilon-greedy）、与环境交互、存 buffer、算 loss；这些由 Runner
      和 Learner 做。本文件里动作选择在 Runner 里用 select_actions_epsilon_greedy(mac.forward(...), avail, epsilon) 完成。

    **通常需要提供的接口**
    - init_hidden(device)：每条 episode 开始时重置 RNN 的 hidden。
    - forward(obs, avail, t, test_mode, device) -> q_values：单步前向，输入当前步各 agent 的
      obs 和 avail_actions，返回 (n_agents, n_actions) 的 Q；内部会更新 hidden（若用 RNN）。
    - 训练时若在 GPU 上跑整条轨迹，可能再提供 forward_torch(obs_t, avail_t, t, device)，避免
      反复 numpy↔tensor 拷贝。
    - 参数由 Learner 通过 mac.agent.parameters() 访问，保存/加载由 Learner 统一做。

    **上下游**
    - 上游（谁调 MAC）：EpisodeRunner（采样时每步调 forward 拿 Q，再自己做 epsilon-greedy 得
      动作）；QMixLearner（训练时对 batch 内每条 episode 按时间步调 forward_torch，得到 Q 后
      与 mixer 一起算 TD loss）。
    - 下游（MAC 调谁）：只调本模块内的 RNNAgent（即 self.agent），不直接碰 env 或 buffer。
    """

    def __init__(self, cfg: Config, n_agents: int, n_actions: int, obs_dim: int):
        self.cfg = cfg
        self.n_agents = n_agents
        self.n_actions = n_actions
        self.obs_dim = obs_dim

        # input dim = obs + agent_id(onehot) + last_action(onehot)
        input_dim = obs_dim
        if cfg.obs_last_action_input:
            input_dim += n_actions
        if cfg.obs_agent_id:
            input_dim += n_agents

        self.agent = RNNAgent(
            input_dim=input_dim,
            n_actions=n_actions,
            hidden_dim=cfg.hidden_dim,
            use_rnn=cfg.use_rnn,
        )

        self.hidden: Optional[th.Tensor] = None

    def init_hidden(self, device: th.device):
        # batch_size_run 固定为 1，所以 batch*n_agents = n_agents（采样时用）
        self.hidden = self.agent.init_hidden(self.n_agents, device=device)

    def init_hidden_batch(self, batch_size: int, device: th.device) -> None:
        """训练时对整批 episode 重置 hidden，与项目原实现一致：一次 (B*A, H)。"""
        self.hidden = self.agent.init_hidden(batch_size * self.n_agents, device=device)

    def _build_inputs(
        self,
        obs: th.Tensor,  # (A, O) on device
        last_actions: Optional[th.Tensor],  # (A, U) on device
        device: th.device,
    ) -> th.Tensor:
        xs = [obs]
        if self.cfg.obs_last_action_input:
            assert last_actions is not None
            xs.append(last_actions)
        if self.cfg.obs_agent_id:
            xs.append(th.eye(self.n_agents, device=device))
        return th.cat(xs, dim=1)  # (A, input_dim)

    def _build_inputs_batch(
        self,
        obs: th.Tensor,  # (B, A, O) on device
        last_actions_onehot: Optional[th.Tensor],  # (B, A, U) or None
        device: th.device,
    ) -> th.Tensor:
        """整批构建输入；obs_agent_id 时每条 episode 一份 eye；obs_last_action_input 时用 last_actions_onehot。"""
        B, A, _ = obs.shape
        xs = [obs.reshape(B * A, -1)]
        if self.cfg.obs_last_action_input:
            if last_actions_onehot is not None:
                xs.append(last_actions_onehot.reshape(B * A, -1))
            else:
                xs.append(th.zeros(B * A, self.n_actions, device=device))
        if self.cfg.obs_agent_id:
            eye = th.eye(self.n_agents, device=device).unsqueeze(0).expand(B, -1, -1)
            xs.append(eye.reshape(B * A, -1))
        return th.cat(xs, dim=1)  # (B*A, input_dim)

    @th.no_grad()
    def forward(
        self,
        obs: np.ndarray,
        avail: np.ndarray,
        t: int,
        test_mode: bool,
        device: th.device,
        last_actions_onehot: Optional[np.ndarray] = None,  # (A, U)，上一拍动作 one-hot，t>=1 时由 runner 传入
    ) -> th.Tensor:
        """
        返回每个 agent 的 q_values: (A, U)
        """
        assert self.hidden is not None
        obs_t = th.from_numpy(obs).float().to(device)
        if self.cfg.obs_last_action_input:
            if last_actions_onehot is not None:
                last_a = th.from_numpy(last_actions_onehot).float().to(device)
            else:
                last_a = th.zeros(self.n_agents, self.n_actions, device=device)
        else:
            last_a = None

        x = self._build_inputs(obs_t, last_a, device=device)
        q, h2 = self.agent(x, self.hidden)
        self.hidden = h2

        # mask unavailable
        avail_t = th.from_numpy(avail).to(device)
        q = q.clone()
        q[avail_t == 0] = -1e10
        return q

    def forward_torch(
        self,
        obs_t: th.Tensor,
        avail_t: th.Tensor,
        t: int,
        device: th.device,
        last_actions_onehot: Optional[th.Tensor] = None,  # (A, U)
    ) -> th.Tensor:
        """
        obs_t: (A, O) on device
        avail_t: (A, U) on device (0/1)
        """
        assert self.hidden is not None
        if self.cfg.obs_last_action_input:
            last_a = last_actions_onehot if last_actions_onehot is not None else th.zeros(self.n_agents, self.n_actions, device=device)
        else:
            last_a = None

        x = self._build_inputs(obs_t, last_a, device=device)
        q, h2 = self.agent(x, self.hidden)
        self.hidden = h2
        q = q.clone()
        q[avail_t == 0] = -1e10
        return q

    def forward_torch_batch(
        self,
        obs_t: th.Tensor,  # (B, A, O)
        avail_t: th.Tensor,  # (B, A, U)
        t: int,
        device: th.device,
        last_actions: Optional[th.Tensor] = None,  # (B, A) long，上一拍动作索引，t>=1 时由 learner 传入
    ) -> th.Tensor:
        """
        整批单步前向（与项目原实现一致：每步一次 forward 处理 B 条 episode），返回 (B, A, U)。
        """
        assert self.hidden is not None
        B = obs_t.shape[0]
        last_onehot = None
        if self.cfg.obs_last_action_input and last_actions is not None:
            last_onehot = F.one_hot(last_actions.clamp(0, self.n_actions - 1), self.n_actions).float()
        x = self._build_inputs_batch(obs_t, last_onehot, device=device)
        q, h2 = self.agent(x, self.hidden)
        self.hidden = h2
        q = q.view(B, self.n_agents, self.n_actions)
        q = q.clone()
        q[avail_t == 0] = -1e10
        return q


# -----------------------------
# Learner: QMIX update
# -----------------------------


class QMixLearner:
    def __init__(self, cfg: Config, mac: BasicMAC, mixer: QMixer, n_agents: int, n_actions: int, state_dim: int, device: th.device):
        self.cfg = cfg
        self.mac = mac
        self.mixer = mixer
        # 目标网络：用 deepcopy 保证参数独立
        import copy

        self.target_mac = copy.deepcopy(mac)
        self.target_mixer = copy.deepcopy(mixer)

        self.n_agents = n_agents
        self.n_actions = n_actions
        self.state_dim = state_dim
        self.device = device

        params = list(self.mac.agent.parameters()) + list(self.mixer.parameters())
        self.optim = th.optim.Adam(params, lr=cfg.lr)

        self.train_steps = 0
        self.last_target_update_step = 0
        if cfg.standardise_rewards:
            self.rew_ms = RunningMeanStd(shape=(1,), device=str(device))
        else:
            self.rew_ms = None

        self.scaler = th.cuda.amp.GradScaler(enabled=cfg.use_amp and device.type == "cuda")

    def to(self, device: th.device):
        self.device = device
        self.mac.agent.to(device)
        self.target_mac.agent.to(device)
        self.mixer.to(device)
        self.target_mixer.to(device)
        if self.rew_ms is not None:
            self.rew_ms.mean = self.rew_ms.mean.to(device)
            self.rew_ms.var = self.rew_ms.var.to(device)

    def _hard_update_targets(self):
        self.target_mac.agent.load_state_dict(self.mac.agent.state_dict())
        self.target_mixer.load_state_dict(self.mixer.state_dict())

    def train_batch(self, batch: Dict[str, th.Tensor], t_env: int, tb=None) -> Dict[str, float]:
        """
        batch:
          obs: (B, T+1, A, O)
          state: (B, T+1, S)
          avail: (B, T+1, A, U)
          actions: (B, T, A)
          rewards: (B, T, 1)
          terminated: (B, T, 1)
          filled: (B, T, 1)
        """
        device = self.device
        obs = to_device(batch["obs"], device)
        state = to_device(batch["state"], device)
        avail = to_device(batch["avail"], device)
        actions = to_device(batch["actions"], device)
        rewards = to_device(batch["rewards"], device)
        terminated = to_device(batch["terminated"], device)
        mask = to_device(batch["filled"], device)

        B, T, A = actions.shape
        # mask padding & terminated transitions: same as common implementations
        mask[:, 1:] = mask[:, 1:] * (1.0 - terminated[:, :-1])

        if self.cfg.standardise_rewards and self.rew_ms is not None:
            self.rew_ms.update(rewards)
            rewards = (rewards - self.rew_ms.mean) / th.sqrt(self.rew_ms.var)

        # --- compute Q for chosen actions (live mac)：按时间步整批前向（与项目原实现一致，避免 B*T 次小 forward）---
        self.mac.agent.train()
        self.mac.init_hidden_batch(B, device=device)
        mac_q = []
        for t in range(T + 1):
            last_actions = actions[:, t - 1] if t >= 1 else None  # (B, A) 上一拍动作索引
            q = self.mac.forward_torch_batch(obs[:, t], avail[:, t], t=t, device=device, last_actions=last_actions)  # (B, A, U)
            mac_q.append(q)
        mac_q = th.stack(mac_q, dim=1)  # (B, T+1, A, U)

        chosen_q = th.gather(mac_q[:, :-1], dim=3, index=actions.unsqueeze(-1)).squeeze(-1)  # (B, T, A)

        # --- target max Q (target mac)：同样按时间步整批前向 ---
        self.target_mac.agent.eval()
        self.target_mac.init_hidden_batch(B, device=device)
        target_q = []
        for t in range(T + 1):
            last_actions = actions[:, t - 1] if t >= 1 else None
            q = self.target_mac.forward_torch_batch(obs[:, t], avail[:, t], t=t, device=device, last_actions=last_actions)  # (B, A, U)
            target_q.append(q)
        target_q = th.stack(target_q, dim=1)  # (B, T+1, A, U)

        target_q = target_q[:, 1:]  # (B, T, A, U) aligned to next step
        avail_next = avail[:, 1:]  # (B, T, A, U)
        target_q = target_q.clone()
        target_q[avail_next == 0] = -1e10

        if self.cfg.double_q:
            # select actions that maximize live Q at next step
            mac_q_detach = mac_q.clone().detach()
            mac_q_detach[avail == 0] = -1e10
            cur_max_actions = mac_q_detach[:, 1:].max(dim=3, keepdim=True)[1]  # (B, T, A, 1)
            target_max_q = th.gather(target_q, 3, cur_max_actions).squeeze(3)  # (B, T, A)
        else:
            target_max_q = target_q.max(dim=3)[0]  # (B, T, A)

        # --- mix to Q_tot ---
        need_aux = tb is not None #表示这一步要不要找 mixer 要“辅助输出”
        if need_aux:
            q_tot, mix_aux = self.mixer(chosen_q, state[:, :-1], return_aux=True)
        else:
            q_tot = self.mixer(chosen_q, state[:, :-1], return_aux=False)
            mix_aux = None
        target_q_tot = self.target_mixer(target_max_q, state[:, 1:])

        # broadcast reward to (B, T, 1) -> (B, T, 1) then to match q_tot shape
        targets = rewards + self.cfg.gamma * (1.0 - terminated) * target_q_tot.detach()

        td_error = q_tot - targets.detach()
        loss = (td_error * mask).pow(2).sum() / mask.sum().clamp(min=1.0)

        self.optim.zero_grad(set_to_none=True)
        if self.scaler.is_enabled():
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optim)
            grad_norm = th.nn.utils.clip_grad_norm_(
                list(self.mac.agent.parameters()) + list(self.mixer.parameters()),
                self.cfg.grad_norm_clip,
            )
            self.scaler.step(self.optim)
            self.scaler.update()
        else:
            loss.backward()
            grad_norm = th.nn.utils.clip_grad_norm_(
                list(self.mac.agent.parameters()) + list(self.mixer.parameters()),
                self.cfg.grad_norm_clip,
            )
            self.optim.step()

        self.train_steps += 1
        # target 硬更新：与 src qmix target_update_interval_or_tau: 200（按 train step）一致
        interval = self.cfg.target_update_interval
        if interval >= 1 and (self.train_steps - self.last_target_update_step) / interval >= 1.0:
            self._hard_update_targets()
            self.last_target_update_step = self.train_steps

        stats = {
            "loss": float(loss.item()),
            "grad_norm": float(grad_norm.item() if isinstance(grad_norm, th.Tensor) else grad_norm),
            "q_tot_mean": float(masked_mean(q_tot.detach(), mask).item()),
            "target_mean": float(masked_mean(targets.detach(), mask).item()),
            "td_error_abs": float(masked_mean(td_error.detach().abs(), mask).item()),
        }

        # qmix panel stats (approved list)
        if tb is not None and mix_aux is not None:
            with th.no_grad():
                w1 = mix_aux["w1"]  # (B*T, A, embed)
                wf = mix_aux["w_final"]  # (B*T, embed, 1)
                v = mix_aux["v"]  # (B*T, 1, 1)

                # mask -> (B*T,)
                valid = mask.squeeze(-1).reshape(-1) > 0.5
                if valid.any():
                    w1_valid = w1[valid]
                    w1_norm = w1_valid.reshape(w1_valid.size(0), -1).norm(dim=1)
                    tb.add_scalar("qmix/mixer_w1_norm_mean", w1_norm.mean().item(), t_env)
                    tb.add_scalar("qmix/mixer_w1_norm_std", w1_norm.std().item(), t_env)

                    wf_valid = wf[valid]
                    wf_norm = wf_valid.reshape(wf_valid.size(0), -1).norm(dim=1)
                    tb.add_scalar("qmix/mixer_w_final_norm_mean", wf_norm.mean().item(), t_env)
                    tb.add_scalar("qmix/mixer_w_final_norm_std", wf_norm.std().item(), t_env)

                    v_valid = v[valid]
                    tb.add_scalar("qmix/mixer_V_mean", v_valid.mean().item(), t_env)
                    tb.add_scalar("qmix/mixer_V_std", v_valid.std().item(), t_env)

                # agent_q stats (pre-mix)
                agent_q_mean = masked_mean(chosen_q.detach(), mask.expand_as(chosen_q)).item()
                agent_q_std = masked_var(chosen_q.detach(), mask.expand_as(chosen_q)).sqrt().item()
                tb.add_scalar("qmix/agent_q_mean", agent_q_mean, t_env)
                tb.add_scalar("qmix/agent_q_std", agent_q_std, t_env)

                qtot_mean = masked_mean(q_tot.detach(), mask).item()
                qtot_std = masked_var(q_tot.detach(), mask).sqrt().item()
                tb.add_scalar("qmix/q_tot_mean", qtot_mean, t_env)
                tb.add_scalar("qmix/q_tot_std", qtot_std, t_env)

        return stats

    def state_dict(self) -> Dict:
        out = {
            "agent": self.mac.agent.state_dict(),
            "mixer": self.mixer.state_dict(),
            "target_agent": self.target_mac.agent.state_dict(),
            "target_mixer": self.target_mixer.state_dict(),
            "optim": self.optim.state_dict(),
            "train_steps": self.train_steps,
            "last_target_update_step": self.last_target_update_step,
            "cfg": dataclasses.asdict(self.cfg),
        }
        if self.rew_ms is not None:
            out["rew_ms_mean"] = self.rew_ms.mean.cpu()
            out["rew_ms_var"] = self.rew_ms.var.cpu()
            out["rew_ms_count"] = self.rew_ms.count
        return out

    def load_state_dict(self, sd: Dict) -> None:
        self.mac.agent.load_state_dict(sd["agent"])
        self.mixer.load_state_dict(sd["mixer"])
        self.target_mac.agent.load_state_dict(sd.get("target_agent", sd["agent"]))
        self.target_mixer.load_state_dict(sd.get("target_mixer", sd["mixer"]))
        self.optim.load_state_dict(sd["optim"])
        self.train_steps = int(sd.get("train_steps", 0))
        self.last_target_update_step = int(sd.get("last_target_update_step", 0))
        if self.rew_ms is not None and "rew_ms_mean" in sd:
            self.rew_ms.mean = sd["rew_ms_mean"].to(self.rew_ms.mean.device)
            self.rew_ms.var = sd["rew_ms_var"].to(self.rew_ms.var.device)
            self.rew_ms.count = float(sd.get("rew_ms_count", self.rew_ms.count))


# -----------------------------
# Checkpoint IO
# -----------------------------


def save_checkpoint(path: str, learner: QMixLearner, t_env: int) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = learner.state_dict()
    payload["t_env"] = int(t_env)
    th.save(payload, path)


def load_checkpoint(path: str, learner: QMixLearner) -> int:
    sd = th.load(path, map_location="cpu")
    learner.load_state_dict(sd)
    return int(sd.get("t_env", 0))


# -----------------------------
# Train / Eval loops
# -----------------------------


@th.no_grad()
def evaluate(cfg: Config, env, runner: EpisodeRunner, mac: BasicMAC, n_eval: int, device: th.device, render: bool, save_replay: bool) -> Dict[str, float]:
    returns = []
    wins = []
    dead_allies_list = []
    dead_enemies_list = []
    for _ in range(n_eval):
        ep = runner.run_episode(mac, epsilon=0.0, test_mode=True, device=device, render=render)
        returns.append(float(ep.rewards.sum()))
        wins.append(float(ep.win))
        dead_allies_list.append(getattr(ep, "dead_allies", 0))
        dead_enemies_list.append(getattr(ep, "dead_enemies", 0))
    if save_replay:
        env.save_replay()
    return {
        "test/return_mean": float(np.mean(returns)) if returns else 0.0,
        "test/return_std": float(np.std(returns)) if returns else 0.0,
        "test/battle_won_mean": float(np.mean(wins)) if wins else 0.0,
        "test/dead_allies_mean": float(np.mean(dead_allies_list)) if dead_allies_list else 0.0,
        "test/dead_enemies_mean": float(np.mean(dead_enemies_list)) if dead_enemies_list else 0.0,
    }


def train(cfg: Config, args: argparse.Namespace) -> None:
    # device
    device = th.device("cuda" if (cfg.device == "cuda" and th.cuda.is_available()) else "cpu")

    set_seed(cfg.seed)

    # output dirs
    run_name = cfg.run_name or f"qmix_{cfg.map_name}_seed{cfg.seed}_{now_str()}"
    out_dir = os.path.join(cfg.out_dir, run_name)
    tb_dir = os.path.join(out_dir, "tb")
    ckpt_dir = os.path.join(out_dir, "checkpoints")
    os.makedirs(out_dir, exist_ok=True)

    # tensorboard (复用项目里已有依赖 tensorboard-logger，避免额外安装 tensorboard 包)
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

    # env
    env = make_smac_env(cfg, seed=cfg.seed)
    env_info = env.get_env_info()
    n_agents = int(env_info["n_agents"])
    n_actions = int(env_info["n_actions"])
    obs_dim = int(env_info["obs_shape"])
    state_dim = int(env_info["state_shape"])
    episode_limit = int(env_info["episode_limit"])

    # build modules
    mac = BasicMAC(cfg, n_agents=n_agents, n_actions=n_actions, obs_dim=obs_dim)
    mixer = QMixer(
        n_agents=n_agents,
        state_dim=state_dim,
        embed_dim=cfg.mixing_embed_dim,
        hypernet_layers=cfg.hypernet_layers,
        hypernet_embed=cfg.hypernet_embed,
    )
    learner = QMixLearner(cfg, mac, mixer, n_agents, n_actions, state_dim, device=device)
    learner.to(device)

    runner = EpisodeRunner(env, cfg, n_agents, n_actions, obs_dim, state_dim, episode_limit)
    buffer = EpisodeReplayBuffer(capacity_episodes=cfg.buffer_size)
    eps_sched = EpsilonSchedule(cfg.epsilon_start, cfg.epsilon_finish, cfg.epsilon_anneal_time)

    # optional: resume
    t_env = 0
    if args.checkpoint_path:
        t_env = load_checkpoint(args.checkpoint_path, learner)
        runner.t_env = t_env
        print(f"[resume] loaded checkpoint {args.checkpoint_path}, t_env={t_env}")

    last_log = 0
    last_test = 0
    last_save = 0
    # 与 src episode_runner 一致：按 log 窗口累积胜场、我方/敌方伤亡，再打 mean 到 tb
    log_n_episodes = 0
    log_wins_sum = 0
    log_dead_allies_sum = 0
    log_dead_enemies_sum = 0

    print(f"[start] device={device}, map={cfg.map_name}, n_agents={n_agents}, n_actions={n_actions}, obs_dim={obs_dim}, state_dim={state_dim}, episode_limit={episode_limit}")
    print(f"[output] {out_dir}")

    while runner.t_env < cfg.t_max:
        epsilon = eps_sched.value(runner.t_env)
        ep = runner.run_episode(mac, epsilon=epsilon, test_mode=False, device=device, render=False)
        buffer.insert(ep)
        log_n_episodes += 1
        log_wins_sum += float(ep.win)
        log_dead_allies_sum += getattr(ep, "dead_allies", 0)
        log_dead_enemies_sum += getattr(ep, "dead_enemies", 0)

        # train step
        if buffer.can_sample(cfg.batch_size):
            batch = buffer.sample(cfg.batch_size)
            # log qmix aux only when logging interval
            tb_for_step = tb if (runner.t_env - last_log >= cfg.log_interval) else None
            stats = learner.train_batch(batch, t_env=runner.t_env, tb=tb_for_step)

        # periodic test
        if runner.t_env - last_test >= cfg.test_interval:
            last_test = runner.t_env
            eval_stats = evaluate(
                cfg, env, runner, mac, n_eval=cfg.test_nepisode, device=device, render=False, save_replay=False
            )
            for k, v in eval_stats.items():
                tb.add_scalar(k, v, runner.t_env)
            print(f"[test t={runner.t_env}] win={eval_stats['test/battle_won_mean']:.3f} return={eval_stats['test/return_mean']:.1f}")

        # periodic save
        if runner.t_env - last_save >= cfg.save_interval or last_save == 0:
            last_save = runner.t_env
            ckpt_path = os.path.join(ckpt_dir, f"t_env_{runner.t_env}.pt")
            save_checkpoint(ckpt_path, learner, t_env=runner.t_env)
            print(f"[save] {ckpt_path}")

        # periodic log（与项目原 runner 一致：上报过去间隔内的胜率、伤亡均值；train/ 为最近一局与 learner 指标）
        if runner.t_env - last_log >= cfg.log_interval:
            n = max(1, log_n_episodes)
            tb.add_scalar("train/battle_won_mean", log_wins_sum / n, runner.t_env)
            tb.add_scalar("train/dead_allies_mean", log_dead_allies_sum / n, runner.t_env)
            tb.add_scalar("train/dead_enemies_mean", log_dead_enemies_sum / n, runner.t_env)
            log_n_episodes = 0
            log_wins_sum = 0
            log_dead_allies_sum = 0
            log_dead_enemies_sum = 0
            last_log = runner.t_env
            tb.add_scalar("train/epsilon", epsilon, runner.t_env)
            tb.add_scalar("train/episode_return", float(ep.rewards.sum()), runner.t_env)
            if buffer.can_sample(cfg.batch_size):
                for k, v in stats.items():
                    tb.add_scalar(f"train/{k}", v, runner.t_env)

    # final save
    ckpt_path = os.path.join(ckpt_dir, f"t_env_{runner.t_env}.pt")
    save_checkpoint(ckpt_path, learner, t_env=runner.t_env)
    print(f"[done] saved final ckpt: {ckpt_path}")

    tb.flush()
    tb.close()
    runner.close()


def main():
    p = argparse.ArgumentParser()
    # core
    p.add_argument("--map_name", type=str, default=Config.map_name)
    p.add_argument("--seed", type=int, default=Config.seed)
    p.add_argument("--t_max", type=int, default=Config.t_max)
    p.add_argument("--device", type=str, default=Config.device, choices=["cuda", "cpu"])
    p.add_argument("--checkpoint_path", type=str, default="", help="训练时 resume 或评测时加载 ckpt .pt 的路径")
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
        # eval mode: load checkpoint, run episodes, optionally render/replay
        device = th.device("cuda" if (cfg.device == "cuda" and th.cuda.is_available()) else "cpu")
        set_seed(cfg.seed)
        env = make_smac_env(cfg, seed=cfg.seed)
        env_info = env.get_env_info()
        n_agents = int(env_info["n_agents"])
        n_actions = int(env_info["n_actions"])
        obs_dim = int(env_info["obs_shape"])
        state_dim = int(env_info["state_shape"])
        episode_limit = int(env_info["episode_limit"])

        mac = BasicMAC(cfg, n_agents=n_agents, n_actions=n_actions, obs_dim=obs_dim)
        mixer = QMixer(
            n_agents=n_agents,
            state_dim=state_dim,
            embed_dim=cfg.mixing_embed_dim,
            hypernet_layers=cfg.hypernet_layers,
            hypernet_embed=cfg.hypernet_embed,
        )
        learner = QMixLearner(cfg, mac, mixer, n_agents, n_actions, state_dim, device=device)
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

