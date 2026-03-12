#!/usr/bin/env python3
"""
VDN (one-file, no Sacred) for SMAC/SC2.

目标（严格对齐项目现有实现，但去掉 Sacred 与多文件“胶水”）：
- 训练/评测行为忠于项目：`src/run.py` + `src/runners/episode_runner.py` + `src/controllers/basic_controller.py`
  + `src/modules/agents/rnn_agent.py` + `src/learners/q_learner.py`(mixer=vdn) + `src/modules/mixers/vdn.py`
- 一个文件包含：配置、环境封装、ReplayBuffer、MAC、agent、mixer、learner、训练循环、评测循环、TB、保存/加载
- TensorBoard 上报规则与项目一致：`src/utils/logging.py`
  - key 不含 "/" 时写到 `stats/<key>`
  - key 含 "/" 时保持原样（例如 qmix/ 面板；VDN 不用该面板，但保持规则一致）

运行示例（在项目根目录）：
  python one_file_done/VDN.py --map_name 2s3z --t_max 2050000

仅评测（加载模型目录）：
  python one_file_done/VDN.py --evaluate --checkpoint_path results/models/<token> --load_step 0 --test_nepisode 20 --render

注意：
- 本脚本使用 SMAC 的 `StarCraft2Env`，并实现一个与项目 `SMACWrapper` 对齐的轻量 wrapper（step 返回 5 元组）。
- 训练的“关键张量 shape”在 `QLearner.train()` 中逐行标注。
"""

from __future__ import annotations

import argparse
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


# -----------------------------
# Utils
# -----------------------------


def set_seed(seed: int) -> None:
    """设置 python/numpy/torch 随机种子，尽量保证可复现。"""
    random.seed(seed)
    np.random.seed(seed)
    th.manual_seed(seed)
    if th.cuda.is_available():
        th.cuda.manual_seed_all(seed)


def now_str() -> str:
    """返回形如 20260303-160755 的时间戳字符串。"""
    return time.strftime("%Y%m%d-%H%M%S")


class Logger:
    """
    轻量 Logger：只保留项目 `src/utils/logging.py` 的 TB 写入语义。

    关键点：TensorBoard key 的前缀规则必须一致：
    - 若 key 含 "/"（例如 "qmix/xxx"），原样写入（用于分 panel）
    - 否则写入 "stats/<key>"
    """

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
        print("*******************")
        print("Tensorboard logging dir:")
        print(directory_name)
        print("*******************")

    def log_stat(self, key: str, value: float, t_env: int) -> None:
        """记录一条标量日志，并写 TensorBoard（若启用）。"""
        self.stats.setdefault(key, []).append((int(t_env), value))
        if self.use_tb:
            tb_key = key if "/" in key else f"stats/{key}"
            self.tb_logger(tb_key, value, int(t_env))

    def print_recent_stats(self) -> None:
        """打印最近的统计（仅用于控制台快速查看）。"""
        if not self.stats:
            return
        # 尽量对齐项目 logger 的输出风格：按 key 排序，epsilon 用窗口 1，其余用窗口 5
        keys = sorted(self.stats.keys())
        lines = []
        for k in keys:
            window = 1 if k == "epsilon" else 5
            vals = [x[1] for x in self.stats[k][-window:]]
            try:
                mean = float(np.mean(vals))
            except Exception:
                mean = float(np.mean([v.item() for v in vals]))
            lines.append(f"{k:<25}{mean:>10.4f}")
        print("Recent Stats | " + " | ".join(lines[:6]))


# -----------------------------
# Running mean/std (对齐 src/components/standarize_stream.py)
# -----------------------------


class RunningMeanStd:
    """Running mean/std（并行方差更新），对齐 `src/components/standarize_stream.py`。"""

    def __init__(self, epsilon: float = 1e-4, shape: Tuple[int, ...] = (1,), device: str = "cpu"):
        self.mean = th.zeros(shape, dtype=th.float32, device=device)
        self.var = th.ones(shape, dtype=th.float32, device=device)
        self.count = float(epsilon)

    def update(self, x: th.Tensor) -> None:
        """用一批样本更新 mean/var。x 最后一维应为 feature 维。"""
        x = x.reshape(-1, x.size(-1))
        batch_mean = x.mean(dim=0)
        batch_var = x.var(dim=0)
        batch_count = x.shape[0]
        self._update_from_moments(batch_mean, batch_var, batch_count)

    def _update_from_moments(self, batch_mean: th.Tensor, batch_var: th.Tensor, batch_count: int) -> None:
        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        new_mean = self.mean + delta * batch_count / tot_count
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + delta.square() * self.count * batch_count / tot_count
        new_var = (m2 / tot_count)
        self.mean = new_mean
        self.var = new_var
        self.count = float(tot_count)


# -----------------------------
# Epsilon schedule & selector (对齐 src/components/epsilon_schedules.py + action_selectors.py)
# -----------------------------


class DecayThenFlatSchedule:
    """对齐 `src/components/epsilon_schedules.py`。VDN 使用 linear 衰减。"""

    def __init__(self, start: float, finish: float, time_length: int, decay: str = "linear"):
        self.start = float(start)
        self.finish = float(finish)
        self.time_length = int(time_length)
        self.delta = (self.start - self.finish) / float(self.time_length) if self.time_length > 0 else 0.0
        self.decay = decay

    def eval(self, T: int) -> float:
        if self.decay == "linear":
            return float(max(self.finish, self.start - self.delta * float(T)))
        raise ValueError(f"Unsupported decay: {self.decay}")


class EpsilonGreedyActionSelector:
    """
    对齐 `src/components/action_selectors.py::EpsilonGreedyActionSelector`。

    输入：
    - agent_inputs: (bs, n_agents, n_actions) 的 Q 值
    - avail_actions: (bs, n_agents, n_actions) 的 0/1 mask
    输出：
    - picked_actions: (bs, n_agents) long
    """

    def __init__(self, args: SN):
        self.args = args
        self.schedule = DecayThenFlatSchedule(
            args.epsilon_start, args.epsilon_finish, args.epsilon_anneal_time, decay="linear"
        )
        self.epsilon = self.schedule.eval(0)

    @th.no_grad()
    def select_action(self, agent_inputs: th.Tensor, avail_actions: th.Tensor, t_env: int, test_mode: bool = False) -> th.Tensor:
        # update epsilon
        self.epsilon = self.schedule.eval(t_env)
        if test_mode:
            self.epsilon = float(self.args.evaluation_epsilon)

        # mask excluded actions (should never be selected)
        masked_q_values = agent_inputs.clone()
        masked_q_values[avail_actions == 0.0] = -float("inf")

        # per-agent epsilon decision
        random_numbers = th.rand_like(agent_inputs[:, :, 0])
        pick_random = (random_numbers < self.epsilon).long()

        # uniform random among available actions
        probs = avail_actions.float()
        probs = probs / probs.sum(dim=2, keepdim=True).clamp(min=1.0)
        random_actions = th.multinomial(probs.view(-1, probs.size(-1)), num_samples=1).view(probs.size(0), probs.size(1))

        picked_actions = pick_random * random_actions + (1 - pick_random) * masked_q_values.max(dim=2)[1]
        return picked_actions.long()


# -----------------------------
# Config (对齐 src/config/default.yaml + envs/sc2.yaml + algs/vdn.yaml)
# -----------------------------


@dataclass
class Config:
    # --- Experiment / logging root ---
    seed: int = 42  # 随机种子（影响 env、np、torch）
    use_cuda: bool = True  # 是否使用 GPU（若不可用会自动回退到 CPU）
    local_results_path: str = "results"  # 对齐 default.yaml：结果输出根目录（tb_logs/models 在其下）

    # --- Env selection (对齐 default.yaml) ---
    env: str = "sc2"  # 环境名：sc2 -> SMACWrapper
    common_reward: bool = True  # SMAC 仅支持 common_reward=True
    reward_scalarisation: str = "sum"  # common_reward 下的 reward 聚合方式（对 SMAC 无实际影响）

    # --- SMAC env_args (对齐 src/config/envs/sc2.yaml) ---
    map_name: str = "2s3z"  # SMAC 地图名
    difficulty: str = "7"  # 敌方 AI 难度 1-7
    step_mul: int = 8  # 每个 env step 对应的 game step 数
    replay_dir: str = ""  # replay 保存目录
    replay_prefix: str = ""  # replay 文件名前缀
    game_version: Optional[str] = None  # 指定 SC2 版本；None 用默认
    continuing_episode: bool = False  # 是否启用 continuing episode
    move_amount: int = 2  # 每步移动距离
    obs_all_health: bool = True  # obs 是否包含所有单位血量
    obs_instead_of_state: bool = False  # 是否用 obs 拼 state
    obs_last_action_env: bool = False  # env.get_obs() 是否包含上一拍动作（sc2.yaml: False）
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

    # --- Runner/loop (对齐 default.yaml + sc2.yaml) ---
    batch_size_run: int = 1  # 并行环境数（项目 EpisodeRunner 仅支持 1）
    t_max: int = 2_050_000  # 训练总环境步数
    test_nepisode: int = 100  # 每次评测 episode 数（sc2.yaml: 100）
    test_interval: int = 50_000  # 评测间隔（环境步）
    log_interval: int = 50_000  # 控制台打印间隔（环境步）
    runner_log_interval: int = 10_000  # runner stats 上报间隔（环境步）
    learner_log_interval: int = 10_000  # learner stats 上报间隔（环境步）

    # --- Replay buffer (对齐 vdn.yaml) ---
    buffer_size: int = 5_000  # replay buffer 容量（按 episode 计）
    buffer_cpu_only: bool = True  # 是否把 replay 放 CPU（避免占用显存）
    batch_size: int = 32  # 每次从 buffer 抽样的 episode 数

    # --- Algo: VDN (对齐 vdn.yaml + default.yaml) ---
    name: str = "vdn"  # 算法名（用于输出目录名）
    gamma: float = 0.99  # 折扣因子
    lr: float = 5e-4  # Adam 学习率（default.yaml）
    grad_norm_clip: float = 10.0  # 梯度裁剪（default.yaml）
    target_update_interval_or_tau: float = 200  # >1: 每 N 个 train step 硬更新；<=1: soft tau
    double_q: bool = True  # Double Q-learning
    standardise_rewards: bool = True  # reward 标准化（vdn.yaml）
    standardise_returns: bool = False  # return 标准化（vdn.yaml，VDN 默认 False）

    # --- Agent/MAC (对齐 default.yaml + vdn.yaml) ---
    agent_output_type: str = "q"  # VDN 用 Q 值
    hidden_dim: int = 64  # agent hidden dim（default.yaml: 64）
    obs_agent_id: bool = True  # agent 输入是否拼 agent id（vdn.yaml: True）
    obs_last_action: bool = False  # agent 输入是否拼上一拍动作 onehot（vdn.yaml: False）
    use_rnn: bool = False  # 是否使用 GRU（vdn.yaml: False）

    # --- Action selector (对齐 vdn.yaml) ---
    action_selector: str = "epsilon_greedy"  # 仅支持 epsilon_greedy（与项目一致）
    epsilon_start: float = 1.0  # 初始 epsilon
    epsilon_finish: float = 0.05  # 最终 epsilon
    epsilon_anneal_time: int = 50_000  # 线性衰减时长（按 t_env）
    evaluation_epsilon: float = 0.0  # 评测时 epsilon（固定）

    # --- Save/Load/Eval (对齐 default.yaml) ---
    save_model: bool = True  # 是否保存模型
    save_model_interval: int = 50_000  # 保存间隔（环境步）
    checkpoint_path: str = ""  # 评测/恢复训练的模型目录（results/models/<token>）
    load_step: int = 0  # 从 checkpoint_dir 选择哪个 step 子目录加载；0 表示选最大
    evaluate: bool = False  # 是否仅评测并退出
    render: bool = False  # 评测时是否 render
    save_replay: bool = False  # 评测时是否保存 replay


# -----------------------------
# Environment wrapper (对齐 src/envs/smac_wrapper.py 的 step/reset 返回)
# -----------------------------


class SMACWrapper:
    """对齐 `src/envs/smac_wrapper.py::SMACWrapper`，让 runner 逻辑与项目一致。"""

    def __init__(self, cfg: Config):
        try:
            from smac.env import StarCraft2Env
        except Exception as e:
            raise RuntimeError(
                "无法 import SMAC。请确认已安装 smac，并且 SC2PATH/地图正确。\n"
                "常见安装：pip install git+https://github.com/oxwhirl/smac.git"
            ) from e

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
        """返回 (obss, info)，对齐 MultiAgentEnv.reset。"""
        if seed is not None:
            self.env.seed(seed)
        obss, _ = self.env.reset()
        return obss, {}

    def step(self, actions: List[int]):
        """
        返回 (obss, reward, terminated, truncated, info)，对齐项目 wrapper。
        - SMAC 原生 step 返回 (reward, terminated, info)
        - wrapper 补齐 obss（下一观测）与 truncated=False
        """
        reward, terminated, info = self.env.step(actions)
        obss = self.get_obs()
        truncated = False
        return obss, reward, terminated, truncated, info

    def get_obs(self):
        """返回所有 agent 的观测列表（SMAC 原生接口）。"""
        return self.env.get_obs()

    def get_state(self):
        """返回全局 state 向量（SMAC 原生接口）。"""
        return self.env.get_state()

    def get_avail_actions(self):
        """返回每个 agent 的可用动作 mask（SMAC 原生接口）。"""
        return self.env.get_avail_actions()

    def get_env_info(self):
        """返回 env 信息 dict：n_agents/n_actions/obs_shape/state_shape/episode_limit 等。"""
        return self.env.get_env_info()

    def render(self):
        """渲染环境（仅评测时可能用）。"""
        self.env.render()

    def close(self):
        """关闭环境并释放资源。"""
        self.env.close()

    def save_replay(self):
        """保存 replay（SMAC 原生接口）。"""
        self.env.save_replay()


# -----------------------------
# 使用场景一：EpisodeBatch —— 装“一批 transition 数据”(B, T, ...)，只负责存和取，不负责插入/抽样
# -----------------------------
# 用途：runner 跑完一条 episode 得到的数据（batch_size=1）；或 buffer.sample(n) 得到的一小批；或 batch[:, :t] 的时间切片。
# 支持：update_step(按步写)、get_field(key) 取张量、slice_view(batch_sl, time_sl) 切片、max_t_filled()、to(device)。字段与 SMAC 强相关，换地图需人工维护。


class OneHot:
    """离散动作 id -> one-hot，写 actions 时顺带写 actions_onehot。"""

    def __init__(self, out_dim: int):
        self.out_dim = int(out_dim)

    def transform(self, tensor: th.Tensor) -> th.Tensor:
        y = tensor.new(*tensor.shape[:-1], self.out_dim).zero_()
        y.scatter_(-1, tensor.long(), 1)
        return y.float()


class EpisodeBatch:
    """
    一批 transition 数据，形状 (B, T, ...)。只做“容器”：可写入(update)、按 key/切片读取、to(device)、max_t_filled。
    不负责“存多少条、从哪抽”——那是 ReplayBuffer 的事。

    底层 self.data 分为两类（与 src EpisodeBatch 一致）：
    - transition_data: 按时间步变的量，shape (B, T, ...)，如 obs/state/actions/reward/filled。
    - episode_data: 整条 episode 一个值，shape (B, ...)，如 episode_const 字段；本实现里多为空。

谁用：
Runner：跑完一条 episode 得到的数据，用 EpisodeBatch(1, episode_limit+1, ...)，一步步 update。
ReplayBuffer：sample(n) 返回 EpisodeBatch；slice_view(slice(None), slice(0, max_ep_t)) 得到时间截断的 EpisodeBatch。
Learner：接收的是 EpisodeBatch。
能做什么：update_step 按步写、get_field(key)、slice_view(batch_sl, time_sl)、max_t_filled()、to(device)。
不做：不负责“能存多少条、从哪抽”，没有 insert_episode_batch、sample。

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
            # data 下有两类存储，与 src/components/episode_buffer.py 一致，便于理解与复用：
            # - transition_data: 按时间步变化的量，shape (B, T, ...)。如 obs/state/actions/reward/terminated/filled 等，每个 t 一个值。
            # - episode_data: 整条 episode 一个值、不随时间变的量，shape (B, ...)。scheme 里 episode_const=True 的字段放这里；本文件 _alloc 未用，多为空 dict。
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
        for k, v in self.data.transition_data.items():
            self.data.transition_data[k] = v.to(device)
        for k, v in self.data.episode_data.items():
            self.data.episode_data[k] = v.to(device)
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
        """往第 t 个时间步写数据。只传要写的字段（关键字参数），写 actions 时会自动写 actions_onehot。

        mark_filled：是否把第 t 步标成“有效步”（filled[t]=1）。训练时用 filled 做 mask，只对有效步算 loss。
        - True：执行 filled[:, t]=1，表示这一步有效。
        - False：不修改 filled。同一步第二次、第三次写时若传 True 也只是再执行一次 filled[t]=1，结果一样；传 False 表示“不改 filled”，避免重复、语义清楚。
        """
        # d[key] 的 shape 为 (B, T, ...)，这里只写第 t 步：[:, t:t+1] 表示“所有 batch，时间维取第 t 步”，结果形状 (B, 1, ...)
        d = self.data.transition_data
        dev = self.device

        if mark_filled:
            d["filled"][:, t : t + 1] = 1  # 该步有效，后续 loss 会参与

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
        """把 other 里 [0:other.batch_size, 0:other.max_seq_length] 的数据拷到本 batch 的 [to_batch_start:to_batch_end, 0:other.max_seq_length]。用于 ReplayBuffer 插入 episode。"""
        n = other.batch_size
        T = other.max_seq_length
        assert to_batch_end - to_batch_start == n
        for k in self.data.transition_data:
            self.data.transition_data[k][to_batch_start:to_batch_end, :T] = other.data.transition_data[k][:n, :T].to(self.device)
        for k in self.data.episode_data:
            self.data.episode_data[k][to_batch_start:to_batch_end] = other.data.episode_data[k][:n].to(self.device)

    def get_field(self, key: str):
        """按字段名取整块张量。key 如 "state"/"obs"/"actions"/"reward"/"filled"/"terminated"/"avail_actions"/"actions_onehot"。"""
        if key in self.data.episode_data:
            return self.data.episode_data[key]
        if key in self.data.transition_data:
            return self.data.transition_data[key]
        raise ValueError(key)

    def slice_view(self, batch_sl, time_sl=None):
        """按 batch 维、时间维切片，返回新 EpisodeBatch（共享底层张量）。time_sl 默认 slice(None) 表示整段时间。"""
        if time_sl is None:
            time_sl = slice(None)
        batch_sl = slice(batch_sl, batch_sl + 1) if isinstance(batch_sl, int) else batch_sl
        time_sl = slice(time_sl, time_sl + 1) if isinstance(time_sl, int) else time_sl
        if isinstance(time_sl, list):
            raise IndexError("Time dim must be contiguous")
        new_data = SN()
        new_data.transition_data = {k: v[batch_sl, time_sl] for k, v in self.data.transition_data.items()}
        new_data.episode_data = {k: v[batch_sl] for k, v in self.data.episode_data.items()}
        new_batch_size = self._get_num_items(batch_sl, self.batch_size)
        new_max_t = self._get_num_items(time_sl, self.max_seq_length)
        return EpisodeBatch(new_batch_size, new_max_t, self.n_agents, self.n_actions, self.obs_shape, self.state_shape, self.device, data=new_data)

    def slice_view_range(self, batch_start: int, batch_end: int):
        """取 batch 维 [batch_start, batch_end) 的一段，时间维整段，返回新 EpisodeBatch。用起止下标，比 slice 直观。"""
        return self.slice_view(slice(batch_start, batch_end), None)

    def slice_view_time(self, time_end: int):
        """取时间维 [0, time_end)，batch 维整段，返回新 EpisodeBatch。用于按有效步数截断。"""
        return self.slice_view(slice(None), slice(0, time_end))

    def _get_num_items(self, idx, max_size: int) -> int:
        """给定某一维的索引 idx 和该维长度 max_size，返回“会选出多少个元素”。"""
        if isinstance(idx, (list, np.ndarray, th.LongTensor)):
            return len(idx)
        if isinstance(idx, slice):
            start, stop, step = idx.indices(max_size)
            return max(0, (stop - start + step - 1) // step)  # 该 slice 覆盖的元素个数
        if isinstance(idx, int):
            return 1
        raise ValueError(idx)

    def max_t_filled(self):
        """返回本 batch 里“有效步数”的最大值（每条 episode 在时间维上 sum(filled)，再对 batch 取 max），用于截断到实际长度、去掉末尾 padding。"""
        return th.sum(self.data.transition_data["filled"], 1).max(0)[0]


# -----------------------------
# 使用场景二：ReplayBuffer —— 只做“大 buffer”：插入 episode、按条抽样，内部用 EpisodeBatch 存
# -----------------------------
# 用途：训练时存很多条 episode，insert_episode_batch(episode_batch)、sample(n) 取出一批给 learner。不混“单条容器”或“视图”。


class ReplayBuffer:
    """
    大 buffer：容量 capacity 条 episode，支持 insert_episode_batch(EpisodeBatch)、can_sample(n)、sample(n)->EpisodeBatch。
    内部就是一个大的 EpisodeBatch + 写指针。Runner 用的“单条 episode 容器”是 EpisodeBatch(1, ...)，不是本类。
    """

    def __init__(
        self,
        capacity: int,
        max_seq_length: int,
        n_agents: int,
        n_actions: int,
        obs_shape: int,
        state_shape: int,
        device: str = "cpu",
    ):
        # 底层用一个大 EpisodeBatch 存 capacity 条 episode，每条时间维 max_seq_length
        self._storage = EpisodeBatch(capacity, max_seq_length, n_agents, n_actions, obs_shape, state_shape, device)
        # 下次写入的起始位置（环形，写满后回到 0）
        self.buffer_index = 0
        # 当前 buffer 里有效 episode 条数（未写满时 = buffer_index，写满后 = capacity）
        self.episodes_in_buffer = 0

    def insert_episode_batch(self, batch: EpisodeBatch):
        """把一条或几条 episode 写入 buffer（环形覆盖）。"""
        n = batch.batch_size
        # 从 buffer_index 开始能连续放下 n 条
        if self.buffer_index + n <= self._storage.batch_size:
            self._storage.copy_from(batch, self.buffer_index, self.buffer_index + n)
            self.buffer_index += n
            self.episodes_in_buffer = max(self.episodes_in_buffer, self.buffer_index)
            self.buffer_index %= self._storage.batch_size  # 写满一圈后回到 0
        else:
            # 会跨过末尾：先写满当前圈剩余位置，再递归写剩下的
            left = self._storage.batch_size - self.buffer_index
            self.insert_episode_batch(batch.slice_view_range(0, left))
            self.insert_episode_batch(batch.slice_view_range(left, n))

    def can_sample(self, n: int) -> bool:
        return self.episodes_in_buffer >= int(n)

    def sample(self, n: int) -> EpisodeBatch:
        """均匀抽 n 条 episode，返回一个 EpisodeBatch（只读）。"""
        assert self.can_sample(n)
        if self.episodes_in_buffer == n:
            return self._storage.slice_view_range(0, n)
        ep_ids = np.random.choice(self.episodes_in_buffer, n, replace=False)
        return self._storage.slice_view(ep_ids)  # 按下标数组取若干条，只能用 slice_view


# -----------------------------
# Networks: Agent + Mixer (对齐 rnn_agent.py + vdn.py)
# -----------------------------


class RNNAgent(nn.Module):
    """对齐 `src/modules/agents/rnn_agent.py::RNNAgent`。"""

    def __init__(self, input_shape: int, args: SN):
        super().__init__()
        self.args = args
        self.fc1 = nn.Linear(input_shape, args.hidden_dim)
        if args.use_rnn:
            self.rnn = nn.GRUCell(args.hidden_dim, args.hidden_dim)
        else:
            self.rnn = nn.Linear(args.hidden_dim, args.hidden_dim)
        self.fc2 = nn.Linear(args.hidden_dim, args.n_actions)

    def init_hidden(self):
        """返回 shape=(1, hidden_dim) 的全零初始 hidden（对齐项目）。"""
        return self.fc1.weight.new(1, self.args.hidden_dim).zero_()

    def forward(self, inputs: th.Tensor, hidden_state: th.Tensor):
        # inputs: (B*A, input_dim)
        # hidden_state: (B*A, hidden_dim)
        x = F.relu(self.fc1(inputs))
        h_in = hidden_state.reshape(-1, self.args.hidden_dim)
        if self.args.use_rnn:
            h = self.rnn(x, h_in)
        else:
            h = F.relu(self.rnn(x))
        q = self.fc2(h)  # (B*A, n_actions)
        return q, h


class VDNMixer(nn.Module):
    """对齐 `src/modules/mixers/vdn.py::VDNMixer`：Q_tot = sum_i Q_i。"""

    def __init__(self):
        super().__init__()

    def forward(self, agent_qs: th.Tensor, states: th.Tensor):
        """前向：按 agent 维求和得到 Q_tot。states 参数仅为对齐调用签名，VDN 不使用它。"""
        # agent_qs: (bs, T, n_agents) -> (bs, T, 1)
        return th.sum(agent_qs, dim=2, keepdim=True)


# -----------------------------
# MAC: BasicMAC (对齐 src/controllers/basic_controller.py)
# -----------------------------


class BasicMAC:
    """
    多 agent 的“中央策略”：参数共享，输入 obs（+ 可选 last_action / agent_id），输出每个 agent 的 Q。

    EpisodeBatch 在这里怎么用（和单 agent “当前步”的对比）：
    - 单 agent 常见写法：当前步 obs/action 各一个向量，没有“多条 episode”也没有“整条轨迹”。
    - 我们这里：EpisodeBatch 装的是 (B 条 episode × T 步) 的数据，形状 (B, T, n_agents, ...)。
      - rollout 时：B=1（一次只跑一条 episode），但容器仍是 (1, T, ...)，我们按“当前步 t”去读：get_field("obs") 得到 (1,T,...)，再 [:, t] 得到当前步 (1, n_agents, obs_dim)。
      - 训练时：learner 从 buffer 里 sample 出一批，B>1，MAC 对这批里“每一步 t”做 forward，所以接口是 (ep_batch, t)：batch 提供整块数据，t 指定“当前步”，只读 batch 的第 t 步。
    - 小结：EpisodeBatch 是“整块 (B,T,...) 的容器”；MAC 每次只关心“当前步 t”，用 get_field("xxx")[:, t] 或 [:, t-1] 取那一步的数据，和单 agent 里“当前步一个向量”是对应的，只是多了一维 B（和多 agent 维）。
    """

    def __init__(self, n_agents: int, n_actions: int, obs_shape: int, args: SN):
        self.n_agents = int(n_agents)
        self.args = args
        # 输入维 = obs + (可选) 上一步 actions_onehot + (可选) agent_id one-hot
        input_shape = int(obs_shape)
        if getattr(args, "obs_last_action", False):
            input_shape += int(n_actions)
        if getattr(args, "obs_agent_id", False):
            input_shape += int(n_agents)
        self.agent = RNNAgent(input_shape, args)
        self.agent_output_type = args.agent_output_type
        self.action_selector = EpsilonGreedyActionSelector(args)
        self.hidden_states: Optional[th.Tensor] = None

    def select_actions(self, ep_batch: EpisodeBatch, t_ep: int, t_env: int, bs=slice(None), test_mode: bool = False):
        """在“当前步”t_ep 为每条 episode 的每个 agent 选动作。ep_batch 是整块 (B,T,...)，这里只用第 t_ep 步。返回 (bs, n_agents) 的 action id。"""
        # EpisodeBatch 用法：get_field("avail_actions") 整块 (B, T, n_agents, n_actions)，[:, t_ep] 取当前步 -> (B, n_agents, n_actions)
        avail_actions = ep_batch.get_field("avail_actions")[:, t_ep]  # (bs, n_agents, n_actions)
        agent_outputs = self.forward(ep_batch, t_ep, test_mode=test_mode)  # (bs, n_agents, n_actions)
        chosen_actions = self.action_selector.select_action(agent_outputs[bs], avail_actions[bs], t_env, test_mode=test_mode)
        return chosen_actions

    def forward(self, ep_batch: EpisodeBatch, t: int, test_mode: bool = False):
        """给定整块 ep_batch 和“当前步”t，只读 batch 里第 t 步的 obs（及可选 t-1 的 last_action），输出当前步每个 agent 的 Q。返回 (B, n_agents, n_actions)。"""
        # 内部用 _build_inputs(ep_batch, t) 从 EpisodeBatch 里取出“第 t 步”的输入，再喂给 agent；hidden 在时间维上沿 t 递推（由外部按 t=0,1,...,T 顺序调用）
        agent_inputs = self._build_inputs(ep_batch, t)  # (bs*n_agents, input_dim)
        agent_outs, self.hidden_states = self.agent(agent_inputs, self.hidden_states)  # (bs*n_agents, n_actions)
        return agent_outs.view(ep_batch.batch_size, self.n_agents, -1)

    def init_hidden(self, batch_size: int):
        """每条 episode 开始时调一次，重置 RNN hidden。batch_size 即当前 ep_batch 的 B（rollout 时=1）。"""
        self.hidden_states = self.agent.init_hidden().unsqueeze(0).expand(batch_size, self.n_agents, -1)

    def parameters(self):
        return self.agent.parameters()

    def load_state(self, other_mac: "BasicMAC"):
        self.agent.load_state_dict(other_mac.agent.state_dict())

    def cuda(self):
        self.agent.cuda()

    def save_models(self, path: str):
        th.save(self.agent.state_dict(), f"{path}/agent.th")

    def load_models(self, path: str):
        self.agent.load_state_dict(th.load(f"{path}/agent.th", map_location=lambda storage, loc: storage))

    def _build_inputs(self, batch: EpisodeBatch, t: int) -> th.Tensor:
        """从 EpisodeBatch 里取出“第 t 步”的输入并拼成 (B*n_agents, input_dim)。只读 batch 的当前步 t（和若需要则 t-1），不关心其它步。"""
        # batch.get_field("obs") 整块 (B, T, n_agents, obs_dim)，[:, t] 即当前步 -> (B, n_agents, obs_dim)
        bs = batch.batch_size
        inputs = [batch.get_field("obs")[:, t]]
        if self.args.obs_last_action:
            if t == 0:
                inputs.append(th.zeros_like(batch.get_field("actions_onehot")[:, t]))
            else:
                inputs.append(batch.get_field("actions_onehot")[:, t - 1])  # 上一步动作 one-hot，(B, n_agents, n_actions)
        if self.args.obs_agent_id:
            inputs.append(th.eye(self.n_agents, device=batch.device).unsqueeze(0).expand(bs, -1, -1))
        inputs = th.cat([x.reshape(bs * self.n_agents, -1) for x in inputs], dim=1)
        return inputs

# -----------------------------
# Runner (对齐 src/runners/episode_runner.py)
# -----------------------------


class EpisodeRunner:
    """对齐项目 EpisodeRunner：收集一条 episode，写入 EpisodeBatch，并上报 runner stats。"""

    def __init__(self, args: SN, logger: Logger, env: SMACWrapper):
        self.args = args
        self.logger = logger
        self.batch_size = int(args.batch_size_run)
        assert self.batch_size == 1, "本 one-file 实现与项目一致：EpisodeRunner 仅支持 batch_size_run=1"
        # env 由外部创建并注入，避免 runner 内部“二次构造 cfg”导致字段不一致
        self.env = env
        self.episode_limit = int(self.env.episode_limit)  # 单条 episode 最大步数（时间维上限 -1，因为 batch 存 T=episode_limit+1）
        self.t = 0   # 当前 episode 内的时间步（0 到 episode_length），写 batch 时用 update_step(self.t, ...)
        self.t_env = 0  # 从训练开始累计的环境步数（所有 episode 步数之和），用于 epsilon/日志/保存间隔
        self.train_returns: List[float] = []
        self.test_returns: List[float] = []
        self.train_stats: Dict[str, float] = {}
        self.test_stats: Dict[str, float] = {}
        self.log_train_stats_t = -1000000

    def setup(
        self,
        n_agents: int,
        n_actions: int,
        obs_shape: int,
        state_shape: int,
        mac: BasicMAC,
    ):
        """注入 env 维度与 mac，并构造 new_batch 工厂（每条 episode 一个 batch，时间维 episode_limit+1）。"""
        self.new_batch = lambda: EpisodeBatch(
            1,
            self.episode_limit + 1,
            n_agents, n_actions, obs_shape, state_shape,
            device=self.args.device,
        )
        self.mac = mac

    def get_env_info(self):
        """透传 env.get_env_info。"""
        return self.env.get_env_info()

    def save_replay(self):
        """透传 env.save_replay。"""
        self.env.save_replay()

    def close_env(self):
        """关闭环境。"""
        self.env.close()

    def reset(self):
        """开始新一条 episode：创建新 batch，reset env，重置 t。"""
        self.batch = self.new_batch()
        self.env.reset()
        self.t = 0

    def run(self, test_mode: bool = False) -> EpisodeBatch:
        """
        运行一条 episode，返回 EpisodeBatch（单条 episode，batch_size=1）。
        - 关键：terminated 写入方式对齐项目：terminated != env_info.get("episode_limit", False)
        - 关键：最后一个 state/obs/avail 会写入 batch（t = episode_length）
        """
        self.reset()
        terminated = False
        episode_return = 0.0  # common_reward=True
        self.mac.init_hidden(batch_size=self.batch_size)

        last_state = None
        last_obs = None
        last_avail = None

        while not terminated:
            # 必须先写当前步 t 的 state/obs/avail，select_actions 会读 batch 里第 t 步的 avail_actions
            self.batch.update_step(
                self.t,
                state=[self.env.get_state()],
                obs=[self.env.get_obs()],
                avail_actions=[self.env.get_avail_actions()],
            )
            actions = self.mac.select_actions(self.batch, t_ep=self.t, t_env=self.t_env, test_mode=test_mode)
            _, reward, terminated_env, truncated, env_info = self.env.step(actions[0].tolist())
            terminated = bool(terminated_env or truncated)
            if test_mode and self.args.render:
                self.env.render()
            episode_return += float(reward)
            # 再写当前步 t 的 actions/reward/terminated（step 之后才有）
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

        # 补写 t=episode_length 的 state/obs/avail（用终止当步缓存的 s_T，避免游戏结束后再调 env 触发 "Game has already ended"）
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

        # 统计数据
        cur_stats = self.test_stats if test_mode else self.train_stats
        cur_returns = self.test_returns if test_mode else self.train_returns
        log_prefix = "test_" if test_mode else ""
        cur_stats.update({k: cur_stats.get(k, 0.0) + float(env_info.get(k, 0.0)) for k in set(cur_stats) | set(env_info)})
        cur_stats["n_episodes"] = 1 + cur_stats.get("n_episodes", 0)
        cur_stats["ep_length"] = self.t + cur_stats.get("ep_length", 0)
        if not test_mode:
            self.t_env += self.t
        cur_returns.append(episode_return)

        # runner stats 上报策略对齐项目
        if test_mode and (len(self.test_returns) == int(self.args.test_nepisode)):
            self._log(cur_returns, cur_stats, log_prefix)
        elif self.t_env - self.log_train_stats_t >= int(self.args.runner_log_interval):
            self._log(cur_returns, cur_stats, log_prefix)
            if hasattr(self.mac.action_selector, "epsilon"):
                self.logger.log_stat("epsilon", float(self.mac.action_selector.epsilon), self.t_env)
            self.log_train_stats_t = self.t_env

        return self.batch

    def _log(self, returns: List[float], stats: Dict[str, float], prefix: str) -> None:
        """对齐项目：把当前窗口内的 returns/stats 写入 logger，并清空窗口缓存。"""
        self.logger.log_stat(prefix + "return_mean", float(np.mean(returns)), self.t_env)
        self.logger.log_stat(prefix + "return_std", float(np.std(returns)), self.t_env)
        returns.clear()
        for k, v in list(stats.items()):
            if k == "n_episodes":
                continue
            self.logger.log_stat(prefix + k + "_mean", float(v) / float(stats["n_episodes"]), self.t_env)
        stats.clear()


# -----------------------------
# Learner: QLearner + VDN mixer (对齐 src/learners/q_learner.py)
# -----------------------------


class QLearner:
    """对齐 `src/learners/q_learner.py`，此文件固定使用 mixer=vdn。"""

    def __init__(self, mac: BasicMAC, logger: Logger, args: SN):
        self.args = args
        self.n_agents = int(args.n_agents)
        self.n_actions = int(args.n_actions)
        self.mac = mac
        self.logger = logger

        self.params = list(mac.parameters())
        self.last_target_update_step = 0
        self.training_steps = 0

        # mixer=vdn（对齐项目：VDN only supports common reward）
        assert bool(args.common_reward), "VDN only supports common reward setting"
        self.mixer = VDNMixer()
        self.params += list(self.mixer.parameters())
        import copy

        self.target_mixer = copy.deepcopy(self.mixer)
        self.target_mac = copy.deepcopy(mac)

        self.optimiser = th.optim.Adam(params=self.params, lr=float(args.lr))
        device = "cuda" if bool(args.use_cuda) else "cpu"
        if bool(self.args.standardise_rewards):
            self.rew_ms = RunningMeanStd(shape=(1,), device=device)
        else:
            self.rew_ms = None

        self.log_stats_t = -int(self.args.learner_log_interval) - 1

    def train(self, batch: EpisodeBatch, t_env: int, episode_num: int):
        """
        严格对齐 `src/learners/q_learner.py::train`。

        关键张量 shape（与项目一致）：
        - rewards = batch.get_field("reward")[:, :-1]           : (B, T, 1)
        - actions = batch.get_field("actions")[:, :-1]          : (B, T, n_agents, 1)
        - terminated = batch.get_field("terminated")[:, :-1]    : (B, T, 1)
        - mask = batch.get_field("filled")[:, :-1].float()     : (B, T, 1)
          mask[:,1:] *= (1 - terminated[:, :-1])
        - avail_actions = batch.get_field("avail_actions")     : (B, T+1, n_agents, n_actions)
        - mac_out (stack over t)                               : (B, T+1, n_agents, n_actions)
        - chosen_action_qvals = gather(mac_out[:,:-1], actions) : (B, T, n_agents)
        - target_mac_out (stack from t=1..T)                   : (B, T, n_agents, n_actions)
        - target_max_qvals (DoubleQ)                           : (B, T, n_agents)
        - VDN mix: q_tot = sum_i Q_i                           : (B, T, 1)
        - TD target: targets                                   : (B, T, 1)
        """
        rewards = batch.get_field("reward")[:, :-1]
        actions = batch.get_field("actions")[:, :-1]
        terminated = batch.get_field("terminated")[:, :-1].float()
        mask = batch.get_field("filled")[:, :-1].float()
        mask[:, 1:] = mask[:, 1:] * (1 - terminated[:, :-1])
        avail_actions = batch.get_field("avail_actions")
        batch_size = int(batch.batch_size)

        if bool(self.args.standardise_rewards) and self.rew_ms is not None:
            self.rew_ms.update(rewards)
            rewards = (rewards - self.rew_ms.mean) / th.sqrt(self.rew_ms.var)

        # common_reward=True：reward 原始 (B,T,1)。数学上保持 (B,T,1) 与 mixer 后的 Q 做差即可得到相同 loss；
        # 扩成 (B,T,n_agents) 是为了与项目 q_learner 接口一致（targets/td_error/mask 统一 (B,T,n_agents)），且若将来用 per-agent reward 无需改形状。
        rewards = rewards.expand(-1, -1, self.n_agents)

        # ---------- live mac: compute Q over time ----------
        # Double DQN 损失函数 L(θ) = mean[ ( y - Q_online(s, a; θ) )² ]
        # y = r + γ * (1 - done) * Q_target( s',  argmax_a' Q_online(s', a'; θ)  ; θ⁻ )
        # 下面一步一步计算公式中的各部分：

        ###### 1.计算 Q_online(s, a; θ)
        mac_out = []
        self.mac.init_hidden(batch.batch_size)
        for t in range(batch.max_seq_length):
            agent_outs = self.mac.forward(batch, t=t)
            mac_out.append(agent_outs)
        mac_out = th.stack(mac_out, dim=1)  # (B, T+1, n_agents, n_actions)
        chosen_action_qvals = th.gather(mac_out[:, :-1], dim=3, index=actions).squeeze(3)  # (B, T, n_agents)

        ####### 2. 计算每一步的 Q_target(s'，.)
        target_mac_out = []
        self.target_mac.init_hidden(batch.batch_size)
        for t in range(batch.max_seq_length):
            target_agent_outs = self.target_mac.forward(batch, t=t)
            target_mac_out.append(target_agent_outs)
        target_mac_out = th.stack(target_mac_out[1:], dim=1)  # (B, T, n_agents, n_actions)
        # Mask out unavailable actions at next step
        target_mac_out[avail_actions[:, 1:] == 0] = -9999999

        if bool(self.args.double_q):
            mac_out_detach = mac_out.clone().detach()
            mac_out_detach[avail_actions == 0] = -9999999
            ###### 3. 计算 action' = argmax_a' Q_online(s', a'; θ)
            cur_max_actions = mac_out_detach[:, 1:].max(dim=3, keepdim=True)[1]  # (B, T, n_agents, 1)
            ###### 4. 计算 Q_target( s',  argmax_a' Q_online(s', a'; θ)  ; θ⁻ )
            target_max_qvals = th.gather(target_mac_out, 3, cur_max_actions).squeeze(3)  # (B, T, n_agents)
        else:
            target_max_qvals = target_mac_out.max(dim=3)[0]  # (B, T, n_agents)

        # ---------- mix: VDN ----------
        # 对 损失函数里做差的减数和被减数都 用mixer网络进行归约，agent_n维度消失
        agent_qs_premix = chosen_action_qvals  # (B, T, n_agents)，用于统计
        chosen_action_qvals = self.mixer(chosen_action_qvals, batch.get_field("state")[:, :-1])  # (B, T, 1)
        target_max_qvals = self.target_mixer(target_max_qvals, batch.get_field("state")[:, 1:])  # (B, T, 1)

        # ---------- TD target ----------
        # 对齐项目 q_learner：common_reward 下 rewards 被 expand 成 (B,T,n_agents)，
        # mixer 输出的 target_max_qvals 为 (B,T,1)，会广播到 (B,T,n_agents)。
        targets = rewards + float(self.args.gamma) * (1 - terminated) * target_max_qvals.detach()  # (B, T, n_agents)

        # chosen_action_qvals 为 (B,T,1)，会广播到 (B,T,n_agents)，与项目一致
        td_error = chosen_action_qvals - targets.detach()  # (B, T, n_agents)
        mask = mask.expand_as(td_error)  # (B, T, n_agents)
        masked_td_error = td_error * mask
        loss = (masked_td_error ** 2).sum() / mask.sum()

        self.optimiser.zero_grad()
        loss.backward()
        grad_norm = th.nn.utils.clip_grad_norm_(self.params, float(self.args.grad_norm_clip))
        self.optimiser.step()

        self.training_steps += 1
        tau_or_interval = float(self.args.target_update_interval_or_tau)
        if tau_or_interval > 1.0 and (self.training_steps - self.last_target_update_step) / tau_or_interval >= 1.0:
            self._update_targets_hard()
            self.last_target_update_step = self.training_steps
        elif tau_or_interval <= 1.0:
            self._update_targets_soft(tau_or_interval)

        # learner stats 上报：对齐项目的 key 与分母
        if int(t_env) - int(self.log_stats_t) >= int(self.args.learner_log_interval):
            self.logger.log_stat("loss", float(loss.item()), int(t_env))
            self.logger.log_stat("grad_norm", float(grad_norm.item() if isinstance(grad_norm, th.Tensor) else grad_norm), int(t_env))
            mask_elems = float(mask.sum().item())
            self.logger.log_stat("td_error_abs", float(masked_td_error.abs().sum().item() / mask_elems), int(t_env))
            # 注意：对齐项目 q_learner：q_taken_mean/target_mean 除以 (mask_elems * n_agents)
            self.logger.log_stat(
                "q_taken_mean",
                float((chosen_action_qvals * mask).sum().item() / (mask_elems * float(self.args.n_agents))),
                int(t_env),
            )
            self.logger.log_stat(
                "target_mean",
                float((targets * mask).sum().item() / (mask_elems * float(self.args.n_agents))),
                int(t_env),
            )
            self.log_stats_t = int(t_env)

    def _update_targets_hard(self):
        """硬更新 target 网络（对齐项目）。"""
        self.target_mac.load_state(self.mac)
        self.target_mixer.load_state_dict(self.mixer.state_dict())

    def _update_targets_soft(self, tau: float):
        """软更新 target 网络（对齐项目）。"""
        for target_param, param in zip(self.target_mac.parameters(), self.mac.parameters()):
            target_param.data.copy_(target_param.data * (1.0 - tau) + param.data * tau)
        for target_param, param in zip(self.target_mixer.parameters(), self.mixer.parameters()):
            target_param.data.copy_(target_param.data * (1.0 - tau) + param.data * tau)

    def cuda(self):
        """把 mac/mixer/target 移到 CUDA。"""
        self.mac.cuda()
        self.target_mac.cuda()
        self.mixer.cuda()
        self.target_mixer.cuda()

    def save_models(self, path: str):
        """保存 agent/mixer/optimizer（对齐项目文件名：agent.th/mixer.th/opt.th）。"""
        os.makedirs(path, exist_ok=True)
        self.mac.save_models(path)
        th.save(self.mixer.state_dict(), f"{path}/mixer.th")
        th.save(self.optimiser.state_dict(), f"{path}/opt.th")

    def load_models(self, path: str):
        """加载 agent/mixer/optimizer（对齐项目）。"""
        self.mac.load_models(path)
        self.target_mac.load_models(path)
        self.mixer.load_state_dict(th.load(f"{path}/mixer.th", map_location=lambda storage, loc: storage))
        self.optimiser.load_state_dict(th.load(f"{path}/opt.th", map_location=lambda storage, loc: storage))


# -----------------------------
# Train / Evaluate (对齐 src/run.py 的逻辑)
# -----------------------------


def build_args_from_config(cfg: Config) -> SN:
    """把 Config 转成与项目 args(SN) 类似的对象，供 MAC/Runner/Learner 复用。"""
    d = dataclasses.asdict(cfg)
    # 无 GPU 时强制 CPU，避免 RunningMeanStd 等在 cuda 上建张量报错
    d["use_cuda"] = bool(cfg.use_cuda and th.cuda.is_available())
    d["device"] = "cuda" if d["use_cuda"] else "cpu"
    # env_args 在项目里是 dict，这里为了 one-file 直白，直接把 env_args 展开在 cfg 上使用；
    # 但 runner 需要 env_args 字段用于打印/唯一 token，故补回去。
    d["env_args"] = {
        "map_name": cfg.map_name,
        "seed": cfg.seed,
        "continuing_episode": cfg.continuing_episode,
        "difficulty": cfg.difficulty,
        "game_version": cfg.game_version,
        "step_mul": cfg.step_mul,
        "replay_dir": cfg.replay_dir,
        "replay_prefix": cfg.replay_prefix,
        "move_amount": cfg.move_amount,
        "obs_all_health": cfg.obs_all_health,
        "obs_instead_of_state": cfg.obs_instead_of_state,
        "obs_last_action": cfg.obs_last_action_env,
        "obs_own_health": cfg.obs_own_health,
        "obs_pathing_grid": cfg.obs_pathing_grid,
        "obs_terrain_height": cfg.obs_terrain_height,
        "obs_timestep_number": cfg.obs_timestep_number,
        "reward_death_value": cfg.reward_death_value,
        "reward_defeat": cfg.reward_defeat,
        "reward_negative_scale": cfg.reward_negative_scale,
        "reward_only_positive": cfg.reward_only_positive,
        "reward_scale": cfg.reward_scale,
        "reward_scale_rate": cfg.reward_scale_rate,
        "reward_sparse": cfg.reward_sparse,
        "reward_win": cfg.reward_win,
        "state_last_action": cfg.state_last_action,
        "state_timestep_number": cfg.state_timestep_number,
        "heuristic_ai": cfg.heuristic_ai,
        "heuristic_rest": cfg.heuristic_rest,
        "debug": cfg.debug,
    }
    return SN(**d)


def pick_checkpoint_subdir(checkpoint_root: str, load_step: int) -> Optional[str]:
    """对齐项目：checkpoint_path 是一个目录，里面子目录名为数字 step。"""
    if not checkpoint_root or not os.path.isdir(checkpoint_root):
        return None
    timesteps = []
    for name in os.listdir(checkpoint_root):
        full_name = os.path.join(checkpoint_root, name)
        if os.path.isdir(full_name) and name.isdigit():
            timesteps.append(int(name))
    if not timesteps:
        return None
    if load_step == 0:
        timestep_to_load = max(timesteps)
    else:
        timestep_to_load = min(timesteps, key=lambda x: abs(x - load_step))
    return os.path.join(checkpoint_root, str(timestep_to_load))


def evaluate_sequential(args: SN, runner: EpisodeRunner):
    """对齐项目：跑 test_nepisode 条 test episode，然后可选保存 replay。"""
    for _ in range(int(args.test_nepisode)):
        runner.run(test_mode=True)
    if bool(args.save_replay):
        runner.save_replay()
    runner.close_env()


def train_sequential(cfg: Config) -> None:
    """对齐项目 `run_sequential`：初始化 runner/buffer/mac/learner，循环训练并按间隔评测/保存/打印。"""
    args = build_args_from_config(cfg)
    set_seed(cfg.seed)

    logger = Logger()
    # TB 输出目录对齐 run.py：results/tb_logs/<unique_token>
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

    buffer = ReplayBuffer(
        int(args.buffer_size),
        episode_limit + 1,
        n_agents, n_actions, obs_shape, state_shape,
        device="cpu" if bool(args.buffer_cpu_only) else str(args.device),
    )

    mac = BasicMAC(n_agents, n_actions, obs_shape, args)
    runner.setup(n_agents=n_agents, n_actions=n_actions, obs_shape=obs_shape, state_shape=state_shape, mac=mac)
    learner = QLearner(mac, logger, args)

    if args.device == "cuda":
        learner.cuda()

    # resume/evaluate
    if cfg.checkpoint_path:
        model_path = pick_checkpoint_subdir(cfg.checkpoint_path, int(cfg.load_step))
        if model_path is None:
            print(f"[warn] checkpoint_path 无可用 step 子目录: {cfg.checkpoint_path}")
        else:
            print(f"[load] {model_path}")
            learner.load_models(model_path)
            runner.t_env = int(os.path.basename(model_path))
            if cfg.evaluate or cfg.save_replay:
                runner.log_train_stats_t = runner.t_env
                evaluate_sequential(args, runner)
                logger.log_stat("episode", runner.t_env, runner.t_env)
                logger.print_recent_stats()
                print("[done] evaluation finished")
                return

    episode = 0
    last_test_T = -int(args.test_interval) - 1
    model_save_time = 0

    print(f"[start] device={args.device} map={cfg.map_name} n_agents={args.n_agents} n_actions={args.n_actions} t_max={cfg.t_max}")
    print(f"[tb] {tb_exp_dir}")

    while runner.t_env <= int(args.t_max):
        episode_batch = runner.run(test_mode=False)
        buffer.insert_episode_batch(episode_batch)

        if buffer.can_sample(int(args.batch_size)):
            # 只做一次采样：从 buffer 里随机抽 batch_size 条 episode，得到时间维仍为整段 max_seq_length 的 EpisodeBatch（短 episode 末尾是 padding）。
            episode_sample = buffer.sample(int(args.batch_size))
            # 真他妈的麻烦：对已抽出的这批数据做时间维截断。抽样后的 batch 里各 episode 有效步数可能都小于 max_seq_length，max_t_filled() 得到的是本批次内的最大有效步数，用于只保留 [0, max_ep_t)、去掉末尾 padding。
            # 因为上一步做了抽样，所以得到的batch_size个episode，并不确保至少有一个episode的有效步数为max_seq_length，所以这一步计算抽样后的批次里的最大有效步数
            max_ep_t = episode_sample.max_t_filled() 
            episode_sample = episode_sample.slice_view_time(max_ep_t)
            if episode_sample.device != args.device:
                episode_sample.to(args.device)
            learner.train(episode_sample, runner.t_env, episode)

        # periodic test
        n_test_runs = max(1, int(args.test_nepisode) // int(runner.batch_size))
        if (runner.t_env - last_test_T) / float(args.test_interval) >= 1.0:
            last_test_T = runner.t_env
            for _ in range(n_test_runs):
                runner.run(test_mode=True)

        # periodic save
        if bool(args.save_model) and (runner.t_env - model_save_time >= int(args.save_model_interval) or model_save_time == 0):
            model_save_time = runner.t_env
            save_path = os.path.join(cfg.local_results_path, "models", unique_token, str(runner.t_env))
            print(f"[save] {save_path}")
            learner.save_models(save_path)

        # periodic console log
        if runner.t_env % int(args.log_interval) == 0:
            logger.print_recent_stats()

        episode += int(args.batch_size_run)

    runner.close_env()


def parse_args() -> argparse.Namespace:
    """命令行参数：尽量与项目 run.py 的常用参数对齐，但保持直白。"""
    p = argparse.ArgumentParser()
    p.add_argument("--map_name", type=str, default=None, help="SMAC map name，如 2s3z/3m/8m")
    p.add_argument("--seed", type=int, default=None, help="随机种子")
    p.add_argument("--t_max", type=int, default=None, help="训练总环境步数")
    p.add_argument("--evaluate", action="store_true", help="仅评测并退出")
    p.add_argument("--checkpoint_path", type=str, default="", help="模型目录（results/models/<token>）")
    p.add_argument("--load_step", type=int, default=0, help="加载哪个 step 子目录；0=最大")
    p.add_argument("--test_nepisode", type=int, default=None, help="评测 episode 数")
    p.add_argument("--render", action="store_true", help="评测时 render")
    p.add_argument("--save_replay", action="store_true", help="评测时保存 replay")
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

