#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
clean_dgn_fixed.py — 单文件 DGN/DRQN-DGN for PyMARL2 SMAC/SMACv2

主要修正点：
1) SMAC 是强部分可观测任务，保留 DGN 图注意力，但加入 GRUCell，按 episode 正确展开；
2) Double-DQN target 使用同一条序列展开得到 Q(s_t) 与 Q(s_{t+1})，避免 recurrent hidden 错位；
3) ε-greedy 只在合法动作中随机采样，避免随机探索频繁采到非法动作；
4) rollout 在 terminal / episode_limit 时也保存 next obs/avail，避免最后一步 bootstrap 用全 0 观测；
5) evaluation 真正跑满 test_nepisode，而不是只跑 batch_size_run 条；


用法：
  python clean/clean_dgn_fixed.py --map 2s3z
  python clean/clean_dgn_fixed.py --map 2s3z --device cuda --t-max 2050000

注意：不修改 PyMARL2 的 env 目录和环境接口。
"""

from __future__ import annotations

import argparse
import inspect
import os
import random
import sys
import time
from dataclasses import dataclass
from functools import partial
from multiprocessing import Pipe, Process
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch as th
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam, RMSprop
from torch.utils.tensorboard import SummaryWriter

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SRC_ROOT = os.path.join(_REPO_ROOT, "src")
if _SRC_ROOT not in sys.path:
    sys.path.insert(0, _SRC_ROOT)

from envs import REGISTRY as ENV_REGISTRY  # noqa: E402


@dataclass
class DGNConfig:
    # env
    map_name: str = "2s3z"
    difficulty: str = "7"
    step_mul: int = 8
    reward_only_positive: bool = True
    reward_scale: bool = True
    reward_scale_rate: float = 20.0

    # controller input; 不强依赖 env 自己是否把 last_action 拼进 obs，这里由 MAC 拼接
    obs_agent_id: bool = True
    obs_last_action: bool = True

    # network
    encoder_dim: int = 128
    rnn_hidden_dim: int = 128
    embed_dim: int = 128
    n_heads: int = 4
    n_graph_layers: int = 2
    q_hidden_dim: int = 128
    dropout: float = 0.0

    # graph
    graph_mode: str = "full"      # "full" or "topk"
    top_k_neighbors: int = 4
    mask_dead_agents_in_graph: bool = True

    # action selection
    epsilon_start: float = 1.0
    epsilon_finish: float = 0.05
    epsilon_anneal_time: int = 300_000
    test_greedy: bool = True
    mask_before_softmax: bool = True

    # learning
    lr: float = 3e-4
    optim: str = "rmsprop"        # SMAC/PyMARL 系列通常 RMSprop 更稳
    gamma: float = 0.99
    grad_norm_clip: float = 10.0
    target_update_interval: int = 200
    double_q: bool = True
    # SMAC/SMACv2 是全局团队奖励；默认用 VDN-style joint TD loss，而不是把同一个全局 reward 当作每个 agent 的独立 reward。
    # 可选值: "vdn" 或 "per_agent"。
    td_loss_mode: str = "vdn"

    # KL regularization
    use_kl_regularization: bool = False
    kl_coefficient: float = 0.03
    kl_layer: int = -1             # 默认最后一层

    # replay/training schedule
    batch_size_run: int = 8
    buffer_size: int = 5000
    batch_size: int = 32
    t_max: int = 2_050_000
    train_steps_per_rollout: int = 8
    test_interval: int = 10_000
    test_nepisode: int = 40
    log_interval: int = 2_000

    seed: int = 42
    device: str = "cuda"
    use_cuda: bool = True
    save_model: bool = False
    save_model_interval: int = 100_000


class EpsilonSchedule:
    def __init__(self, start: float, finish: float, time_length: int):
        self.start = float(start)
        self.finish = float(finish)
        self.time_length = max(int(time_length), 1)
        self.delta = (self.start - self.finish) / self.time_length

    def value(self, t_env: int) -> float:
        return max(self.finish, self.start - self.delta * t_env)


def _mask_q_by_avail(q: th.Tensor, avail: th.Tensor) -> th.Tensor:
    q = q.clone()
    q[avail == 0] = -1e10
    dead = avail.sum(dim=-1, keepdim=True) == 0
    if dead.any():
        q = th.where(dead.expand_as(q), th.zeros_like(q), q)
    return q


def _sample_legal_random_actions(avail_actions: th.Tensor) -> th.Tensor:
    """avail_actions: [B, A, n_actions], return [B, A]."""
    probs = avail_actions.float()
    denom = probs.sum(dim=-1, keepdim=True)
    # 理论上 SMAC dead agent 至少 no-op 合法；这里兜底避免 multinomial NaN
    probs = th.where(denom > 0, probs / denom.clamp_min(1.0), th.ones_like(probs) / probs.shape[-1])
    return th.multinomial(probs.reshape(-1, probs.shape[-1]), 1).view(*probs.shape[:-1])


def _obs_alive_mask(obs: th.Tensor) -> th.Tensor:
    """用 obs 是否全 0 近似判断 agent 是否存活；形状 [B, A]."""
    return (obs.abs().sum(dim=-1) > 1e-8).float()


def build_adjacency_matrix(
    obs: th.Tensor,
    graph_mode: str = "full",
    top_k: int = 4,
    mask_dead_agents: bool = True,
) -> th.Tensor:
    """
    返回 [B, A, A] 的 0/1 邻接矩阵。
    SMAC observation 中没有稳定的绝对二维坐标，默认 full graph 更稳；topk 只能用 obs 特征距离近似。
    """
    B, A, _ = obs.shape
    device = obs.device

    if graph_mode == "full":
        adj = th.ones(B, A, A, device=device)
    elif graph_mode == "topk":
        x1 = obs.unsqueeze(2).expand(-1, -1, A, -1)
        x2 = obs.unsqueeze(1).expand(-1, A, -1, -1)
        dist = th.norm(x1 - x2, dim=-1)
        adj = th.zeros(B, A, A, device=device)
        k = min(top_k + 1, A)
        idx = th.topk(dist, k=k, dim=-1, largest=False).indices
        adj.scatter_(2, idx, 1.0)
    else:
        raise ValueError(f"Unknown graph_mode={graph_mode}; use 'full' or 'topk'.")

    # self-loop 必须保留
    eye = th.eye(A, device=device).unsqueeze(0)
    adj = th.maximum(adj, eye)

    if mask_dead_agents:
        alive = _obs_alive_mask(obs)  # [B, A]
        live_pair = alive.unsqueeze(1) * alive.unsqueeze(2)
        adj = adj * live_pair
        # dead row 至少保留 self-loop，避免 attention 全 -inf
        adj = th.maximum(adj, eye)
    return adj


class MultiHeadRelationKernel(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.wq = nn.Linear(d_model, d_model)
        self.wk = nn.Linear(d_model, d_model)
        self.wv = nn.Linear(d_model, d_model)
        self.wo = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: th.Tensor, adj: th.Tensor, return_attn: bool = False):
        B, A, D = x.shape
        q = self.wq(x).view(B, A, self.n_heads, self.d_head).transpose(1, 2)
        k = self.wk(x).view(B, A, self.n_heads, self.d_head).transpose(1, 2)
        v = self.wv(x).view(B, A, self.n_heads, self.d_head).transpose(1, 2)
        scores = th.matmul(q, k.transpose(-2, -1)) / np.sqrt(self.d_head)
        mask = adj.unsqueeze(1).bool()
        scores = scores.masked_fill(~mask, -1e10)
        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        y = th.matmul(attn, v).transpose(1, 2).contiguous().view(B, A, D)
        y = self.wo(y)
        if return_attn:
            return y, attn
        return y


class DGNLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        self.kernel = MultiHeadRelationKernel(d_model, n_heads, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 2 * d_model),
            nn.ReLU(inplace=True),
            nn.Linear(2 * d_model, d_model),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: th.Tensor, adj: th.Tensor, return_attn: bool = False):
        if return_attn:
            msg, attn = self.kernel(x, adj, return_attn=True)
        else:
            msg = self.kernel(x, adj, return_attn=False)
            attn = None
        x = self.norm1(x + self.dropout(msg))
        x = self.norm2(x + self.dropout(self.ffn(x)))
        if return_attn:
            return x, attn
        return x


class DGNAgent(nn.Module):
    """共享参数的 recurrent DGN agent。"""

    def __init__(
        self,
        input_dim: int,
        n_actions: int,
        n_agents: int,
        encoder_dim: int,
        rnn_hidden_dim: int,
        embed_dim: int,
        n_heads: int,
        n_graph_layers: int,
        q_hidden_dim: int,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.n_actions = n_actions
        self.n_agents = n_agents
        self.rnn_hidden_dim = rnn_hidden_dim
        self.embed_dim = embed_dim
        self.n_graph_layers = n_graph_layers

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, encoder_dim),
            nn.ReLU(inplace=True),
        )
        self.rnn = nn.GRUCell(encoder_dim, rnn_hidden_dim)
        self.to_graph = nn.Sequential(
            nn.Linear(rnn_hidden_dim, embed_dim),
            nn.ReLU(inplace=True),
        )
        self.graph_layers = nn.ModuleList(
            [DGNLayer(embed_dim, n_heads, dropout) for _ in range(n_graph_layers)]
        )
        # DenseNet-style: Q network 使用 encoder 表示 + 每一层图卷积输出
        q_in_dim = embed_dim * (n_graph_layers + 1)
        self.q_net = nn.Sequential(
            nn.Linear(q_in_dim, q_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(q_hidden_dim, n_actions),
        )

    def init_hidden(self, batch_size: int, device: th.device) -> th.Tensor:
        return th.zeros(batch_size, self.n_agents, self.rnn_hidden_dim, device=device)

    def forward_step(
        self,
        inputs: th.Tensor,           # [B, A, input_dim]
        hidden: th.Tensor,           # [B, A, rnn_hidden_dim]
        adj: th.Tensor,              # [B, A, A]
        return_attention: bool = False,
    ):
        B, A, _ = inputs.shape
        enc = self.encoder(inputs.reshape(B * A, -1))
        h = self.rnn(enc, hidden.reshape(B * A, -1)).view(B, A, self.rnn_hidden_dim)
        z = self.to_graph(h)

        q_inputs = [z]
        attentions = []
        x = z
        for layer in self.graph_layers:
            if return_attention:
                x, attn = layer(x, adj, return_attn=True)
                attentions.append(attn)
            else:
                x = layer(x, adj, return_attn=False)
            q_inputs.append(x)
        q = self.q_net(th.cat(q_inputs, dim=-1))
        if return_attention:
            return q, h, attentions
        return q, h

    def forward_sequence(
        self,
        inputs_seq: th.Tensor,       # [B, T, A, input_dim]
        obs_seq: th.Tensor,          # [B, T, A, obs_dim], only for graph construction
        hidden: Optional[th.Tensor],
        config: DGNConfig,
        return_attention: bool = False,
    ):
        B, T, A, _ = inputs_seq.shape
        if hidden is None:
            hidden = self.init_hidden(B, inputs_seq.device)
        qs = []
        attn_by_t = []
        h = hidden
        for t in range(T):
            adj = build_adjacency_matrix(
                obs_seq[:, t],
                graph_mode=config.graph_mode,
                top_k=config.top_k_neighbors,
                mask_dead_agents=config.mask_dead_agents_in_graph,
            )
            if return_attention:
                q, h, attns = self.forward_step(inputs_seq[:, t], h, adj, return_attention=True)
                attn_by_t.append(attns)
            else:
                q, h = self.forward_step(inputs_seq[:, t], h, adj, return_attention=False)
            qs.append(q)
        q_seq = th.stack(qs, dim=1)
        if return_attention:
            return q_seq, h, attn_by_t
        return q_seq, h


class EpisodeBatch:
    def __init__(self, batch_size: int, max_seq_length: int, n_agents: int, n_actions: int,
                 obs_shape: int, state_shape: int, device: th.device):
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


class ReplayBuffer:
    def __init__(self, capacity: int):
        self.capacity = int(capacity)
        self.episodes: List[EpisodeBatch] = []

    def insert(self, ep: EpisodeBatch):
        # 存 CPU，避免大 replay buffer 占满显存；sample 后再搬到 device
        ep_cpu = EpisodeBatch(
            ep.batch_size, ep.max_seq_length,
            ep.data["obs"].shape[2], ep.data["avail_actions"].shape[3],
            ep.data["obs"].shape[3], ep.data["state"].shape[2],
            th.device("cpu"),
        )
        for k, v in ep.data.items():
            ep_cpu.data[k].copy_(v.detach().cpu())
        for b in range(ep.batch_size):
            one = EpisodeBatch(1, ep.max_seq_length, ep.data["obs"].shape[2], ep.data["avail_actions"].shape[3],
                               ep.data["obs"].shape[3], ep.data["state"].shape[2], th.device("cpu"))
            for k in ep_cpu.data:
                one.data[k][0].copy_(ep_cpu.data[k][b])
            self.episodes.append(one)
        if len(self.episodes) > self.capacity:
            self.episodes = self.episodes[-self.capacity:]

    def can_sample(self, batch_size: int) -> bool:
        return len(self.episodes) >= batch_size

    def sample(self, batch_size: int, device: th.device) -> EpisodeBatch:
        eps = random.sample(self.episodes, batch_size)
        b0 = eps[0]
        out = EpisodeBatch(
            batch_size, b0.max_seq_length,
            b0.data["obs"].shape[2], b0.data["avail_actions"].shape[3],
            b0.data["obs"].shape[3], b0.data["state"].shape[2], device,
        )
        for i, ep in enumerate(eps):
            for k, v in ep.data.items():
                out.data[k][i].copy_(v[0].to(device))
        return out


class DGNMAC:
    def __init__(self, agent: DGNAgent, config: DGNConfig, n_agents: int, n_actions: int,
                 obs_shape: int, device: th.device):
        self.agent = agent
        self.config = config
        self.n_agents = n_agents
        self.n_actions = n_actions
        self.obs_shape = obs_shape
        self.device = device
        self.hidden_states: Optional[th.Tensor] = None

    def init_hidden(self, batch_size: int):
        self.hidden_states = self.agent.init_hidden(batch_size, self.device)

    def build_inputs_from_tensors(self, obs: th.Tensor, last_actions_onehot: th.Tensor) -> th.Tensor:
        B, A, _ = obs.shape
        parts = [obs]
        if self.config.obs_last_action:
            parts.append(last_actions_onehot)
        if self.config.obs_agent_id:
            eye = th.eye(A, device=obs.device).unsqueeze(0).expand(B, -1, -1)
            parts.append(eye)
        return th.cat(parts, dim=-1)

    def build_inputs_seq(self, batch: EpisodeBatch) -> th.Tensor:
        obs = batch["obs"]
        B, Tp1, A, _ = obs.shape
        last_actions = th.zeros(B, Tp1, A, self.n_actions, device=obs.device)
        last_actions[:, 1:] = batch["actions_onehot"][:, :-1]
        parts = [obs]
        if self.config.obs_last_action:
            parts.append(last_actions)
        if self.config.obs_agent_id:
            eye = th.eye(A, device=obs.device).view(1, 1, A, A).expand(B, Tp1, -1, -1)
            parts.append(eye)
        return th.cat(parts, dim=-1)

    def select_actions(self, batch: EpisodeBatch, t: int, t_env: int, bs: List[int],
                       test_mode: bool, epsilon_schedule: Optional[EpsilonSchedule]) -> th.Tensor:
        if self.hidden_states is None or self.hidden_states.shape[0] != batch.batch_size:
            self.init_hidden(batch.batch_size)

        obs = batch["obs"][bs, t]
        avail = batch["avail_actions"][bs, t]
        if t == 0:
            last_actions = th.zeros(len(bs), self.n_agents, self.n_actions, device=self.device)
        else:
            last_actions = batch["actions_onehot"][bs, t - 1]
        inputs = self.build_inputs_from_tensors(obs, last_actions)
        hidden = self.hidden_states[bs]
        adj = build_adjacency_matrix(
            obs,
            graph_mode=self.config.graph_mode,
            top_k=self.config.top_k_neighbors,
            mask_dead_agents=self.config.mask_dead_agents_in_graph,
        )
        with th.no_grad():
            q, next_h = self.agent.forward_step(inputs, hidden, adj, return_attention=False)
            self.hidden_states[bs] = next_h.detach()
            q = _mask_q_by_avail(q, avail)
            greedy = q.argmax(dim=-1)
            if test_mode and self.config.test_greedy:
                return greedy
            eps = epsilon_schedule.value(t_env) if epsilon_schedule is not None else 0.0
            random_actions = _sample_legal_random_actions(avail)
            explore = (th.rand(greedy.shape, device=self.device) < eps)
            return th.where(explore, random_actions, greedy)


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
    """尽量传入 reward_scale 等参数；若当前 PyMARL2 env 不接受，自动回退。"""
    try:
        return env_fn(**env_args)
    except TypeError:
        sig = inspect.signature(env_fn)
        allowed = {k: v for k, v in env_args.items() if k in sig.parameters}
        return env_fn(**allowed)


def _sc2_env_worker(remote, env_fn_wrapped: _CloudpickleWrapper, env_args: Dict) -> None:
    env = _safe_make_env(env_fn_wrapped.x, env_args)
    while True:
        cmd, data = remote.recv()
        if cmd == "step":
            reward, terminated, info = env.step(data)
            remote.send({
                "obs": env.get_obs(),
                "state": env.get_state(),
                "avail_actions": env.get_avail_actions(),
                "reward": reward,
                "terminated": terminated,
                "info": info,
            })
        elif cmd == "reset":
            env.reset()
            remote.send({
                "obs": env.get_obs(),
                "state": env.get_state(),
                "avail_actions": env.get_avail_actions(),
            })
        elif cmd == "get_env_info":
            remote.send({
                "n_agents": env.n_agents,
                "n_actions": env.n_actions,
                "obs_shape": env.get_obs_size(),
                "state_shape": env.get_state_size(),
                "episode_limit": env.episode_limit,
            })
        elif cmd == "close":
            env.close()
            remote.close()
            break
        else:
            raise NotImplementedError(cmd)


class ParallelSC2Pool:
    def __init__(self, config: DGNConfig, env_fn, env_args: Dict):
        self.config = config
        self.n_run = config.batch_size_run
        self.parent_conns, self.worker_conns = zip(*[Pipe() for _ in range(self.n_run)])
        env_fn_wrapped = _CloudpickleWrapper(env_fn)
        self.ps = [Process(target=_sc2_env_worker, args=(conn, env_fn_wrapped, env_args))
                   for conn in self.worker_conns]
        for p in self.ps:
            p.daemon = True
            p.start()
        self.parent_conns[0].send(("get_env_info", None))
        self.env_info = self.parent_conns[0].recv()

    def close(self):
        for conn in self.parent_conns:
            try:
                conn.send(("close", None))
            except Exception:
                pass
        for p in self.ps:
            p.join(timeout=2)


def _to_tensor(data, device: th.device) -> th.Tensor:
    if isinstance(data, (list, tuple)):
        arr = np.stack(data, axis=0)
    else:
        arr = np.asarray(data)
    return th.as_tensor(arr, dtype=th.float32, device=device)


def collect_parallel_rollout(mac: DGNMAC, pool: ParallelSC2Pool, episode_limit: int,
                             obs_shape: int, state_shape: int, n_agents: int, n_actions: int,
                             device: th.device, t_env: int, epsilon_schedule: Optional[EpsilonSchedule],
                             test_mode: bool = False) -> Tuple[EpisodeBatch, List[float], int, List[Dict]]:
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
        alive_envs = [i for i, done in enumerate(terminated) if not done]
        if not alive_envs:
            break

        actions = mac.select_actions(batch, t, t_env, alive_envs, test_mode, epsilon_schedule)
        for j, b in enumerate(alive_envs):
            batch.data["actions"][b, t] = actions[j].view(n_agents, 1)
            batch.data["actions_onehot"][b, t] = F.one_hot(actions[j].long(), num_classes=n_actions).float()

        for j, b in enumerate(alive_envs):
            pool.parent_conns[b].send(("step", actions[j].detach().cpu().numpy().astype(np.int64).tolist()))

        for b in alive_envs:
            data = pool.parent_conns[b].recv()
            info = data.get("info", {}) or {}
            infos[b] = info
            reward = float(data["reward"])
            env_terminated = bool(data["terminated"])
            timeout = bool(info.get("episode_limit", False))

            batch.data["reward"][b, t, 0] = reward
            batch.data["terminated"][b, t, 0] = 1.0 if (env_terminated and not timeout) else 0.0
            returns[b] += reward
            n_env_steps += 1

            # 关键：无论是否 terminal，都保存 t+1 的 obs/state/avail，供 bootstrap 或 mask 使用。
            if t + 1 <= episode_limit:
                batch.data["obs"][b, t + 1] = _to_tensor(data["obs"], device)
                batch.data["state"][b, t + 1] = _to_tensor(data["state"], device)
                batch.data["avail_actions"][b, t + 1] = _to_tensor(data["avail_actions"], device)
                if not env_terminated:
                    batch.data["filled"][b, t + 1, 0] = 1.0

            if env_terminated:
                terminated[b] = True

        t += 1

    return batch, returns, n_env_steps, infos


class DGNLearner:
    def __init__(self, mac: DGNMAC, config: DGNConfig, device: th.device):
        self.mac = mac
        self.config = config
        self.device = device
        if config.optim.lower() == "adam":
            self.optimiser = Adam(mac.agent.parameters(), lr=config.lr)
        elif config.optim.lower() == "rmsprop":
            self.optimiser = RMSprop(mac.agent.parameters(), lr=config.lr, alpha=0.99, eps=1e-5)
        else:
            raise ValueError(config.optim)

        self.target_agent = DGNAgent(
            input_dim=mac.agent.input_dim,
            n_actions=mac.n_actions,
            n_agents=mac.n_agents,
            encoder_dim=config.encoder_dim,
            rnn_hidden_dim=config.rnn_hidden_dim,
            embed_dim=config.embed_dim,
            n_heads=config.n_heads,
            n_graph_layers=config.n_graph_layers,
            q_hidden_dim=config.q_hidden_dim,
            dropout=config.dropout,
        ).to(device)
        self.target_agent.load_state_dict(mac.agent.state_dict())
        self.train_steps = 0
        self.last_target_update = 0

    def _compute_kl_loss(self, attn_by_t: List[List[th.Tensor]], mask: th.Tensor, terminated: th.Tensor) -> th.Tensor:
        # attn_by_t[t][layer] = [B, H, A, A]
        if len(attn_by_t) < 2:
            return th.tensor(0.0, device=self.device)
        layer_idx = self.config.kl_layer
        n_layers = len(attn_by_t[0])
        if layer_idx < 0:
            layer_idx = n_layers + layer_idx
        layer_idx = max(0, min(layer_idx, n_layers - 1))

        losses = []
        trans_mask = (mask[:, :, 0] * (1.0 - terminated[:, :, 0])).float()  # [B, T]
        for t in range(len(attn_by_t) - 1):
            p = attn_by_t[t][layer_idx].clamp_min(1e-8)
            q = attn_by_t[t + 1][layer_idx].detach().clamp_min(1e-8)
            kl = (p * (p.log() - q.log())).sum(dim=-1).mean(dim=(1, 2))  # [B]
            losses.append(kl * trans_mask[:, t])
        stacked = th.stack(losses, dim=1)
        denom = trans_mask.sum().clamp_min(1.0)
        return stacked.sum() / denom

    def train(self, batch: EpisodeBatch, t_env: int) -> Dict[str, float]:
        rewards = batch["reward"][:, :-1]                         # [B, T, 1]
        actions = batch["actions"][:, :-1]                        # [B, T, A, 1]
        terminated = batch["terminated"][:, :-1].float()          # [B, T, 1]
        filled = batch["filled"][:, :-1].float()                  # [B, T, 1]
        avail_next = batch["avail_actions"][:, 1:]                # [B, T, A, U]

        # episode 结束之后的 padding transition 不参与训练
        mask = filled.clone()
        mask[:, 1:] = mask[:, 1:] * (1.0 - terminated[:, :-1])

        inputs_seq = self.mac.build_inputs_seq(batch)              # [B, T+1, A, input]
        obs_seq = batch["obs"]                                    # [B, T+1, A, obs]
        B, Tp1, A, _ = obs_seq.shape
        T = Tp1 - 1

        if self.config.use_kl_regularization:
            q_all, _, attn_by_t = self.mac.agent.forward_sequence(
                inputs_seq, obs_seq, hidden=None, config=self.config, return_attention=True,
            )
        else:
            q_all, _ = self.mac.agent.forward_sequence(
                inputs_seq, obs_seq, hidden=None, config=self.config, return_attention=False,
            )
            attn_by_t = None
        q = q_all[:, :-1]                                          # [B, T, A, U]
        chosen_q = q.gather(3, actions).squeeze(-1)                # [B, T, A]

        with th.no_grad():
            target_q_all, _ = self.target_agent.forward_sequence(
                inputs_seq, obs_seq, hidden=None, config=self.config, return_attention=False
            )
            target_next_q = target_q_all[:, 1:]                    # [B, T, A, U]
            target_next_q = _mask_q_by_avail(target_next_q, avail_next)

            if self.config.double_q:
                live_next_q = _mask_q_by_avail(q_all[:, 1:], avail_next)
                next_actions = live_next_q.argmax(dim=-1, keepdim=True)
                max_next_q = target_next_q.gather(3, next_actions).squeeze(-1)
            else:
                max_next_q = target_next_q.max(dim=-1)[0]

            if self.config.td_loss_mode == "vdn":
                # VDN-style joint TD target for shared team reward.
                # 这比把同一个全局 reward 复制给每个 agent 做独立 TD loss 更适合 SMAC。
                # Mask 掉已死亡 agent 的 utility（avail_actions 全为 0 表示死亡）
                alive_mask = (avail_next.sum(dim=-1, keepdim=True) > 0).float()  # [B, T, A, 1]
                joint_next_q = (max_next_q * alive_mask.squeeze(-1)).sum(dim=2, keepdim=True)  # [B, T, 1]
                targets = rewards + self.config.gamma * (1.0 - terminated) * joint_next_q
            elif self.config.td_loss_mode == "per_agent":
                targets = rewards.expand(-1, -1, A) + self.config.gamma * (1.0 - terminated.expand(-1, -1, A)) * max_next_q
            else:
                raise ValueError(f"Unknown td_loss_mode={self.config.td_loss_mode}")

        if self.config.td_loss_mode == "vdn":
            # Mask 掉当前时间步已死亡 agent 的 utility
            avail_curr = batch["avail_actions"][:, :-1]            # [B, T, A, U]
            alive_mask_curr = (avail_curr.sum(dim=-1, keepdim=True) > 0).float()  # [B, T, A, 1]
            chosen_joint_q = (chosen_q * alive_mask_curr.squeeze(-1)).sum(dim=2, keepdim=True)  # [B, T, 1]
            td_error = chosen_joint_q - targets                    # [B, T, 1]
            loss_mask = mask                                      # [B, T, 1]
        else:
            td_error = chosen_q - targets                         # [B, T, A]
            loss_mask = mask.expand_as(td_error)

        td_loss = ((td_error * loss_mask) ** 2).sum() / loss_mask.sum().clamp_min(1.0)

        kl_loss = th.tensor(0.0, device=self.device)
        if self.config.use_kl_regularization:
            kl_loss = self._compute_kl_loss(attn_by_t, mask, terminated)
        loss = td_loss + self.config.kl_coefficient * kl_loss

        self.optimiser.zero_grad()
        loss.backward()
        grad_norm = th.nn.utils.clip_grad_norm_(self.mac.agent.parameters(), self.config.grad_norm_clip)
        self.optimiser.step()

        self.train_steps += 1
        if self.train_steps - self.last_target_update >= self.config.target_update_interval:
            self.target_agent.load_state_dict(self.mac.agent.state_dict())
            self.last_target_update = self.train_steps

        denom = loss_mask.sum().clamp_min(1.0)
        if self.config.td_loss_mode == "vdn":
            q_taken_log = (chosen_joint_q * loss_mask).sum() / denom
            target_log = (targets * loss_mask).sum() / denom
        else:
            q_taken_log = (chosen_q * loss_mask).sum() / denom
            target_log = (targets * loss_mask).sum() / denom

        return {
            "loss": float(loss.item()),
            "td_loss": float(td_loss.item()),
            "kl_loss": float(kl_loss.item()),
            "grad_norm": float(grad_norm.item() if isinstance(grad_norm, th.Tensor) else grad_norm),
            "q_taken_mean": float(q_taken_log.item()),
            "target_mean": float(target_log.item()),
            "td_error_abs": float((td_error.abs() * loss_mask).sum().item() / denom.item()),
        }


def evaluate(mac: DGNMAC, pool: ParallelSC2Pool, episode_limit: int, obs_shape: int,
             state_shape: int, n_agents: int, n_actions: int, n_episodes: int,
             device: th.device) -> Dict[str, float]:
    mac.agent.eval()
    all_returns: List[float] = []
    all_infos: List[Dict] = []
    with th.no_grad():
        while len(all_returns) < n_episodes:
            _, returns, _, infos = collect_parallel_rollout(
                mac, pool, episode_limit, obs_shape, state_shape, n_agents, n_actions,
                device, t_env=0, epsilon_schedule=None, test_mode=True,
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


def make_env_args(config: DGNConfig) -> Dict:
    return {
        "map_name": config.map_name,
        "difficulty": config.difficulty,
        "step_mul": config.step_mul,
        "seed": config.seed,
        "reward_only_positive": config.reward_only_positive,
        "reward_scale": config.reward_scale,
        "reward_scale_rate": config.reward_scale_rate,
    }


def train(config: DGNConfig):
    random.seed(config.seed)
    np.random.seed(config.seed)
    th.manual_seed(config.seed)
    if th.cuda.is_available():
        th.cuda.manual_seed_all(config.seed)

    device = th.device("cuda" if th.cuda.is_available() and config.use_cuda and config.device == "cuda" else "cpu")
    print(f"[clean_dgn_fixed] device={device}")

    log_dir = os.path.join(_REPO_ROOT, "results", "tb_logs", f"dgn_fixed_{config.map_name}_seed{config.seed}_{int(time.time())}")
    os.makedirs(log_dir, exist_ok=True)
    writer = SummaryWriter(log_dir)

    env_fn = ENV_REGISTRY["sc2"]
    env_args = make_env_args(config)
    temp_env = _safe_make_env(env_fn, env_args)
    n_agents = temp_env.n_agents
    n_actions = temp_env.n_actions
    obs_shape = temp_env.get_obs_size()
    state_shape = temp_env.get_state_size()
    episode_limit = temp_env.episode_limit
    temp_env.close()

    print(f"[clean_dgn_fixed] map={config.map_name}, n_agents={n_agents}, n_actions={n_actions}, obs={obs_shape}, state={state_shape}, limit={episode_limit}")
    print(f"[clean_dgn_fixed] graph={config.graph_mode}, recurrent=True, last_action={config.obs_last_action}, agent_id={config.obs_agent_id}, kl={config.use_kl_regularization}")
    print(f"[clean_dgn_fixed] batch_size_run={config.batch_size_run}, train_steps_per_rollout={config.train_steps_per_rollout}, batch_size={config.batch_size}, target_update_interval={config.target_update_interval}, td_loss_mode={config.td_loss_mode}")

    input_dim = obs_shape
    if config.obs_last_action:
        input_dim += n_actions
    if config.obs_agent_id:
        input_dim += n_agents

    agent = DGNAgent(
        input_dim=input_dim,
        n_actions=n_actions,
        n_agents=n_agents,
        encoder_dim=config.encoder_dim,
        rnn_hidden_dim=config.rnn_hidden_dim,
        embed_dim=config.embed_dim,
        n_heads=config.n_heads,
        n_graph_layers=config.n_graph_layers,
        q_hidden_dim=config.q_hidden_dim,
        dropout=config.dropout,
    ).to(device)
    mac = DGNMAC(agent, config, n_agents, n_actions, obs_shape, device)
    learner = DGNLearner(mac, config, device)
    pool = ParallelSC2Pool(config, env_fn, env_args)
    buffer = ReplayBuffer(config.buffer_size)
    eps_schedule = EpsilonSchedule(config.epsilon_start, config.epsilon_finish, config.epsilon_anneal_time)

    t_env = 0
    episode_num = 0
    last_test_t = -config.test_interval
    last_log_t = 0
    last_save_t = 0
    last_train_log: Dict[str, float] = {}

    try:
        while t_env < config.t_max:
            batch, returns, n_steps, infos = collect_parallel_rollout(
                mac, pool, episode_limit, obs_shape, state_shape, n_agents, n_actions,
                device, t_env, eps_schedule, test_mode=False,
            )
            t_env += n_steps
            episode_num += len(returns)
            buffer.insert(batch)

            if buffer.can_sample(config.batch_size):
                for _ in range(config.train_steps_per_rollout):
                    sample = buffer.sample(config.batch_size, device)
                    last_train_log = learner.train(sample, t_env)

            if t_env - last_log_t >= config.log_interval:
                train_return_mean = float(np.mean(returns))
                train_win_rate = float(np.mean([1.0 if info.get("battle_won", False) else 0.0 for info in infos]))
                writer.add_scalar("train/return_mean", train_return_mean, t_env)
                writer.add_scalar("train/win_rate", train_win_rate, t_env)
                writer.add_scalar("train/epsilon", eps_schedule.value(t_env), t_env)
                for k, v in last_train_log.items():
                    writer.add_scalar(f"train/{k}", v, t_env)
                last_log_t = t_env

            if t_env - last_test_t >= config.test_interval:
                stats = evaluate(mac, pool, episode_limit, obs_shape, state_shape, n_agents, n_actions,
                                 config.test_nepisode, device)
                writer.add_scalar("test/win_rate", stats["test_win_rate"], t_env)
                writer.add_scalar("test/return_mean", stats["test_return_mean"], t_env)
                writer.add_scalar("test/return_std", stats["test_return_std"], t_env)
                print(
                    f"[t={t_env:8d}] eps={eps_schedule.value(t_env):.3f} "
                    f"test_win={stats['test_win_rate']:.3f} test_ret={stats['test_return_mean']:.2f} "
                    f"last_train_ret={np.mean(returns):.2f} episodes={episode_num} "
                    f"loss={last_train_log.get('loss', 0.0):.4f}"
                )
                last_test_t = t_env

            if config.save_model and t_env - last_save_t >= config.save_model_interval:
                save_dir = os.path.join(log_dir, "models", f"t_{t_env}")
                os.makedirs(save_dir, exist_ok=True)
                th.save(mac.agent.state_dict(), os.path.join(save_dir, "agent.pt"))
                last_save_t = t_env

    finally:
        if config.save_model:
            save_dir = os.path.join(log_dir, "models", "final")
            os.makedirs(save_dir, exist_ok=True)
            th.save(mac.agent.state_dict(), os.path.join(save_dir, "agent.pt"))
        pool.close()
        writer.close()
        print("[clean_dgn_fixed] finished")


def parse_args() -> DGNConfig:
    p = argparse.ArgumentParser(description="Fixed clean DGN/DRQN-DGN on SMAC/SMACv2")
    p.add_argument("--map", default="2s3z")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--t-max", type=int, default=None)
    p.add_argument("--buffer-size", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--batch-size-run", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--train-steps-per-rollout", type=int, default=None, help="每个并行 rollout 后做多少次 learner 更新；默认 8，避免 batch_size_run=8 时严重欠训练")
    p.add_argument("--td-loss-mode", choices=["vdn", "per_agent"], default=None, help="SMAC 全局团队奖励默认用 vdn；若想复现原 DGN per-agent TD，可设 per_agent")
    p.add_argument("--target-update-interval", type=int, default=None)
    p.add_argument("--epsilon-anneal-time", type=int, default=None)
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--no-cuda", action="store_true")
    p.add_argument("--optim", choices=["adam", "rmsprop"], default=None)
    p.add_argument("--graph-mode", choices=["full", "topk"], default=None)
    p.add_argument("--top-k-neighbors", type=int, default=None)
    p.add_argument("--use-kl", action="store_true")
    p.add_argument("--kl-coefficient", type=float, default=None)
    p.add_argument("--save-model", action="store_true")
    args = p.parse_args()

    cfg = DGNConfig(map_name=args.map, seed=args.seed, device=args.device)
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
    if args.train_steps_per_rollout is not None:
        cfg.train_steps_per_rollout = args.train_steps_per_rollout
    if args.target_update_interval is not None:
        cfg.target_update_interval = args.target_update_interval
    if args.td_loss_mode is not None:
        cfg.td_loss_mode = args.td_loss_mode
    if args.epsilon_anneal_time is not None:
        cfg.epsilon_anneal_time = args.epsilon_anneal_time
    if args.optim is not None:
        cfg.optim = args.optim
    if args.graph_mode is not None:
        cfg.graph_mode = args.graph_mode
    if args.top_k_neighbors is not None:
        cfg.top_k_neighbors = args.top_k_neighbors
    if args.use_kl:
        cfg.use_kl_regularization = True
    if args.kl_coefficient is not None:
        cfg.kl_coefficient = args.kl_coefficient
    if args.no_cuda:
        cfg.use_cuda = False
    if args.save_model:
        cfg.save_model = True
    return cfg


if __name__ == "__main__":
    train(parse_args())
