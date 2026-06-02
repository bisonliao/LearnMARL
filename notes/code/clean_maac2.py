#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
clean_maac2.py - single-file MAAC on Multi-Agent Particle Environments (MPE).

This file intentionally tracks the original MAAC implementation under MAAC/:
  - independent discrete policies, one policy network per MPE agent;
  - centralized attention critic with one Q head per agent;
  - MAAC/COMA-style counterfactual baseline for discrete policies;
  - transition replay buffer, not episode replay;
  - target policies and target critic updated by Polyak averaging.

The reason this file exists separately from clean_maac.py:
  clean_maac.py adapts MAAC to SMAC, whose team reward, partial observability,
  available-action masks, and recurrent actor make the implementation depart
  from the MPE reference. This file keeps the environment and algorithm close
  to the official MPE MAAC code so it is easier to debug MAAC itself.

Run from repository root, for example:
  python clean/clean_maac2.py --env-id simple_spread --n-episodes 50000
  python clean/clean_maac2.py --env-id simple_reference --device cuda
"""

from __future__ import annotations

import argparse
import importlib
import inspect
import os
import random
import sys
import time
from dataclasses import dataclass
from itertools import chain
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch as th
import torch.nn as nn
import torch.nn.functional as F
import gym.spaces as gym_spaces
from gym.spaces import Box, Discrete
from torch.optim import Adam
from torch.utils.tensorboard import SummaryWriter


_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_MAAC_ROOT = os.path.join(_REPO_ROOT, "MAAC")
os.environ.setdefault("SUPPRESS_MA_PROMPT", "1")
if not hasattr(gym_spaces, "prng"):
    # Old multiagent-particle-envs imports gym.spaces.prng, removed in newer gym.
    # It only uses prng.np_random.rand(...), so numpy.random is sufficient here.
    class _GymPrngCompat:
        np_random = np.random

    gym_spaces.prng = _GymPrngCompat()
if _MAAC_ROOT not in sys.path:
    # Enables fallback import of MAAC/envs/mpe_scenarios for custom scenarios.
    sys.path.insert(0, _MAAC_ROOT)


@dataclass
class MAAC2Config:
    """Configuration for MPE MAAC training.

    Parameters:
      env_id: MPE scenario name, e.g. simple_spread, simple_reference.
      n_rollout_threads: number of independent MPE envs stepped synchronously.
      n_episodes/episode_length: total training episodes and fixed MPE horizon.
      terminal_on_episode_end: treat the fixed MPE horizon as terminal in replay.
      buffer_length/batch_size: transition replay capacity and sample size.
      steps_per_update/num_updates: update cadence, matching MAAC/main.py.
      pol_hidden_dim/critic_hidden_dim/attend_heads: network sizes.
      gamma/tau/pi_lr/q_lr/reward_scale: MAAC/SAC optimization hyperparameters.
      explore_eps_*: rollout-time epsilon randomization to prevent early policy collapse.
      norm_rews: whether ReplayBuffer normalizes rewards when sampling.
      device/use_cuda: training device control.
      log_interval/test_interval/test_episodes: logging and deterministic eval.
      success_metric: auto-detected MPE task metric, or an explicit metric name.
      success_distance: distance threshold used by navigation-style success.
      success_require_no_collision: whether success also requires zero collisions.
      save_model/save_interval: optional checkpointing.
    """

    env_id: str = "simple_spread"
    n_rollout_threads: int = 12
    n_episodes: int = 50_000
    episode_length: int = 25
    terminal_on_episode_end: bool = True

    buffer_length: int = 1_000_000
    batch_size: int = 1024
    steps_per_update: int = 100
    num_updates: int = 4
    norm_rews: bool = True

    pol_hidden_dim: int = 128
    critic_hidden_dim: int = 128
    attend_heads: int = 4
    norm_in: bool = True

    gamma: float = 0.99
    tau: float = 0.001
    pi_lr: float = 1e-3
    q_lr: float = 1e-3
    critic_weight_decay: float = 1e-3
    reward_scale: float = 100.0
    soft: bool = True
    explore_eps_start: float = 0.30
    explore_eps_final: float = 0.10
    explore_eps_anneal_steps: int = 2_000_000

    seed: int = 1
    device: str = "cuda"
    use_cuda: bool = True

    log_interval: int = 100
    test_interval: int = 1000
    test_episodes: int = 24
    success_metric: str = "auto"
    success_distance: float = 0.1
    success_require_no_collision: bool = False
    save_model: bool = False
    save_interval: int = 5000


def soft_update(target: nn.Module, source: nn.Module, tau: float) -> None:
    """Polyak update target parameters toward source parameters."""
    with th.no_grad():
        for target_param, param in zip(target.parameters(), source.parameters()):
            target_param.data.mul_(1.0 - tau).add_(param.data, alpha=tau)


def hard_update(target: nn.Module, source: nn.Module) -> None:
    """Copy source parameters into target."""
    target.load_state_dict(source.state_dict())


def disable_gradients(module: nn.Module) -> None:
    """Temporarily prevent a module from accumulating gradients."""
    for p in module.parameters():
        p.requires_grad_(False)


def enable_gradients(module: nn.Module) -> None:
    """Re-enable gradients after disable_gradients."""
    for p in module.parameters():
        p.requires_grad_(True)


def onehot_from_logits(logits: th.Tensor, eps: float = 0.0, dim: int = 1) -> th.Tensor:
    """Return one-hot argmax actions with optional epsilon-greedy noise."""
    argmax_acs = (logits == logits.max(dim, keepdim=True)[0]).float()
    if eps == 0.0:
        return argmax_acs
    rand_idxs = np.random.choice(range(logits.shape[dim]), size=logits.shape[0])
    rand_acs = th.eye(logits.shape[dim], device=logits.device)[rand_idxs]
    choose_rand = th.rand(logits.shape[0], device=logits.device) < eps
    return th.where(choose_rand.view(-1, 1), rand_acs, argmax_acs)


def categorical_sample(probs: th.Tensor) -> Tuple[th.Tensor, th.Tensor]:
    """Sample one-hot actions from a categorical probability tensor."""
    int_acs = th.multinomial(probs, 1)
    acs = th.zeros_like(probs).scatter_(1, int_acs, 1.0)
    return int_acs, acs


class BasePolicy(nn.Module):
    """MLP policy base, copied conceptually from MAAC/utils/policies.py."""

    def __init__(
        self,
        input_dim: int,
        out_dim: int,
        hidden_dim: int = 64,
        norm_in: bool = True,
        onehot_dim: int = 0,
    ):
        """Build a two-hidden-layer MLP policy."""
        super().__init__()
        self.in_fn = nn.BatchNorm1d(input_dim, affine=False) if norm_in else nn.Identity()
        self.fc1 = nn.Linear(input_dim + onehot_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, out_dim)

    def forward(self, x):
        """Forward pass; x may optionally be (obs, onehot_label)."""
        onehot = None
        if isinstance(x, tuple):
            x, onehot = x
        inp = self.in_fn(x)
        if onehot is not None:
            inp = th.cat((onehot, inp), dim=1)
        h1 = F.leaky_relu(self.fc1(inp))
        h2 = F.leaky_relu(self.fc2(h1))
        return self.fc3(h2)


class DiscretePolicy(BasePolicy):
    """Discrete stochastic policy used by each MPE agent."""

    def forward(
        self,
        obs: th.Tensor,
        sample: bool = True,
        return_all_probs: bool = False,
        return_log_pi: bool = False,
        regularize: bool = False,
        return_entropy: bool = False,
    ):
        """Return a one-hot action and optional MAAC training quantities."""
        logits = super().forward(obs)
        probs = F.softmax(logits, dim=1)
        if sample:
            int_act, act = categorical_sample(probs)
        else:
            act = onehot_from_logits(probs)
            int_act = act.max(dim=1, keepdim=True)[1]

        rets = [act]
        if return_log_pi or return_entropy:
            log_probs = F.log_softmax(logits, dim=1)
        if return_all_probs:
            rets.append(probs)
        if return_log_pi:
            rets.append(log_probs.gather(1, int_act))
        if regularize:
            rets.append([(logits ** 2).mean()])
        if return_entropy:
            rets.append(-(log_probs * probs).sum(1).mean())
        return rets[0] if len(rets) == 1 else tuple(rets)


class AttentionAgent:
    """One MPE agent: online policy, target policy, and policy optimizer."""

    def __init__(
        self,
        num_in_pol: int,
        num_out_pol: int,
        hidden_dim: int = 64,
        lr: float = 1e-3,
        norm_in: bool = True,
        onehot_dim: int = 0,
    ):
        """Initialize online and target discrete policies."""
        self.policy = DiscretePolicy(
            num_in_pol, num_out_pol, hidden_dim=hidden_dim, norm_in=norm_in, onehot_dim=onehot_dim
        )
        self.target_policy = DiscretePolicy(
            num_in_pol, num_out_pol, hidden_dim=hidden_dim, norm_in=norm_in, onehot_dim=onehot_dim
        )
        hard_update(self.target_policy, self.policy)
        self.policy_optimizer = Adam(self.policy.parameters(), lr=lr)

    def step(self, obs: th.Tensor, explore: bool = False) -> th.Tensor:
        """Select a one-hot action for a batch of observations."""
        return self.policy(obs, sample=explore)


class AttentionCritic(nn.Module):
    """Official MAAC-style central attention critic for MPE transitions."""

    def __init__(
        self,
        sa_sizes: Sequence[Tuple[int, int]],
        hidden_dim: int = 128,
        norm_in: bool = True,
        attend_heads: int = 4,
    ):
        """Build one Q head per agent plus shared attention projections."""
        super().__init__()
        if hidden_dim % attend_heads != 0:
            raise ValueError("critic_hidden_dim must be divisible by attend_heads")
        self.sa_sizes = list(sa_sizes)
        self.nagents = len(sa_sizes)
        self.attend_heads = attend_heads

        self.critic_encoders = nn.ModuleList()
        self.critics = nn.ModuleList()
        self.state_encoders = nn.ModuleList()
        for sdim, adim in sa_sizes:
            encoder = nn.Sequential()
            if norm_in:
                encoder.add_module("enc_bn", nn.BatchNorm1d(sdim + adim, affine=False))
            encoder.add_module("enc_fc1", nn.Linear(sdim + adim, hidden_dim))
            encoder.add_module("enc_nl", nn.LeakyReLU())
            self.critic_encoders.append(encoder)

            critic = nn.Sequential()
            critic.add_module("critic_fc1", nn.Linear(2 * hidden_dim, hidden_dim))
            critic.add_module("critic_nl", nn.LeakyReLU())
            critic.add_module("critic_fc2", nn.Linear(hidden_dim, adim))
            self.critics.append(critic)

            state_encoder = nn.Sequential()
            if norm_in:
                state_encoder.add_module("s_enc_bn", nn.BatchNorm1d(sdim, affine=False))
            state_encoder.add_module("s_enc_fc1", nn.Linear(sdim, hidden_dim))
            state_encoder.add_module("s_enc_nl", nn.LeakyReLU())
            self.state_encoders.append(state_encoder)

        attend_dim = hidden_dim // attend_heads
        self.key_extractors = nn.ModuleList(
            [nn.Linear(hidden_dim, attend_dim, bias=False) for _ in range(attend_heads)]
        )
        self.selector_extractors = nn.ModuleList(
            [nn.Linear(hidden_dim, attend_dim, bias=False) for _ in range(attend_heads)]
        )
        self.value_extractors = nn.ModuleList(
            [nn.Sequential(nn.Linear(hidden_dim, attend_dim), nn.LeakyReLU()) for _ in range(attend_heads)]
        )
        self.shared_modules = [
            self.key_extractors,
            self.selector_extractors,
            self.value_extractors,
            self.critic_encoders,
        ]

    def shared_parameters(self) -> Iterable[nn.Parameter]:
        """Parameters whose gradients are accumulated across agent heads."""
        return chain(*[m.parameters() for m in self.shared_modules])

    def scale_shared_grads(self) -> None:
        """Match official MAAC: average shared-module gradients over agents."""
        for p in self.shared_parameters():
            if p.grad is not None:
                p.grad.data.mul_(1.0 / self.nagents)

    def forward(
        self,
        inps: Sequence[Tuple[th.Tensor, th.Tensor]],
        agents: Optional[Sequence[int]] = None,
        return_q: bool = True,
        return_all_q: bool = False,
        regularize: bool = False,
        return_attend: bool = False,
    ):
        """Compute Q_i for requested agents from [(obs_i, action_i), ...]."""
        if agents is None:
            agents = range(len(self.critic_encoders))
        states = [s for s, _ in inps]
        actions = [a for _, a in inps]
        encoder_inps = [th.cat((s, a), dim=1) for s, a in inps]

        sa_encodings = [encoder(inp) for encoder, inp in zip(self.critic_encoders, encoder_inps)]
        s_encodings = [self.state_encoders[a_i](states[a_i]) for a_i in agents]

        all_head_keys = [[k_ext(enc) for enc in sa_encodings] for k_ext in self.key_extractors]
        all_head_values = [[v_ext(enc) for enc in sa_encodings] for v_ext in self.value_extractors]
        all_head_selectors = [[sel_ext(enc) for enc in s_encodings] for sel_ext in self.selector_extractors]

        other_all_values: List[List[th.Tensor]] = [[] for _ in agents]
        all_attend_logits: List[List[th.Tensor]] = [[] for _ in agents]
        all_attend_probs: List[List[th.Tensor]] = [[] for _ in agents]

        for curr_keys, curr_values, curr_selectors in zip(
            all_head_keys, all_head_values, all_head_selectors
        ):
            for out_i, a_i, selector in zip(range(len(agents)), agents, curr_selectors):
                keys = [k for j, k in enumerate(curr_keys) if j != a_i]
                values = [v for j, v in enumerate(curr_values) if j != a_i]
                attend_logits = th.matmul(
                    selector.view(selector.shape[0], 1, -1), th.stack(keys).permute(1, 2, 0)
                )
                scaled_logits = attend_logits / np.sqrt(keys[0].shape[1])
                attend_weights = F.softmax(scaled_logits, dim=2)
                other_values = (th.stack(values).permute(1, 2, 0) * attend_weights).sum(dim=2)
                other_all_values[out_i].append(other_values)
                all_attend_logits[out_i].append(attend_logits)
                all_attend_probs[out_i].append(attend_weights)

        all_rets = []
        for out_i, a_i in enumerate(agents):
            agent_rets = []
            critic_in = th.cat((s_encodings[out_i], *other_all_values[out_i]), dim=1)
            all_q = self.critics[a_i](critic_in)
            int_acs = actions[a_i].max(dim=1, keepdim=True)[1]
            q = all_q.gather(1, int_acs)
            if return_q:
                agent_rets.append(q)
            if return_all_q:
                agent_rets.append(all_q)
            if regularize:
                # Official coefficient is included inside the critic return.
                attend_mag_reg = 1e-3 * sum((logit ** 2).mean() for logit in all_attend_logits[out_i])
                agent_rets.append((attend_mag_reg,))
            if return_attend:
                agent_rets.append(all_attend_probs[out_i])
            all_rets.append(agent_rets[0] if len(agent_rets) == 1 else tuple(agent_rets))
        return all_rets[0] if len(all_rets) == 1 else all_rets


class ReplayBuffer:
    """Transition replay buffer organized per agent, matching MAAC/utils/buffer.py."""

    def __init__(self, max_steps: int, num_agents: int, obs_dims: Sequence[int], ac_dims: Sequence[int]):
        """Allocate per-agent transition arrays."""
        self.max_steps = int(max_steps)
        self.num_agents = num_agents
        self.obs_buffs = [np.zeros((max_steps, odim), dtype=np.float32) for odim in obs_dims]
        self.ac_buffs = [np.zeros((max_steps, adim), dtype=np.float32) for adim in ac_dims]
        self.rew_buffs = [np.zeros(max_steps, dtype=np.float32) for _ in range(num_agents)]
        self.next_obs_buffs = [np.zeros((max_steps, odim), dtype=np.float32) for odim in obs_dims]
        self.done_buffs = [np.zeros(max_steps, dtype=np.uint8) for _ in range(num_agents)]
        self.filled_i = 0
        self.curr_i = 0

    def __len__(self) -> int:
        """Number of filled transition slots."""
        return self.filled_i

    def push(self, observations, actions, rewards, next_observations, dones) -> None:
        """Insert a batch of vectorized-env transitions."""
        nentries = len(observations)
        if self.curr_i + nentries > self.max_steps:
            rollover = self.max_steps - self.curr_i
            for agent_i in range(self.num_agents):
                self.obs_buffs[agent_i] = np.roll(self.obs_buffs[agent_i], rollover, axis=0)
                self.ac_buffs[agent_i] = np.roll(self.ac_buffs[agent_i], rollover, axis=0)
                self.rew_buffs[agent_i] = np.roll(self.rew_buffs[agent_i], rollover)
                self.next_obs_buffs[agent_i] = np.roll(self.next_obs_buffs[agent_i], rollover, axis=0)
                self.done_buffs[agent_i] = np.roll(self.done_buffs[agent_i], rollover)
            self.curr_i = 0
            self.filled_i = self.max_steps

        for agent_i in range(self.num_agents):
            self.obs_buffs[agent_i][self.curr_i : self.curr_i + nentries] = np.vstack(
                [observations[e_i][agent_i] for e_i in range(nentries)]
            )
            self.ac_buffs[agent_i][self.curr_i : self.curr_i + nentries] = actions[agent_i]
            self.rew_buffs[agent_i][self.curr_i : self.curr_i + nentries] = rewards[:, agent_i]
            self.next_obs_buffs[agent_i][self.curr_i : self.curr_i + nentries] = np.vstack(
                [next_observations[e_i][agent_i] for e_i in range(nentries)]
            )
            self.done_buffs[agent_i][self.curr_i : self.curr_i + nentries] = dones[:, agent_i]

        self.curr_i += nentries
        if self.filled_i < self.max_steps:
            self.filled_i = min(self.max_steps, self.filled_i + nentries)
        if self.curr_i == self.max_steps:
            self.curr_i = 0

    def sample(self, batch_size: int, device: th.device, norm_rews: bool = True):
        """Sample a transition batch as lists [agent0_tensor, ...]."""
        inds = np.random.choice(np.arange(self.filled_i), size=batch_size, replace=True)

        def cast(x: np.ndarray) -> th.Tensor:
            return th.as_tensor(x, dtype=th.float32, device=device)

        rews = []
        for agent_i in range(self.num_agents):
            r = self.rew_buffs[agent_i][inds]
            if norm_rews:
                mean = self.rew_buffs[agent_i][: self.filled_i].mean()
                std = self.rew_buffs[agent_i][: self.filled_i].std()
                r = (r - mean) / (std + 1e-8)
            rews.append(cast(r))

        return (
            [cast(self.obs_buffs[i][inds]) for i in range(self.num_agents)],
            [cast(self.ac_buffs[i][inds]) for i in range(self.num_agents)],
            rews,
            [cast(self.next_obs_buffs[i][inds]) for i in range(self.num_agents)],
            [cast(self.done_buffs[i][inds]) for i in range(self.num_agents)],
        )

    def get_average_rewards(self, n_steps: int) -> List[float]:
        """Average recent per-step rewards for each agent."""
        if self.filled_i == 0:
            return [0.0 for _ in range(self.num_agents)]
        if self.filled_i == self.max_steps:
            inds = np.arange(self.curr_i - n_steps, self.curr_i)
        else:
            inds = np.arange(max(0, self.curr_i - n_steps), self.curr_i)
        return [float(self.rew_buffs[i][inds].mean()) for i in range(self.num_agents)]


class AttentionSAC:
    """Single-file AttentionSAC wrapper, faithful to MAAC/algorithms/attention_sac.py."""

    def __init__(
        self,
        agent_init_params: Sequence[Dict[str, int]],
        sa_size: Sequence[Tuple[int, int]],
        gamma: float,
        tau: float,
        pi_lr: float,
        q_lr: float,
        reward_scale: float,
        pol_hidden_dim: int,
        critic_hidden_dim: int,
        attend_heads: int,
        norm_in: bool,
        critic_weight_decay: float,
        device: th.device,
    ):
        """Initialize policies, central attention critic, targets, and optimizers."""
        self.nagents = len(sa_size)
        self.agents = [
            AttentionAgent(
                lr=pi_lr,
                hidden_dim=pol_hidden_dim,
                norm_in=norm_in,
                **params,
            )
            for params in agent_init_params
        ]
        self.critic = AttentionCritic(sa_size, hidden_dim=critic_hidden_dim, norm_in=norm_in, attend_heads=attend_heads)
        self.target_critic = AttentionCritic(sa_size, hidden_dim=critic_hidden_dim, norm_in=norm_in, attend_heads=attend_heads)
        hard_update(self.target_critic, self.critic)
        self.critic_optimizer = Adam(self.critic.parameters(), lr=q_lr, weight_decay=critic_weight_decay)
        self.gamma = gamma
        self.tau = tau
        self.reward_scale = reward_scale
        self.device = device
        self.niter = 0
        self.to(device)

    @classmethod
    def init_from_env(cls, env, cfg: MAAC2Config, device: th.device):
        """Instantiate from a vectorized MPE env's spaces."""
        agent_init_params = []
        sa_size = []
        for acsp, obsp in zip(env.action_space, env.observation_space):
            if not isinstance(acsp, Discrete):
                raise ValueError("clean_maac2.py currently supports discrete MPE action spaces only")
            agent_init_params.append({"num_in_pol": obsp.shape[0], "num_out_pol": acsp.n})
            sa_size.append((obsp.shape[0], acsp.n))
        return cls(
            agent_init_params=agent_init_params,
            sa_size=sa_size,
            gamma=cfg.gamma,
            tau=cfg.tau,
            pi_lr=cfg.pi_lr,
            q_lr=cfg.q_lr,
            reward_scale=cfg.reward_scale,
            pol_hidden_dim=cfg.pol_hidden_dim,
            critic_hidden_dim=cfg.critic_hidden_dim,
            attend_heads=cfg.attend_heads,
            norm_in=cfg.norm_in,
            critic_weight_decay=cfg.critic_weight_decay,
            device=device,
        )

    @property
    def policies(self) -> List[DiscretePolicy]:
        """Online policies for all agents."""
        return [a.policy for a in self.agents]

    @property
    def target_policies(self) -> List[DiscretePolicy]:
        """Target policies for all agents."""
        return [a.target_policy for a in self.agents]

    def to(self, device: th.device) -> None:
        """Move all networks to device."""
        self.device = device
        self.critic.to(device)
        self.target_critic.to(device)
        for agent in self.agents:
            agent.policy.to(device)
            agent.target_policy.to(device)

    def prep_training(self) -> None:
        """Set all networks to train mode."""
        self.critic.train()
        self.target_critic.train()
        for agent in self.agents:
            agent.policy.train()
            agent.target_policy.train()

    def prep_rollouts(self) -> None:
        """Set online policies to eval mode for environment interaction."""
        for agent in self.agents:
            agent.policy.eval()

    def step(self, observations: Sequence[th.Tensor], explore: bool = False) -> List[th.Tensor]:
        """Step all agents' policies for batched observations."""
        return [a.step(obs, explore=explore) for a, obs in zip(self.agents, observations)]

    def update_critic(self, sample, soft: bool = True) -> Dict[str, float]:
        """Update central attention critic exactly like official MAAC."""
        obs, acs, rews, next_obs, dones = sample
        next_acs = []
        next_log_pis = []
        for pi, ob in zip(self.target_policies, next_obs):
            curr_next_ac, curr_next_log_pi = pi(ob, return_log_pi=True)
            next_acs.append(curr_next_ac)
            next_log_pis.append(curr_next_log_pi)

        trgt_critic_in = list(zip(next_obs, next_acs))
        critic_in = list(zip(obs, acs))
        next_qs = self.target_critic(trgt_critic_in)
        critic_rets = self.critic(critic_in, regularize=True)

        q_loss = th.tensor(0.0, device=self.device)
        q_abs = th.tensor(0.0, device=self.device)
        target_abs = th.tensor(0.0, device=self.device)
        td_abs = th.tensor(0.0, device=self.device)
        for a_i, nq, log_pi, (pq, regs) in zip(range(self.nagents), next_qs, next_log_pis, critic_rets):
            target_q = rews[a_i].view(-1, 1) + self.gamma * nq * (1 - dones[a_i].view(-1, 1))
            if soft:
                target_q = target_q - log_pi / self.reward_scale
            td = pq - target_q.detach()
            q_loss = q_loss + F.mse_loss(pq, target_q.detach())
            for reg in regs:
                q_loss = q_loss + reg
            q_abs = q_abs + pq.detach().abs().mean()
            target_abs = target_abs + target_q.detach().abs().mean()
            td_abs = td_abs + td.detach().abs().mean()

        self.critic_optimizer.zero_grad()
        q_loss.backward()
        self.critic.scale_shared_grads()
        grad_norm = th.nn.utils.clip_grad_norm_(self.critic.parameters(), 10 * self.nagents)
        self.critic_optimizer.step()
        self.niter += 1
        denom = float(self.nagents)
        return {
            "critic_loss": float(q_loss.item()),
            "critic_grad_norm": float(grad_norm.item() if isinstance(grad_norm, th.Tensor) else grad_norm),
            "q_abs_mean": float((q_abs / denom).item()),
            "target_abs_mean": float((target_abs / denom).item()),
            "td_abs_mean": float((td_abs / denom).item()),
        }

    def update_policies(self, sample, soft: bool = True) -> Dict[str, float]:
        """Update all policies with MAAC counterfactual baseline."""
        obs, _, _, _, _ = sample
        samp_acs = []
        all_probs = []
        all_log_pis = []
        all_pol_regs = []
        entropies = []

        for pi, ob in zip(self.policies, obs):
            curr_ac, probs, log_pi, pol_regs, ent = pi(
                ob,
                return_all_probs=True,
                return_log_pi=True,
                regularize=True,
                return_entropy=True,
            )
            samp_acs.append(curr_ac)
            all_probs.append(probs)
            all_log_pis.append(log_pi)
            all_pol_regs.append(pol_regs)
            entropies.append(ent)

        critic_in = list(zip(obs, samp_acs))
        critic_rets = self.critic(critic_in, return_all_q=True)

        total_pol_loss = 0.0
        total_grad_norm = 0.0
        total_q = 0.0
        disable_gradients(self.critic)
        for a_i, probs, log_pi, pol_regs, (q, all_q) in zip(
            range(self.nagents), all_probs, all_log_pis, all_pol_regs, critic_rets
        ):
            curr_agent = self.agents[a_i]
            v = (all_q * probs).sum(dim=1, keepdim=True)
            pol_target = q - v
            if soft:
                pol_loss = (log_pi * (log_pi / self.reward_scale - pol_target).detach()).mean()
            else:
                pol_loss = (log_pi * (-pol_target).detach()).mean()
            for reg in pol_regs:
                pol_loss = pol_loss + 1e-3 * reg

            curr_agent.policy_optimizer.zero_grad()
            pol_loss.backward()
            grad_norm = th.nn.utils.clip_grad_norm_(curr_agent.policy.parameters(), 0.5)
            curr_agent.policy_optimizer.step()

            total_pol_loss += float(pol_loss.item())
            total_grad_norm += float(grad_norm.item() if isinstance(grad_norm, th.Tensor) else grad_norm)
            total_q += float(q.detach().mean().item())
        enable_gradients(self.critic)

        denom = float(self.nagents)
        return {
            "policy_loss": total_pol_loss / denom,
            "policy_grad_norm": total_grad_norm / denom,
            "policy_entropy": float(th.stack(entropies).mean().item()),
            "policy_q_mean": total_q / denom,
        }

    def update_all_targets(self) -> None:
        """Soft update all target networks."""
        soft_update(self.target_critic, self.critic, self.tau)
        for agent in self.agents:
            soft_update(agent.target_policy, agent.policy, self.tau)

    def save(self, path: str) -> None:
        """Save model parameters."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        th.save(
            {
                "agents": [
                    {
                        "policy": a.policy.state_dict(),
                        "target_policy": a.target_policy.state_dict(),
                        "policy_optimizer": a.policy_optimizer.state_dict(),
                    }
                    for a in self.agents
                ],
                "critic": self.critic.state_dict(),
                "target_critic": self.target_critic.state_dict(),
                "critic_optimizer": self.critic_optimizer.state_dict(),
            },
            path,
        )


def _load_scenario(scenario_name: str):
    """Load scenario from installed MPE first, then MAAC local scenarios."""
    import multiagent.scenarios as old_scenarios

    try:
        return old_scenarios.load(scenario_name + ".py").Scenario()
    except Exception:
        new_scenarios = importlib.import_module("envs.mpe_scenarios")
        return new_scenarios.load(scenario_name + ".py").Scenario()


def make_mpe_env(scenario_name: str, seed: int, discrete_action: bool = True):
    """Create a single MPE environment."""
    from multiagent.environment import MultiAgentEnv

    scenario = _load_scenario(scenario_name)
    world = scenario.make_world()
    env_kwargs = {
        "reset_callback": scenario.reset_world,
        "reward_callback": scenario.reward,
        "observation_callback": scenario.observation,
        # Some legacy MPE scenarios ship broken benchmark_data callbacks. We
        # compute metrics directly from world state below, so the env itself can
        # safely skip info_callback and remain compatible across more tasks.
        "info_callback": None,
        "post_step_callback": getattr(scenario, "post_step", None),
        "discrete_action": discrete_action,
    }
    allowed = inspect.signature(MultiAgentEnv).parameters
    env_kwargs = {k: v for k, v in env_kwargs.items() if k in allowed and v is not None}
    env = MultiAgentEnv(world, **env_kwargs)
    if hasattr(env, "seed"):
        env.seed(seed)
    np.random.seed(seed)
    return env


def _object_batch(items: Sequence[Sequence[np.ndarray]]) -> np.ndarray:
    """Build [n_envs, n_agents] object array for possibly heterogeneous obs dims."""
    n_envs = len(items)
    n_agents = len(items[0])
    out = np.empty((n_envs, n_agents), dtype=object)
    for e_i, env_items in enumerate(items):
        for a_i, item in enumerate(env_items):
            out[e_i, a_i] = np.asarray(item, dtype=np.float32)
    return out


class SyncMPEVecEnv:
    """Tiny synchronous vectorized MPE wrapper avoiding a baselines dependency."""

    def __init__(self, env_id: str, n_envs: int, seed: int):
        """Create n_envs independent MPE environments."""
        self.envs = [make_mpe_env(env_id, seed + 1000 * i, discrete_action=True) for i in range(n_envs)]
        self.n_envs = n_envs
        self.observation_space = self.envs[0].observation_space
        self.action_space = self.envs[0].action_space
        self.n_agents = len(self.action_space)

    def reset(self) -> np.ndarray:
        """Reset all environments."""
        return _object_batch([env.reset() for env in self.envs])

    def step(self, actions: Sequence[Sequence[np.ndarray]]):
        """Step all environments synchronously."""
        results = [env.step(env_actions) for env, env_actions in zip(self.envs, actions)]
        obs, rews, dones, infos = zip(*results)
        return _object_batch(obs), np.asarray(rews, dtype=np.float32), np.asarray(dones, dtype=np.uint8), infos

    def close(self) -> None:
        """Close all environments if they expose close()."""
        for env in self.envs:
            if hasattr(env, "close"):
                env.close()


def build_torch_obs(obs: np.ndarray, device: th.device) -> List[th.Tensor]:
    """Convert vectorized env obs [E, A] object array to per-agent tensors."""
    n_agents = obs.shape[1]
    return [
        th.as_tensor(np.vstack([obs[e_i, a_i] for e_i in range(obs.shape[0])]), dtype=th.float32, device=device)
        for a_i in range(n_agents)
    ]


def actions_per_env(agent_actions: Sequence[th.Tensor]) -> List[List[np.ndarray]]:
    """Rearrange per-agent action batches into per-env action lists."""
    action_np = [ac.detach().cpu().numpy() for ac in agent_actions]
    n_envs = action_np[0].shape[0]
    return [[action_np[a_i][e_i] for a_i in range(len(action_np))] for e_i in range(n_envs)]


def epsilon_randomize_actions(agent_actions: Sequence[th.Tensor], epsilon: float) -> List[th.Tensor]:
    """Replace a fraction of sampled one-hot rollout actions by random actions.

    The original MAAC policy samples from its categorical distribution during
    exploration. On simple_spread, a run can still become nearly deterministic
    early and plateau in a partial-coverage behavior. This epsilon layer is
    deliberately outside the policy gradient update: it broadens replay data
    collection without changing the MAAC/COMA-style actor loss.
    """
    if epsilon <= 0.0:
        return list(agent_actions)

    randomized = []
    for acts in agent_actions:
        batch_size, n_actions = acts.shape
        replace = th.rand(batch_size, device=acts.device) < epsilon
        if not replace.any():
            randomized.append(acts)
            continue
        rand_idx = th.randint(0, n_actions, (batch_size, 1), device=acts.device)
        rand_acts = th.zeros_like(acts).scatter_(1, rand_idx, 1.0)
        randomized.append(th.where(replace.view(-1, 1), rand_acts, acts))
    return randomized


def linear_epsilon(step: int, start: float, final: float, anneal_steps: int) -> float:
    """Linear rollout epsilon schedule."""
    if anneal_steps <= 0:
        return final
    frac = min(1.0, max(0.0, step / float(anneal_steps)))
    return start + frac * (final - start)


def _is_collision(agent1, agent2) -> bool:
    """Return whether two MPE agents overlap."""
    delta_pos = agent1.state.p_pos - agent2.state.p_pos
    dist = np.sqrt(np.sum(np.square(delta_pos)))
    return bool(dist < agent1.size + agent2.size)


def _entity_distance(entity1, entity2) -> float:
    """Euclidean distance between two MPE entities."""
    return float(np.sqrt(np.sum(np.square(entity1.state.p_pos - entity2.state.p_pos))))


def infer_success_metric(scenario_name: str, success_metric: str) -> str:
    """Map a scenario name to the most appropriate built-in success metric."""
    if success_metric != "auto":
        return success_metric
    if scenario_name == "simple_spread":
        return "landmark_coverage"
    if scenario_name in {"simple", "simple_speaker_listener", "simple_reference", "multi_speaker_listener"}:
        return "agent_goal"
    if scenario_name in {"simple_adversary", "simple_push"}:
        return "adversarial_goal"
    if scenario_name in {"simple_tag", "simple_world_comm"}:
        return "tag"
    return "none"


def compute_mpe_state_metrics(
    env: SyncMPEVecEnv,
    scenario_name: str,
    success_metric: str,
    distance_threshold: float,
    require_no_collision: bool,
) -> Dict[str, float]:
    """Compute MPE task metrics from the current world state.

    MPE scenarios do not share a SMAC-like battle_won field. This function
    therefore reports two categories:
      1. generic geometry metrics that are meaningful for most particle tasks;
      2. success metrics only when a scenario's objective can be inferred.

    For mixed adversarial tasks we intentionally avoid a single ambiguous
    success_rate and instead expose good_success_rate/adversary_success_rate.
    """
    metric = infer_success_metric(scenario_name, success_metric)
    landmark_successes = []
    coverage = []
    occupied_counts = []
    collision_counts = []
    min_agent_landmark_dists = []
    goal_pair_successes = []
    goal_pair_dists = []
    good_successes = []
    adversary_successes = []
    caught_counts = []

    for raw_env in env.envs:
        world = raw_env.world
        n_landmarks = len(world.landmarks)
        adversaries = [a for a in world.agents if getattr(a, "adversary", False)]
        good_agents = [a for a in world.agents if not getattr(a, "adversary", False)]

        # Count a landmark as occupied if any agent is sufficiently close. This
        # is the native success signal for simple_spread and remains useful as
        # an auxiliary coverage diagnostic for other landmark-based tasks.
        occupied = 0
        if n_landmarks > 0:
            landmark_min_dists = []
            for landmark in world.landmarks:
                min_dist = min(
                    _entity_distance(agent, landmark) for agent in world.agents
                )
                landmark_min_dists.append(min_dist)
                if min_dist < distance_threshold:
                    occupied += 1
            min_agent_landmark_dists.append(float(np.mean(landmark_min_dists)))

        # Count unique pairwise collisions, which is easier to interpret than
        # the scenario's per-agent collision count that double-counts pairs.
        collisions = 0
        for i, agent_i in enumerate(world.agents):
            if not getattr(agent_i, "collide", False):
                continue
            for agent_j in world.agents[i + 1 :]:
                if getattr(agent_j, "collide", False) and _is_collision(agent_i, agent_j):
                    collisions += 1

        landmark_coverage = float(occupied / n_landmarks) if n_landmarks > 0 else 0.0
        landmark_success = n_landmarks > 0 and occupied == n_landmarks
        if require_no_collision:
            landmark_success = landmark_success and collisions == 0

        landmark_successes.append(float(landmark_success))
        coverage.append(landmark_coverage)
        occupied_counts.append(float(occupied))
        collision_counts.append(float(collisions))

        # Communication/navigation scenarios encode "agent X should reach
        # landmark Y" as agent.goal_a / agent.goal_b pairs. In simple, the same
        # idea is implicit: the only agent should reach the only landmark.
        goal_pairs = []
        if scenario_name == "simple" and len(world.agents) == 1 and len(world.landmarks) == 1:
            goal_pairs.append((world.agents[0], world.landmarks[0]))
        for agent in world.agents:
            goal_a = getattr(agent, "goal_a", None)
            goal_b = getattr(agent, "goal_b", None)
            if goal_a is not None and goal_b is not None and hasattr(goal_a, "state") and hasattr(goal_b, "state"):
                goal_pairs.append((goal_a, goal_b))

        if goal_pairs:
            dists = [_entity_distance(goal_a, goal_b) for goal_a, goal_b in goal_pairs]
            successes = [float(d < distance_threshold) for d in dists]
            goal_pair_dists.append(float(np.mean(dists)))
            goal_pair_successes.append(float(np.mean(successes)))

        # Adversarial goal tasks give both teams a meaningful but opposite
        # interpretation. Good agents are successful if any good agent reaches
        # the goal; adversaries are successful if any adversary reaches it.
        if metric == "adversarial_goal":
            goals = [getattr(a, "goal_a", None) for a in world.agents if getattr(a, "goal_a", None) is not None]
            goal = goals[0] if goals else None
            if goal is not None:
                good_near = any(_entity_distance(a, goal) < distance_threshold for a in good_agents)
                adv_near = any(_entity_distance(a, goal) < distance_threshold for a in adversaries)
                good_successes.append(float(good_near))
                adversary_successes.append(float(adv_near))

        # Tag-style tasks define success through adversary-good collisions.
        if metric == "tag":
            caught = 0
            for good in good_agents:
                if any(_is_collision(good, adv) for adv in adversaries):
                    caught += 1
            caught_rate = float(caught / len(good_agents)) if good_agents else 0.0
            caught_counts.append(float(caught))
            adversary_successes.append(caught_rate)
            good_successes.append(1.0 - caught_rate)

    metrics = {
        "landmark_coverage_mean": float(np.mean(coverage)),
        "occupied_landmarks_mean": float(np.mean(occupied_counts)),
        "agent_collision_count_mean": float(np.mean(collision_counts)),
    }
    if min_agent_landmark_dists:
        metrics["min_agent_landmark_dist_mean"] = float(np.mean(min_agent_landmark_dists))
    if metric == "landmark_coverage":
        metrics["success_rate"] = float(np.mean(landmark_successes))
    if metric == "agent_goal" and goal_pair_successes:
        metrics["success_rate"] = float(np.mean(goal_pair_successes))
        metrics["goal_pair_success_rate"] = float(np.mean(goal_pair_successes))
        metrics["goal_pair_distance_mean"] = float(np.mean(goal_pair_dists))
    if metric in {"adversarial_goal", "tag"}:
        if good_successes:
            metrics["good_success_rate"] = float(np.mean(good_successes))
        if adversary_successes:
            metrics["adversary_success_rate"] = float(np.mean(adversary_successes))
        if caught_counts:
            metrics["caught_good_agents_mean"] = float(np.mean(caught_counts))
    return metrics


def reduce_mpe_episode_metrics(metric_trace: Sequence[Dict[str, float]], scenario_name: str, success_metric: str):
    """Reduce per-step metric snapshots to one episode-level metric dict."""
    if not metric_trace:
        return {}
    metric = infer_success_metric(scenario_name, success_metric)
    if metric != "tag":
        return dict(metric_trace[-1])

    # In tag/world_comm, a catch is an event that may happen before the final
    # frame, so success should be measured as "caught at least once".
    reduced = dict(metric_trace[-1])
    adversary_success = max(m.get("adversary_success_rate", 0.0) for m in metric_trace)
    caught_count = max(m.get("caught_good_agents_mean", 0.0) for m in metric_trace)
    reduced["adversary_success_rate"] = float(adversary_success)
    reduced["good_success_rate"] = float(1.0 - adversary_success)
    reduced["caught_good_agents_mean"] = float(caught_count)
    return reduced


def format_success_metrics(metrics: Dict[str, float]) -> str:
    """Compact console display for whichever success metric a scenario exposes."""
    if "success_rate" in metrics:
        return f"success={metrics['success_rate']:.3f}"
    if "good_success_rate" in metrics or "adversary_success_rate" in metrics:
        good = metrics.get("good_success_rate", 0.0)
        adv = metrics.get("adversary_success_rate", 0.0)
        return f"good_success={good:.3f} adv_success={adv:.3f}"
    return "success=n/a"


def evaluate(model: AttentionSAC, cfg: MAAC2Config, env_id: str, device: th.device, seed: int) -> Dict[str, float]:
    """Run deterministic evaluation episodes."""
    env = SyncMPEVecEnv(env_id, 1, seed)
    model.prep_rollouts()
    episode_returns = []
    per_agent_returns = []
    episode_success_metrics: List[Dict[str, float]] = []
    with th.no_grad():
        for _ in range(cfg.test_episodes):
            obs = env.reset()
            ret = np.zeros(env.n_agents, dtype=np.float32)
            metric_trace = []
            for _t in range(cfg.episode_length):
                torch_obs = build_torch_obs(obs, device)
                torch_actions = model.step(torch_obs, explore=False)
                obs, rewards, _dones, _infos = env.step(actions_per_env(torch_actions))
                ret += rewards[0]
                metric_trace.append(
                    compute_mpe_state_metrics(
                        env,
                        scenario_name=env_id,
                        success_metric=cfg.success_metric,
                        distance_threshold=cfg.success_distance,
                        require_no_collision=cfg.success_require_no_collision,
                    )
                )
            episode_success_metrics.append(
                reduce_mpe_episode_metrics(metric_trace, scenario_name=env_id, success_metric=cfg.success_metric)
            )
            per_agent_returns.append(ret.copy())
            episode_returns.append(float(ret.sum()))
    env.close()
    per_agent_arr = np.asarray(per_agent_returns, dtype=np.float32)
    stats = {
        "test/return_total_mean": float(np.mean(episode_returns)),
        "test/return_total_std": float(np.std(episode_returns)),
    }
    if per_agent_arr.shape[1] > 0:
        stats["test/return_team_mean"] = float(per_agent_arr[:, 0].mean())
    for a_i in range(per_agent_arr.shape[1]):
        stats[f"test/agent{a_i}_return_mean"] = float(per_agent_arr[:, a_i].mean())
    for key in episode_success_metrics[0]:
        stats[f"test/{key}"] = float(np.mean([m[key] for m in episode_success_metrics if key in m]))
    return stats


def train(cfg: MAAC2Config) -> None:
    """Main training loop for clean MAAC on MPE."""
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    th.manual_seed(cfg.seed)
    if th.cuda.is_available():
        th.cuda.manual_seed_all(cfg.seed)

    device = th.device("cuda" if cfg.use_cuda and cfg.device == "cuda" and th.cuda.is_available() else "cpu")
    env = SyncMPEVecEnv(cfg.env_id, cfg.n_rollout_threads, cfg.seed)
    model = AttentionSAC.init_from_env(env, cfg, device)
    replay_buffer = ReplayBuffer(
        cfg.buffer_length,
        model.nagents,
        [obsp.shape[0] for obsp in env.observation_space],
        [acsp.shape[0] if isinstance(acsp, Box) else acsp.n for acsp in env.action_space],
    )

    log_dir = os.path.join(
        _REPO_ROOT, "results", "tb_logs", f"maac2_{cfg.env_id}_seed{cfg.seed}_{int(time.time())}"
    )
    os.makedirs(log_dir, exist_ok=True)
    writer = SummaryWriter(log_dir)

    print(
        f"[clean_maac2] env={cfg.env_id} agents={model.nagents} threads={cfg.n_rollout_threads} "
        f"episode_length={cfg.episode_length} device={device}"
    )
    print(
        f"[clean_maac2] pi_lr={cfg.pi_lr} q_lr={cfg.q_lr} gamma={cfg.gamma} tau={cfg.tau} "
        f"reward_scale={cfg.reward_scale} batch={cfg.batch_size} updates={cfg.num_updates}"
    )
    print(
        f"[clean_maac2] rollout_epsilon={cfg.explore_eps_start}->{cfg.explore_eps_final} "
        f"over {cfg.explore_eps_anneal_steps} env steps"
    )
    print(f"[clean_maac2] terminal_on_episode_end={cfg.terminal_on_episode_end}")
    print(f"[clean_maac2] tensorboard log dir: {log_dir}")

    t_env = 0
    last_test_ep = -cfg.test_interval
    last_log_ep = 0
    last_save_ep = 0
    last_train_log: Dict[str, float] = {}
    last_train_success_log: Dict[str, float] = {}
    last_eps = cfg.explore_eps_start

    try:
        for ep_i in range(0, cfg.n_episodes, cfg.n_rollout_threads):
            obs = env.reset()
            model.prep_rollouts()
            ep_returns = np.zeros((cfg.n_rollout_threads, model.nagents), dtype=np.float32)
            metric_trace = []

            for et_i in range(cfg.episode_length):
                torch_obs = build_torch_obs(obs, device)
                with th.no_grad():
                    torch_agent_actions = model.step(torch_obs, explore=True)
                    eps = linear_epsilon(
                        t_env,
                        cfg.explore_eps_start,
                        cfg.explore_eps_final,
                        cfg.explore_eps_anneal_steps,
                    )
                    last_eps = eps
                    torch_agent_actions = epsilon_randomize_actions(torch_agent_actions, eps)
                agent_actions = [ac.detach().cpu().numpy() for ac in torch_agent_actions]
                actions = actions_per_env(torch_agent_actions)
                next_obs, rewards, dones, _infos = env.step(actions)

                # Legacy MPE never emits done=True for fixed-horizon tasks.
                # For replay learning, however, the final transition of our
                # configured episode_length should not bootstrap into a
                # non-existent next timestep. Marking the truncation terminal
                # keeps critic targets aligned with the finite-horizon rollout.
                replay_dones = dones
                if cfg.terminal_on_episode_end and et_i == cfg.episode_length - 1:
                    replay_dones = np.ones_like(dones, dtype=np.uint8)

                replay_buffer.push(obs, agent_actions, rewards, next_obs, replay_dones)
                ep_returns += rewards
                obs = next_obs
                t_env += cfg.n_rollout_threads
                metric_trace.append(
                    compute_mpe_state_metrics(
                        env,
                        scenario_name=cfg.env_id,
                        success_metric=cfg.success_metric,
                        distance_threshold=cfg.success_distance,
                        require_no_collision=cfg.success_require_no_collision,
                    )
                )

                if len(replay_buffer) >= cfg.batch_size and (t_env % cfg.steps_per_update) < cfg.n_rollout_threads:
                    model.prep_training()
                    for _u_i in range(cfg.num_updates):
                        sample = replay_buffer.sample(cfg.batch_size, device=device, norm_rews=cfg.norm_rews)
                        critic_stats = model.update_critic(sample, soft=cfg.soft)
                        policy_stats = model.update_policies(sample, soft=cfg.soft)
                        model.update_all_targets()
                        last_train_log = {**critic_stats, **policy_stats}
                    model.prep_rollouts()

            last_train_success_log = reduce_mpe_episode_metrics(
                metric_trace, scenario_name=cfg.env_id, success_metric=cfg.success_metric
            )

            if ep_i - last_log_ep >= cfg.log_interval:
                recent_rews = replay_buffer.get_average_rewards(cfg.episode_length * cfg.n_rollout_threads)
                train_total = float(ep_returns.sum(axis=1).mean())
                train_team = float(ep_returns[:, 0].mean()) if model.nagents > 0 else train_total
                writer.add_scalar("train/return_total_mean", train_total, ep_i)
                writer.add_scalar("train/return_team_mean", train_team, ep_i)
                for a_i, rew in enumerate(recent_rews):
                    writer.add_scalar(f"train/agent{a_i}_mean_episode_reward", rew * cfg.episode_length, ep_i)
                writer.add_scalar("train/buffer_size", len(replay_buffer), ep_i)
                writer.add_scalar("train/t_env", t_env, ep_i)
                writer.add_scalar("train/explore_epsilon", last_eps, ep_i)
                for k, v in last_train_log.items():
                    writer.add_scalar(f"train/{k}", v, ep_i)
                for k, v in last_train_success_log.items():
                    writer.add_scalar(f"train/{k}", v, ep_i)
                print(
                    f"[ep={ep_i:7d} t={t_env:9d}] train_total={train_total:.3f} "
                    f"{format_success_metrics(last_train_success_log)} "
                    f"critic_loss={last_train_log.get('critic_loss', 0.0):.4f} "
                    f"policy_loss={last_train_log.get('policy_loss', 0.0):.4f}"
                )
                last_log_ep = ep_i

            if ep_i - last_test_ep >= cfg.test_interval:
                stats = evaluate(model, cfg, cfg.env_id, device, cfg.seed + 99_999 + ep_i)
                for k, v in stats.items():
                    writer.add_scalar(k, v, ep_i)
                print(
                    f"  [TEST ep={ep_i}] return_total={stats['test/return_total_mean']:.3f} "
                    f"{format_success_metrics({k[5:]: v for k, v in stats.items() if k.startswith('test/')})} "
                    f"+/- {stats['test/return_total_std']:.3f}"
                )
                last_test_ep = ep_i

            if cfg.save_model and ep_i - last_save_ep >= cfg.save_interval:
                model.save(os.path.join(log_dir, "models", f"model_ep{ep_i}.pt"))
                last_save_ep = ep_i

    finally:
        if cfg.save_model:
            model.save(os.path.join(log_dir, "models", "model_final.pt"))
        env.close()
        writer.close()
        print("[clean_maac2] finished")


def parse_args() -> MAAC2Config:
    """Parse command-line arguments into MAAC2Config."""
    p = argparse.ArgumentParser(description="Clean single-file MAAC on MPE")
    p.add_argument("--env-id", default="simple_spread")
    p.add_argument("--n-rollout-threads", type=int, default=None)
    p.add_argument("--n-episodes", type=int, default=None)
    p.add_argument("--episode-length", type=int, default=None)
    p.add_argument(
        "--no-terminal-on-episode-end",
        action="store_true",
        help="Do not mark the fixed MPE horizon as terminal in replay targets",
    )
    p.add_argument("--buffer-length", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--steps-per-update", type=int, default=None)
    p.add_argument("--num-updates", type=int, default=None)
    p.add_argument("--no-norm-rews", action="store_true")
    p.add_argument("--pol-hidden-dim", type=int, default=None)
    p.add_argument("--critic-hidden-dim", type=int, default=None)
    p.add_argument("--attend-heads", type=int, default=None)
    p.add_argument("--pi-lr", type=float, default=None)
    p.add_argument("--q-lr", type=float, default=None)
    p.add_argument("--tau", type=float, default=None)
    p.add_argument("--gamma", type=float, default=None)
    p.add_argument("--reward-scale", type=float, default=None)
    p.add_argument("--hard-policy-loss", action="store_true", help="Disable soft entropy term in actor/critic targets")
    p.add_argument("--explore-eps-start", type=float, default=None)
    p.add_argument("--explore-eps-final", type=float, default=None)
    p.add_argument("--explore-eps-anneal-steps", type=int, default=None)
    p.add_argument("--no-epsilon-explore", action="store_true", help="Disable rollout epsilon-random action replacement")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--no-cuda", action="store_true")
    p.add_argument("--log-interval", type=int, default=None)
    p.add_argument("--test-interval", type=int, default=None)
    p.add_argument("--test-episodes", type=int, default=None)
    p.add_argument(
        "--success-metric",
        choices=["auto", "none", "landmark_coverage", "agent_goal", "adversarial_goal", "tag"],
        default="auto",
        help="MPE success metric definition; auto chooses one from the scenario name",
    )
    p.add_argument(
        "--success-distance",
        type=float,
        default=None,
        help="Distance threshold for navigation/coverage success metrics",
    )
    p.add_argument(
        "--success-require-no-collision",
        action="store_true",
        help="Count an episode as successful only if all landmarks are occupied and no agents collide",
    )
    p.add_argument("--save-model", action="store_true")
    args = p.parse_args()

    cfg = MAAC2Config(env_id=args.env_id, seed=args.seed, device=args.device, success_metric=args.success_metric)
    for arg_name, cfg_name in [
        ("n_rollout_threads", "n_rollout_threads"),
        ("n_episodes", "n_episodes"),
        ("episode_length", "episode_length"),
        ("buffer_length", "buffer_length"),
        ("batch_size", "batch_size"),
        ("steps_per_update", "steps_per_update"),
        ("num_updates", "num_updates"),
        ("pol_hidden_dim", "pol_hidden_dim"),
        ("critic_hidden_dim", "critic_hidden_dim"),
        ("attend_heads", "attend_heads"),
        ("pi_lr", "pi_lr"),
        ("q_lr", "q_lr"),
        ("tau", "tau"),
        ("gamma", "gamma"),
        ("reward_scale", "reward_scale"),
        ("explore_eps_start", "explore_eps_start"),
        ("explore_eps_final", "explore_eps_final"),
        ("explore_eps_anneal_steps", "explore_eps_anneal_steps"),
        ("log_interval", "log_interval"),
        ("test_interval", "test_interval"),
        ("test_episodes", "test_episodes"),
        ("success_distance", "success_distance"),
    ]:
        val = getattr(args, arg_name)
        if val is not None:
            setattr(cfg, cfg_name, val)
    if args.no_norm_rews:
        cfg.norm_rews = False
    if args.hard_policy_loss:
        cfg.soft = False
    if args.no_terminal_on_episode_end:
        cfg.terminal_on_episode_end = False
    if args.no_epsilon_explore:
        cfg.explore_eps_start = 0.0
        cfg.explore_eps_final = 0.0
    if args.no_cuda:
        cfg.use_cuda = False
    if args.success_require_no_collision:
        cfg.success_require_no_collision = True
    if args.save_model:
        cfg.save_model = True
    return cfg


if __name__ == "__main__":
    train(parse_args())
