import importlib
import os

import numpy as np

from ..multiagentenv import MultiAgentEnv
from .atari_maps import get_map_params


class MultiAgentAtariEnv(MultiAgentEnv):
    """PettingZoo Atari parallel-env adapter for the PyMARL2 env interface."""

    def __init__(
        self,
        map_name="space_invaders_v2",
        scenario_args=None,
        obs_type="ram",
        full_action_space=False,
        max_cycles=1000,
        reward_mode=None,
        state_mode="ram",
        state_last_action=False,
        state_timestep_number=False,
        normalize_obs=True,
        ram_stack=1,
        random_noop_max=0,
        reward_scale=1.0,
        reward_clip=None,
        seed=None,
        seed_with_worker=False,
        keep_alive_reward=0.01,
        lose_point_penalty=1.0,
        competitive_bonus_value=200.0,
        render_mode=None,
        auto_rom_install_path=None,
    ):
        self.map_name = map_name
        self.map_params = get_map_params(map_name)
        self.scenario_args = dict(self.map_params.get("default_env_args", {}))
        self.scenario_args.update(dict(scenario_args or {}))
        self.obs_type = obs_type
        self.full_action_space = full_action_space
        self.episode_limit = int(max_cycles)
        self.reward_mode = reward_mode or self.map_params["default_reward_mode"]
        self.state_mode = state_mode
        self.state_last_action = bool(state_last_action)
        self.state_timestep_number = bool(state_timestep_number)
        self.normalize_obs = bool(normalize_obs)
        self.ram_stack = int(ram_stack)
        if self.ram_stack < 1:
            raise ValueError("ram_stack must be >= 1, got {}".format(ram_stack))
        if self.ram_stack > 1 and self.obs_type != "ram":
            raise ValueError("ram_stack is only supported when obs_type='ram'.")
        self.random_noop_max = int(random_noop_max)
        if self.random_noop_max < 0:
            raise ValueError("random_noop_max must be >= 0, got {}".format(random_noop_max))
        self.reward_scale = float(reward_scale)
        self.reward_clip = reward_clip
        self.seed_value = seed
        self._rng = np.random.RandomState(seed if seed is not None else None)
        self.keep_alive_reward = float(keep_alive_reward)
        self.lose_point_penalty = float(lose_point_penalty)
        self.competitive_bonus_value = float(competitive_bonus_value)
        self.render_mode = render_mode
        self.auto_rom_install_path = self._resolve_repo_path(auto_rom_install_path)

        self.episode_steps = 0
        self._episode_count = 0
        self._last_info = {}
        self._stats = {
            "episode_limit": 0,
            "atari_terminated": 0,
            "atari_truncated": 0,
        }
        self._reset_episode_stats()

        self.env = self._make_env()
        self.possible_agents = list(getattr(self.env, "possible_agents", []))
        if not self.possible_agents:
            self._normalise_reset(self._reset_env(self.seed_value))
            self.possible_agents = list(getattr(self.env, "possible_agents", self.env.agents))

        self.n_agents = len(self.possible_agents)
        expected_agents = int(self.map_params.get("n_agents", self.n_agents))
        if self.n_agents != expected_agents:
            raise ValueError(
                "Multi-Agent Atari map '{}' expected {} agents, got {} agents: {}".format(
                    self.map_name, expected_agents, self.n_agents, self.possible_agents
                )
            )
        self.agent_index = {agent: i for i, agent in enumerate(self.possible_agents)}

        self.agent_obs_sizes = [self._flatdim(self.env.observation_space(agent)) for agent in self.possible_agents]
        self.obs_frame_size = max(self.agent_obs_sizes)
        self.obs_size = self.obs_frame_size * self.ram_stack
        self.agent_action_sizes = [self._action_size(self.env.action_space(agent)) for agent in self.possible_agents]
        self.n_actions = max(self.agent_action_sizes)

        self.obs_frames = {
            agent: [
                np.zeros(self.agent_obs_sizes[i], dtype=np.float32)
                for _ in range(self.ram_stack)
            ]
            for i, agent in enumerate(self.possible_agents)
        }
        self.obs = {
            agent: np.zeros(self.obs_size, dtype=np.float32)
            for agent in self.possible_agents
        }
        self.last_action = np.zeros((self.n_agents, self.n_actions), dtype=np.float32)
        self.active_agents = set(self.possible_agents)
        self.terminated = False

        self.reset()
        self.state_size = len(self.get_state())

    def _resolve_repo_path(self, path):
        if path in (None, ""):
            return None
        path = os.path.expanduser(str(path))
        if os.path.isabs(path):
            return path
        repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
        return os.path.join(repo_root, path)

    def _make_env(self):
        kwargs = dict(self.scenario_args)
        kwargs.update({
            "obs_type": self.obs_type,
            "full_action_space": self.full_action_space,
            "max_cycles": self.episode_limit,
            "render_mode": self.render_mode,
        })
        if self.auto_rom_install_path is not None:
            kwargs["auto_rom_install_path"] = self.auto_rom_install_path

        try:
            module = importlib.import_module(self.map_params["module"])
            return module.parallel_env(**kwargs)
        except ImportError as exc:
            raise ImportError(
                "Could not import PettingZoo Atari map '{}'. Install Atari dependencies "
                "with `pip install 'pettingzoo[atari]==1.24.3'` or install "
                "`multi-agent-ale-py` for the current PettingZoo version. Original error: {}".format(
                    self.map_name, exc
                )
            )
        except OSError as exc:
            raise OSError(
                "Could not create PettingZoo Atari map '{}'. Atari ROMs are required; "
                "install them with AutoROM or pass env_args.auto_rom_install_path to a ROM directory. "
                "Original error: {}".format(self.map_name, exc)
            )

    def _flatdim(self, space):
        if hasattr(space, "shape") and space.shape is not None:
            return int(np.prod(space.shape))
        if hasattr(space, "n"):
            return int(space.n)
        raise TypeError("Unsupported Atari observation space: {}".format(space))

    def _action_size(self, space):
        if hasattr(space, "n"):
            return int(space.n)
        raise TypeError("MultiAgentAtariEnv supports discrete action spaces only.")

    def _normalise_reset(self, result):
        if isinstance(result, tuple) and len(result) == 2:
            return result[0], result[1]
        return result, {}

    def _normalise_step(self, result):
        if len(result) == 5:
            return result
        if len(result) == 4:
            obs, rewards, dones, infos = result
            return obs, rewards, dones, {agent: False for agent in dones}, infos
        raise ValueError("Unexpected PettingZoo Atari step return of length {}".format(len(result)))

    def _reset_env(self, seed):
        try:
            return self.env.reset(seed=seed)
        except TypeError:
            return self.env.reset()

    def _empty_obs(self, agent):
        del agent
        return np.zeros(self.obs_size, dtype=np.float32)

    def _empty_frame_obs(self, agent):
        return np.zeros(self.agent_obs_sizes[self.agent_index[agent]], dtype=np.float32)

    def _flatten_obs(self, obs):
        flat = np.asarray(obs, dtype=np.float32).reshape(-1)
        if self.normalize_obs:
            flat = flat / 255.0
        return flat

    def _padded(self, values, size):
        out = np.zeros(size, dtype=np.float32)
        if values is None:
            return out
        values = np.asarray(values, dtype=np.float32).reshape(-1)
        out[: min(len(values), size)] = values[:size]
        return out

    def _stacked_agent_obs(self, agent):
        frames = self.obs_frames[agent]
        return np.concatenate([
            self._padded(frame, self.obs_frame_size) for frame in frames
        ]).astype(np.float32)

    def _update_agent_obs(self, observations, infos=None, reset_stack=False):
        del infos
        for agent in self.possible_agents:
            if agent in observations:
                frame = self._flatten_obs(observations[agent])
            else:
                frame = self._empty_frame_obs(agent)

            if reset_stack:
                self.obs_frames[agent] = [frame.copy() for _ in range(self.ram_stack)]
            else:
                self.obs_frames[agent] = self.obs_frames[agent][1:] + [frame]
            self.obs[agent] = self._stacked_agent_obs(agent)
        self.active_agents = set(getattr(self.env, "agents", []))

    def _active_action_dict(self, actions):
        actions = np.asarray(actions).reshape(-1)
        self.last_action = np.zeros((self.n_agents, self.n_actions), dtype=np.float32)
        action_dict = {}
        for agent in self.possible_agents:
            agent_id = self.agent_index[agent]
            action = int(actions[agent_id])
            action = min(max(action, 0), self.agent_action_sizes[agent_id] - 1)
            self.last_action[agent_id, action] = 1.0
            if agent not in self.active_agents:
                continue
            action_dict[agent] = action
        return action_dict

    def _noop_action_dict(self):
        return {
            agent: 0
            for agent in self.possible_agents
            if agent in self.active_agents
        }

    def _reset_episode_stats(self):
        self._episode_reward_raw_sum = 0.0
        self._episode_reward_raw_positive_sum = 0.0
        self._episode_reward_shared_unscaled = 0.0
        self._episode_reward_shared = 0.0
        self._episode_competitive_bonus_count = 0
        self._episode_noop_steps = 0
        self._episode_action_counts = None
        self._episode_agent_raw_rewards = {}
        if hasattr(self, "possible_agents"):
            self._episode_agent_raw_rewards = {
                agent: 0.0 for agent in self.possible_agents
            }
        if hasattr(self, "n_actions"):
            self._episode_action_counts = np.zeros((self.n_agents, self.n_actions), dtype=np.float32)

    def _raw_reward_values(self, rewards):
        return [float(rewards.get(agent, 0.0)) for agent in self.possible_agents]

    def _competitive_bonus_count(self, values):
        return sum(1 for value in values if value >= self.competitive_bonus_value)

    def _shared_reward(self, rewards, terminated):
        values = self._raw_reward_values(rewards)
        if not values:
            return 0.0

        if self.reward_mode == "mean":
            return float(np.mean(values))
        if self.reward_mode == "sum":
            return float(np.sum(values))
        if self.reward_mode == "positive_sum":
            return float(np.sum(np.maximum(values, 0.0)))
        if self.reward_mode == "positive_sum_without_bonus":
            cleaned = []
            for value in values:
                if value >= self.competitive_bonus_value:
                    value -= self.competitive_bonus_value
                cleaned.append(max(value, 0.0))
            return float(np.sum(cleaned))
        if self.reward_mode == "keep_alive":
            negative_events = sum(1 for value in values if value < 0.0)
            positive_events = sum(1 for value in values if value > 0.0)
            reward = self.keep_alive_reward
            reward += positive_events * self.keep_alive_reward
            reward -= negative_events * self.lose_point_penalty
            if terminated and negative_events:
                reward -= self.lose_point_penalty
            return float(reward)
        raise ValueError("Unknown Atari reward_mode '{}'".format(self.reward_mode))

    def _transform_reward(self, reward):
        reward = float(reward) * self.reward_scale
        if self.reward_clip in (None, "none", False):
            return reward
        if self.reward_clip == "sign":
            return float(np.sign(reward))
        if self.reward_clip == "positive":
            return 1.0 if reward > 0.0 else 0.0
        if self.reward_clip == "unit":
            return float(np.clip(reward, -1.0, 1.0))
        raise ValueError("Unknown Atari reward_clip '{}'".format(self.reward_clip))

    def _record_actions(self):
        if self._episode_action_counts is None:
            self._episode_action_counts = np.zeros((self.n_agents, self.n_actions), dtype=np.float32)
        self._episode_action_counts += self.last_action

    def _update_episode_rewards(self, raw_rewards, reward_unscaled, reward):
        self._episode_reward_raw_sum += float(np.sum(raw_rewards)) if raw_rewards else 0.0
        self._episode_reward_raw_positive_sum += float(np.sum(np.maximum(raw_rewards, 0.0))) if raw_rewards else 0.0
        self._episode_reward_shared_unscaled += float(reward_unscaled)
        self._episode_reward_shared += float(reward)
        self._episode_competitive_bonus_count += self._competitive_bonus_count(raw_rewards)
        for agent, value in zip(self.possible_agents, raw_rewards):
            self._episode_agent_raw_rewards[agent] = self._episode_agent_raw_rewards.get(agent, 0.0) + float(value)

    def _episode_info(self):
        info = {
            "atari_episode_reward_raw_sum": float(self._episode_reward_raw_sum),
            "atari_episode_reward_raw_positive_sum": float(self._episode_reward_raw_positive_sum),
            "atari_episode_reward_shared_unscaled": float(self._episode_reward_shared_unscaled),
            "atari_episode_reward_shared": float(self._episode_reward_shared),
            "atari_episode_competitive_bonus_count": float(self._episode_competitive_bonus_count),
            "atari_episode_noop_steps": float(self._episode_noop_steps),
            "atari_episode_reward_scale": float(self.reward_scale),
        }
        if self.reward_clip not in (None, "none", False):
            info["atari_episode_reward_clipped"] = 1.0
        for agent in self.possible_agents:
            info["atari_episode_reward_raw_{}".format(agent)] = float(
                self._episode_agent_raw_rewards.get(agent, 0.0)
            )
        if self._episode_action_counts is not None:
            total_actions = float(np.sum(self._episode_action_counts))
            info["atari_episode_action_total"] = total_actions
            for action_id in range(self.n_actions):
                action_count = float(np.sum(self._episode_action_counts[:, action_id]))
                info["atari_episode_action_{}_count".format(action_id)] = action_count
                info["atari_episode_action_{}_frac".format(action_id)] = (
                    action_count / total_actions if total_actions > 0.0 else 0.0
                )
        return info

    def _scalar_info(self, infos):
        out = {}
        for agent, info in infos.items():
            if not isinstance(info, dict):
                continue
            for key, value in info.items():
                if isinstance(value, (int, float, np.integer, np.floating, bool)):
                    out["{}_{}".format(agent, key)] = float(value)
        return out

    def step(self, actions):
        if self.terminated:
            return 0.0, True, {"episode_limit": self.episode_steps >= self.episode_limit}

        obs, rewards, terminations, truncations, infos = self._normalise_step(
            self.env.step(self._active_action_dict(actions))
        )
        self._record_actions()
        self.episode_steps += 1
        self._update_agent_obs(obs, infos)

        active_or_possible = self.possible_agents
        terminated = all(bool(terminations.get(agent, True)) for agent in active_or_possible)
        truncated = all(bool(truncations.get(agent, False)) for agent in active_or_possible)
        episode_limit = self.episode_steps >= self.episode_limit or truncated
        self.terminated = terminated or truncated or self.episode_steps >= self.episode_limit

        raw_rewards = self._raw_reward_values(rewards)
        reward_unscaled = self._shared_reward(rewards, self.terminated)
        reward = self._transform_reward(reward_unscaled)
        self._update_episode_rewards(raw_rewards, reward_unscaled, reward)

        info = self._scalar_info(infos)
        info.update({
            "episode_limit": bool(episode_limit),
            "atari_terminated": float(terminated),
            "atari_truncated": float(truncated),
            "atari_reward_raw_sum": float(np.sum(raw_rewards)) if raw_rewards else 0.0,
            "atari_reward_raw_mean": float(np.mean(raw_rewards)) if raw_rewards else 0.0,
            "atari_reward_shared_unscaled": float(reward_unscaled),
            "atari_reward_shared": float(reward),
            "atari_competitive_bonus_count": float(self._competitive_bonus_count(raw_rewards)),
        })
        for agent, value in zip(self.possible_agents, raw_rewards):
            info["atari_reward_raw_{}".format(agent)] = float(value)

        if self.terminated:
            info.update(self._episode_info())
            for key in ("episode_limit", "atari_terminated", "atari_truncated"):
                self._stats[key] = self._stats.get(key, 0) + int(bool(info.get(key, False)))
        self._last_info = info
        return reward, self.terminated, info

    def get_obs(self):
        return np.asarray([self.get_obs_agent(i) for i in range(self.n_agents)], dtype=np.float32)

    def get_obs_agent(self, agent_id):
        agent = self.possible_agents[agent_id]
        return self._padded(self.obs.get(agent, self._empty_obs(agent)), self.obs_size)

    def get_obs_size(self):
        return self.obs_size

    def get_state(self):
        if self.state_mode == "ram":
            for agent in self.possible_agents:
                if agent in self.active_agents:
                    state = self.get_obs_agent(self.agent_index[agent])
                    break
            else:
                state = self.get_obs_agent(0)
        elif self.state_mode == "obs":
            state = np.concatenate([self.get_obs_agent(i) for i in range(self.n_agents)]).astype(np.float32)
        else:
            raise ValueError("Unknown Atari state_mode '{}'".format(self.state_mode))

        if self.state_last_action:
            state = np.append(state, self.last_action.flatten())
        if self.state_timestep_number:
            state = np.append(state, self.episode_steps / self.episode_limit)
        return state.astype(np.float32)

    def get_state_size(self):
        return self.state_size

    def get_avail_actions(self):
        return [self.get_avail_agent_actions(i) for i in range(self.n_agents)]

    def get_avail_agent_actions(self, agent_id):
        agent = self.possible_agents[agent_id]
        avail = np.zeros(self.n_actions, dtype=np.int32)
        if agent in self.active_agents:
            avail[: self.agent_action_sizes[agent_id]] = 1
        else:
            avail[0] = 1
        return avail

    def get_total_actions(self):
        return self.n_actions

    def reset(self):
        seed = None if self.seed_value is None else int(self.seed_value) + self._episode_count
        self._episode_count += 1
        if seed is not None:
            self._rng = np.random.RandomState(seed + 1000003)
        obs, infos = self._normalise_reset(self._reset_env(seed))
        self.episode_steps = 0
        self.terminated = False
        self._reset_episode_stats()
        self.last_action = np.zeros((self.n_agents, self.n_actions), dtype=np.float32)
        self._update_agent_obs(obs, infos, reset_stack=True)
        self._last_info = self._scalar_info(infos)

        if self.random_noop_max > 0:
            noop_steps = int(self._rng.randint(0, self.random_noop_max + 1))
            for _ in range(noop_steps):
                if self.terminated:
                    break
                obs, rewards, terminations, truncations, infos = self._normalise_step(
                    self.env.step(self._noop_action_dict())
                )
                self.episode_steps += 1
                self._episode_noop_steps += 1
                self._update_agent_obs(obs, infos)
                terminated = all(bool(terminations.get(agent, True)) for agent in self.possible_agents)
                truncated = all(bool(truncations.get(agent, False)) for agent in self.possible_agents)
                self.terminated = terminated or truncated or self.episode_steps >= self.episode_limit
                self._last_info = self._scalar_info(infos)

            self.last_action = np.zeros((self.n_agents, self.n_actions), dtype=np.float32)

        return self.get_obs(), self.get_state()

    def render(self):
        return self.env.render()

    def close(self):
        self.env.close()

    def seed(self):
        return self.seed_value

    def save_replay(self):
        pass

    def get_stats(self):
        return dict(self._stats)
