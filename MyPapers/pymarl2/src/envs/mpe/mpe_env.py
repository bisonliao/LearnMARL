import importlib

import numpy as np

from ..multiagentenv import MultiAgentEnv
from .battle_won import make_battle_won_plugin


class MPEEnv(MultiAgentEnv):
    """PettingZoo/MPE2 parallel-env adapter for the PyMARL2 env interface."""

    def __init__(
        self,
        map_name="simple_spread_v3",
        scenario_args=None,
        reward_aggregation="mean",
        state_mode="entity",
        seed=None,
        seed_with_worker=False,
        battle_won_enable=True,
        battle_won_config=None,
        reward_shaping=None,
    ):
        self.map_name = map_name
        self.scenario_args = dict(scenario_args or {})
        self.reward_aggregation = reward_aggregation
        self.state_mode = state_mode
        self.seed_value = seed
        self.reward_shaping = self._parse_reward_shaping(reward_shaping)
        self.episode_steps = 0
        self._episode_count = 0
        self._last_shaping_potential = None
        self.battle_won_plugin = make_battle_won_plugin(
            self.map_name,
            battle_won_config,
            enabled=battle_won_enable,
        )

        self.env = self._make_env()
        self.possible_agents = list(getattr(self.env, "possible_agents", []))
        if not self.possible_agents:
            self.env.reset(seed=self.seed_value)
            self.possible_agents = list(getattr(self.env, "possible_agents", self.env.agents))
        self.n_agents = len(self.possible_agents)
        self.agent_index = {agent: i for i, agent in enumerate(self.possible_agents)}

        self.agent_obs_sizes = [self._flatdim(self._obs_space(agent)) for agent in self.possible_agents]
        self.obs_size = max(self.agent_obs_sizes)
        self.agent_action_sizes = [self._action_size(self.env.action_space(agent)) for agent in self.possible_agents]
        self.n_actions = max(self.agent_action_sizes)
        self.episode_limit = int(self.scenario_args.get("max_cycles", getattr(self.env, "max_cycles", 25)))

        self.obs = {agent: np.zeros(self.agent_obs_sizes[i], dtype=np.float32)
                    for i, agent in enumerate(self.possible_agents)}
        self.action_masks = {agent: self._static_avail_actions(i)
                             for i, agent in enumerate(self.possible_agents)}
        self.terminated = False
        self._last_info = {}
        self._stats = {
            "episode_limit": 0,
            "mpe_terminated": 0,
            "mpe_truncated": 0,
        }

        self.reset()
        self.state_size = len(self.get_state())

    def _make_env(self):
        errors = []
        for package in ("mpe2", "pettingzoo.mpe"):
            try:
                module = self._import_scenario(package)
                return module.parallel_env(**self.scenario_args)
            except ImportError as exc:
                errors.append("{}: {}".format(package, exc))
            except AttributeError as exc:
                errors.append("{}: {}".format(package, exc))
        raise ImportError(
            "Could not import MPE scenario '{}'. Install a Python 3.9+ environment with "
            "`pip install mpe2==1.1.0`, or use a PettingZoo version that still ships MPE. "
            "Import attempts: {}".format(self.map_name, "; ".join(errors))
        )

    def _import_scenario(self, package):
        try:
            return importlib.import_module("{}.{}".format(package, self.map_name))
        except ImportError as module_error:
            try:
                root = importlib.import_module(package)
                return getattr(root, self.map_name)
            except (ImportError, AttributeError):
                raise module_error

    def _flatdim(self, space):
        try:
            from gymnasium.spaces import utils as gymnasium_utils
            return int(gymnasium_utils.flatdim(space))
        except Exception:
            pass

        try:
            from gym.spaces import utils as gym_utils
            return int(gym_utils.flatdim(space))
        except Exception:
            pass

        if hasattr(space, "shape") and space.shape is not None:
            return int(np.prod(space.shape))
        if hasattr(space, "n"):
            return int(space.n)
        raise TypeError("Unsupported observation space: {}".format(space))

    def _obs_space(self, agent):
        space = self.env.observation_space(agent)
        if hasattr(space, "spaces") and "observation" in space.spaces:
            return space.spaces["observation"]
        return space

    def _flatten_obs(self, obs, agent):
        try:
            from gymnasium.spaces import utils as gymnasium_utils
            flat = gymnasium_utils.flatten(self._obs_space(agent), obs)
        except Exception:
            try:
                from gym.spaces import utils as gym_utils
                flat = gym_utils.flatten(self._obs_space(agent), obs)
            except Exception:
                flat = np.asarray(obs)
        return np.asarray(flat, dtype=np.float32).reshape(-1)

    def _action_size(self, space):
        if hasattr(space, "n"):
            return int(space.n)
        raise TypeError(
            "MPEEnv currently supports discrete action spaces only. "
            "Set scenario_args.continuous_actions=False for '{}'.".format(self.map_name)
        )

    def _empty_obs(self, agent):
        return np.zeros(self.agent_obs_sizes[self.agent_index[agent]], dtype=np.float32)

    def _padded(self, values, size):
        out = np.zeros(size, dtype=np.float32)
        if values is None:
            return out
        values = np.asarray(values, dtype=np.float32).reshape(-1)
        out[: min(len(values), size)] = values[:size]
        return out

    def _normalise_reset(self, result):
        if isinstance(result, tuple) and len(result) == 2:
            return result[0], result[1]
        return result, {}

    def _reset_env(self, seed):
        try:
            return self.env.reset(seed=seed)
        except TypeError:
            return self.env.reset()

    def _normalise_step(self, result):
        if len(result) == 5:
            return result
        if len(result) == 4:
            obs, rewards, dones, infos = result
            return obs, rewards, dones, {agent: False for agent in dones}, infos
        raise ValueError("Unexpected PettingZoo step return of length {}".format(len(result)))

    def _active_action_dict(self, actions):
        actions = np.asarray(actions).reshape(-1)
        active_agents = set(getattr(self.env, "agents", []))
        action_dict = {}
        for agent in self.possible_agents:
            if agent not in active_agents:
                continue
            agent_id = self.agent_index[agent]
            action = int(actions[agent_id])
            action = min(max(action, 0), self.agent_action_sizes[agent_id] - 1)
            avail = self.action_masks.get(agent, self._static_avail_actions(agent_id))
            if action >= len(avail) or avail[action] <= 0:
                valid = np.flatnonzero(avail[: self.agent_action_sizes[agent_id]] > 0)
                action = int(valid[0]) if len(valid) else 0
            action_dict[agent] = action
        return action_dict

    def _split_obs_and_mask(self, obs):
        if isinstance(obs, dict) and "observation" in obs:
            return obs["observation"], obs.get("action_mask")
        return obs, None

    def _static_avail_actions(self, agent_id):
        avail = np.zeros(self.n_actions, dtype=np.int32)
        avail[: self.agent_action_sizes[agent_id]] = 1
        return avail

    def _update_agent_obs(self, observations, infos=None):
        infos = infos or {}
        for agent in self.possible_agents:
            if agent in observations:
                obs, obs_mask = self._split_obs_and_mask(observations[agent])
                self.obs[agent] = self._flatten_obs(obs, agent)
            else:
                obs_mask = None
                self.obs[agent] = self._empty_obs(agent)

            info = infos.get(agent, {})
            info_mask = info.get("action_mask") if isinstance(info, dict) else None
            mask = obs_mask if obs_mask is not None else info_mask
            if mask is None:
                self.action_masks[agent] = self._static_avail_actions(self.agent_index[agent])
            else:
                self.action_masks[agent] = self._padded(mask, self.n_actions).astype(np.int32)

    def _aggregate_reward(self, rewards):
        values = [float(rewards.get(agent, 0.0)) for agent in self.possible_agents]
        if self.reward_aggregation == "mean":
            return float(np.mean(values)) if values else 0.0
        if self.reward_aggregation == "sum":
            return float(np.sum(values))
        if self.reward_aggregation == "first":
            return values[0] if values else 0.0
        raise ValueError("Unknown reward_aggregation '{}'".format(self.reward_aggregation))

    def _parse_reward_shaping(self, config):
        config = dict(config or {})
        mode = str(config.get("mode", "none")).lower()
        return {
            "mode": mode,
            "cover_distance": float(config.get("cover_distance", 0.1)),
            "max_distance_coef": float(config.get("max_distance_coef", 0.0)),
            "hinge_coef": float(config.get("hinge_coef", 0.0)),
            "progress_coef": float(config.get("progress_coef", 0.0)),
            "terminal_success_bonus": float(config.get("terminal_success_bonus", 0.0)),
        }

    def _reward_shaping_enabled(self):
        return self.reward_shaping.get("mode", "none") not in ("none", "off", "false")

    def _scalar_info(self, infos):
        out = {}
        for agent, info in infos.items():
            if not isinstance(info, dict):
                continue
            for key, value in info.items():
                if isinstance(value, (int, float, np.integer, np.floating, bool)):
                    out["{}_{}".format(agent, key)] = float(value)
        return out

    def _entity_state(self):
        unwrapped = getattr(self.env, "unwrapped", self.env)
        world = getattr(unwrapped, "world", None)
        if world is None and hasattr(unwrapped, "aec_env"):
            world = getattr(unwrapped.aec_env, "world", None)
        if world is None:
            return self._obs_state()

        entities = list(getattr(world, "entities", []))
        if not entities:
            return self._obs_state()

        features = []
        for entity in entities:
            state = getattr(entity, "state", None)
            is_agent = 1.0 if entity in getattr(world, "agents", []) else 0.0
            is_landmark = 1.0 if entity in getattr(world, "landmarks", []) else 0.0
            color = self._padded(getattr(entity, "color", np.zeros(3, dtype=np.float32)), 3)
            pos = self._padded(getattr(state, "p_pos", np.zeros(getattr(world, "dim_p", 2))), 2)
            vel = self._padded(getattr(state, "p_vel", np.zeros(getattr(world, "dim_p", 2))), 2)
            comm = self._padded(getattr(state, "c", np.zeros(getattr(world, "dim_c", 0))), getattr(world, "dim_c", 0))
            base = np.asarray([
                is_agent,
                is_landmark,
                float(getattr(entity, "movable", False)),
                float(getattr(entity, "collide", False)),
                float(getattr(entity, "size", 0.0)),
                float(getattr(entity, "mass", getattr(entity, "initial_mass", 0.0))),
            ], dtype=np.float32)
            features.extend([base, color, pos, vel, comm])
        return np.concatenate(features).astype(np.float32)

    def _obs_state(self):
        return np.concatenate([self.get_obs_agent(i) for i in range(self.n_agents)]).astype(np.float32)

    def _pettingzoo_state(self):
        if not hasattr(self.env, "state"):
            return self._obs_state()
        state = self.env.state()
        return np.asarray(state, dtype=np.float32).reshape(-1)

    def _world(self):
        unwrapped = getattr(self.env, "unwrapped", self.env)
        world = getattr(unwrapped, "world", None)
        if world is None and hasattr(unwrapped, "aec_env"):
            world = getattr(unwrapped.aec_env, "world", None)
        return world

    def _simple_spread_min_dists(self, world):
        if self.map_name != "simple_spread_v3" or world is None:
            return None
        agents = list(getattr(world, "agents", []))
        landmarks = list(getattr(world, "landmarks", []))
        if not agents or not landmarks:
            return None

        min_dists = []
        for landmark in landmarks:
            dists = [
                float(np.linalg.norm(agent.state.p_pos - landmark.state.p_pos))
                for agent in agents
            ]
            min_dists.append(min(dists))
        return np.asarray(min_dists, dtype=np.float32)

    def _shaping_potential(self, min_dists):
        cover_distance = self.reward_shaping["cover_distance"]
        hinge = np.maximum(min_dists - cover_distance, 0.0)
        return -float(np.sum(hinge))

    def _shape_reward(self, reward, world, terminated):
        if not self._reward_shaping_enabled():
            return reward, {}

        min_dists = self._simple_spread_min_dists(world)
        if min_dists is None:
            return reward, {}

        cover_distance = self.reward_shaping["cover_distance"]
        max_dist = float(np.max(min_dists))
        hinge = float(np.sum(np.maximum(min_dists - cover_distance, 0.0)))
        covered = int(np.sum(min_dists < cover_distance))
        success = covered == len(min_dists)

        max_distance_component = -self.reward_shaping["max_distance_coef"] * max_dist
        hinge_component = -self.reward_shaping["hinge_coef"] * hinge

        potential = self._shaping_potential(min_dists)
        if self._last_shaping_potential is None:
            progress_delta = 0.0
        else:
            progress_delta = potential - self._last_shaping_potential
        self._last_shaping_potential = potential
        progress_component = self.reward_shaping["progress_coef"] * progress_delta

        terminal_component = 0.0
        if terminated and success:
            terminal_component = self.reward_shaping["terminal_success_bonus"]

        shaping_reward = (
            max_distance_component
            + hinge_component
            + progress_component
            + terminal_component
        )
        info = {
            "mpe_reward_base": float(reward),
            "mpe_reward_shaping": float(shaping_reward),
            "mpe_reward_max_distance_penalty": float(max_distance_component),
            "mpe_reward_hinge_penalty": float(hinge_component),
            "mpe_reward_progress": float(progress_component),
            "mpe_reward_terminal_success_bonus": float(terminal_component),
        }
        return float(reward + shaping_reward), info

    def step(self, actions):
        if self.terminated:
            return 0.0, True, {"episode_limit": self.episode_steps >= self.episode_limit}

        obs, rewards, terminations, truncations, infos = self._normalise_step(
            self.env.step(self._active_action_dict(actions))
        )
        self.episode_steps += 1
        self._update_agent_obs(obs, infos)
        world = self._world()
        if world is not None:
            self.battle_won_plugin.update(world)

        terminated = all(bool(terminations.get(agent, True)) for agent in self.possible_agents)
        truncated = all(bool(truncations.get(agent, False)) for agent in self.possible_agents)
        episode_limit = self.episode_steps >= self.episode_limit or truncated
        self.terminated = terminated or truncated or self.episode_steps >= self.episode_limit

        reward = self._aggregate_reward(rewards)
        info = self._scalar_info(infos)
        info.update({
            "episode_limit": bool(episode_limit),
            "mpe_terminated": float(terminated),
            "mpe_truncated": float(truncated),
        })
        reward, shaping_info = self._shape_reward(reward, world, self.terminated)
        info.update(shaping_info)
        if self.terminated:
            if world is not None:
                info.update(self.battle_won_plugin.final_info(world))
            for key in ("episode_limit", "mpe_terminated", "mpe_truncated"):
                self._stats[key] = self._stats.get(key, 0) + int(bool(info.get(key, False)))
            if "battle_won" in info:
                self._stats["battle_won"] = self._stats.get("battle_won", 0) + int(bool(info["battle_won"]))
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
        if self.state_mode == "entity":
            return self._entity_state()
        if self.state_mode == "obs":
            return self._obs_state()
        if self.state_mode == "pettingzoo":
            return self._pettingzoo_state()
        raise ValueError("Unknown state_mode '{}'".format(self.state_mode))

    def get_state_size(self):
        return self.state_size

    def get_avail_actions(self):
        return [self.get_avail_agent_actions(i) for i in range(self.n_agents)]

    def get_avail_agent_actions(self, agent_id):
        agent = self.possible_agents[agent_id]
        return self.action_masks.get(agent, self._static_avail_actions(agent_id))

    def get_total_actions(self):
        return self.n_actions

    def reset(self):
        seed = None if self.seed_value is None else int(self.seed_value) + self._episode_count
        self._episode_count += 1
        obs, infos = self._normalise_reset(self._reset_env(seed))
        self.episode_steps = 0
        self.terminated = False
        self._last_shaping_potential = None
        self._update_agent_obs(obs, infos)
        world = self._world()
        if world is not None:
            self.battle_won_plugin.reset(world)
        self._last_info = self._scalar_info(infos)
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
