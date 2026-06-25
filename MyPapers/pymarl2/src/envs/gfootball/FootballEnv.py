import numpy as np
import gfootball.env as football_env
from gfootball.env import config as football_config
from gfootball.env import observation_preprocessing
from ..multiagentenv import MultiAgentEnv
import gym
import torch as th


class GoogleFootballEnv(MultiAgentEnv):

    def __init__(
        self,
        dense_reward=False,
        write_full_episode_dumps=False,
        write_goal_dumps=False,
        dump_freq=0,
        render=False,
        num_agents=4,
        time_limit=200,
        time_step=0,
        map_name='academy_counterattack_hard',
        stacked=False,
        representation="simple115",
        rewards='scoring,checkpoints',
        logdir='football_dumps',
        write_video=False,
        number_of_right_players_agent_controls=0,
        seed=0,
        state_last_action=False,
    ):
        self.dense_reward = dense_reward
        self.write_full_episode_dumps = write_full_episode_dumps
        self.write_goal_dumps = write_goal_dumps
        self.dump_freq = dump_freq
        self.render = render
        self.n_agents = num_agents
        self.episode_limit = time_limit
        self.time_step = time_step
        self.env_name = map_name
        self.stacked = stacked
        self.representation = representation
        self.rewards = rewards
        self.logdir = logdir
        self.write_video = write_video
        self.number_of_right_players_agent_controls = number_of_right_players_agent_controls
        self.seed = seed
        self.state_last_action = state_last_action

        self._validate_player_controls()
        self.env = football_env.create_environment(
            write_full_episode_dumps=self.write_full_episode_dumps,
            write_goal_dumps=self.write_goal_dumps,
            env_name=self.env_name,
            stacked=self.stacked,
            representation=self.representation,
            rewards=self.rewards,
            logdir=self.logdir,
            render=self.render,
            write_video=self.write_video,
            dump_frequency=self.dump_freq,
            number_of_left_players_agent_controls=self.n_agents,
            number_of_right_players_agent_controls=self.number_of_right_players_agent_controls,
            channel_dimensions=(observation_preprocessing.SMM_WIDTH, observation_preprocessing.SMM_HEIGHT))
        self.env.seed(self.seed)

        action_space = self.env.action_space
        if hasattr(action_space, "nvec"):
            self.n_actions = int(action_space.nvec[0])
        else:
            self.n_actions = int(action_space.n)

        self.action_space = [gym.spaces.Discrete(self.n_actions) for _ in range(self.n_agents)]
        obs_space = self.env.observation_space
        if self.n_agents == 1:
            obs_space_low = obs_space.low
            obs_space_high = obs_space.high
        else:
            obs_space_low = obs_space.low[0]
            obs_space_high = obs_space.high[0]
        self.observation_space = [
            gym.spaces.Box(low=obs_space_low, high=obs_space_high, dtype=obs_space.dtype)
            for _ in range(self.n_agents)
        ]

        self.obs = None
        self.last_action = np.zeros((self.n_agents, self.n_actions), dtype=np.float32)
        self._episode_score_reward = 0.0
        self._stats = {
            "battle_won": 0,
            "draw": 0,
            "football_goal_diff": 0.0,
        }

    def _validate_player_controls(self):
        scenario_config = football_config.Config({"level": self.env_name}).ScenarioConfig()
        max_left_players = int(scenario_config.controllable_left_players)
        max_right_players = int(scenario_config.controllable_right_players)
        if self.n_agents < 1:
            raise ValueError("gfootball env_args.num_agents must be at least 1.")
        if self.n_agents > max_left_players:
            raise ValueError(
                "gfootball map '{}' supports at most {} controllable left players, "
                "but env_args.num_agents={} was requested. Set env_args.num_agents "
                "to <= {} or choose a multi-player scenario such as "
                "academy_3_vs_1_with_keeper / academy_counterattack_easy / "
                "academy_counterattack_hard.".format(
                    self.env_name,
                    max_left_players,
                    self.n_agents,
                    max_left_players,
                )
            )
        if self.number_of_right_players_agent_controls > max_right_players:
            raise ValueError(
                "gfootball map '{}' supports at most {} controllable right players, "
                "but number_of_right_players_agent_controls={} was requested.".format(
                    self.env_name,
                    max_right_players,
                    self.number_of_right_players_agent_controls,
                )
            )

    def step(self, _actions):
        """Returns reward, terminated, info."""
        if th.is_tensor(_actions):
            actions = _actions.cpu().numpy()
        else:
            actions = _actions
        self.time_step += 1
        actions = np.asarray(actions).reshape(-1)
        if self.n_agents == 1 and self.number_of_right_players_agent_controls == 0:
            env_actions = int(actions[0])
        else:
            env_actions = actions.tolist()
        self.last_action = np.eye(self.n_actions, dtype=np.float32)[actions.astype(np.int64)]
        obs, rewards, done, infos = self.env.step(env_actions)
        infos = dict(infos)

        self.obs = obs
        self._episode_score_reward += self._to_float(infos.get("score_reward", 0.0))

        if not done and self.time_step >= self.episode_limit:
            done = True
            infos["episode_limit"] = True

        if done:
            self._add_episode_stats(infos)

        return self._reward_sum(rewards), done, infos

    def _reward_sum(self, rewards):
        return float(np.asarray(rewards, dtype=np.float32).sum())

    def _to_float(self, value):
        return float(np.asarray(value).reshape(-1)[0])

    def _extract_score(self):
        try:
            raw_obs = self.env.unwrapped.observation()
        except Exception:
            return None
        if isinstance(raw_obs, (list, tuple)) and raw_obs:
            raw_obs = raw_obs[0]
        if isinstance(raw_obs, dict) and "score" in raw_obs:
            score = np.asarray(raw_obs["score"]).reshape(-1)
            if score.size >= 2:
                return int(score[0]), int(score[1])
        return None

    def _add_episode_stats(self, infos):
        score = self._extract_score()
        if score is None:
            goal_diff = self._episode_score_reward
        else:
            left_score, right_score = score
            infos["football_left_score"] = float(left_score)
            infos["football_right_score"] = float(right_score)
            goal_diff = float(left_score - right_score)

        battle_won = float(goal_diff > 0.0)
        draw = float(goal_diff == 0.0)
        infos["football_goal_diff"] = goal_diff
        infos["battle_won"] = battle_won
        infos["draw"] = draw

        self._stats["battle_won"] += int(battle_won)
        self._stats["draw"] += int(draw)
        self._stats["football_goal_diff"] += goal_diff

    def get_obs(self):
        """Returns all agent observations in a list."""
        return self.obs.reshape(self.n_agents, -1)

    def get_obs_agent(self, agent_id):
        """Returns observation for agent_id."""
        return self.obs[agent_id].reshape(-1)

    def get_obs_size(self):
        """Returns the size of the observation."""
        return int(np.prod(self.observation_space[0].shape))

    def get_global_state(self):
        state = self.obs.flatten()
        if self.state_last_action:
            state = np.append(state, self.last_action.flatten())
        return state.astype(np.float32)

    def get_state(self):
        """Returns the global state."""
        return self.get_global_state()

    def get_state_size(self):
        """Returns the size of the global state."""
        state_size = self.get_obs_size() * self.n_agents
        if self.state_last_action:
            state_size += self.n_agents * self.n_actions
        return state_size

    def get_avail_actions(self):
        """Returns the available actions of all agents in a list."""
        return [[1 for _ in range(self.n_actions)] for agent_id in range(self.n_agents)]

    def get_avail_agent_actions(self, agent_id):
        """Returns the available actions for agent_id."""
        return self.get_avail_actions()[agent_id]

    def get_total_actions(self):
        """Returns the total number of actions an agent could ever take."""
        return self.action_space[0].n

    def reset(self):
        """Returns initial observations and states."""
        self.time_step = 0
        self._episode_score_reward = 0.0
        self.last_action = np.zeros((self.n_agents, self.n_actions), dtype=np.float32)
        self.obs = self.env.reset()

        return self.get_obs(), self.get_state()

    def render(self):
        pass

    def close(self):
        self.env.close()

    def seed(self):
        pass

    def save_replay(self):
        """Save a replay."""
        pass

    def get_stats(self):
        return dict(self._stats)
