import numpy as np


def _dist(entity_a, entity_b):
    return float(np.linalg.norm(entity_a.state.p_pos - entity_b.state.p_pos))


def _goal(world):
    for agent in getattr(world, "agents", []):
        goal = getattr(agent, "goal_a", None)
        if goal is not None:
            return goal
    return None


class NullBattleWon:
    def reset(self, world):
        pass

    def update(self, world):
        pass

    def final_info(self, world):
        return {}


class SimpleReferenceBattleWon:
    def __init__(self, config):
        self.goal_distance = float(config.get("goal_distance", 0.1))

    def reset(self, world):
        pass

    def update(self, world):
        pass

    def final_info(self, world):
        agents = list(getattr(world, "agents", []))
        distances = []

        for speaker in agents:
            target_agent = getattr(speaker, "goal_a", None)
            target_landmark = getattr(speaker, "goal_b", None)
            if target_agent is None or target_landmark is None:
                continue
            distances.append(_dist(target_agent, target_landmark))

        if not distances:
            return {"battle_won": 0.0}

        distances = np.asarray(distances, dtype=np.float32)
        success = bool(np.all(distances < self.goal_distance))

        return {
            "battle_won": float(success),
            "mpe_reference_agents_at_goal": float(np.sum(distances < self.goal_distance)),
            "mpe_reference_goal_success_rate": float(np.mean(distances < self.goal_distance)),
            "mpe_reference_goal_dist_mean": float(distances.mean()),
            "mpe_reference_goal_dist_max": float(distances.max()),
        }


class SimpleSpreadBattleWon:
    def __init__(self, config):
        self.cover_distance = float(config.get("landmark_cover_distance", 0.1))
        self.diagnostic_distances = tuple(float(v) for v in config.get(
            "diagnostic_cover_distances",
            (0.15, 0.2, 0.25),
        ))
        self.require_no_final_collision = bool(config.get("require_no_final_collision", False))
        self.last_info = {}

    def reset(self, world):
        self.last_info = {}

    def update(self, world):
        self.last_info = self._info(world)

    def final_info(self, world):
        return self._info(world)

    def _info(self, world):
        agents = list(getattr(world, "agents", []))
        landmarks = list(getattr(world, "landmarks", []))
        if not agents or not landmarks:
            return {"battle_won": 0.0}

        min_dists = []
        covered = 0
        for landmark in landmarks:
            dist = min(_dist(agent, landmark) for agent in agents)
            min_dists.append(dist)
            covered += int(dist < self.cover_distance)

        collisions = self._collisions(agents)
        all_covered = covered == len(landmarks)
        no_collision_ok = not self.require_no_final_collision or collisions == 0
        battle_won = float(all_covered and no_collision_ok)
        min_dists = np.asarray(min_dists, dtype=np.float32)

        return {
            "battle_won": battle_won,
            "mpe_spread_covered_landmarks": float(covered),
            "mpe_spread_coverage": float(covered / len(landmarks)),
            "mpe_spread_min_landmark_dist_mean": float(min_dists.mean()),
            "mpe_spread_min_landmark_dist_max": float(min_dists.max()),
            "mpe_spread_final_collisions": float(collisions),
            **self._diagnostic_threshold_info(min_dists, len(landmarks), no_collision_ok),
        }

    def _diagnostic_threshold_info(self, min_dists, n_landmarks, no_collision_ok):
        info = {}
        for distance in self.diagnostic_distances:
            covered = int(np.sum(min_dists < distance))
            suffix = self._distance_suffix(distance)
            info["mpe_spread_covered_landmarks_at_{}".format(suffix)] = float(covered)
            info["mpe_spread_coverage_at_{}".format(suffix)] = float(covered / n_landmarks)
            info["mpe_spread_success_at_{}".format(suffix)] = float(
                covered == n_landmarks and no_collision_ok
            )
        return info

    def _distance_suffix(self, distance):
        return ("{:.3f}".format(distance)).rstrip("0").rstrip(".").replace(".", "p")

    def _collisions(self, agents):
        collisions = 0
        for i, agent_i in enumerate(agents):
            if not getattr(agent_i, "collide", False):
                continue
            for agent_j in agents[i + 1:]:
                if not getattr(agent_j, "collide", False):
                    continue
                dist = _dist(agent_i, agent_j)
                min_dist = getattr(agent_i, "size", 0.0) + getattr(agent_j, "size", 0.0)
                collisions += int(dist < min_dist)
        return collisions


REGISTRY = {
    "simple_reference_v3": SimpleReferenceBattleWon,
    "simple_spread_v3": SimpleSpreadBattleWon,
}


def make_battle_won_plugin(map_name, config=None, enabled=True):
    if not enabled:
        return NullBattleWon()

    config = dict(config or {})
    if isinstance(config.get(map_name), dict):
        config = dict(config[map_name])

    plugin_cls = REGISTRY.get(map_name)
    if plugin_cls is None:
        return NullBattleWon()
    return plugin_cls(config)
