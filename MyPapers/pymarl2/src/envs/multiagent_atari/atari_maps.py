"""Supported PettingZoo Atari maps for the PyMARL2 adapter."""


ATARI_MAPS = {
    "space_invaders_v2": {
        "module": "pettingzoo.atari.space_invaders_v2",
        "n_agents": 2,
        "default_reward_mode": "positive_sum_without_bonus",
        "default_env_args": {
            "moving_shields": True,
            "alternating_control": False,
            "zigzaging_bombs": False,
            "fast_bomb": False,
            "invisible_invaders": False,
        },
    },
    "pong_v3": {
        "module": "pettingzoo.atari.pong_v3",
        "n_agents": 2,
        "default_reward_mode": "keep_alive",
        "default_env_args": {
            "num_players": 2,
            "game_version": "classic",
        },
    },
    "entombed_cooperative_v3": {
        "module": "pettingzoo.atari.entombed_cooperative_v3",
        "n_agents": 2,
        "default_reward_mode": "mean",
        "default_env_args": {},
    },
}


def get_map_params(map_name):
    if map_name not in ATARI_MAPS:
        raise KeyError(
            "Unknown Multi-Agent Atari map '{}'. Supported maps: {}".format(
                map_name, ", ".join(sorted(ATARI_MAPS))
            )
        )
    return ATARI_MAPS[map_name]
