from functools import partial
import sys
import os

from .multiagentenv import MultiAgentEnv

from .starcraft import StarCraft2Env
from .matrix_game import OneStepMatrixGame
from .stag_hunt import StagHunt
from .mpe import MPEEnv

def env_fn(env, **kwargs) -> MultiAgentEnv:
    return env(**kwargs)

def lazy_gfootball_env(**kwargs) -> MultiAgentEnv:
    from .gfootball import GoogleFootballEnv
    return GoogleFootballEnv(**kwargs)

def lazy_multiagent_atari_env(**kwargs) -> MultiAgentEnv:
    from .multiagent_atari import MultiAgentAtariEnv
    return MultiAgentAtariEnv(**kwargs)

REGISTRY = {}
REGISTRY["sc2"] = partial(env_fn, env=StarCraft2Env)
REGISTRY["stag_hunt"] = partial(env_fn, env=StagHunt)
REGISTRY["one_step_matrix_game"] = partial(env_fn, env=OneStepMatrixGame)
REGISTRY["mpe"] = partial(env_fn, env=MPEEnv)
REGISTRY["gfootball"] = lazy_gfootball_env
REGISTRY["ma_atari"] = lazy_multiagent_atari_env

if sys.platform == "linux":
    os.environ.setdefault("SC2PATH", "~/StarCraftII")
