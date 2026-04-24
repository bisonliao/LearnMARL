**PantheonRL-A MARL Library for Dynamic Training Interactions**

AAAI, 2022

### 1、Introduction

我们提出了PantheonRL，支持动态训练交互（dynamic training interactions）的多智能体强化学习软件包，它支持：

1. dynamic training interactions: self-play, round-robin, few-shot, zero-shot training
2. 基于SB3，SB3提供基本的RL算法
3. web界面发起和监控实验

Pantheon，是万神殿的意思。

### 2、Related Work

类似的库有MAVA 和 PyMARL，但他们提供的是固定的MARL算法实现和环境。

而PettingZoo则是侧重于MARL环境的提供。

我们的工作更像是PettingZoo和RLLib的组合，提供了一定程度的agent定制化。每个智能体对象都配备了自己的回放缓冲区和学习算法，允许用户轻松混合和匹配智能体、交换它们的角色，并为自适应多智能体强化学习单独进行微调。

### 3、PantheonRL Framework

我们的设计是把 n 个agent的训练拆分为 n 个单智能体RL实例。PantheonRL把 n 个智能体区分为 自我智能体 和 n-1 个其他伙伴智能体。每个智能体都配备自己的回放缓冲区和学习算法。一个关键的设计特征是，每个智能体的学习算法可以从现成的 SB3 算法中选择，例如 PPO，而无需任何修改。

<img src="img/image-20260415084627815.png" alt="image-20260415084627815" style="zoom:80%;" />

官方示例代码片段：

```python
"""
This is a simple example training script for PettingZoo environments. It also
demonstrates how to handle environments where the partners have different
observation and action spaces.

To run this script, remember to first install pettingzoo's classic environments
via `pip install "pettingzoo[classic]"`

You can also swap out tictactoe_v3 with some other classic environment
"""

from pettingzoo.classic import tictactoe_v3 as e

from stable_baselines3 import PPO

from pantheonrl.common.agents import OnPolicyAgent
from pantheonrl.envs.pettingzoo import PettingZooAECWrapper

# We have a simple wrapper class that converts PettingZoo environments to
# work with our framework.
#
# WARNING: PettingZoo environments with complex spaces may not be directly
# compatible with our agents.
env = PettingZooAECWrapper(e.env())


print(env.n_players)
# PettingZoo has many multi-player environments. To ensure that each agent
# understands their specific observation/action space, use the getDummyEnv
# function.
for i in range(env.n_players - 1):
    partner = OnPolicyAgent(PPO('MlpPolicy', env.getDummyEnv(i), verbose=1))

    # The second parameter ensures that the partner is assigned to a certain
    # player number. Forgetting this parameter would mean that all of the
    # partner agents can be picked as `player 2`, but none of them can be
    # picked as `player 3`.
    env.add_partner_agent(partner, player_num=i + 1)

ego = PPO('MlpPolicy', env, verbose=1)
ego.learn(total_timesteps=100000)
```



### 代码开放

[这里](https://github.com/Stanford-ILIAD/PantheonRL)，能够比较方便的安装和训练起来。虽然有依赖tf，但主体还是基于Pytorch的。

但我觉得PantheonRL的API设计不好理解，我估计用不好它，它的影响力应该也打不开。

简单的训练了一个overcooked任务，能够收敛。