  **Stabilising Experience Replay for Deep Multi-Agent Reinforcement Learning**

ICML'2017

### 1 Introduction

IQL是重要的MARL方法，因为它能够很好的应对动作空间爆炸问题，有很好的扩展性。而且由于它只使用最新的rollout经验来更新算法，在实际工程中能够很好的应对MARL场景下典型的环境不稳定问题（也就是其他agent是环境的一部分，这些agent都在更新策略，导致环境dynamics是变化的）。

但是引入深度神经网络后的 IDQN 对于环境不稳定问题会更敏感，因为它使用了replay buffer，由于作为环境一部分的其他agent也在更新，所以replay buffer里的旧经验不再能反映当下的环境的dynamics，从而让模型的学习误入歧途。一些针对IDQN的优化手段对此会限制 replay buffer的大小或者干脆禁用replay buffer，以减少过时经验的干扰，但这样就让样本效率大大下降了，也影响MARL学习的稳定性。

本论文针对这个问题，提出了两个创新的优化手段：

1. 把replay buffer里的数据当作 off-environment data，引入重要性采样（想想PPO中的类似做法），老的经验数据会产生较低的重要性权重，从而把过时的数据自然的衰减掉，矫正他们的影响
2. 通过一个低维度的指纹（如训练轮数 `e` + 探索率 `ε`），让 agent 的 Q 网络知道这条经验来自训练的哪个阶段，从而学会"同一状态在不同训练时期可能有不同价值"，避免被过时经验误导。

在SMAC环境下的实验结果表明我们的方法对于稳定IQL（IDQN）的训练非常有效。

### 2 Related work

### 3 Background

IQL/IDQN方法中，每个agent各自学习自己的Q函数，输入只包括自己的部分观测和个别的全局state信息（在严格的decentralized POMDP设定下通常没有，但任务有时候会提供某些public signal如回合阶段标记等）。由于是基于部分观测，通常会在Q函数里使用RNN子网络来沉淀 action-observation 历史轨迹。另外当多个agent同质时，IQL/IDQN方法有时候会在多个agent间共享神经网络，这样可以提高样本利用率。

### 4 Method

理论推导依赖完全合作场景的假设；竞争场景需重新分析。奖励形式可以是共享的团队奖励，也可以是个体奖励。

#### 4.1.Importance Sampling

![image-20260529101623182](img/image-20260529101623182.png)

<img src="img/image-20260529102703481.png" alt="image-20260529102703481" style="zoom:67%;" />

#### 4.2. Fingerprints

![image-20260529105017134](img/image-20260529105017134.png)

<img src="img/image-20260529111017095.png" alt="image-20260529111017095" style="zoom:67%;" />

### 5 Experiments

摘录一个主要的结果图如下，更多信息见文档原文

![image-20260529110120448](img/image-20260529110120448.png)

### 6 Conclusion

本文提出了两种在深度多智能体强化学习中稳定经验回放的方法：多智能体重要性采样和指纹机制。我们在一个具有挑战性的分布式 StarCraft 微操任务上验证了这两种方法。实验结果表明，借助我们提出的方法，经验回放可以成功地与多智能体 Q 学习结合，实现深度多智能体价值函数的稳定训练。

### 7 代码

论文没有给出官方代码