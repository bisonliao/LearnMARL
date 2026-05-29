**Actor-Attention-Critic for Multi-Agent Reinforcement Learning**

ICML'2019

### 1 Introduction

我们提出一种CTDE范式下的Actor-Critic方法，叫做MAAC（Multi-Actor-Attention-Critic），创新点在于对集中训练的Critic使用注意力机制，让每个agent动态的学习和选择哪些agent需要关注，从而提升在复杂交互MARL场景下的agent的性能。

我们的方法不限 （合作/竞争/混合）场景、不限动作空间、不限奖励形式。

### 2 Related work

### 3 MAAC

![image-20260529152612664](img/image-20260529152612664.png)

### 4 Experiments

实验使用的 MPE 环境，简单摘录一张图表如下，更多数据见论文原文。

![image-20260529153308603](img/image-20260529153308603.png)

### 5 Conclusion

我们提出了一种用于在多智能体场景中训练去中心化策略的算法。核心思想是**利用注意力机制来筛选与 Critic 价值估计相关的信息**。

我们从以下三个维度分析了所提方法的性能：

- 智能体数量的变化（可扩展性）
- 不同的奖励配置（合作/竞争/混合）
- 相关观测信息的范围（局部观测 vs. 全局信息）

实验结果展现出良好的前景，我们计划未来将该方法扩展到**更复杂、动态性更强的多智能体环境**中。

### 6 代码

提供了[官方代码](https://github.com/shariqiqbal2810/MAAC)，基于pytorch，看起来还比较正常，虽然比较久远了。