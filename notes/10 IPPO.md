**Is Independent Learning All You Need in the StarCraft Multi-Agent Challenge?**

### 1 Introduction

MARL架构有三种常见方案：

1. Independent Learning（IL），用单agent的方式来解决MARL，每个agent独立学习。主要问题是其他agent学习过程中导致的环境不稳定问题
2. 完全中心化的训练联合策略，输出联合动作的概率/价值。主要问题是动作空间的指数膨胀，且不方便分布式部署
3. CTDE，包括联合Q函数的价值分解（VDN，QMix）和 A-C类方法（中心化训练Critic网络+区中心化的Actor的方式）。其中价值分解的方式的一个主要问题是相对过度泛化（relative overgeneralization ？？），会让策略陷入次优，但它有个优势是支持连续动作空间

本论文呈现了Independent PPO在SMAC环境中取得SOTA或者相当的性能（例如超过MAPPO甚至QMix）。我们假定PPO的一些工程技巧例如梯度/价值裁剪可以消除理论上的局限（例如环境的不稳定问题）

### 2 Related Work

介绍了COMA、VDN、QMix、MADDPG、IQL、IAC等MARL领域基础算法的特点

### 3 Background

介绍了Dec-POMDP、CTDE、Trust Region Policy Optimization

### 4 IPPO

具体设计：

1. 各agent共享A-C神经网络参数
2. 各agent输入局部观测的最近几帧的堆叠。critic也只输入局部观测。
3. 使用全局的共享奖励。奖励不分解，每个agent直接使用全局奖励。这个在理论上不合理，涉及到credit assignment问题，但是论文强调了通过clipping等机制能克服
4. 调参很重要：clipping机制（包括policy/value clipping）、优势函数归一化、神经网络参数初始化（截断正态分布）
5. 论文中的IPPO方法没有用到POMDPs场景下常见的RNN+BPTT机制，而是通过帧堆叠+时序卷积（conv1d，因为SMAC环境下是结构化的局部观测）来处理。

作为对比，论文中还提到了另外一个方法IAC：

**IAC = Independent Actor-Critic**，是最基础的独立学习（Independent Learning）Actor-Critic 变体。

主要算法思路

1. **独立架构**：每个 agent 独立维护自己的 Actor 和 Critic 网络，参数可共享也可不共享；
2. **局部输入**：Actor 和 Critic 都只以该 agent 的**局部观测历史** 为输入；
3. **全局奖励**：所有 agent 使用相同的**团队标量奖励**进行更新，不做信用分解；
4. **标准 AC 更新**：使用常规的策略梯度 + TD 误差更新，**无 PPO 的 clipping、无中心化 critic、无多智能体信用分配机制**

### 5 Empirical Results

#### 5.1 IPPO性能

测试环境：SMAC的16个地图，最大的AI对手难度（SMAC任务通常是一组RL agent合作来对战游戏AI，游戏AI可以选择不同的难度， RL agent通常有不同的游戏角色和动作技能，但在RL agent的设计上是同构的，通过agent-id 和有效动作掩码来区分）

![image-20260312095801649](img/image-20260312095801649.png)

#### 5.2 中心化critic的作用

![image-20260312100914934](img/image-20260312100914934.png)

#### 5.3 消融实验

我们发现，在六个研究的 SMAC 地图中，既没有策略裁剪也没有价值裁剪的 IPPO（对应 IAC [9] 的一个变体）表现都很差。此外，我们发现策略裁剪对性能至关重要。

图就不贴了，曲线簇用了同色系，看不清。可以看原文。

### 6 Discussion

重申了前面的实验结果：

1. IPPO 性能超过了使用集中状态的多种算法，例如QMIX、MAPPO
2. PPO 的clipping，尤其是策略剪切，对性能至关重要
3. 至少在一些困难的 SMAC 地图上，IPPO这样一种不需要学习联合或集中值函数，也不以任何其他方式利用中心状态信息的算法达到了性能最优

### 7 Conclusion

尽管独立学习（IL）有理论缺陷，但简单的 IPPO 在 SMAC 基准上能达到甚至超越更复杂的 CTDE 方法（如 QMIX、MAPPO）。消融实验证明，PPO 的 **policy clipping** 是性能关键，它帮助独立学习缓解了环境非平稳性问题，且这种效果不能简单用"降低学习率"替代。在 SMAC 中，critic 使用全局状态信息（如 MAPPO/IPPO-c）反而可能损害性能，说明"更多信息≠更好学习"。

### 代码开放

无

但[epymarl](https://github.com/uoe-agents/epymarl)项目提供了ippo的实现。稍微有些差异，例如默认开启了rnn机制（可以配置关闭）

尝试用默认参数训练是可以收敛的：

```
python src/main.py --config=ippo --env-config=sc2 with env_args.map_name="2s3z"
```

![image-20260312104145413](img/image-20260312104145413.png)