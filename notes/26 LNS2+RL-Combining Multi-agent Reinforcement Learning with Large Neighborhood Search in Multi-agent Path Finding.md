**LNS2+RL-Combining Multi-agent Reinforcement Learning with Large Neighborhood Search in Multi-agent Path Finding**

AAAI, 2025

### 1、Introduction

多智能体路径规划（MAPF）是物流和仓库管理中的一个关键组成部分，其重点是为在已知环境中的机器人团队规划最短无碰撞路径。

这个领域有很多算法，其中LNS2，是一种优先规划（prioritized planning ）算法，PP+SIPPS。它的特点是快、对于比较简单的场景很有效，但是在复杂场景下会有较多的碰撞。

而基于MARL的算法，训练慢却在复杂场景下质量比PP类算法高（碰撞更少）。

论文把两者结合起来，扬长避短，这个方法叫做 LNS2+RL。在训练的早期阶段，使用费时的基于MARL的算法搜索碰撞少的路径，后期则切换到PP+SIPPS算法，依赖SIPPS算法进一步修复agent没有达到的目标。

实验中，我们只训练了一个MARL模型，把它用于 LNS2+RL，在很多agent密度很高的不同场景测试，这些场景下的团队大小、地图结构都不同于训练时候的场景。实验结果显示效果很好。而且我们还在一个真实的仓库环境测试了 LNS2+RL。

#### 为什么不能简单的用图论中的最短路径搜索解决？

<img src="img/image-20260414092558336.png" alt="image-20260414092558336" style="zoom:80%;" />

### 2、Prior Work

### 3、Background

<img src="img/image-20260414081843119.png" alt="image-20260414081843119" style="zoom:80%;" />

### 4、Method

![image-20260414090316262](img/image-20260414090316262.png)

### 5、Experiments

摘录一张图，更详细的见原文

![image-20260414090800900](img/image-20260414090800900.png)

乍一看，觉得奇怪，似乎点画线是成功率对吧（上升趋势），每个子图下，红色的都没有绿色的高，也就是LNS2+RL打不过LNS2呀。

再结合上面说的CP只对LNS2+RL / LNS2有效，那点画线应该是CP，不是成功率，实线才是成功率，就说得通了。因为x轴也不是训练时间，而是agent个数

### 6、Conclusion

本文提出 LNS2+RL，一种将多智能体强化学习（MARL）与大邻域搜索（LNS2）融合的新型 MAPF 算法。其核心思路是：在迭代修复的早期阶段，用 MARL 规划器替代传统的 PP+SIPPS，以更高质量（更少冲突）的路径应对高难度子问题；随着冲突减少，算法自适应切换回快速的 PP+SIPPS，高效清理剩余冲突，从而在解质量与计算效率间取得平衡。实验表明，LNS2+RL 在高密度、复杂地图任务上，成功率与剩余冲突数均显著优于 LNS2、LaCAM、EECBS 和 SCRIMP 等基线方法，且在真实仓库混合仿真中验证了其实用性。

### 代码开放

提供了代码，[这里](https://github.com/marmotlab/LNS2-RL)