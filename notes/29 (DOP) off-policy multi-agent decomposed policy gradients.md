**(DOP) off-policy multi-agent decomposed policy gradients**

ICLR'2021

### 1、Introduction

Multi-agent Policy Gradient（MAPG）方法性能比Multi-agent value based approaches要差，主要是因为：

1. MAPG方法不支持off-policy learning，重要性采样的计算会因为多个agent的比值连乘导致方差指数级增加
2. 在centralized critic with decentralized actor (CCDA) 范式下，一个次优的actor 会通过critic 对其他agent的actor的训练造成负面影响。直观地，梯度更新会将智能体向能够提高全局 Q 值的方向移动，但其他智能体的动作的存在会导致对这些方向估计的方差很大。
3. 对于确定性的MAPG方法（deterministic policies，我理解是连续动作空间的，例如DDPG），有效的进行credit assignment是个挑战

（上面三个原因，一点都不直观，我没有看懂）

我们提出了一种multi-agent **d**ecomposed **o**ff-policy **p**olicy gradient method (DOP)， 把价值函数分解的思路引入multi-agent actor-critic框架里，将集中式评论者分解为依赖于局部动作的各个局部评论者的加权线性求和，并采取off-policy的方式训练，可以用于离散动作空间（stochastic policies）或者连续动作空间（deterministic policies）的任务。

线性分解critic的局限性就是它的表现能力有限，导致价值评估有偏差。但我们的研究显示这点瑕不掩瑜。

### 2、Background

### 3、Analysis

### 4、Decomposed Off-policy Policy Gradient

![image-20260422104350658](img/image-20260422104350658.png)

#### 算法伪代码：

![image-20260422105141464](img/image-20260422105141464.png)

#### 公式详解

![image-20260422123358740](img/image-20260422123358740.png)

### 5、Experiments

只摘录部分结果截图，更多信息见论文原文

![image-20260422105418327](img/image-20260422105418327.png)

### 6、Conclusion

本文首先明确指出当前主流多智能体策略梯度（MAPG）算法在性能上受限的三大核心瓶颈。为突破上述限制，本文提出了一种分解式Actor-Critic方法——DOP（Decomposed Off-Policy policy gradients）。该方法将价值分解思想引入多智能体策略梯度框架，通过线性分解集中式Critic，在保留集中训练优势的同时，天然实现了信用分配、缓解了CDM问题，并使多智能体随机策略的离线评估在计算上变得可行。

理论证明与实验评估一致表明，DOP能够在离散与连续动作空间下实现稳定且高效的多智能体离线策略学习，为多智能体强化学习中的策略梯度方法提供了兼具样本效率与训练稳定性的新范式。

### 7、代码公开

有，在[这里](https://github.com/TonghanWang/DOP)，从readme和issue来看，质量较差，维护欠缺，功能不全。

[PyMARL2](https://github.com/hijkzzz/pymarl2) 有实现DOP，质量应该高很多。