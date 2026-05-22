**QTRAN： Learning to Factorize with Transformation for Cooperative Multi-Agent Reinforcement learning**

venue：ICML 2019

### 1 Introduction

MARL有三类方法：

1. Independent Learning：典型代表有IPPO, IDQN, IQL
2. 中心化方法：典型代表有Guestrin et al. (2002b) and Kok & Vlassis (2006) 
3. CTDE方法：
   1. A-C类：典型代表有COMA，MADDPG，MA-SAC（这是我给的品牌名，论文标题是Multiagent Soft Q-Learning）
   2. 价值分解类：VDN和QMix

本文提出另外一种价值分解类的CTDE方法。

VDN/QMix这些值分解技术仍然存在结构限制，即 VDN 中的可加分解性和 QMIX 中的单调性，常常无法对本可分解的任务进行分解。本论文的目标是成功地分解任何可分解的任务，不受可加性/单调性问题的影响。（**确实，公地悲剧和囚徒困境就是典型的不符合VDN/QMix的假设的**，个体利益最大化往往可能伤及整体利益）

我们将原始的联合动作价值函数转化为一个新的、容易因式分解的函数，并且在两个函数中具有相同的最优动作。这是通过学习一个状态价值函数来完成的，该函数校正了代理部分可观测性问题的严重性。我们的方法叫做QTRAN。

QTRAN由以下相互连接的深度神经网络组成：(i) 联合动作值网络，(ii) 个体动作值网络，以及 (iii) 状态值网络。为了训练这一架构，我们为每个神经网络定义了适当的损失函数。



### 2 Background

#### 2.1 Dec-POMDPs and CTDE

#### 2.2  IGM Condition and Factorizable Task

![image-20260313083819041](img/image-20260313083819041.png)

### 3 QTRAN: Learning to Factorize with Transformation

#### 3.1  Conditions for the Factor Functions

![image-20260313085842019](img/image-20260313085842019.png)

##### 尝试更直观的理解：

![image-20260313095709439](img/image-20260313095709439.png)

#### 3.2 + 3.3 QTRAN的架构和损失函数

![image-20260313105353390](img/image-20260313105353390.png)

QTRAN里的V网络，是不是就是RL中的状态价值函数？答：不是！

<img src="img/image-20260313110627786.png" alt="image-20260313110627786" style="zoom:67%;" />

#### 3.4 Tracking the Joint Action-value Function Differently

![image-20260313112235096](img/image-20260313112235096.png)

bison:这个思想在COMA方法里也使用了。



![image-20260313131748249](img/image-20260313131748249.png)

### 4 Experiment

#### 4.1 Environments

两个环境：

1. Multi-domain Gaussian Squeeze：多个同构的agent要协同的分配资源才能让全局回报最大
2. Modified predator-prey（MPP）：只有多个猎手同时捕获到猎物才能得到全局正奖励1，否则-P的奖励

#### 4.2 Results

![image-20260313131514245](img/image-20260313131514245.png)

### 5 Conclusion

本文提出了 **QTRAN 方法**，通过变换将联合动作价值函数分解为个体函数，实现了集中训练与分散执行。

理论分析表明 QTRAN 能处理比 VDN 和 QMIX **更广泛的任务类别**，摆脱了加性和单调性结构约束。

实验结果证实 QTRAN 性能**显著优于前人方法**，尤其在非单调性较强的复杂协作场景中优势明显。

### 代码开放

有，在[这里](https://github.com/Sonkyunghwan/QTRAN)，从readme.md看不怎么规范，连requirements.txt都没有提供。 

从star和issues等数据看，影响力比较小，但实际训练中，`L_nopt` 约束过松、收敛慢、超参敏感、计算成本高。在SMAC等复杂 MARL 环境中，QMIX 的实际表现有时反而优于 QTRAN。

因此后来又有人在ICLR 2020发表了 QTRAN++，结果QTRAN++连代码都没有提供。

[pymarl2](https://github.com/hijkzzz/pymarl2)有实现QTRAN