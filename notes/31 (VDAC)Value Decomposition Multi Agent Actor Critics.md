**(VDAC)Value Decomposition Multi Agent Actor Critics**

AAAI'2021

### 1 Introduction

论文指出，在MARL领域，on-policy A-C方法，例如COMA，在SMAC II 的某些场景下，性能不及QMIX。为了缩小这里的性能差距，论文提出了一个新方法叫Value-Decomposition Actor-Critic (VDAC)，它基于A2C框架，把全局的状态价值函数分解为各个agent的状态价值函数的加权线性和。并且论文通过实验尝试回答下面四个问题：

![image-20260521122557793](img/image-20260521122557793.png)

### 2 Related Work

略

### 3 Background

复习一下COMA的基本思想：

所有agent共享一套actor-critic网络；训练时候，全局的信息可以用于critic输入以帮助训练；COMA的Q价值函数的设计非常巧妙，可以输入其他所有agent的动作、全局状态、目标agent的id信息，输出目标agent的所有动作的价值，据此集合目标agent的动作分布，就可以计算目标agent的动作的价值期望，再用具体某动作的价值减去价值期望，就是该具体动作的优势，用于策略梯度更新。这就是反事实用于credit assign。

### 4 Methods

#### 4.1 算法设计

基线方法的理解，尤其是IAC和Naive Critic我傻傻的搞不清

![image-20260521123338243](img/image-20260521123338243.png)

简单的说：

1. `IAC` 是**完全去中心化**的（训练和执行都只看局部）；
2. `Naive Critic` 是**CTDE架构**（训练时 Critic 看全局，执行时 Actor 只看局部），但它的优势函数没有做任何个体贡献拆解，相当于“团队拿了奖金，大家平均发”。是MARL文献中常说的MAA2C

![image-20260521125506530](img/image-20260521125506530.png)

#### 4.2 VDAC vs. DOP

<img src="img/image-20260521132239611.png" alt="image-20260521132239611" style="zoom:80%;" />

### 5 Experiments

#### 5.1 整体结果

![image-20260521125716231](img/image-20260521125716231.png)

上图中黑色虚线的意义：

| 属性         | 说明                                                         |
| :----------- | :----------------------------------------------------------- |
| **代表对象** | SMAC 环境内置的 **heuristic AI（启发式规则智能体）**         |
| **行为策略** | 基于手工规则：如「攻击最近敌人」「集火残血单位」「保持阵型」等简单策略 |
| **图中作用** | **性能基准线（baseline）**：衡量学习算法是否真正「学会协同」，而非仅靠规则就能赢 |
| **数值特征** | 在多数困难地图（如 `3s5z`, `bane vs bane`）上胜率较低（常 < 20%），在简单地图上可能较高 |

#### 5.2 消融实验

| Ablation 编号        | 研究问题（RQ）               | 对比方法                                       | 核心验证目标                               |
| :------------------- | :--------------------------- | :--------------------------------------------- | :----------------------------------------- |
| Ablation 1即Figure 4 | RQ1: TD优势梯度够不够用？    | `Naive Critic` vs `COMA`                       | 验证「简单梯度」能否替代「复杂反事实梯度」 |
| Ablation 2即Figure 5 | RQ2: 值分解有没有用？        | `VDAC-sum` vs `IAC`                            | 验证「结构化信用分配」是否带来性能增益     |
| Ablation 3即Figure 6 | RQ3: VDAC vs QMIX 谁更实用？ | `VDAC-mix` vs `QMIX`                           | 验证「训练效率+性能」的权衡优势            |
| Ablation 4即Figure 7 | RQ4: VDAC哪些组件最关键？    | `VDAC-sum` vs `VDAC-mix(linear)` vs `VDAC-mix` | 验证「全局状态」+「非线性mixing」的必要性  |

<img src="img/image-20260521130321899.png" alt="image-20260521130321899" style="zoom:80%;" />

<img src="img/image-20260521130933383.png" alt="image-20260521130933383" style="zoom: 80%;" />

### 6 Conclusion

本文提出了一种新型信用分配型 Actor-Critic 框架，该框架通过强制全局状态价值与塑形后的局部状态价值之间满足单调性关系。理论上，我们证明了所提方法能够收敛至局部最优策略。实验上，在 StarCraft 微操基准任务上的测试表明，该方法有效弥合了多智能体 Actor-Critic 与 Q-learning 方法之间的性能差距，并在训练效率与最终性能之间取得了良好平衡。此外，我们通过一系列消融实验识别出影响算法性能的关键因素。未来工作中，我们计划将该框架应用于真实场景，例如半自动或全自动驾驶车辆的高速公路匝道汇入任务。

### 7 代码

官方没有提供代码，但是[玄策](https://github.com/agi-brain/xuance)这个年轻的库有提供。另外这个[热心网友](https://github.com/hahayonghuming/VDACs)也有提供。[pymarl2](https://github.com/hijkzzz/pymarl2)有提供，名字叫VMIX。

用pymarl2中的实现尝试训练了一个简单的场景：

```shell
python src/main.py --config=vmix --env-config=sc2 with env_args.map_name=2s3z
```

![image-20260522095448211](img/image-20260522095448211.png)

pymarl2的代码并不直观，因为要做到组件复用。我让cursor帮我根据pymarl2的实现，生成了[单文件版本](code/clean_vmix.py)，用简单任务训练可以收敛，不过环境的封装是依赖pymarl2已有的实现的：

```shell
python clean/clean_vmix.py
```

能够收敛，但感觉胜率还是不够高：

![image-20260523110059708](img/image-20260523110059708.png)