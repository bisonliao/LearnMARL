**(HAPPO)Trust region policy optimisation in multi-agent reinforcement learning**

ICLR, 2022

### 1 Introduction

在单智能体RL中，通过在当前策略的可信邻域内优化策略，从而避免朝着风险方向进行激进的更新，信赖域学习可以保证每次迭代的性能单调提高。这也是TRPO/PPO算法的主要思想。

但是简单地将策略梯度方法应用于MARL就会失效，原因就是之前说的环境不稳定的问题。通过CTDE范式，将所有agent的局部观测和动作应用到中心化的价值函数的训练，每个智能体会相应地调整其策略参数，因此CTDE范式允许将单智能体策略梯度方法直接扩展到多智能体场景，例如MAPPO方法。然而，这些方法是为同质代理设计的（即共享相同的动作空间和策略参数），这在很大程度上限制了它们的适用性，并可能损害性能。

我们提出了HATRPO和HAPPO方法，他们具备单调改进保证。更重要的是，HATRPO/HAPPO 不要求智能体的同质性，也不要求对联合 Q 函数的可分解性有任何其他限制性假设。

### 2 PRELIMINARIES

### 3 MULTI-AGENT TRUST REGION LEARNING

前面两章一堆数学定理/公式，看不懂，先忽略。

### 4 PRACTICALALGORITHMS

![image-20260401163252503](img/image-20260401163252503.png)

### 5 EXPERIMENTS

从实验结果来看，HAPPO/HATRPO在SMAC任务里并没有太多优势，但是在ma-mujoco任务里有显著优势。论文认为是由于SMAC任务**不够困难**，无法有效区分算法能力。而MuJoCo任务需要**异构策略**（不同身体部位需要不同的控制策略），且智能体数量越多，优势差距越大。因此，论文的核心贡献在需要异构策略的复杂多智能体连续控制任务上体现得最为明显。

<img src="img/image-20260401163835225.png" alt="image-20260401163835225" style="zoom:80%;" />

根据论文内容和 Multi-Agent MuJoCo 环境的标准命名约定，**mxn-agent** 中的数字含义如下：

| 符号  | 含义                            | 说明                                 |
| :---- | :------------------------------ | :----------------------------------- |
| **m** | 智能体数量                      | 参与协作的独立智能体总数             |
| **n** | 每个智能体控制的身体部位/关节数 | 每个智能体负责控制的关节或自由度数量 |

### 6 CONCLUSION

本文成功将信任域学习扩展到多智能体强化学习场景，提出了首个具有理论保证的单调改进性质的MARL算法。核心贡献是多智能体优势分解引理，该引理无需参数共享或联合价值函数可分解的假设。基于此，作者开发了两个实用算法HATRPO和HAPPO，在SMAC和Multi-Agent MuJoCo基准测试中均达到state-of-the-art性能。未来工作方向是将安全约束融入HATRPO/HAPPO，提出严格的安全感知MARL解决方案。

### 代码开放

有提供，在[这里](https://github.com/cyanrain7/Trust-Region-Policy-Optimisation-in-Multi-Agent-Reinforcement-Learning)

### HARL系列

北大研发了一系列的HARL算法，代码开放在[这里](https://github.com/PKU-MARL/HARL)， 论文在[这里](https://jmlr.org/papers/v25/23-0488.html)

This repository contains the **official implementation** of **Heterogeneous-Agent Reinforcement Learning (HARL)** algorithms, including **HAPPO**, **HATRPO**, **HAA2C**, **HADDPG**, **HATD3**, **HAD3QN**, and **HASAC**, based on PyTorch. ***HARL algorithms are markedly different from MAPPO in that they are generally applicable to heterogeneous agents and are supported by rigorous theories, often achieving superior performance.*** 

**Key features**

- HARL algorithms achieve coordinated agent updates by employing the *sequential update scheme*, different from the *simultaneous update scheme* utilized by MAPPO and MADDPG.
- HARL algorithms enjoy theoretical guarantees of **monotonic improvement** and **convergence to equilibrium**, ensuring their efficacy in promoting cooperative behavior among agents.
- Both on-policy and off-policy HARL algorithms, exemplified by **HAPPO** and **HASAC** respectively, demonstrate superior performance across a wide range of benchmarks.

代码安装、执行还是比较清晰简单的：

```shell
(harl) bison@DESKTOP-131BM3V:~/HARL/examples$ python train.py --algo happo --exp_name test --seed 42
Env pettingzoo_mpe Task simple_spread_v2-continuous Algo happo Exp test
```

