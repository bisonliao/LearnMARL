**(QPLEX)DUPLEX DUELING MULTI-AGENT Q-Learning**

ICLR, 2021

### 1、Introduction

为了实现多智能体 Q 学习的有效 CTDE，关键是联合贪婪动作应当等同于各个智能体的个体贪婪动作的集合，这称为 IGM（个体-全局-最大化）原则。这个IGM原则提供了两个优势：

1. 在集中训练（学习联合Q函数）和分散执行（使用各自的Q函数）期间确保策略的一致性
2. 使得联合 Q 函数的一步 TD 目标的可扩展集中训练（从各自的 Q 函数推导联合贪婪动作选择）成为可能

然而代表性算法QMIX和VDN方法采取线性加和的结构，是IGM的充分但非必要条件。但这样的结构限制了它们可以表示的联合动作-价值函数类别，可能导致性能下降或训练不稳定的潜在风险。

QPLEX 引入了对决结构 Q = V + A 来表示联合和个体（双重）动作价值函数，然后将 IGM 原则重新形式化为基于优势的 IGM，充分实现 了IGM 原则。这种重构将IGM一致性转化为对优势函数取值范围的约束，从而促进具有线性分解结构的动作-价值函数学习。

QPLEX 显示了支持离线训练的能力，这是其他基线方法所不具备的。（注意不是off-policy，是offline training）它能够高效利用多来源离线数据，无需额外的在线探索。

### 2、Preliminaries

### 3、 QPLEX:DUPLEX DUELING MULTI-AGENT Q-LEARNING

#### 3.1 总体结构

![image-20260424101745557](img/image-20260424101745557.png)

#### 3.2 数据流转和损失函数

![image-20260424102031693](img/image-20260424102031693.png)

#### 3.3 解惑

![image-20260424105409815](img/image-20260424105409815.png)



<img src="img/image-20260521095239098.png" alt="image-20260521095239098" style="zoom:67%;" />

### 4、Experiments

只摘录部分结果，更多数据见原文

![image-20260424105629909](img/image-20260424105629909.png)

### 5、Conclusion

在本文中，我们介绍了QPLEX，一种新型的多智能体Q学习框架，它允许集中式端到端训练，并学会分解联合动作价值函数，以实现去中心化执行。QPLEX利用了双重决斗架构，有效编码了联合与个体贪婪动作选择上的IGM一致性约束。我们的理论分析表明，QPLEX实现了完整的IGM函数类。实证结果显示，它在在线和离线数据收集环境中都显著优于最先进的基线方法。特别是，QPLEX具备强大的支持离线训练的能力。这种能力为QPLEX提供了高样本效率以及利用离线多源数据集的机会。在连续动作空间中使用QPLEX的价值分解来研究离线多智能体强化学习将是一个有趣且有价值的方向。

### 6、代码开放

在[这里](https://github.com/wjh720/QPLEX)，粗看代码质量相当差，没有docker目录说cd docker，也没有提供requirements.txt什么的。

[PyMARL2](https://github.com/hijkzzz/pymarl2)实现了QPLEX，试了一条简单的任务，可以收敛：

```
python src/main.py --config=qplex --env-config=sc2 with env_args.map_name=3m
```

![image-20260424140316165](img/image-20260424140316165.png)

训练一个复杂的任务，也收敛了，不过600万步以后崩塌了：

```python
python src/main.py --config=qplex --env-config=sc2 with env_args.map_name=corridor
```

![image-20260430073201110](img/image-20260430073201110.png)