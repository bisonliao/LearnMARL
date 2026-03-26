**TarMAC: Targeted Multi-Agent Communication**

ICML，2020

### 1 Introduction

我们提出了TarMAC：

1. 合作型的多agent DRL框架，使用CTDE范式的Actor-Critic架构
2. 允许每一个agent 主动选择其他要通信的agent。这种有针对性的通信行为通过一个简单的基于签名的软注意力机制实现：发送者在发送消息的同时广播一个密钥，该密钥编码了消息的预期接收智能体的属性，并被接收者用来评估消息的相关性。
3. 该通信机制是隐式学习的，不需要任何注意力监督，而是通过使用任务奖励的端到端训练结果产生的。
4. 我们的实验结果显示：复杂的现实世界任务可能需要大量agent经历多轮的协作交流和推理，涉及大量信息、需要在记忆中保持，并通过高带宽通信通道进行交换；而不只是每个时间步进行一次通信。

### 2 Related Work

### 3 Technical Background

### 4 TarMAC: Targeted Multi-Agent Communication

明确把通信机制用于Actor-Critic架构下的Actor中，而Critic是一个输入所有agent的动作和隐藏层信息并输出一个标量Q值的中心化神经网络。其具体设计与 MADDPG一致。

![image-20260324100840973](img/image-20260324100840973.png)

#### **困惑1**

怎么支持多轮通信的时候不重复输入局部观测、不重复输出动作的？

<img src="img/image-20260324101030963.png" alt="image-20260324101030963" style="zoom: 80%;" />

#### 困惑2

<img src="img/image-20260324105622882.png" alt="image-20260324105622882" style="zoom:80%;" />

#### 困惑3

<img src="img/image-20260326075042440.png" alt="image-20260326075042440" style="zoom:80%;" />

### 5 Experiments

#### 特性对比

对比了几个MARL通信框架：IC3Net / ATOC / VAIN / CommNet / DIAL的特性：

<img src="img/image-20260324110507461.png" alt="image-20260324110507461" style="zoom: 50%;" />

#### 性能情况

![image-20260324104141261](img/image-20260324104141261.png)

### 6 Conclusion

我们介绍了TarMAC，一种用于多智能体强化学习的架构，它通过发送者-接收者的软注意机制以及多轮协作推理，实现了智能体之间的目标性连续通信。在四个不同环境中的评估表明，我们的模型能够学习直观的通信注意行为并提升性能，即使在非合作环境中，也仅以任务奖励作为唯一监督。虽然TarMAC使用连续向量作为消息，但也可以将其强制为离散形式。

### 代码开放

文中未明确声明开源代码