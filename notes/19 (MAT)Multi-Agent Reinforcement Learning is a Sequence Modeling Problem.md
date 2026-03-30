**(MAT)Multi-Agent Reinforcement Learning is a Sequence Modeling Problem**

NeurIPS, 2022

### 1 Introduction

自回归的序列方法，不只是应用于NLP，在CV和RL上也引起了浓厚的研究兴趣。例如ViT。

在RL领域，Decision Transformer这个方法，就是在预先收集的离线数据上，以一种监督学习的方式，训练自回归序列模型。

自回归序列方法应用于RL的核心，是多agent优势分解理论和序列化更新方案（我理解主要是指mask机制使得逐步看到前面agent的动作结果）。

我们提出了MAT方法（Multi-Agent Transformer），不同于Decision Transformer，MAT使用在线的方式来训练模型，需要和环境交互、试错，采取on-policy算法。

### 2 Preliminaries

#### 2.2 Multi-Agent Advantage Decomposition Theorem

![image-20260330135249091](img/image-20260330135249091.png)

### 3 TheSurprising Connection Between MARL and Sequence Models

上图已经总结了。

### 4 TheMulti-Agent Transformer

<img src="img/image-20260330143603755.png" alt="image-20260330143603755" style="zoom:80%;" />

#### 解惑1

![image-20260330145725017](img/image-20260330145725017.png)

#### 解惑2

![image-20260330150542385](C:\GitHub\LearnMARL\notes\img\image-20260330150542385.png)