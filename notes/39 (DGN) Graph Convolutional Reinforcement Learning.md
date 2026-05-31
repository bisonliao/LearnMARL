**Graph Convolutional Reinforcement Learning**

ICLR'2020

### 1 Introduction

MARL领域，多个智能体之间学会协同是非常重要的。通信、平均场理论、因果影响三类手段被研究用来帮助多智能体间学会协同，但他们都有缺点/局限。

我们提出了一个利用图卷积的CTDE方法，基于DQN，所以叫做DGN。DGN在多个智能体间共享神经网络参数，每个智能体是图里的node，它的局部观测是node的属性；node和它的邻居智能体之间有边连接。然后DGN对这个图进行卷积计算，并且采用带注意力机制的关系卷积核计算每条边对本节点的权重。而且DGN还会对关系的表征进行时序正则化（temporally regularized），以帮助智能体学习协同策略。

实验表明，DGN 可以让智能体学习到有效的协同策略，性能上明显超过当下的SOTA方法。

### 2 Related work

#### 2.1 GCN

<img src="img/image-20260528084811040.png" alt="image-20260528084811040" style="zoom:80%;" />



### 3 Method

简单的说就是：DGN训练的时候，输入包括所有agent的完整graph进行前向传播和后向传播；DGN执行的时候，对每个agent来说，只输入本agent和它的邻居构成的子图进行前向传播，从而实现CTDE，但不是纯粹的CTDE，因为每个节点都需要和它的邻居进行通信，获得邻居的特征信息。

这里会带来一个误解：执行阶段，单个agent的每次决策，输入的一定是一个限于一跳的子图，那不管该已经训练好的模型有多少层卷积有多强的广大感受野，输入的数据就只有一跳，那一定不可能无中生有得到超出一跳的感受野。这个是错误的。

如果执行时真的只给模型一次性输入 ego-agent 与一跳邻居的静态子图，并且邻居的 latent features 不是由它们自己的邻居计算出来的，而只是原始一跳观测特征。那样两层、三层卷积确实无法获得真实两跳、三跳信息。但这不是论文中 DGN 执行阶段的设定。论文说执行时 agent 只需要来自邻居的 latent features，例如通过通信获得；latent features 本身可以是邻居经过图卷积后形成的表示，所以多跳信息可以沿图传播。

如果执行实现成“每个 agent 单独截取一跳子图并独立前向，不让邻居的表示携带其邻居信息”，那么确实会产生训练/执行 gap，并且执行感受野被限制在一跳。但按论文 DGN 的设计，执行阶段不是这样做的；它是每层只进行一跳通信，多层之后形成多跳感受野。因此论文意义上的 DGN 执行阶段并不一定限于一跳。



#### 3.1 Graph Convolution

<img src="img/image-20260528092455558.png" alt="image-20260528092455558" style="zoom:80%;" />

#### 3.2 Relation Kernel

<img src="img/image-20260528101708394.png" alt="image-20260528101708394" style="zoom:80%;" />

##### 疑问

<img src="img/image-20260528103449087.png" alt="image-20260528103449087" style="zoom:80%;" />

#### 3.3 Temporal Relation Regularization

<img src="img/image-20260528104741451.png" alt="image-20260528104741451" style="zoom:80%;" />

<img src="img/image-20260529122559806.png" alt="image-20260529122559806" style="zoom:80%;" />

### 4 Experiments

简单摘录实验结果如下，更多数据见原文。

![image-20260528105425725](img/image-20260528105425725.png)

### 5 Conclusion

我们提出了图卷积强化学习方法。DGN 能够自适应多智能体环境中底层图结构的动态变化，并利用带关系核的卷积操作，从逐步扩大的感受野中提取潜在特征，以学习协作策略。

此外，通过对智能体间的关系表征施加时间正则化约束，使协作行为在时间上更加一致稳定。

实验结果表明，在多种协作型多智能体场景中，DGN 的性能显著优于现有方法。

### 6 Code

提供了[官方代码](https://github.com/PKU-RL/DGN)，粗看代码是基于tensorflow和keras的。

让AI基于pymarl2提供的SMAC环境实现了一个文件的[clean_dgn.py](code/clean_dgn.py)，对于 2s3z 简单任务可以收敛：

![image-20260529134906870](img/image-20260529134906870.png)

对于SMAC这种共享全局奖励的任务，

1. 实现的时候采取了VDN机制把各个agent的Q值加起来求损失，
2. 没有开启KL散度正则,
3. agent的Q网络内部使用了RNN机制，而不是MLP



训练3s_vs_5z这个难度较高的任务，也能收敛：

![image-20260601072933194](img/image-20260601072933194.png)

