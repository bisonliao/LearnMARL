**Learning Multiagent Communication with Backpropagation**

NeurIPS，2016

### 1 Introduction

本文提出 **CommNet**：一个让多个完全合作的智能体通过**可学习的连续向量通信**进行协调的端到端神经网络模型；通信内容不是人工指定，而是与策略一起通过反向传播学习，且支持智能体数量动态变化。

### 2 Communication Model

所有agent共享CommNet网络的参数，CommNet由三部分组成

1. 观测编码层，将局部观测转化为内部状态，通常为MLP架构
2. 通信循环层，将内部状态和收到的消息作为输入，迭代出新的内部状态，并在agent间通信交换内部状态，通常为RNN架构（例如LSTM，GRU，对于简单任务也可以是MLP）
3. 动作决策层，将通信循环层迭代产生的最新内部状态作为输入，输出动作分布概率，通常为MLP架构

直接看伪代码：

```python
# ==========================================
#  CommNet 前向传播流程 (Forward Pass)
# ==========================================
# 输入：所有智能体的观测状态列表 s = [s_1, s_2, ..., s_J]
# 参数：通信步数 K, 智能体数量 J
# 输出：所有智能体的动作分布 a = [a_1, a_2, ..., a_J]
##### 特别注意：符号的上标是时间步或者迭代次数，下标是agent编号 ####

def commnet_forward(s_list, model_params):
    J = len(s_list)  # 智能体数量
    K = model_params.comm_steps  # 通信次数，例如 K=2
    
    # 1. 编码阶段 (Encoder)
    # 将每个智能体的原始观测 s 转换为初始隐藏状态 h^0
    # 公式：h^0_j = r(s_j)
    h = [] 
    for j in range(J):
        s_j = s_list[j]
        h_j = Encoder(s_j)  # 通常是全连接层或 Embedding
        h.append(h_j)
    
    # 初始化通信向量 c^0 为 0
    c = [zeros_like(h_j) for h_j in h]

    # 2. 通信循环阶段 (Communication Loop)
    # 在内部进行 K 次“思考”和“交流”，不消耗环境时间
    for k in range(K):
        h_next = []
        
        # 2.1 更新隐藏状态 (思考)
        # 公式：h^{k+1}_j = f_k(h^k_j, c^k_j)
        for j in range(J):
            # 每个智能体根据自己的状态 + 收到的消息，更新自己的大脑
            h_new_j = CommunicationModule(h[j], c[j]) 
            h_next.append(h_new_j)
        
        # 2.2 广播通信 (交流)
        # 公式：c^{k+1}_j = (1 / (J-1)) * sum(h^{k+1}_{j'} for j' != j)
        # 所有智能体把更新后的 h 广播出去，每个人收到其他人的平均值
        sum_h = sum(h_next)  # 所有智能体 h 的总和
        
        for j in range(J):
            # 减去自己的 h，得到其他人的总和，然后求平均
            others_sum = sum_h - h_next[j]
            c[j] = others_sum / (J - 1)
        
        # 更新 h 进入下一步通信
        h = h_next

    # 3. 解码阶段 (Decoder)
    # 通信结束后，用最终的隐藏状态 h^K 决定动作
    # 公式：a_j ~ q(h^K_j)
    actions = []
    for j in range(J):
        action_prob = Decoder(h[j])  # 输出动作概率分布 (Softmax)
        actions.append(action_prob)
    
    return actions

# ==========================================
#  环境交互主循环 (Environment Loop)
# ==========================================
def run_episode(env, model):
    s_list = env.reset()  # 获取初始观测 [s_1, ..., s_J]
    done = False
    
    while not done:
        # 1. 模型决策
        action_probs = commnet_forward(s_list, model)
        
        # 2. 采样动作 (根据概率分布选择具体动作)
        actions = [sample(prob) for prob in action_probs]
        
        # 3. 执行动作，环境更新
        # 环境返回新的观测 s_next 和奖励 r
        s_list, rewards, done = env.step(actions)
        
        # 4. 存储数据用于训练 (s, a, r, s_next)
        buffer.store(s_list, actions, rewards)
    
    # 5. 训练更新 (反向传播)
    train_model(buffer, model)
```

数据流动图：

```shell
[环境 Environment]
    │
    ▼ (提供原始观测)
[观测状态 s_1, s_2, ... s_J]  <-- 这是输入，每个智能体不一样
    │
    ▼ (编码 Encoder r)
[隐藏状态 h^0_1, h^0_2, ... h^0_J] <-- 这是大脑初始想法
    │
    ├───────────────────────────────┐
    ▼ (通信循环 K 次)                │
    │                               │
    │ 1. 更新大脑：h_new = f(h, c)   │
    │ 2. 广播消息：c = mean(h_others)│ <── 这里 h 在变，c 也在变
    │                               │
    └───────────────────────────────┘
    │
    ▼ (最终隐藏状态 h^K)
[解码器 Decoder q]
    │
    ▼ (输出动作概率)
[动作 a_1, a_2, ... a_J]
    │
    ▼ (执行)
[环境 Environment] --> 产生奖励 R --> 反向传播更新参数
```

#### 如何与经典RL算法结合

这样理解：

1. 替换了神经网络的架构，只是输出头不同
2. 前向传播内部集成了多次通信和消化的过程
3. 损失函数和反向传播机制上，与经典的强化学习算法（如策略梯度、PPO 等）是完全兼容且透明的

<img src="img/image-20260325162402489.png" alt="image-20260325162402489" style="zoom:67%;" />

#### 与TarMAC的区别

![image-20260326080217010](img/image-20260326080217010.png)

#### 引入了RNN，是否涉及到BPTT？

CommNet 基础模型在环境时间步上状态重置，无需跨步 BPTT；但在使用 LSTM 处理部分可观测任务时，通常需携带跨步状态，此时需要跨步 BPTT，而通信步 *K* 始终需要反向传播。

<img src="img/image-20260325164014982.png" alt="image-20260325164014982" style="zoom:67%;" />

### 3 Related Work

### 4 Experiments

摘录一张表，详细的见论文原文

![image-20260325164626433](img/image-20260325164626433.png)

### 5 Discussion and Future Work

CommNet 是一个支持动态智能体数量、可学习连续通信的 MARL 控制器，在四个异构任务上均优于无通信/全连接/离散通信基线；未来可探索异构智能体类型和更大规模智能体群体的扩展。

### 代码开放

给了个[链接](http://cims.nyu.edu/~sainbar/commnet/)，访问不了了。