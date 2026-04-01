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

#### 解惑3

类PPO伪代码：

```
for iteration = 1 to K do:

    # =========================================================================
    # 1. 数据收集阶段 (Inference / Rollout)
    # =========================================================================
    # 🔴 区别 1: 每个 Iteration 随机打乱智能体决策顺序 (Permutation)
    # 目的：保证公平性，逼近纳什均衡，避免固定顺序带来的偏差
    agent_order = Shuffle([1, 2, ..., n])  # i_1, i_2, ..., i_n

    for t = 1 to T (episode steps) do:
        # 获取所有智能体的局部观测
        obs_seq = [o^{i_1}, o^{i_2}, ..., o^{i_n}]  # Shape: [n, obs_dim]

        # 🔴 区别 2: Encoder 并行处理所有观测 (充当 Critic)
        # 输出 latent 表示 o_hat，同时用于计算价值 V 和作为 Decoder 的 Memory
        obs_latent = Encoder(obs_seq, params=φ)  # Shape: [n, d_model]
        
        # 🔴 区别 3: Decoder 自回归生成动作 (充当 Actor)
        # 标准 PPO 是所有 agent 同时并行输出动作；MAT 必须串行生成
        action_seq = [START_TOKEN]
        for m = 1 to n do:
            # 输入：已生成的动作序列 + Encoder 输出的观测表示 (Cross-Attention)
            # 注意：第 m 个智能体的动作依赖前 m-1 个智能体的动作
            prob = Decoder(action_seq, obs_latent, params=θ) 
            a^{i_m} = Sample(prob)
            action_seq.append(a^{i_m})
        
        # 执行联合动作 (环境中是同时执行的，但策略生成是串行的)
        joint_action = [a^{i_1}, ..., a^{i_n}]
        reward, next_obs = Env.step(joint_action)
        
        # 存入 Buffer
        Store(obs_seq, joint_action, reward, obs_latent)

    # =========================================================================
    # 2. 策略更新阶段 (Training / Update)
    # =========================================================================
    # 🔴 区别 4: 训练时是并行计算的 (Teacher Forcing)
    # 因为 Buffer 里已经有了所有动作，不需要像推理时那样串行生成
    for update_step = 1 to PPO_Epochs do:
        Batch = Sample(D, size=B)
        
        # --- Critic 更新 (Encoder) ---
        # 🔴 区别 5: Encoder 的损失是 MSE (Bellman Error)，而非 PPO Loss
        # 目标：最小化价值估计误差
        V_pred = ValueHead(Encoder(Batch.obs, φ))
        V_target = ComputeTDTarget(Batch.reward, V_pred)
        Loss_Encoder = MSE(V_pred, V_target)  # 公式 (4)

        # --- Actor 更新 (Decoder) ---
        # 计算优势函数 (基于 Encoder 输出的 V)
        Advantage = ComputeGAE(Batch.reward, V_pred)
        
        # 🔴 区别 6: Decoder 输入完整动作序列，利用 Masked Attention 并行计算
        # 标准 PPO 是独立计算每个 agent 的概率；MAT 是联合序列建模
        # Mask 确保计算第 m 个动作时只能看到 1~m-1 的动作
        Policy_Dist = Decoder(Batch.action_seq_shifted, Batch.obs_latent, params=θ)
        
        # 🔴 区别 7: 使用 PPO Clip Loss，但条件概率包含前序动作
        # π(a^{i_m} | obs, a^{i_1:m-1})
        Ratio = Policy_Dist / Old_Policy_Dist
        Loss_Decoder = -min(Ratio * Advantage, clip(Ratio, 1±ε) * Advantage) # 公式 (5)

        # --- 联合优化 ---
        # 🔴 区别 8: Encoder 和 Decoder 通过总 Loss 联合反向传播更新
        # 标准 PPO 通常分开更新 Actor 和 Critic，MAT 是端到端联合更新
        Total_Loss = Loss_Encoder + Loss_Decoder
        Update(φ, θ, gradient=Backprop(Total_Loss))

    # 更新旧策略参数 (用于计算 Ratio)
    Old_Policy_Dist = Policy_Dist
```

<img src="img/image-20260331080811017.png" alt="image-20260331080811017" style="zoom:80%;" />

### 5 Experiments

![image-20260331073148542](img/image-20260331073148542.png)

#### generalization of MAT

见论文原文

### 6 Conclusion

1. **核心贡献**：本文首次建立了合作式多智能体强化学习（MARL）与通用序列建模（SM）之间的桥梁，提出 Multi-Agent Transformer (MAT)，将联合策略优化问题转化为自回归序列生成问题。
2. **理论保障**：MAT 基于多智能体优势分解定理，通过 Encoder-Decoder 架构实现线性复杂度的策略搜索，并保证训练过程中的单调性能提升。
3. **实验验证**：在 StarCraftII、Multi-Agent MuJoCo、Bi-DexHands 等多个挑战性基准上，MAT 性能显著超越 MAPPO、HAPPO 等当前 SOTA 方法，并展现出优异的少样本泛化能力。
4. **未来展望**：基于 MARL 与序列模型的连接，作者计划将多智能体学习任务融入大型多模态序列模型（如 GATO），探索更通用的智能体架构。

### 代码开放

[这里](https://github.com/PKU-MARL/Multi-Agent-Transformer)

尝试运行官方代码，可以收敛

```shell
scripts/train_smac.py
```

然AI帮我从项目里整理出一个[等价的single file实现的MAT](code/MAT.py), （代码依然很复杂），也可以收敛:

![image-20260401101630736](img/image-20260401101630736.png)