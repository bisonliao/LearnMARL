# MARL 顶会选题灵感：10 条可展开方向

## Summary

基于 `two.md`，现有笔记主要覆盖这些正交构件：基础算法 `IPPO/MAPPO/QMIX/VDN/HAPPO/MADDPG/SAC/DQN`，训练范式 `IL/CTDE/CTCE-Serial/去中心化/离线/模型式`，结构模块 `RNN/Transformer/RetNet/GCN/GAT/Attention/通信/Mixer`，问题域 `信用分配、非平稳、部分可观测、长时域、大规模、离线OOD、安全约束、社会困境`。

下面 10 条优先按“单卡/小集群 + 方法实验论文”筛选，避免纯堆模型。近年模型参考：RetNet、Mamba、RWKV、Hyena、KAN、xLSTM、Liquid Time-constant Networks、Titans 记忆模块等。

## 10 条创意

### 1. Mamba-MAPPO：用选择性状态空间建模 agent 历史

- 组合：MAPPO + CTDE + Mamba/SSM + POMDP。
- 核心想法：把 MAPPO/IPPO 中处理局部历史的 GRU 替换为轻量 Mamba block，让 agent 根据观测动态选择“该记住什么”。
- 卖点：不是简单换 backbone，而是针对部分可观测和长时域信用分配，比较 GRU/Transformer/RetNet/Mamba 的记忆能力与样本效率。
- 实验：SMAC、GRF Academy、MPE partial-observable variants。

### 2. KAN-QMIX：可解释 Mixer 与信用分配

- 组合：QMIX/VDN + CTDE价值分解 + KAN。
- 核心想法：用 KAN 替代 QMIX 的 hypernetwork/mixer MLP，让 `Q_tot=f(Q_1,...,Q_n,s)` 的非线性贡献曲线更可解释。
- 卖点：能画出每个 agent Q 对全局 Q 的边函数，解释信用分配；同时测试是否比 QPLEX/WQMIX 更稳。
- 风险：KAN 可能训练慢，需主打“小模型、可解释、参数效率”。

### 3. Role-Aware HAPPO：角色诊断驱动的序列更新顺序

- 组合：HAPPO + 角色多样性指标 + CTDE-Serial。
- 核心想法：HAPPO 随机决定 agent 更新顺序，但角色差异大的任务里，顺序可能影响稳定性。用在线 role diversity / influence score 决定谁先更新。
- 卖点：非常贴近熟悉的 HAPPO/MAPPO；贡献点清楚：从随机序列更新变成角色感知序列更新。
- 实验：SMAC 不同地图、MA-MuJoCo、MPE speaker-listener。

### 4. Tacit-MAPPO：训练通信，执行无通信的轻量版 TACO

- 组合：MAPPO + attention communication + distillation/self-supervision。
- 核心想法：训练时允许 centralized critic 和 agent 间 advice/message；执行时用自身轨迹预测队友意图，逐步蒸馏掉通信。
- 卖点：比“又一个通信网络”更强，因为目标是无通信执行，适合现实部署。
- 实验：SMAC 通信受限版、Predator-Prey、GRF Academy。

### 5. Diffusion-QMIX：用扩散模型生成反事实联合动作

- 组合：QMIX/COMA + diffusion model + credit assignment。
- 核心想法：训练一个条件扩散模型生成合理 joint action counterfactuals，用于估计“如果某 agent 改动作，全局回报如何变”。
- 卖点：把 COMA 的反事实优势扩展到高维/连续/组合动作空间。
- 风险：实现稍重；可先做离线生成辅助，不要一开始做在线控制主干。

### 6. RWKV/IPPO：线性复杂度的长历史独立学习

- 组合：IPPO + RWKV + 帧堆叠/RNN 替代。
- 核心想法：IPPO 在 SMAC 里靠工程 trick 很强，但历史建模通常粗糙。RWKV 兼具并行训练和 RNN 式推理，适合长 episode 的低成本 agent memory。
- 卖点：目标不是赢过所有 CTDE，而是证明强 IL 在长历史 POMDP 中仍有空间。
- 实验：SMAC long-horizon、MOSMAC、部分可观测 MPE。

### 7. Hyena-Mixer：长时域多目标任务的高效全局 Mixer

- 组合：QMIX/QPLEX + Hyena long convolution + 多目标/长时域。
- 核心想法：全局价值不仅依赖当前 `Q_i`，也依赖过去子任务阶段。用 Hyena 长卷积对 episode-level latent 做 mixer conditioning。
- 卖点：直指 MOSMAC 这类长 horizon multi-objective benchmark。
- 实验：MOSMAC、SMAC sequential subtask variants。

### 8. Local-Global Contrastive MAPPO：局部观测与全局状态对齐

- 组合：MAPPO + CTDE + contrastive/self-supervised representation。
- 核心想法：训练期有全局 state，执行期只有局部 obs。用对比学习让局部历史表示预测/对齐全局协作因子，而不是只把 state 喂给 critic。
- 卖点：解决“CTDE 训练用了全局信息，但 actor 没真正吸收”的老问题，和 CADP/TACO 思路相通但更简单。
- 实验：SMAC、MA-MuJoCo、GRF。

### 9. Offline MAPPO with Joint-Action OOD Detector

- 组合：MAPPO/QMIX + offline MARL + OOD joint action detection。
- 核心想法：离线 MARL 中危险的是联合动作分布外。训练一个轻量 density/energy model，对 actor 更新时的 joint action 加约束。
- 卖点：比 AlberDICE 更工程友好，能落到 MAPPO/QMIX 代码上。
- 实验：OG-MARL 数据集、SMAC offline、MA-MuJoCo offline。

### 10. Liquid-HAPPO：非平稳环境下的自适应时间常数策略

- 组合：HAPPO/MAPPO + Liquid Time-constant Network + non-stationarity。
- 核心想法：其他 agent 政策变化导致环境动态漂移；Liquid 网络的连续时间动态可让 actor/critic 根据输入改变时间常数，适配快变/慢变队友。
- 卖点：对应笔记里的“环境不稳定问题”，比简单加 RNN 更有机制解释。
- 实验：IQL replay stabilization variants、SMAC with changing teammates、self-play round-robin。

## 优先级建议

最推荐先做这 3 个：`KAN-QMIX`、`Role-Aware HAPPO`、`Local-Global Contrastive MAPPO`。它们最贴近已经熟悉的 QMIX/MAPPO/HAPPO，单卡可做，故事也不像“硬套新模型”。

次优先：`Mamba-MAPPO`、`Tacit-MAPPO`、`Offline MAPPO OOD`。它们更像顶会方法论文，但实验和消融会更重。

## 验证标准

每个 idea 至少要能回答四个问题：相比强基线提升什么、为什么 MARL 特有、不是简单换 backbone、单卡能否在 2-3 个环境完成充分消融。

最低实验组合：`SMAC + MPE/MA-MuJoCo + 一个针对性环境`；最低消融：去掉新模块、替换为 GRU/MLP/Transformer、参数量对齐、训练稳定性曲线、不同 agent 数或 horizon 泛化。

## Assumptions

默认目标是“方法 + 实验”型论文，算力是单卡/小集群。近年模型依据来自 RetNet、Mamba、RWKV、Hyena、KAN、xLSTM、Liquid Time-constant Networks、Titans 等公开论文/页面：

- [RetNet](https://www.microsoft.com/en-us/research/publication/retentive-network-a-successor-to-transformer-for-large-language-models/)
- [Mamba](https://arxiv.org/abs/2312.00752)
- [RWKV](https://arxiv.org/abs/2305.13048)
- [Hyena](https://arxiv.org/abs/2302.10866)
- [KAN](https://arxiv.org/abs/2404.19756)
- [xLSTM](https://arxiv.org/abs/2405.04517)
- [Liquid Time-constant Networks](https://ojs.aaai.org/index.php/AAAI/article/view/16936)
- [Titans](https://papers.nips.cc/paper_files/paper/2025/file/a4ca07aa108036f80cbb5b82285fd4b1-Paper-Conference.pdf)
