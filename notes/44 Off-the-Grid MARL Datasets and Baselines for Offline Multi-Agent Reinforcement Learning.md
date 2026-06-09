**Off-the-Grid MARL: Datasets and Baselines for Offline Multi-Agent Reinforcement Learning**

AAMAS'2023



这篇论文的核心问题意识是：很多真实工业系统天然是多智能体系统，例如交通调度、网约车车队、列车网络、电网管理等，但这些系统往往很难构建高保真的专用模拟器；相反，在实际运行过程中，它们常常能够积累大量历史运行数据。因此，offline MARL 的价值在于：不再依赖大量在线环境交互，而是从固定的静态数据集中学习出可以部署到真实系统中的控制策略。论文认为，这条路线对真实应用很重要，但 offline MARL 当时仍处于早期阶段，缺少像单智能体 offline RL 中 D4RL、RL Unplugged 那样被广泛采用的公开数据集、标准基准、baseline 和评估协议，因此社区很难判断算法进展，也很难复现已有结果。作者提出 OG-MARL，就是为了填补这个标准化缺口。

论文的主要贡献可以概括为三个层次:

第一，作者提出 OG-MARL 作为一个生成 offline MARL 数据集的框架。它不是单纯发布几个数据文件，而是提供一个 Python package，可以较低成本地包裹已有 MARL 环境并记录经验轨迹，从而生成新的离线数据集。同时作者还提供网站来托管和分发这些数据集。这个设计目标是让 offline MARL 的数据集建设变得可扩展，而不是只停留在一次性 benchmark。

第二，OG-MARL 提供了一组面向 cooperative offline MARL 的多样化数据集。论文覆盖的环境包括 SMAC、Multi-Agent MuJoCo、Flatland 以及 PettingZoo 中的一些环境。这些环境覆盖了比较广的任务特征：既有离散动作空间，也有连续动作空间；既有向量观测，也有像素观测；既有 dense reward，也有 sparse reward；智能体数量从 2 个到 27 个不等；同时还包含同质智能体和异质智能体。这个设计说明作者不是想只服务于某一种特定任务，而是希望 benchmark 能覆盖 cooperative MARL 中常见的多种困难来源。对每个 environment scenario，作者都提供 Poor、Medium 和 Good 三种数据集。这三类数据集不是按环境本身划分，而是按生成轨迹的 joint policy 的质量来划分。也就是说，Poor 数据来自较差的联合策略，Medium 来自中等质量策略，Good 来自较好策略。这个划分很重要，因为 offline RL/MARL 的算法表现高度依赖数据质量：从差数据中学习、从中等数据中改进、从好数据中保持或超越行为策略，难度和算法需求都不同。

第三，论文提供了一组 offline cooperative MARL baseline 的稳定实现。OG-MARL 不只是数据集仓库，还试图提供可复现、可比较的算法实现。主要有：MAICQ / OMAR / ITD3+CQL / ITD3+BC / MATD3+CQL / MATD3+BC / QMIX+CQL / QMIX+BCQ。

这篇论文特别强调 cooperative offline MARL，而不是所有类型的 MARL。也就是说，它主要服务于合作型多智能体任务，智能体通常共享团队目标或至少围绕共同任务进行协作。

在线 MARL 可以通过不断试错修正策略，但 offline MARL 只能依赖历史数据，因此会遇到更严重的**分布外动作、联合动作覆盖不足、行为策略质量不均、数据多样性不足等问题**。尤其在多智能体场景中，联合动作空间随智能体数量快速膨胀，数据集很难覆盖所有可能协作模式。因此，像 CQL、BCQ、MAICQ、OMAR 这类方法，本质上都在不同程度上处理“如何在不乱 extrapolate 的前提下，从离线数据中改进策略”的问题。



<img src="img/image-20260609091133948.png" alt="image-20260609091133948" style="zoom:80%;" />

Figure 2 聚合了 SMAC 和 MAMuJoCo 各自所有任务的结果，并分别在 Good、Medium、Poor 三类数据集上画 performance profiles；阴影区域是 95% confidence bands，蓝色 BC 是简单的 behaviour cloning。

横轴是 normalized episode return，记作 τ。可以理解为“性能门槛”。横轴越往右，要求越高。例如 τ=0.2 表示一个比较低的归一化回报门槛，τ=0.8 表示一个很高的归一化回报门槛。

纵轴是 fraction of runs with score > τ。可以理解为“有多少比例的实验结果超过了这个门槛”。纵轴越高，说明该算法在更多任务/随机种子/实验设置下达到了这个水平。

所以读图时可以这样看：

某条曲线在 τ=0.5 时的纵轴值是 0.8，意思是：这个算法大约有 80% 的结果超过了 0.5 的归一化回报。

某条曲线在 τ=0.8 时的纵轴值是 0.3，意思是：这个算法只有大约 30% 的结果能达到比较高的性能。

曲线整体越靠右上，算法越好。因为这表示它在低门槛、中等门槛、高门槛下都有较高比例的 runs 能超过要求。反过来，如果曲线很快掉到 0，说明该算法只有少数结果能达到稍高性能，大多数任务或随机种子表现不佳。

曲线下降得越慢，说明算法越稳定、整体性能越强。因为随着门槛 τ 提高，它仍然有不少 runs 能超过该门槛。曲线下降得越快，说明算法可能只在低分区间还可以，一旦要求提高，就很少有实验能达标。

阴影区域越窄，说明结果越稳定、统计不确定性越小；阴影越宽，说明不同任务或随机种子之间波动更大，结论不那么稳定。论文说明这些阴影是基于 stratified sampling 的 percentile bootstrap 得到的 95% 置信带。

**offline MARL领域还不成熟，主要的算法有：**

| 算法                                    | 大致地位                                   | 核心思想                                                     |
| --------------------------------------- | ------------------------------------------ | ------------------------------------------------------------ |
| MABCQ                                   | 早期代表性 offline decentralized MARL 方法 | 面向去中心化 offline MARL，利用 value deviation 和 transition normalization 修正离线数据诱导的转移偏差，缓解多智能体策略执行时的不协调问题。([arXiv](https://arxiv.org/abs/2108.01832?utm_source=chatgpt.com)) |
| MAICQ / ICQ-MA                          | 很重要的 early baseline，引用较多          | “Believe what you see”：只信任数据集中出现过的 state-action pair 来做价值估计，避免对数据外动作过度外推；再把 ICQ 扩展到多智能体，通过分解 joint policy 处理多智能体复杂性。([NeurIPS 会议论文集](https://proceedings.neurips.cc/paper/2021/hash/550a141f12de6341fba65b0ad0433500-Abstract.html?utm_source=chatgpt.com)) |
| OMAR                                    | 影响力很高，经常作为 offline MARL baseline | Offline Multi-Agent RL with Actor Rectification。它认为保守 Q 函数下，普通一阶 actor 更新容易陷入局部最优，因此用 actor rectification 改进 actor，使其更好地优化 conservative value function。论文声称在多种多智能体控制任务上达到 SOTA。([arXiv](https://arxiv.org/abs/2111.11188?utm_source=chatgpt.com)) |
| CFCQL                                   | 代表性 conservative value 方法             | Counterfactual Conservative Q-Learning，把 CQL 的保守价值估计思想搬到 offline MARL，并用 counterfactual 思路缓解多智能体中 joint action 维度高、OOD 动作和 Q 过估计更严重的问题。([OpenReview](https://openreview.net/forum?id=62zmO4mv8X&utm_source=chatgpt.com)) |
| QMIX+CQL / QMIX+BCQ                     | 常用组合型 baseline                        | 不是全新架构，而是把 online cooperative MARL 经典 QMIX 和 offline RL 中的 CQL/BCQ 结合。OG-MARL 将它们作为新的 cooperative offline MARL baseline 纳入。 |
| ITD3+CQL / MATD3+CQL                    | 连续控制场景常见 baseline                  | 把 TD3 类 actor-critic 方法与 CQL 结合。ITD3 更偏 independent TD3，MATD3 更偏 multi-agent centralized critic。常用于 Multi-Agent MuJoCo 这类连续动作任务。OG-MARL 将它们纳入 baseline 套件。 |
| OMIGA                                   | 近几年很重要的 value decomposition 路线    | Offline MARL with Implicit Global-to-Local Value Regularization。它批评已有方法多在个体层面加 offline regularization，而没有充分考虑全局多智能体系统；其核心是把 global-level value regularization 转成隐式 local value regularization，同时支持 in-sample learning。([arXiv](https://arxiv.org/abs/2307.11620?utm_source=chatgpt.com)) |
| OMAC                                    | OMIGA 相近方向，强调 value factorization   | Offline MARL with Coupled Value Factorization。它用 coupled value factorization，把全局价值分解成 local 和 shared components，并用 in-sample learning 避免评估 OOD actions。([arXiv](https://arxiv.org/abs/2306.08900?utm_source=chatgpt.com)) |
| MADT / Multi-Agent Decision Transformer | 序列建模/Transformer 路线代表              | 把 offline MARL 看成序列建模问题，用 Decision Transformer 思路在 SMAC 离线数据上预训练，并研究 offline pretraining 到 online fine-tuning、跨任务泛化、few-shot/zero-shot 等问题。([arXiv](https://arxiv.org/abs/2112.02845?utm_source=chatgpt.com)) |
| MOMA-PPO                                | model-based offline MARL 代表              | 针对 offline coordination problem，作者指出很多 model-free 方法在协调密集任务中不足，于是提出 model-based Offline Multi-Agent PPO，通过学习 world model 生成合成交互数据，帮助智能体达成策略一致和微调。([arXiv](https://arxiv.org/abs/2305.17198?utm_source=chatgpt.com)) |