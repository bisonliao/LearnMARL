# learn MARL

## 论文

| ID | venu/year | title | main idea | classification | 问题 |
| ---- | ---- | ---- | ---- | ---- | ---- |
|1|AAAI|Cooperative Policy Agreement-Learning Diverse Policy for Offline MARL|非常复杂，不忍细看。不太准确的描述：CPA方法其实就是训练出一个CVAE解码器，根据s和内部维护的同步的k，解码出动作序列e。 而训练CVAE解码器的监督学习的数据，来自自回归决策机制训练出来的CTCE的MARL策略|合作，离线学习|离线学习|
|2|AAAI|**GRSN-Gated Recurrent Spiking Neurons for POMDPs and MARL**|脉冲神经网路，可以让计算开销更小、且天然带有时序信息、更加接近生物大脑的原理，但是应用于RL时存在一个问题：SNN的多个时间步才能产生一步RL决策，也就是存在时序不匹配。本论文提出了一种对齐范式（TAP）来解决该问题，并提出了门限循环脉冲神经元可应用于TAP。由于我本人缺乏SNN的基础，没有深入阅读。|不限，是基础架构的创新|基础架构创新|
|3|AAAI|**MARC-Investigating Relational State Abstraction in Collaborative MARL**|论文认为，影响样本效率的一个关键因素是：agent的观测如何表示。而空间关系提供了agent以及物体间相对位置与方向，对于导航、协同合作都是至关重要的。论文聚焦在agent间无通信的合作MARL场景，提出了**MARC**框架（Multi Agent Relational Critic)，将agent的观测表示为空间的相对位置，并利用图卷积网络（GCN）进行处理，从而学习到结构化的观测表示。|合作，个体奖励|状态表示|
|4|AAAI|**LNS2+RL-Combining Multi-agent Reinforcement Learning with Large Neighborhood Search in Multi-agent Path Finding**|本文提出 LNS2+RL，一种将多智能体强化学习（MARL）与大邻域搜索（LNS2）融合的新型 MAPF 算法。其核心思路是：在迭代修复的早期阶段，用 MARL 规划器替代传统的 PP+SIPPS，以更高质量（更少冲突）的路径应对高难度子问题；随着冲突减少，算法自适应切换回快速的 PP+SIPPS，高效清理剩余冲突，从而在解质量与计算效率间取得平衡。实验表明，LNS2+RL 在高密度、复杂地图任务上，成功率与剩余冲突数均显著优于 LNS2、LaCAM、EECBS 和 SCRIMP 等基线方法，且在真实仓库混合仿真中验证了其实用性。|合作，个体奖励|仓储物流场景下的路径搜索|
|5|AAAI|**PantheonRL-A MARL Library for Dynamic Training Interactions**|提出了PantheonRL，支持动态训练交互（dynamic training interactions）的多智能体强化学习软件包，它支持：1. dynamic training interactions: self-play, round-robin, few-shot, zero-shot training。2. 基于SB3，SB3提供基本的RL算法。3. web界面发起和监控实验。PantheonRL并不提供QMIX/VDN/COMA这样的算法，默认的训练范式是独立学习，具体表现为IPPO/IDQN/IA2C这样的，设计哲学是为自适应 MARL 牺牲部分训练稳定性，换取策略模块化与交互灵活性。|不限|MARL库|
|6|basic/??|**(IPPO)Is Independent Learning All You Need in the StarCraft Multi-Agent Challenge**|各agent共享A-C神经网络参数;各agent输入局部观测的最近几帧的堆叠，critic也只输入局部观测；使用全局的共享奖励，奖励不分解，每个agent直接使用全局奖励。这个在理论上不合理，涉及到credit assignment问题，但是论文强调了通过clipping等机制能克服；调参很重要：clipping机制（包括policy/value clipping）、优势函数归一化、神经网络参数初始化（截断正态分布）<br/>；论文中的IPPO方法没有用到POMDPs场景下常见的RNN+BPTT机制，而是通过帧堆叠+时序卷积（conv1d，因为SMAC环境下是结构化的局部观测）来处理。||独立学习|
|7|basic/NeurIPS|**(MAPPO)The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games**|在PPO的基础上做细微修改：所有agent同构，共享A-C网络；采取CTDE范式，价值网络可以输入全局信息，仅用于训练阶段。|合作， 全局/共享奖励|CTDE|
|8|basic/ICML|**(QTRAN)Learning to Factorize with Transformation for Cooperative Multi-Agent Reinforcement learning**|类似QMix/VDN，但是QTRAN能够适配更广泛的MARL任务。QMix/VDN适用的价值分解场合有限，例如公地悲剧/囚徒困境场景就不满足线性可加和单调递增的约束。|合作，全局/共享奖励|CTDE-价值分解|
|9|NeurIPS(2020)|**1 (MADDPG)Multi-Agent Actor-Critic for Mixed Cooperative-Competitive Environments**|N个agent，每个agent 使用DDPG算法，他们之间不共享神经网络，也不共享Replay Buffer。actor输入局部观测，critic输入上帝视角（所有agent的观测+所有agent的动作都输入），为actor的优化提供方向。|竞争/合作/mix，局部/个体奖励|CTDE|
|10|basic/AAAI|**2 (COMA)Counterfactual Multi-Agent Policy Gradients**|所有agent共享一套actor-critic网络；训练时候，全局的信息可以用于critic输入以帮助训练；COMA的Q价值函数的设计非常巧妙，可以输入其他所有agent的动作、全局状态、目标agent的id信息，输出目标agent的所有动作的价值，据此集合目标agent的动作分布，就可以计算目标agent的动作的价值期望，再用具体某动作的价值减去价值期望，就是该具体动作的优势，用于策略梯度更新。这就是反事实用于credit assign。|合作，全局/共享奖励|CTDE-信用分配|
|11|basic/ICML|**3 QMIX-Monotonic Value Function Factorisation for Deep Multi-Agent Reinforcement Learning**|所有agent共享Q网络和Mixer网络。合作且只需要全局奖励的场景下，通过一个可学习的mixer网络把N个agent的q值做线性加和得到全局的Q值，基于这个全局的Q值来推导损失函数和反向传播，从而学习N个Q网络和mixer网络。mixer网络负责学习贡献分配。|合作，全局/共享奖励|CTDE-价值分解|
|12|basic/AAMAS|**4(VDN)Value Decomposition Networks for Cooperative Multi-Agent Reinforcement Learning**|所有agent共享Q网络。类似QMix，区别只是直接用系数1把N个agent的q值做线性加和得到全局的Q值，并强调用DRQN|合作，全局/共享奖励|CTDE-价值分解|
|13|basic/ICML|**(TarMAC)Targeted Multi-Agent Communication**|类似MADDPG的架构，Actor内置通信机制。agent间通信，每个agent输出的消息构成为K,V，并输出一个Q表示我方关注什么消息。每个agent的Q与其他所有agent的KV做注意力计算得到该agent从其他agent获得的信息，如果两个agent需要更多的通信，那么K和Q的点积会更大，从而该K对应的V会在最终消息构成里占比更高。该通信机制不需要额外的学习机制，和RL的训练一起做到了端到端。每个时间步之间可以多轮通信。|合作，全局/共享奖励|通信|
|14|basic/NeurIPS|Learning Multiagent Communication with Backpropagation|一种通用的MARL通信机制CommNet，可以与PPO等带策略网络的经典算法结合。通信机制的设计非常类似TarMAC，不过没有用到注意力机制。CommNet对其他agent都是平等对待，把他们的消息加和平均后使用；TarMAC会用注意力机制对不同的agent消息做权重计算。这是他们通信机制上关键的区别。|合作，全局/共享奖励|通信|
|15|basic/NeurIPS|Learning to Communicate with Deep Multi-Agent Reinforcement Learning|提出的DIAL方法基于shared DRQN+CTDE，DRQN网络输入（自己的观测、自己上一步的动作、自己的历史隐藏向量、其他agent的消息），输出离散动作Q值和实数的消息向量，动作作用于环境，消息向量经过DRU处理后作用域其他智能体。训练时梯度能穿过通信通道从接收者传回发送者。禁用了经验回放，只使用新鲜经验即用即抛。其他同常规的DRQN|合作，全局/共享奖励|通信|
|16|basic/NeurIPS|**(MAT)Multi-Agent Reinforcement Learning is a Sequence Modeling Problem**|MAT 就是把多智能体联合决策问题，通过 优势分解定理转化为了一个 序列生成问题，然后用 Transformer 来解这个序列问题，训练时利用 PPO保证稳定性。是一个集中训练、集中决策执行的方法。|合作，全局/共享奖励|CTCE-序列化决策|
|17|ICLR|UPDeT-Universal Multi-agent RL via Policy Decoupling with Transformers|UPDeT替代典型CTDE方法中的个体动作价值网络并做到同一类任务中的不同场景保持架构不变，不用新增神经网络参数，从而实现可迁移。具体做法就是1）使用Transformer encoder来适配观测到的实体个数变化；2）使用Aggregate/Preserve/Abandon三种预设的子网络的动态组合让动作输出维度随观测实体数量动态生成。|合作，全局共享奖励|通用性和可迁移|
|18|ICML|**ICML-2025-Sable-a Performant, Efficient and Scalable Sequence Model for MARL**|类似MAT一种序列化的CTCE方法，Sable使用的是Retentive Networks(号称Transformer的继任者)，实现了高性能（45个任务有36个打败了SOTA方法）、高内存利用率（内存使用量与agent数量是线性关系）、高扩展性（实验中高达1000个agent）|合作，全局/共享奖励|CTCE-序列化决策|
|19|basic/ICML|(MFRL)Mean Field Multi-Agent Reinforcement Learning|均值场MARL以“个体与群体（邻居）平均动作”的两体交互近似多体交互，破解大规模维度灾难。|一般和（General-Sum）随机博弈，采用个体奖励|维度灾难|
|20|basic/ICML|Stabilising Experience Replay for Deep Multi-Agent Reinforcement Learning|IQL引入神经网络后的IDQN 对于环境不稳定问题会更敏感，因为它使用了replay buffer，由于作为环境一部分的其他agent也在更新，所以replay buffer里的旧经验不再能反映当下的环境的dynamics，从而让模型的学习误入歧途。论文提出两个优化方案：对replay buffer中的每个经验引入重要性采样，从而降低旧经验在损失函数里的权重。第二个方案是引入时间戳信息从而增广Q函数输入的观测信息，避免（观测-动作）完全相同的新旧经验让模型学习到折中的次优策略。|合作，奖励形式不限|环境不稳定问题|
|21|basic/ICML|（MAAC）Actor-Attention-Critic for Multi-Agent Reinforcement Learning|基于CTDE下的SAC范式，对集中训练的critic引入注意力机制，让每个agent动态的学习和选择哪些agent需要关注。并且和COMA一样使用反事实基线来计算优势函数，实现credit assignment。虽然是基于SAC，但该思想不限合作/竞争/混合，也不限于动作空间类型和奖励类型|不限竞合场景和奖励函数类型|CTDE-如何训练critic|
|22|basic/ICLR|(DGN) Graph Convolutional Reinforcement Learning|一个利用图卷积的CTDE方法，基于DQN，所以叫做DGN。DGN在多个智能体间共享神经网络参数，每个智能体是图里的node，它的局部观测是node的属性；node和它的邻居智能体之间有边连接。然后DGN对这个图进行卷积计算，并且采用带注意力机制的关系卷积核计算每条边对本节点的权重。而且DGN还会对关系的表征进行时序正则化（temporally regularized），以帮助智能体学习协同策略。|合作，局部/个体奖励| CTDE-图卷积方法          |

关于MARL的agent间通信的机制，其实他们都很类似：

1. 由于是局部观测，所以一般都会用RNN类模块沉淀历史信息。如果涉及到跨时间步的隐藏信息传递，那么网络更新要适用BPTT算法。但CommNet和TarMAC是可选RNN的
2. RNN类模块通常会输入自己的局部观测和来自其他agent的消息，输出动作（作用于环境）和待发出的消息（作用域其他agent）
3. 两个实践步之间，通常允许多次agent间通信
4. 有的算法做的粗糙一些，把其他agent发过来的消息做简单加和平均作为输入，有的算法做的精细一点，何时通信、和谁通信，会适用门限机制和注意力机制做筛选

| ID | venu/year | title | main idea | classification | 问题 |
| ---- | ---- | ---- | ---- | ---- | ---- |
|1|AAMAS|Benchmarking MARL onLong Horizon Sequential Multi-Objective Tasks|codex：提出MOSMAC，一个基于SMAC扩展的长时域多目标MARL benchmark。任务把战斗和导航两个目标组合起来，并用6-8个连续子任务拉长horizon；实验显示现有算法在短任务尚可，长时域多目标任务明显吃力。|合作，全局/共享奖励|Benchmark-长时域多目标任务|
|2|AAMAS|CADP Towards Better Centralized Learning for Decentralized|codex：认为传统CTDE“不够中心化”，agent策略训练时只看局部观测，没充分利用全局协作信息。CADP让agent在训练期通过注意力交换advice，再用KL剪枝把对其他agent的依赖逐步压回只依赖自己，从而保持去中心执行。|合作，全局/共享奖励|CTDE-通信/训练期协作信息利用|
|3|AAMAS|Centralized Model and Exploration Policy for Multi-Agent RL|codex：提出MARCO，面向Dec-POMDP的模型式MARL。训练时学习一个基于全局状态和联合动作的中心化环境模型，并在模型里优化去中心策略；再学习中心化探索策略，专门采集模型不确定性高的区域，以降低真实环境交互样本量。|合作，全局/共享奖励|模型式MARL-样本效率|
|4|AAMAS|From Explicit Communication to Tacit Cooperation A Novel Paradigm for Cooperative MARL|codex：提出TACO：训练早期用注意力显式通信获得队友相关信息，同时让每个agent用自身局部轨迹自监督重构该信息；随后逐步降低真实通信占比，最后执行时不通信但能近似推断队友意图。|合作，全局/共享奖励|通信-从显式通信到无通信执行|
|5|AAMAS|Get It in Writing-Formal Contracts Mitigate Social Dilemmas in Multi-Agent RL|codex：把经济学里的形式合约引入Markov game：agent可自愿签订有约束力的、依赖状态和动作的奖励转移规则。理论上在足够丰富的合约空间下可使社会最优成为均衡；实验用MOCA在Cleanup/Harvest等社会困境中提升整体福利。|一般和，个体奖励|社会困境-契约机制|
|6|AAMAS|Incentive-based MARL Approach for Commons Dilemmas in Property-based Environments|codex：提出ORAA监管者算法和P-MADDPG，用于土地/传粉者这类property-based公地资源困境。监管者在线采样不同激励，用学习到的agent模型模拟反应，从而在预算受限下提高个体收益并维持资源可持续。|一般和，个体奖励|社会困境-激励机制|
|7|AAMAS|JaxMARL-Multi-Agent RL Environments and Algorithms in JAX|codex：提出JaxMARL库，把常用MARL环境和baseline算法用JAX统一实现，使环境rollout和训练都能在GPU/TPU上并行。还提出SMAX作为无需StarCraft II引擎的简化SMAC，核心贡献是加速和统一评测。|不限|MARL库/Benchmark|
|8|AAMAS|Off-the-Grid MARL Datasets and Baselines for Offline Multi-Agent Reinforcement Learning|codex：提出OG-MARL，给离线合作MARL提供数据集生成框架、公开数据集和baseline。覆盖SMAC、Multi-Agent MuJoCo、Flatland、PettingZoo等环境，并按Poor/Medium/Good轨迹质量组织数据，补齐离线MARL缺少标准评测的问题。|合作，离线学习|离线学习-Benchmark/数据集|
|9|AAMAS|Phantom - A RL-driven Multi-Agent Framework to Model Complex Systems|codex：提出Phantom，用MARL友好的方式搭建agent-based modeling框架。重点支持动态部分可观测、agent异质偏好/类型、共享策略、动态通信网络和复杂行动顺序，目标是把经济系统、市场、拍卖等复杂系统建模接到MARL训练上。|不限|MARL框架/复杂系统建模|
|10|AAMAS|Sample and Communication Efficient Fully Decentralized MARL Policy Evaluation via a New Approach Local TD Update.|codex：研究完全去中心化MARL中的策略评估问题。核心是两次邻居通信之间允许多步本地TD更新，以降低通信频率；论文证明在平均奖励设定下该做法能保持样本效率并显著降低通信复杂度，但本地步数过多会带来agent-drift。|合作，平均奖励|去中心化MARL-通信效率/策略评估|
|11|env|Google Research Football-A Novel Reinforcement Learning Environment|codex：提出Google Research Football，一个开源3D足球RL环境。它支持单智能体、多智能体、自博弈和可自定义场景，提供Football Benchmarks和Football Academy，并给出IMPALA/PPO/Ape-X DQN等baseline，用来研究稀疏奖励、随机性、团队协作和长期策略。|不限|Benchmark/环境-足球|
|12|env|OpenSpiel-A Framework for Reinforcement Learning in Games|codex：OpenSpiel是面向博弈中RL、搜索和规划研究的通用框架，不是单一环境。它覆盖n-player、零和/合作/一般和、完美/不完美信息、顺序/同步动作等游戏，并内置CFR、MCTS、DQN、PSRO、AlphaRank等算法和评测工具。|不限|博弈/RL框架|
|13|env|SMACv1|codex：提出StarCraft Multi-Agent Challenge，把StarCraft II微操抽象成合作Dec-POMDP benchmark。每个agent控制一个单位，执行时只能用局部观测，训练时可用全局state；14个场景同时考验部分可观测、协作、信用分配和高维输入。|合作，全局/共享奖励|Benchmark-星际微操|
|14|ICLR|Dealing with Non-Stationarity in MARL via Trust-Region Decomposition|codex：提出δ-stationarity来度量合作MARL训练中的非平稳性，并证明它可由连续联合策略的KL散度控制。进一步提出MAMT，用消息传递估计多agent联合策略变化，再用mirror descent做trust-region式更新，以缓解其他agent策略变化带来的环境漂移。|合作，全局/共享奖励|环境不稳定问题|
|15|ICLR|Exploiting Structure in Offline Multi-Agent RL-The Benefits of Low Interaction Rank|codex：研究离线general-sum MARL中的近似均衡学习，提出interaction rank刻画奖励/价值函数中agent交互结构。低interaction rank函数对分布偏移更鲁棒；结合χ2正则和no-regret学习，可把复杂度从随agent数指数增长降到随interaction rank增长。|一般和，离线学习|离线学习-结构假设/分布偏移|
|16|ICLR|Jensen-Shannon Divergence in Safe Multi- Agent RL|codex：一篇短文，核心是把MACPO这类Safe MARL里常用的KL约束替换/补充为Jensen-Shannon divergence。作者认为JS更对称，能更好捕捉策略分布差异；在Multi-Agent MuJoCo实验中报告了更高reward和更低cost。|不限，安全约束|Safe MARL-策略约束|
|17|ICLR|Sample-Efficient Multi-Agent RL-An Optimization Perspective|codex：偏理论。提出MADC（Multi-Agent Decoupling Coefficient）刻画general-sum Markov Game中的探索难度，并给出MAMEX统一框架，在低MADC和函数逼近条件下可样本高效学习NE/CCE/CE，覆盖model-free和model-based两类设定。|一般和，奖励形式不限|理论-样本效率/探索|
|18|ICML|ICML-2022-Policy Diagnosis via Measuring Role Diversity in Cooperative Multi-agent RL|codex：提出“角色/角色多样性”指标来诊断合作MARL任务和训练策略是否匹配。结论很实用：动作角色差异大时不宜强参数共享；通信不总是有利，可能增加输入变量使统计误差收敛变慢；角色多样性可指导共享、通信和训练策略选择。|合作，全局/共享奖励|角色建模/策略诊断|
|19|ICML|ICML-2022-The Power of Exploiter Provable Multi-Agent RL in Large State Spaces|codex：偏理论。提出GOLF with Exploiter，自博弈中维护main player和exploiter，exploiter专门寻找当前策略漏洞以促进学习。论文还提出multi-agent Bellman-Eluder dimension，并证明低BE维Markov games可用多项式样本学到Nash equilibrium。|竞争/一般和，奖励形式不限|理论-样本效率/大状态空间|
|20|ICML|ICML-2023-Partially Observable Multi-agent RL with (Quasi-)Efficiency The Blessing of Information Sharing|codex：研究POSG/Dec-POMDP中“信息共享”对可解性的影响。结论不是简单鼓吹通信：完全/适当信息共享能带来准多项式或样本高效算法，但即便一阶延迟共享，求团队最优仍可能NP-hard；作者给出有限记忆压缩来折中信息量和可解性。|合作/一般和，部分可观测|部分可观测-信息共享|
|21|ICML|ICML-2025-Incentivize without Bonus Provably Efficient Model-based Online Multi-agent RL for Markov Games|codex：提出VMG，一个model-based在线general-sum Markov game算法。它不显式构造UCB bonus，而是通过正则化/偏置经验模型估计，让模型估计本身偏向能最大化best-response value的方向，从而实现探索-利用平衡并给出函数逼近下的样本效率保证。|一般和，奖励形式不限|理论-模型式MARL/样本效率|
|22|IJCAI|CADP-Towards Better Centralized Learning for Decentralized Execution in MARL|codex：CADP的完整版本。核心仍是认为传统CTDE训练期“不够中心化”：agent策略网络缺少来自其他agent的协作信息。方法在训练期用注意力式advice exchange增强联合探索，再用decentralized pruning把依赖逐步剪回独立执行。|合作，全局/共享奖励|CTDE-通信/训练期协作信息利用|
|23|NeurIPS|NeurIPS-2020-Flatland Competition 2020-MAPF and MARL for Efficient|codex：Flatland竞赛论文，任务是铁路网络中的车辆重调度/多智能体路径规划。论文总结参赛方案：RL方案常配合课程学习、出发调度、状态mask、交通灯式局部规则等工程技巧；结论也很清醒，纯RL离OR/搜索式方法仍有明显距离。|合作，个体/全局混合奖励|Benchmark-铁路调度/MAPF|
|24|NeurIPS|NeurIPS-2020-model-based-multi-agent-rl-in-zero-sum-markov-games-with-near-optimal-sample-complexity-Paper|codex：偏理论，研究有generative model的无限时域折扣two-player zero-sum Markov game。简单地先采样学习经验模型，再在经验模型上求近似Nash，就能达到接近minimax最优的样本复杂度；还构造smooth planning oracle改善求策略的复杂度。|竞争，零和奖励|理论-模型式MARL/样本效率|
|25|NeurIPS|NeurIPS-2021-pessimism-meets-invariance-provably-efficient-offline-mean-field-multi-agent-rl-Paper|codex：提出SAFARI，把“离线RL的悲观原则”和“均值场MARL的置换不变性”结合。用RKHS mean embedding表示大规模同质agent的均值场状态，并在离线数据覆盖最优策略的弱假设下，证明可样本高效学习离线mean-field MARL。|一般和，离线学习|离线学习-均值场/样本效率|
|26|NeurIPS|NeurIPS-2022-distributed-influence-augmented-local-simulators-for-parallel-marl-in-large-networked-systems-Paper-Conference|codex：提出DIALS思路：把大规模网络系统分解成多个局部区域，每个区域用独立local simulator并行训练，同时学习influence predictor来近似外部区域对本地的影响。目标是让交通灯等大系统不用跑完整全局模拟器，也能可扩展训练。|合作，局部/个体奖励|大规模MARL-并行仿真|
|27|NeurIPS|NeurIPS-2022-minimax-optimal-multi-agent-rl-in-markov-games-with-a-generative-model-Paper-Conference|codex：偏理论，提出Q-FTRL和自适应采样，在有generative model的有限时域Markov game中学习均衡。利用FTRL打破joint action空间随agent数爆炸的问题，并用Bernstein式bonus优化horizon依赖；固定玩家数时达到近minimax最优样本复杂度。|竞争/一般和，奖励形式不限|理论-样本效率/均衡学习|
|28|NeurIPS|NeurIPS-2022-relational-reasoning-via-set-transformers-provable-efficiency-and-applications-to-marl-Paper-Conference|codex：研究置换不变合作MARL中的关系推理。论文证明set transformer比普通permutation-invariant MLP更能表达agent间复杂关系，并把transformer用于离线model-free/model-based MARL，给出随agent数不增长或仅对数增长的次优界。|合作，离线学习|状态表示-关系推理/Transformer|
|29|NeurIPS|NeurIPS-2022-towards-a-standardised-performance-evaluation-protocol-for-cooperative-marl-Paper-Conference|codex：不是新算法，而是批判合作MARL评测混乱：常用少数SMAC地图、种子少、统计报告不充分，很多地图已接近饱和。论文提出标准化评测协议，强调多环境、多随机种子、置信区间/性能剖面等，以避免“看起来进步”的假象。|合作，全局/共享奖励|评测协议/Benchmark|
|30|NeurIPS|NeurIPS-2023-alberdice-addressing-out-of-distribution-joint-actions-in-offline-multi-agent-rl-via-alternating-stationary-distribution-correction-estimation-Paper-Conference|codex：提出AlberDICE解决离线MARL里的OOD joint action问题。它不直接在指数级联合动作空间做保守Q学习，而是每次固定其他agent，交替求一个agent的best response，并用stationary distribution正则贴近数据中的联合分布，理论上收敛到Nash policy。|合作，离线学习|离线学习-OOD联合动作|
|31|NeurIPS|NeurIPS-2023-dual-self-awareness-value-decomposition-framework-without-individual-global-max-for-cooperative-marl-Paper-Conference|codex：提出DAVE，目标是完全摆脱价值分解中的IGM假设。每个agent有ego policy负责执行动作，alter-ego value参与联合价值评估和信用分配；通过显式搜索让ego找能最大化Qtot的局部动作，并用anti-ego exploration避免陷入坏局部最优。|合作，全局/共享奖励|CTDE-价值分解/突破IGM|
|32|NeurIPS|NeurIPS-2023-imp-marl-a-suite-of-environments-for-large-scale-infrastructure-management-planning-via-marl-Paper-Datasets_and_Benchmarks|codex：提出IMP-MARL环境套件，面向桥梁/海上风电等基础设施维护规划。每个agent管理一个组件，权衡检查、维修成本和系统失效风险；环境最高到100个agent。实验显示CTDE方法比全中心化或独立学习更可扩展，但50个以上agent仍很有挑战。|合作，全局/共享奖励|Benchmark-基础设施维护/大规模|
|33|NeurIPS|NeurIPS-2023-scalable-primal-dual-actor-critic-method-for-safe-multi-agent-rl-with-general-utilities-Paper-Conference|codex：研究带general utilities的Safe MARL：目标和约束都可是不只是累积奖励的非线性occupancy measure函数。提出primal-dual actor-critic，用shadow reward和k-hop邻域截断，在空间相关性衰减假设下仅依赖局部通信，兼顾安全约束和可扩展训练。|合作，安全约束|Safe MARL-去中心化/通信效率|
|34|NeurIPS|NeurIPS-2024-dispelling-the-mirage-of-progress-in-offline-marl-through-standardised-baselines-and-evaluation-Paper-Datasets_and_Benchmarks_Track|codex：系统复查离线MARL评测，指出很多SOTA声明受baseline弱、训练预算/早停、在线评估协议不一致等影响。作者用标准化baseline在47个数据集中的35个追平或超过既有SOTA，并提出离线MARL评测规范。|合作，离线学习|离线学习-评测协议/Benchmark|
|35|basic/ICML|Deep Decentralized Multi-task Multi-Agent Reinforcement Learning under Partial Observability|codex：提出部分可观测下的多任务MARL问题，并给出两阶段方法：先用Dec-HDRQN、hysteretic learning和CERTs在各单任务上稳定学习，再把多个专用DRQN蒸馏成一个不需要任务ID的通用循环策略。训练和执行都不依赖显式通信。|合作，局部/个体奖励|多任务MARL/部分可观测|
|36|basic/NeurIPS|Multi-Agent Common Knowledge Reinforcement Learning|codex：提出MACKRL，利用agent之间的common knowledge来做去中心化协调。它学习一棵层次化policy tree，高层按群体共同知识协调子群，必要时下放到更小子群或个体策略；执行时仍完全去中心化，是介于独立学习和联合动作学习之间的思路。|合作，全局/共享奖励|去中心化协调/共同知识|
|37|basic/AAMAS|Multi-Agent Reinforcement Learning in Sequential Social Dilemmas|codex：把传统矩阵博弈中的社会困境扩展为Sequential Social Dilemma。通过经验博弈分析把Markov game中的长期策略映射成合作/背叛 payoff matrix，并用Gathering、Wolfpack等环境研究“贪婪”和“恐惧”如何导致多智能体学习中的合作失败。|一般和，个体奖励|社会困境|
|38|basic/ICML|Multi-Agent Reinforcement Learning: Independent vs. Cooperative Agents|codex：早期MARL论文，比较独立Q-learning agent和合作agent。合作方式包括共享即时感知、共享episode经验、共享已学策略。结论是：相关且可高效利用的信息能提升学习；共享经验/策略可加速但有通信成本；联合任务中合作agent可达到独立agent达不到的表现。|合作，个体奖励|独立学习/合作学习对比|

## 环境

| name        | url                                                          | memo                                                         |
| ----------- | ------------------------------------------------------------ | ------------------------------------------------------------ |
| **MPE**     | https://github.com/openai/multiagent-particle-envs/tree/master | 不错。A simple multi-agent particle world with a continuous observation and discrete action space。已经归档不更新，建议从PettingZoo库来使用MPE |
| PettingZoo  | https://github.com/Farama-Foundation/PettingZoo              | akin to a multi-agent version of Gymnasium.包括的任务有：Atari中的MARL任务、Butterfly、MPE、经典的棋牌类任务、SISL。任务类型包括合作和竞争都有 |
| **VMAS**    | https://github.com/proroklab/VectorizedMultiAgentSimulator   | It is comprised of a fully-differentiable vectorized 2D physics engine written in PyTorch and a set of challenging multi-robot scenarios. <br />类似MPE，很多2D小任务。BenchMARL库训练了经典算法来完成VMAS任务 |
| lb-foraging | https://github.com/uoe-agents/lb-foraging                    | a mixed cooperative-competitive game where Agents navigate a grid world and collect food by cooperating with other agents if needed. |
| RWARE       | https://github.com/uoe-agents/robotic-warehouse              | The multi-robot warehouse (RWARE) environment simulates a warehouse with robots moving and delivering requested goods. |
| **SMACv2**  | https://github.com/oxwhirl/smac                              | For cooperative MARL based on  StarCraft II, a Real-Time Strategy game. 默认设定是 Team vs Bot，所以归类为 **Cooperative** |
| GR Football | https://github.com/google-research/football                  |                                                              |

## 标准库

| name          | url                                                     | memo                                                         |
| ------------- | ------------------------------------------------------- | ------------------------------------------------------------ |
| epymarl       | https://github.com/uoe-agents/epymarl                   | 不错，包括很多经典算法和经典环境。但是代码的实现因为Sacred等原因不太直观 |
| pymarl        | https://github.com/oxwhirl/pymarl                       | 年久失修了，用epymarl更好                                    |
| cleanmarl     | https://github.com/AmineAndam04/cleanmarl               | 待验证。号称一个文件实现一个算法，直观好懂。看维护时间还比较新 |
| marlbenchmark | https://github.com/marlbenchmark                        | 待验证。分off-policy和on-policy两个仓库，主要是前者。年代有些救援 |
| marl-book     | https://github.com/marl-book/codebase                   | 待验证，一本书的随书代码，维护时间还比较新。用到foraging和RWARE两个环境，实现了几个经典常见的MARL算法 |
| MARLlib       | https://github.com/Replicable-MARL/MARLlib              | 待验证，很庞大很厉害的样子，集成了非常多的环境。a MARL Extension for RLlib |
| pymarl2       | https://github.com/hijkzzz/pymarl2                      | 待验证，fine tuned pymarl，大多数场景胜率100%。包括的算法很全 |
| BenchMARL     | https://github.com/facebookresearch/BenchMARL/tree/main | a Multi-Agent Reinforcement Learning (MARL) training library <br />created to enable reproducibility and benchmarking across <br />different MARL algorithms and environments. |

## 优秀同行

https://github.com/TimeBreaker/ 整理了很多MARL相关的资料！！





我按你的标准筛：**高手团队 + 有官方代码/框架 + 后续容易被当 baseline/工具使用 + 对你做 KAN-QMIX 有帮助**。我推荐先读这 5 篇，顺序也按优先级排好了。

| 优先级 | two.md ID | 推荐论文                                                     | 为什么值得读                                                 |
| ------ | --------: | ------------------------------------------------------------ | ------------------------------------------------------------ |
| 1      |        13 | **SMACv1: The StarCraft Multi-Agent Challenge**              | 这是 QMIX/VDN/COMA/MAPPO 等合作 MARL 的核心实验环境。官方 GitHub 明确说 SMAC 与 PyMARL 一起发布，PyMARL 含 QMIX、COMA 等实现。你现在做 KAN-QMIX，必须真正理解 SMAC 的任务设定、reward、partial observability、SC2 版本坑。 |
| 2      |         7 | **JaxMARL: Multi-Agent RL Environments and Algorithms in JAX** | Oxford/Foerster/Whiteson/Rocktaschel 等强团队，官方代码 `FLAIROx/JaxMARL`。它不只是环境库，还包含常用 MARL environments 和 baseline algorithms，并提出 SMAX。对你后续做快速多 seed、评测协议、SMAC 替代环境非常有帮助。 |
| 3      |        12 | **OpenSpiel: A Framework for Reinforcement Learning in Games** | Google DeepMind 官方库。虽然不是专门合作 MARL，但它是博弈/RL/搜索/规划的基础框架，支持 zero-sum、cooperative、general-sum、perfect/imperfect information 等。适合补“博弈视角”，避免只会 SMAC/QMIX 这一条线。 |
| 4      |         8 | **Off-the-Grid MARL: Datasets and Baselines for Offline MARL** | 官方 GitHub `instadeepai/og-marl`，提供 offline MARL datasets + baselines + unified API。你现在做的是 online KAN-QMIX，但 offline MARL 的 baseline/评测思维很值得学，尤其是“数据质量、baseline 是否强、评测是否公平”。 |
| 5      |  29 或 34 | **Towards a Standardised Performance Evaluation Protocol for Cooperative MARL** / **Dispelling the Mirage of Progress in Offline MARL** | 如果你只能选一篇，先读 ID 29；如果你对 offline 也有兴趣，再读 ID 34。它们不是新算法，但非常适合你当前困境：KAN-QMIX 是否真的比 baselines 好，不能只看单 seed 或少数地图。标准化评测论文会直接提高你写 ICML 实验章节的质量。 |

**我最建议的阅读路线：**

1. 先读 **SMACv1**，因为你现在的实验成败就在 SMAC hard maps 上。
2. 再读 **JaxMARL**，学习现代 MARL benchmark/library 怎么组织 baseline 和大规模评测。
3. 然后读 **Evaluation Protocol / Mirage**，把“怎么证明自己方法强”这件事搞清楚。
4. 最后读 **OpenSpiel** 和 **OG-MARL**，扩展博弈和离线视角。

我暂时不推荐你优先读 CADP、TACO、DAVE、AlberDICE 这类“看起来有方法点”的论文，原因是：它们可能有启发，但不一定满足你这次定的标准，尤其是**官方代码、被库收录、baseline 复用度**这三点没有上面几篇稳。

Sources: [SMAC GitHub](https://github.com/oxwhirl/smac), [PyMARL GitHub](https://github.com/oxwhirl/pymarl), [JaxMARL GitHub](https://github.com/FLAIROx/JaxMARL), [JaxMARL paper](https://arxiv.org/abs/2311.10090), [OpenSpiel GitHub](https://github.com/google-deepmind/open_spiel), [OG-MARL GitHub](https://github.com/instadeepai/og-marl), [Standardised MARL Protocol](https://arxiv.org/abs/2209.10485), [Mirage Offline MARL](https://arxiv.org/abs/2406.09068).





