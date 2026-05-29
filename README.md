# learn MARL

## 论文

黑体title标识出比较重要的论文（例如基础类、或者有很好的代码实现的、或者创意突出的）

|  | venu/year | title | main idea | classification | 问题 |
| ---- | ---- | ---- | ---- | ---- | ---- |
|1|AAAI|Cooperative Policy Agreement-Learning Diverse Policy for Offline MARL|非常复杂，不忍细看。不太准确的描述：CPA方法其实就是训练出一个CVAE解码器，根据s和内部维护的同步的k，解码出动作序列e。 而训练CVAE解码器的监督学习的数据，来自自回归决策机制训练出来的CTCE的MARL策略|合作，离线学习|离线学习|
||AAAI|(VDAC)Value_Decomposition_Multi_Agent_Actor_Critics|把价值分解用于Actor-Critic方法，基于A2C架构，提出了VDAC两个变种：VDAC-Sum和VDAC-Mix|合作，全局/共享奖励|CTDE-价值分解|
||AAAI|**T2MAC: Targeted and Trusted Multi-Agent Communication through Selective Engagement and Evidence-Driven Integration**|本论文提出了T2MAC方法，目的是让合作场景下agent间更加准确的有选择的通信。**摒弃传统广播机制**，通过通信选择网络动态学习“何时通信”及“与谁通信”。采用 Dirichlet 分布表示智能体策略。|合作，共享全局奖励|通信|
|2|AAAI|**GRSN-Gated Recurrent Spiking Neurons for POMDPs and MARL**|脉冲神经网路，可以让计算开销更小、且天然带有时序信息、更加接近生物大脑的原理，但是应用于RL时存在一个问题：SNN的多个时间步才能产生一步RL决策，也就是存在时序不匹配。本论文提出了一种对齐范式（TAP）来解决该问题，并提出了门限循环脉冲神经元可应用于TAP。由于我本人缺乏SNN的基础，没有深入阅读。|不限，是基础架构的创新|基础架构创新|
|3|AAAI|**MARC-Investigating Relational State Abstraction in Collaborative MARL**|论文认为，影响样本效率的一个关键因素是：agent的观测如何表示。而空间关系提供了agent以及物体间相对位置与方向，对于导航、协同合作都是至关重要的。论文聚焦在agent间无通信的合作MARL场景，提出了**MARC**框架（Multi Agent Relational Critic)，将agent的观测表示为空间的相对位置，并利用图卷积网络（GCN）进行处理，从而学习到结构化的观测表示。|合作，个体奖励|状态表示|
|4|AAAI|**LNS2+RL-Combining Multi-agent Reinforcement Learning with Large Neighborhood Search in Multi-agent Path Finding**|本文提出 LNS2+RL，一种将多智能体强化学习（MARL）与大邻域搜索（LNS2）融合的新型 MAPF 算法。其核心思路是：在迭代修复的早期阶段，用 MARL 规划器替代传统的 PP+SIPPS，以更高质量（更少冲突）的路径应对高难度子问题；随着冲突减少，算法自适应切换回快速的 PP+SIPPS，高效清理剩余冲突，从而在解质量与计算效率间取得平衡。实验表明，LNS2+RL 在高密度、复杂地图任务上，成功率与剩余冲突数均显著优于 LNS2、LaCAM、EECBS 和 SCRIMP 等基线方法，且在真实仓库混合仿真中验证了其实用性。|合作，个体奖励|仓储物流场景下的路径搜索|
|5|AAAI|**PantheonRL-A MARL Library for Dynamic Training Interactions**|提出了PantheonRL，支持动态训练交互（dynamic training interactions）的多智能体强化学习软件包，它支持：1. dynamic training interactions: self-play, round-robin, few-shot, zero-shot training。2. 基于SB3，SB3提供基本的RL算法。3. web界面发起和监控实验。PantheonRL并不提供QMIX/VDN/COMA这样的算法，默认的训练范式是独立学习，具体表现为IPPO/IDQN/IA2C这样的，设计哲学是为自适应 MARL 牺牲部分训练稳定性，换取策略模块化与交互灵活性。|不限|MARL库|
|6|AAAI|Successor Features Based Multi-Agent RL for Event-Based Decentralized MDPs|我看不懂|||
|7|AAMAS|Benchmarking MARL onLong Horizon Sequential Multi-Objective Tasks||||
|8|AAMAS|CADP Towards Better Centralized Learning for Decentralized||||
|9|AAMAS|Centralized Model and Exploration Policy for Multi-Agent RL||||
|10|AAMAS|From Explicit Communication to Tacit Cooperation A Novel Paradigm for Cooperative MARL||||
|11|AAMAS|Get It in Writing-Formal Contracts Mitigate Social Dilemmas in Multi-Agent RL||||
|12|AAMAS|Incentive-based MARL Approach for Commons Dilemmas in Property-based Environments||||
|13|AAMAS|JaxMARL-Multi-Agent RL Environments and Algorithms in JAX||||
|14|AAMAS|Off-the-Grid MARL Datasets and Baselines for Offline Multi-Agent Reinforcement Learning||||
|15|AAMAS|Phantom - A RL-driven Multi-Agent Framework to Model Complex Systems||||
|16|AAMAS|Sample and Communication Efficient Fully Decentralized MARL Policy Evaluation via a New Approach Local TD Update.||||
|17|basic/??|**(IPPO)Is Independent Learning All You Need in the StarCraft Multi-Agent Challenge**|各agent共享A-C神经网络参数;各agent输入局部观测的最近几帧的堆叠，critic也只输入局部观测；使用全局的共享奖励，奖励不分解，每个agent直接使用全局奖励。这个在理论上不合理，涉及到credit assignment问题，但是论文强调了通过clipping等机制能克服；调参很重要：clipping机制（包括policy/value clipping）、优势函数归一化、神经网络参数初始化（截断正态分布）<br/>；论文中的IPPO方法没有用到POMDPs场景下常见的RNN+BPTT机制，而是通过帧堆叠+时序卷积（conv1d，因为SMAC环境下是结构化的局部观测）来处理。||独立学习|
||basic/PLOS|**（IDQN IQL）Multiagent cooperation and competition with deep reinforcement learning**|真的就是独立的DQN思路：不共享网络参数，每个agent各自DQN算法各自获得个体奖励，每个agent都能看到全局的状态（Pong游戏画面）。通过调整个体的奖励实现合作和竞争。|合作/竞争，局部/个体奖励|独立学习|
|18|basic/NeurIPS|**(MAPPO)The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games**|在PPO的基础上做细微修改：所有agent同构，共享A-C网络；采取CTDE范式，价值网络可以输入全局信息，仅用于训练阶段。|合作， 全局/共享奖励|CTDE|
|19|basic/ICML|**(QTRAN)Learning to Factorize with Transformation for Cooperative Multi-Agent Reinforcement learning**|类似QMix/VDN，但是QTRAN能够适配更广泛的MARL任务。QMix/VDN适用的价值分解场合有限，例如公地悲剧/囚徒困境场景就不满足线性可加和单调递增的约束。|合作，全局/共享奖励|CTDE-价值分解|
|20|NeurIPS(2020)|**1 (MADDPG)Multi-Agent Actor-Critic for Mixed Cooperative-Competitive Environments**|N个agent，每个agent 使用DDPG算法，他们之间不共享神经网络，也不共享Replay Buffer。actor输入局部观测，critic输入上帝视角（所有agent的观测+所有agent的动作都输入），为actor的优化提供方向。|竞争/合作/mix，局部/个体奖励|CTDE|
|21|basic/AAAI|**2 (COMA)Counterfactual Multi-Agent Policy Gradients**|所有agent共享一套actor-critic网络；训练时候，全局的信息可以用于critic输入以帮助训练；COMA的Q价值函数的设计非常巧妙，可以输入其他所有agent的动作、全局状态、目标agent的id信息，输出目标agent的所有动作的价值，据此集合目标agent的动作分布，就可以计算目标agent的动作的价值期望，再用具体某动作的价值减去价值期望，就是该具体动作的优势，用于策略梯度更新。这就是反事实用于credit assign。|合作，全局/共享奖励|CTDE-信用分配|
|22|basic/ICML|**3 QMIX-Monotonic Value Function Factorisation for Deep Multi-Agent Reinforcement Learning**|所有agent共享Q网络和Mixer网络。合作且只需要全局奖励的场景下，通过一个可学习的mixer网络把N个agent的q值做线性加和得到全局的Q值，基于这个全局的Q值来推导损失函数和反向传播，从而学习N个Q网络和mixer网络。mixer网络负责学习贡献分配。|合作，全局/共享奖励|CTDE-价值分解|
|23|basic/AAMAS|**4(VDN)Value Decomposition Networks for Cooperative Multi-Agent Reinforcement Learning**|所有agent共享Q网络。类似QMix，区别只是直接用系数1把N个agent的q值做线性加和得到全局的Q值，并强调用DRQN|合作，全局/共享奖励|CTDE-价值分解|
|24|basic/ICML|**(TarMAC)Targeted Multi-Agent Communication**|类似MADDPG的架构，Actor内置通信机制。agent间通信，每个agent输出的消息构成为K,V，并输出一个Q表示我方关注什么消息。每个agent的Q与其他所有agent的KV做注意力计算得到该agent从其他agent获得的信息，如果两个agent需要更多的通信，那么K和Q的点积会更大，从而该K对应的V会在最终消息构成里占比更高。该通信机制不需要额外的学习机制，和RL的训练一起做到了端到端。每个时间步之间可以多轮通信。|合作，全局/共享奖励|通信|
|25|basic/NeurIPS|Learning Multiagent Communication with Backpropagation|一种通用的MARL通信机制CommNet，可以与PPO等带策略网络的经典算法结合。通信机制的设计非常类似TarMAC，不过没有用到注意力机制。CommNet对其他agent都是平等对待，把他们的消息加和平均后使用；TarMAC会用注意力机制对不同的agent消息做权重计算。这是他们通信机制上关键的区别。|合作，全局/共享奖励|通信|
|26|basic/NeurIPS|Learning to Communicate with Deep Multi-Agent Reinforcement Learning|提出的DIAL方法基于shared DRQN+CTDE，DRQN网络输入（自己的观测、自己上一步的动作、自己的历史隐藏向量、其他agent的消息），输出离散动作Q值和实数的消息向量，动作作用于环境，消息向量经过DRU处理后作用域其他智能体。训练时梯度能穿过通信通道从接收者传回发送者。禁用了经验回放，只使用新鲜经验即用即抛。其他同常规的DRQN|合作，全局/共享奖励|通信|
||basic/ICLR|(IC3NET)Learning when to Communicate at Scale in Multiagent Cooperative and Competitive Tasks|IC3Net 是一个基于参数共享 LSTM 的多智能体通信框架，通常和REINFORCE这类带策略网络的算法结合。智能体通过门控机制学习何时广播其隐藏状态作为连续通信向量（以均值聚合），配合个体化奖励与策略梯度训练，从而在合作、竞争及混合场景中均能有效学习协作策略并避免向对手泄露信息。|竞合都行，个体奖励|通信|
|27|basic/NeurIPS|**(MAT)Multi-Agent Reinforcement Learning is a Sequence Modeling Problem**|MAT 就是把多智能体联合决策问题，通过 优势分解定理转化为了一个 序列生成问题，然后用 Transformer 来解这个序列问题，训练时利用 PPO保证稳定性。是一个集中训练、集中决策执行的方法。|合作，全局/共享奖励|CTCE-序列化决策|
|||||||
|28|env|Google Research Football-A Novel Reinforcement Learning Environment||||
|29|env|OpenSpiel-A Framework for Reinforcement Learning in Games||||
|30|env|SMACv1||||
|31|ICLR|Dealing with Non-Stationarity in MARL via Trust-Region Decomposition||||
|32|ICLR|Exploiting Structure in Offline Multi-Agent RL-The Benefits of Low Interaction Rank||||
|33|ICLR|Jensen-Shannon Divergence in Safe Multi- Agent RL||||
|34|ICLR|Sample-Efficient Multi-Agent RL-An Optimization Perspective||||
|35|ICLR|UPDeT-Universal Multi-agent RL via Policy Decoupling with Transformers|UPDeT替代典型CTDE方法中的个体动作价值网络并做到同一类任务中的不同场景保持架构不变，不用新增神经网络参数，从而实现可迁移。具体做法就是1）使用Transformer encoder来适配观测到的实体个数变化；2）使用Aggregate/Preserve/Abandon三种预设的子网络的动态组合让动作输出维度随观测实体数量动态生成。|合作，全局共享奖励|通用性和可迁移|
||ICLR|Maximum Entropy Heterogeneous-Agent Reinforcement Learning|介绍了HARL算法系列中的HASAC算法|合作，全局共享奖励|CTDE-序列化决策|
||ICLR|**(RIIT) Rethinking the Implementation Tricks and Monotonicity Constraint in Cooperative Multi-Agent Reinforcement Learning**|又一个将价值分解应用到Actor-Critic范式的方法|合作，全局共享奖励|CTDE-价值分解|
||ICLR|MAGPO-Multi Agent Guided Policy Optimization|MAGPO是一种CTDE方法，但是却不是论文中提到的vanilla CTDE，它融合了CTCE典型方法（MAT/Sable）和CTDS的做法，提升了CTDE方法的对全局信息的利用效果。使用类PPO整体框架，训练中心化的自回归向导（教师），向导策略允许agents序列化的输出动作，每个agents可以看到前面agents的动作，并充分利用全局协同信息，去中心化学生输入自己的局部观测，损失函数采取KL散度约束来紧密对齐向导策略。|合作，全局共享奖励|CTDE-序列化决策|
||ICLR|**(DOP) off-policy multi-agent decomposed policy gradients.**|我们提出了DOP， 把价值函数分解的思路（例如QMIX/VDN）引入multi-agent actor-critic框架里，将集中式评论者分解为依赖于局部动作的各个局部评论者的加权线性求和，并采取off-policy的方式训练，可以用于离散动作空间或者连续动作空间的任务。|合作，全局共享奖励|CTDE-价值分解|
||ICLR|**(QPLEX)DUPLEX DUELING MULTI-AGENT Q-Learning**|QPLEX 引入了对决结构 Q = V + A 来表示联合和个体（双重）动作价值函数，然后将 IGM 原则重新形式化为基于优势的 IGM。这种重构将IGM一致性转化为对优势函数取值范围的约束，从而促进具有线性分解结构的动作-价值函数学习。QPLEX 显示了支持离线训练的能力，它能够高效利用多来源离线数据，无需额外的在线探索。|合作，全局共享奖励|CTDE-价值分解|
||ICLR|**（HAPPO）Trust region policy optimisation in multi-agent reinforcement learning**|HAPPO 将单智能体 PPO 扩展到多智能体场景，关键创新是"顺序策略更新"——每次迭代时智能体按随机顺序依次更新，后更新的智能体能感知到前面智能体的策略变化。与传统 PPO 直接使用优势函数 A*(*s*,*a) 不同，HAPPO 在更新第 m个智能体时，使用的权重项累积了前面 m−1个智能体的策略比率变化。智能体可以是异构的，不要求参数共享，也不要求动作空间相同。|合作，全局/共享奖励|CTDE-序列化决策|
||JMLR|**(HARL)Heterogeneous-Agent Reinforcement Learning**|**HAPPO**, **HATRPO**, **HAA2C**, **HADDPG**, **HATD3**, **HAD3QN**, and **HASAC**。北大搞了一系列的HAxxx算法。都是序列化更新的思想。并在很多的任务上都测试了性能。见HARL这个github项目。以HAD3QN为例：通过维护一个仅用于训练的全局 Critic 来提供协作信号，而智能体自己的分布式 Critic 网络结构从头到尾只接受局部输入，因此训练和执行时的网络结构完全一致，天然支持去中心化执行。|合作，全局/共享奖励|CTDE-序列化决策|
|36|ICML|ICML-2022-Policy Diagnosis via Measuring Role Diversity in Cooperative Multi-agent RL||||
|37|ICML|ICML-2022-The Power of Exploiter Provable Multi-Agent RL in Large State Spaces||||
|38|ICML|ICML-2023-Partially Observable Multi-agent RL with (Quasi-)Efficiency The Blessing of Information Sharing||||
|39|ICML|ICML-2025-Incentivize without Bonus Provably Efficient Model-based Online Multi-agent RL for Markov Games||||
|40|ICML|**ICML-2025-Sable-a Performant, Efficient and Scalable Sequence Model for MARL**|类似MAT一种序列化的CTCE方法，Sable使用的是Retentive Networks(号称Transformer的继任者)，实现了高性能（45个任务有36个打败了SOTA方法）、高内存利用率（内存使用量与agent数量是线性关系）、高扩展性（实验中高达1000个agent）|合作，全局/共享奖励|CTCE-序列化决策|
|41|IJCAI|CADP-Towards Better Centralized Learning for Decentralized Execution in MARL||||
|42|NeurIPS|NeurIPS-2020-Flatland Competition 2020-MAPF and MARL for Efficient||||
|43|NeurIPS|NeurIPS-2020-model-based-multi-agent-rl-in-zero-sum-markov-games-with-near-optimal-sample-complexity-Paper||||
|44|NeurIPS|NeurIPS-2021-pessimism-meets-invariance-provably-efficient-offline-mean-field-multi-agent-rl-Paper||||
|45|NeurIPS|NeurIPS-2022-distributed-influence-augmented-local-simulators-for-parallel-marl-in-large-networked-systems-Paper-Conference||||
|46|NeurIPS|NeurIPS-2022-minimax-optimal-multi-agent-rl-in-markov-games-with-a-generative-model-Paper-Conference||||
|47|NeurIPS|NeurIPS-2022-relational-reasoning-via-set-transformers-provable-efficiency-and-applications-to-marl-Paper-Conference||||
|48|NeurIPS|NeurIPS-2022-towards-a-standardised-performance-evaluation-protocol-for-cooperative-marl-Paper-Conference||||
|49|NeurIPS|NeurIPS-2023-alberdice-addressing-out-of-distribution-joint-actions-in-offline-multi-agent-rl-via-alternating-stationary-distribution-correction-estimation-Paper-Conference||||
|50|NeurIPS|NeurIPS-2023-dual-self-awareness-value-decomposition-framework-without-individual-global-max-for-cooperative-marl-Paper-Conference||||
|51|NeurIPS|NeurIPS-2023-imp-marl-a-suite-of-environments-for-large-scale-infrastructure-management-planning-via-marl-Paper-Datasets_and_Benchmarks||||
|52|NeurIPS|NeurIPS-2023-scalable-primal-dual-actor-critic-method-for-safe-multi-agent-rl-with-general-utilities-Paper-Conference||||
|53|NeurIPS|NeurIPS-2024-dispelling-the-mirage-of-progress-in-offline-marl-through-standardised-baselines-and-evaluation-Paper-Datasets_and_Benchmarks_Track||||
||NeurIPS|**(Weighted QMIX) Expanding Monotonic Value Function Factorisation**|在QMIX的基础上引入了额外的无单调性限制的Q网络。在计算损失函数中 TD 目标 y 时，无单调性限制的Q网络用于评估联合动作u的Q值作为目标y。在更新网络时候，对每个transition的损失引入规则化的权重得到加权后的损失函数。WQMIX既打破了 QMIX 无法表达非单调价值函数的局限，又保证了算法在复杂协同任务中能稳定恢复出最优策略。|合作，全局/共享奖励|CTDE-价值分解|
||NeurIPS|**(LICA) Learning Implicit Credit Assignment for Cooperative Multi-Agent Reinforcement Learning**|LICA利用了两个关键组件：一个集中式评价超网络（centralized critic hypernetwork），它将状态表示整合到策略梯度中；以及一种自适应熵正则化方案，用于动态控制策略的随机性，从而鼓励在整个训练过程中进行持久且一致的智能体探索。|合作，全局/共享奖励|CTDE-信用分配|
|54|surveys|Multi-agent deep reinforcement learning a survey||||
|55|surveys|Multi-Agent Reinforcement Learning-A Selective Overview of Theories and Algorithms||||
|56|surveys|The_world_of_Independent_learners_is_not_Markovian||||
|57|basic/ICML|(MFRL)Mean Field Multi-Agent Reinforcement Learning|均值场MARL以“个体与群体（邻居）平均动作”的两体交互近似多体交互，破解大规模维度灾难。|一般和（General-Sum）随机博弈，采用个体奖励|维度灾难|
|58|basic/ICML|Stabilising Experience Replay for Deep Multi-Agent Reinforcement Learning|IQL引入神经网络后的IDQN 对于环境不稳定问题会更敏感，因为它使用了replay buffer，由于作为环境一部分的其他agent也在更新，所以replay buffer里的旧经验不再能反映当下的环境的dynamics，从而让模型的学习误入歧途。论文提出两个优化方案：对replay buffer中的每个经验引入重要性采样，从而降低旧经验在损失函数里的权重。第二个方案是引入时间戳信息从而增广Q函数输入的观测信息，避免（观测-动作）完全相同的新旧经验让模型学习到折中的次优策略。|合作，奖励形式不限|环境不稳定问题|
|59|basic/ICML|（MAAC）Actor-Attention-Critic for Multi-Agent Reinforcement Learning|基于CTDE下的SAC范式，对集中训练的critic引入注意力机制，让每个agent动态的学习和选择哪些agent需要关注。并且和COMA一样使用反事实基线来计算优势函数，实现credit assignment。虽然是基于SAC，但该思想不限合作/竞争/混合，也不限于动作空间类型和奖励类型|不限竞合场景和奖励函数类型|CTDE-如何训练critic|
|60|basic/ICML|Deep Decentralized Multi-task Multi-Agent Reinforcement Learning under Partial Observability||||
|61|basic/NeurIPS|Multi-Agent Common Knowledge Reinforcement Learning||||
|62|basic/AAMAS|Multi-Agent Reinforcement Learning in Sequential Social Dilemmas||||
|63|basic/ICLR|(DGN) Graph Convolutional Reinforcement Learning|一个利用图卷积的CTDE方法，基于DQN，所以叫做DGN。DGN在多个智能体间共享神经网络参数，每个智能体是图里的node，它的局部观测是node的属性；node和它的邻居智能体之间有边连接。然后DGN对这个图进行卷积计算，并且采用带注意力机制的关系卷积核计算每条边对本节点的权重。而且DGN还会对关系的表征进行时序正则化（temporally regularized），以帮助智能体学习协同策略。|合作，局部/个体奖励| CTDE-图卷积方法          |
|64|basic/ICML|Multi-Agent Reinforcement Learning: Independent vs. Cooperative Agents||||

关于MARL的agent间通信的机制，其实他们都很类似：

1. 由于是局部观测，所以一般都会用RNN类模块沉淀历史信息。如果涉及到跨时间步的隐藏信息传递，那么网络更新要适用BPTT算法。但CommNet和TarMAC是可选RNN的
2. RNN类模块通常会输入自己的局部观测和来自其他agent的消息，输出动作（作用于环境）和待发出的消息（作用域其他agent）
3. 两个实践步之间，通常允许多次agent间通信
4. 有的算法做的粗糙一些，把其他agent发过来的消息做简单加和平均作为输入，有的算法做的精细一点，何时通信、和谁通信，会适用门限机制和注意力机制做筛选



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





