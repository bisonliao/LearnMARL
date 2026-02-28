# learn MARL

|  | venu/year | title | main idea | classification | pros and cons |
| ---- | ---- | ---- | ---- | ---- | ---- |
|1|AAAI|Cooperative Policy Agreement-Learning Diverse Policy for Offline MARL||||
|2|AAAI|GRSN-Gated Recurrent Spiking Neurons for POMDPs and MARL||||
|3|AAAI|Investigating Relational State Abstraction in Collaborative MARL||||
|4|AAAI|LNS2+RL-Combining Multi-agent Reinforcement Learning with Large Neighborhood Search in Multi-agent Path Finding||||
|5|AAAI|PantheonRL-A MARL Library for Dynamic Training Interactions||||
|6|AAAI|Successor Features Based Multi-Agent RL for Event-Based Decentralized MDPs||||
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
|17|basic/??|(IPPO)Is Independent Learning All You Need in the StarCraft Multi-Agent Challenge||||
|18|basic/NeurIPS|(MAPPO)The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games||||
|19|basic/ICML|(QTRAN)Learning to Factorize with Transformation for Cooperative Multi-Agent Reinforcement learning||||
|20|NeurIPS(2020)|**1 (MADDPG)Multi-Agent Actor-Critic for Mixed Cooperative-Competitive Environments**|N个agent，每个agent 使用DDPG算法，他们之间不共享神经网络，也不共享Replay Buffer。actor输入局部观测，critic输入上帝视角（所有agent的观测+所有agent的动作都输入），为actor的优化提供方向。|竞争/合作/mix|竞合场景都适合；由于critic输入上帝视角，所以扩展性不好|
|21|basic/AAAI|2 (COMA)Counterfactual Multi-Agent Policy Gradients||||
|22|basic/ICML|3 QMIX-Monotonic Value Function Factorisation for Deep Multi-Agent Reinforcement Learning||||
|23|basic/AAMAS|4(VDN)Value Decomposition Networks for Cooperative Multi-Agent Reinforcement Learning||||
|24|basic/ICML|(TarMAC)Targeted Multi-Agent Communication||||
|25|basic/NeurIPS|Learning Multiagent Communication with Backpropagation||||
|26|basic/NeurIPS|Learning to Communicate with Deep Multi-Agent Reinforcement Learning||||
|27|basic/NeurIPS|(MAT)Multi-Agent Reinforcement Learning is a Sequence Modeling Problem||||
|28|env|Google Research Football-A Novel Reinforcement Learning Environment||||
|29|env|OpenSpiel-A Framework for Reinforcement Learning in Games||||
|30|env|SMACv1||||
|31|ICLR|Dealing with Non-Stationarity in MARL via Trust-Region Decomposition||||
|32|ICLR|Exploiting Structure in Offline Multi-Agent RL-The Benefits of Low Interaction Rank||||
|33|ICLR|Jensen-Shannon Divergence in Safe Multi- Agent RL||||
|34|ICLR|Sample-Efficient Multi-Agent RL-An Optimization Perspective||||
|35|ICLR|UPDeT-Universal Multi-agent RL via Policy Decoupling with Transformers||||
|36|ICML|ICML-2022-Policy Diagnosis via Measuring Role Diversity in Cooperative Multi-agent RL||||
|37|ICML|ICML-2022-The Power of Exploiter Provable Multi-Agent RL in Large State Spaces||||
|38|ICML|ICML-2023-Partially Observable Multi-agent RL with (Quasi-)Efficiency The Blessing of Information Sharing||||
|39|ICML|ICML-2025-Incentivize without Bonus Provably Efficient Model-based Online Multi-agent RL for Markov Games||||
|40|ICML|ICML-2025-Sable-a Performant, Efficient and Scalable Sequence Model for MARL||||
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
|54|surveys|Multi-agent deep reinforcement learning a survey||||
|55|surveys|Multi-Agent Reinforcement Learning-A Selective Overview of Theories and Algorithms||||
|56|surveys|The_world_of_Independent_learners_is_not_Markovian||||
|57|basic/ICML|Mean Field Multi-Agent Reinforcement Learning||||
|58|basic/ICML|Stabilising Experience Replay for Deep Multi-Agent Reinforcement Learning||||
|59|basic/ICML|Actor-Attention-Critic for Multi-Agent Reinforcement Learning||||
|60|basic/ICML|Deep Decentralized Multi-task Multi-Agent Reinforcement Learning under Partial Observability||||
|61|basic/NeurIPS|Multi-Agent Common Knowledge Reinforcement Learning||||
|62|basic/AAMAS|Multi-Agent Reinforcement Learning in Sequential Social Dilemmas||||
|63|basic/ICLR|Graph Convolutional Reinforcement Learning||||
|64|basicICML|Multi-Agent Reinforcement Learning: Independent vs. Cooperative Agents||||


