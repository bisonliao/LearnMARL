**OpenSpiel：A Framework for Reinforcement Learning in Games**

这是一篇来自DeepMind团队的关于OpenSpiel的说明文档，不是论文。



**术语解释：**

Games：
这里不是狭义的电子游戏，而是“博弈/交互问题”。可以理解为：多个玩家在状态中选择动作，动作导致状态变化，最后或过程中得到各自收益。

n-player：
n 个玩家参与的博弈。n 可以是 1，也可以是多个。MARL 通常关心 n ≥ 2。

zero-sum：
零和博弈。所有玩家收益之和为 0。一个人多赢一点，别人总体就少赢一点。典型例子：围棋、扑克中的两人零和设定。

cooperative：
合作博弈。所有玩家目标一致，通常共享相同收益。一个人好，大家都好。SMAC/SMACv2 常见设定就是这种。

general-sum：
一般和博弈。既不是纯合作，也不是严格零和。玩家之间可能部分合作、部分竞争。比如既要共同完成任务，又各自有私利。

one-shot：
一次性博弈。通常只有一个决策状态，玩家选择一次动作后就结束。比如剪刀石头布、矩阵博弈。

sequential：
序贯博弈。游戏分多步进行，后面的状态依赖前面的动作。大多数 RL 环境都是 sequential。

turn-taking：
轮流行动。某一时刻只有一个玩家做动作。比如象棋、围棋。

simultaneous-move：
同时行动。多个玩家在同一状态下同时选择动作，然后系统根据联合动作转移。比如剪刀石头布；MARL 中很多环境也是这种。

perfect information：
完美信息。玩家行动时知道完整历史状态，没有隐藏信息。比如围棋、象棋。

imperfect information：
不完美信息。玩家只能看到部分信息，不知道真实完整历史。比如扑克中不知道对手手牌；MARL 中的 partial observability 也接近这个概念。

最简记法：

zero-sum：你赢我输。

cooperative：大家一起赢或一起输。

general-sum：有合作也有竞争。

one-shot：只决策一次。

sequential：多步决策。

turn-taking：轮流动。

simultaneous-move：同时动。

perfect information：全知道。

imperfect information：有隐藏信息。



one-shot 和 bandit 都是“一步决策问题”，都没有长期状态转移。但它们不完全一样。

OpenSpiel 里 one-shot game 更准确地说是 normal-form game：一个 single state 的 simultaneous-move game，也就是玩家在同一个状态下各自选一次动作，然后游戏结束。两人 one-shot game 通常就是 matrix game。

和 bandit 的相同点：

都没有 sequential decision-making。

都不是“今天的动作影响明天状态”的问题。

一次动作后就得到 reward/payoff。

核心差别：

bandit 通常是单智能体问题。

你选一个 arm，环境给你一个随机奖励。奖励分布通常假设是固定的，不会因为“另一个会学习的对手”而变。

one-shot game 通常是多智能体博弈问题。

你的收益不只取决于你的动作，还取决于其他玩家同时选了什么动作。



**我虽然读了不少于20篇MARL论文，但是看到文中的Table 1和Table 2还是很陌生，即使是Table2中显示为MARL的算法。你输出两个表格，分别对Table 1中的任务和Table 2中的算法，做一个简明扼要的科普描述，要不看起来仅仅就是代号**

Table 1：OpenSpiel 中的任务 / 游戏环境

| 名称                           | 简明理解                                                     |
| ------------------------------ | ------------------------------------------------------------ |
| Backgammon                     | 西洋双陆棋。有骰子随机性，属于带 chance event 的完美信息棋类游戏。 |
| Breakthrough                   | 两人棋盘对弈，类似简化国际象棋兵卒推进，占到对方底线获胜。   |
| Bridge bidding                 | 桥牌叫牌阶段。典型不完美信息多人博弈，因为不知道其他人的牌。 |
| Catch                          | 简单单智能体 RL 玩具任务，通常是移动挡板接住下落物体。       |
| Coin Game                      | 多智能体网格世界，智能体抢硬币，常用于研究合作、背叛、社会困境。 |
| Connect Four                   | 四子棋。两人轮流落子，先连成四个获胜。                       |
| Cooperative Box-Pushing        | 合作推箱子。多个智能体需要协作移动箱子。                     |
| Chess                          | 国际象棋。经典两人零和、轮流行动、完美信息游戏。             |
| First-price Sealed-bid Auction | 第一价格密封拍卖。玩家同时秘密出价，最高价者获胜并支付自己的报价。 |
| Go                             | 围棋。经典两人零和、完美信息、大规模搜索游戏。               |
| Goofspiel                      | 一种扑克牌竞价游戏。玩家用手牌竞争奖始牌，常有同时动作和不完美信息味道。 |
| Hanabi                         | 花火。合作纸牌游戏，自己看不到自己的牌，靠队友提示协作。常用于 zero-shot coordination。 |
| Havannah                       | 抽象棋盘连接游戏，和 Hex 类似，目标是在六边形棋盘上形成特定连接结构。 |
| Hex                            | 海克斯棋。两人轮流落子，谁先连接自己两边边界谁赢。           |
| Kuhn poker                     | 极简扑克。只有几张牌和很少下注轮次，常用于测试不完美信息博弈算法。 |
| Laser Tag                      | 激光标签网格世界。多智能体在局部观测环境中移动、追逐、攻击或合作。 |
| Leduc poker                    | 比 Kuhn poker 稍复杂的简化扑克，常用于 CFR、NFSP、Deep CFR 等算法测试。 |
| Liar’s Dice                    | 骰子欺骗游戏。玩家不知道对方骰子，需要推断、虚张声势。       |
| Markov Soccer                  | 网格足球随机博弈。两个智能体移动、抢球、射门，常用于多智能体 RL。 |
| Matching Pennies               | 猜硬币正反。最小型零和矩阵博弈之一，常用于分析混合策略均衡。 |
| Matrix Games                   | 矩阵博弈总称，例如囚徒困境、猎鹿、剪刀石头布等一次性博弈。   |
| Negotiation                    | 谈判任务。多个玩家围绕资源分配进行协商，通常是 general-sum。 |
| Oshi-Zumo                      | 推相扑抽象游戏。玩家通过“出价/用石子”推动棋子，像资源消耗型对抗博弈。 |
| Oware                          | 非洲播棋类游戏，属于 Mancala 家族，轮流移动棋子、收集种子。  |
| Pentago                        | 棋盘连珠游戏。落子后还要旋转棋盘区域，增加组合复杂度。       |
| Phantom Tic-Tac-Toe            | 幻影井字棋。带隐藏信息的井字棋，不完全知道对方落子情况。     |
| Pig                            | 掷骰子风险游戏。玩家决定继续掷还是停手，考察风险收益权衡。   |
| Quoridor                       | 障碍棋。玩家既能移动棋子，也能放墙阻挡对手。                 |
| Tic-Tac-Toe                    | 井字棋。最简单的两人完美信息零和博弈。                       |
| Tiny Bridge                    | 简化版桥牌，用较小规模模拟桥牌中的信息不完全和合作。         |
| Tiny Hanabi                    | 简化版 Hanabi，用小状态空间研究合作与不完美信息。            |
| Y                              | 抽象连接棋类游戏，和 Hex 类似，目标是在三角/六边形结构上完成连接。 |
| Cliff-Walking                  | 悬崖行走。经典单智能体 RL 网格任务，考察探索与风险。         |

Table 2：OpenSpiel 中的算法

| 名称                               | 类别         | 简明理解                                                     |
| ---------------------------------- | ------------ | ------------------------------------------------------------ |
| Minimax / Alpha-Beta               | Search       | 极大极小搜索。假设对手也最优，自己选最坏情况下最好的动作；Alpha-Beta 是剪枝加速版。 |
| Monte Carlo Tree Search, MCTS      | Search       | 蒙特卡洛树搜索。通过大量模拟对局评估动作，AlphaGo 系列中很核心。 |
| Lemke-Howson                       | Optimization | 求两人一般和矩阵博弈 Nash equilibrium 的经典算法。           |
| Sequence-form Linear Programming   | Optimization | 用线性规划求解两人零和扩展式博弈，常用于扑克这类序贯不完美信息游戏。 |
| CFR                                | Tabular      | Counterfactual Regret Minimization。扑克 AI 经典算法，通过最小化反事实遗憾逼近 Nash equilibrium。 |
| CFR-BR                             | Tabular      | CFR against Best Responder。把 CFR 和 best response 结合，用于评估或改进策略。 |
| Exploitability / Best Response     | Tabular      | 可被利用度评估。看一个策略距离均衡有多远，对手最优反制能赚多少。 |
| External Sampling MCCFR            | Tabular      | Monte Carlo CFR 变体，只采样部分动作/路径，降低 CFR 的计算成本。 |
| Outcome Sampling MCCFR             | Tabular      | 另一种 Monte Carlo CFR，只采样实际 outcome trajectory，用采样估计遗憾。 |
| Q-learning                         | Tabular      | 经典值函数 RL。学习 Q(s,a)，选择长期回报最高的动作。         |
| Value Iteration                    | Tabular      | 动态规划算法。已知环境模型时，反复 Bellman backup 求最优价值。 |
| A2C                                | RL           | Advantage Actor-Critic。Actor 学策略，Critic 估价值，用 advantage 降低方差。 |
| DQN                                | RL           | Deep Q-Network。用神经网络近似 Q 值，是深度 RL 经典算法。    |
| EVA                                | RL           | Ephemeral Value Adjustments。给 value-based agent 加临时价值修正，提高规划/决策效果。 |
| Deep CFR                           | MARL         | CFR 的深度学习版本，用神经网络近似遗憾或策略，扩展到更大扑克类游戏。 |
| Exploitability Descent, ED         | MARL         | 直接沿着降低 exploitability 的方向优化策略，目标是逼近均衡。 |
| XFP                                | MARL         | Extensive-form Fictitious Play。扩展式博弈里的虚拟博弈，反复对对手平均策略求 best response。 |
| NFSP                               | MARL         | Neural Fictitious Self-Play。用神经网络实现 fictitious play，一个网络学 best response，一个网络学平均策略。 |
| NeuRD                              | MARL         | Neural Replicator Dynamics。把进化博弈中的复制动态和神经网络策略更新结合。 |
| RPG / RMPG                         | MARL         | Regret Policy Gradients / Regret-Matching Policy Gradients。把遗憾最小化思想引入 policy gradient。 |
| PSRO                               | MARL         | Policy-Space Response Oracles。不断加入新策略，构建策略级 meta-game，再求解 meta-strategy。 |
| QPG                                | MARL         | Q-based all-action Policy Gradients。利用所有动作的 Q 值做策略梯度更新，而不只依赖采样动作。 |
| RCFR                               | MARL         | Regression CFR。用回归模型近似 CFR 中的遗憾表，是 tabular CFR 到函数近似的过渡。 |
| PSROrN                             | MARL         | Rectified Nash Response。PSRO 变体，强调对当前策略集合中“更相关/更强”的对手产生反应。 |
| α-Rank                             | Eval / Viz   | 多智能体策略排序方法。不是训练算法，主要用于评估一组策略谁更强、更稳定。 |
| Replicator / Evolutionary Dynamics | Eval / Viz   | 进化博弈动态可视化。观察策略群体随时间如何演化。             |

最关键的理解：

Table 1 不是“MARL 常见 benchmark 列表”，而是“各种博弈环境的大杂烩”。

Table 2 不是“深度 MARL 算法列表”，而是“搜索 + 博弈求解 + RL + MARL + 评估工具”的合集。