**JaxMARL:Multi-Agent RL Environments and Algorithms in JAX**

AAMAS'2024

1. JaxMARL 的核心不是新算法，而是 MARL 实验基础设施。
2. 它针对的是两个问题：MARL 训练计算慢，MARL 评估覆盖窄。导致后者的一个原因可能是因为训练太慢，所以无法在充分广泛的环境对MARL算法做评估。
3. JAX 的关键作用是让环境 rollout 和模型训练都能在 GPU/TPU 上完成。
4. 论文主张 JaxMARL 相比传统训练方式最高可实现 12500x wall-clock speedup。
5. SMAX 是 SMAC/SMACv2 的 JAX 化、向量化、简化替代，去掉 StarCraft II 引擎依赖，同时保留部分 MARL 难点。实现的环境还包括MPE、MABrax、Hanabi、Overcooked、CoinGame、STORM。
6. JaxMARL 支持常见 baseline，如 IPPO、MAPPO、QMIX、VDN、IQL。
7. 论文最重要的方法论观点是：MARL 新方法应在更广泛环境上评估，否则容易产生环境过拟合和不可靠比较。
8. 对研究者而言，JaxMARL 的意义是让多环境、大规模、快速、可重复的 MARL 实验更现实。
9. 代码在[这里](https://github.com/flairox/jaxmarl)





怎么理解Zero-shot coordination和 ad-hoc teamplay还有General-sum 场景？

可以把这几个概念理解成 MARL 里的三种“问题设定”。JaxMARL 论文把 Hanabi 和 Overcooked 归到 zero-shot coordination / ad-hoc teamplay，把 CoinGame 和 STORM 归到 general-sum literature。

**一、Zero-shot coordination，零样本协作**

核心问题是：

一个智能体在测试时遇到“从没一起训练过的队友”，能不能立刻合作好？

这里的 zero-shot 不是指没有训练，而是指：

训练时没有和这个具体队友一起训练过；
测试时不能再针对这个队友重新训练；
最好一上来就能配合，而不是磨合很多局之后才会配合。

直观例子：

你会做饭，但你从没和某个人一起下过厨房。现在你们要马上一起做一道菜。你不能先和他训练一百次，也不能事先约定暗号。你需要根据常识、环境状态、对方动作，马上判断：他在切菜，那我去拿盘子；他去拿洋葱，那我别重复拿。

这就是 zero-shot coordination 的味道。

在 MARL 里，它关心的是：

智能体是否学到了“通用协作能力”；
而不是只会和训练时那几个固定队友配合；
测试搭档换了，策略还能不能工作。

Hanabi 和 Overcooked 经常被用来研究这个问题。因为这两个环境都强烈依赖队友之间的默契和分工。JaxMARL 论文也明确把 Hanabi 和 Overcooked 放在 ZSC 和 ad-hoc teamplay 这一类中。

**二、Ad-hoc teamplay，临时组队协作**

核心问题是：

一个智能体突然加入一个未知团队，能不能和陌生队友合作完成任务？

它和 zero-shot coordination 很接近，但侧重点略有不同。

Zero-shot coordination 更强调：

测试时遇到未见过的队友；
最好不经过额外学习就能配合。

Ad-hoc teamplay 更强调：

团队是临时组成的；
队友策略未知；
智能体要在交互过程中识别队友风格，并做出适应。

直观例子：

你临时加入一个陌生游戏队伍。你不知道队友是保守型、激进型，还是喜欢某种固定套路。你一边打，一边观察他们的动作，然后调整自己的行为。

所以 ad-hoc teamplay 里通常会更强调：

识别队友类型；
在线适应；
和不同风格的队友配合；
在没有预先协调协议的情况下合作。

简单区分：

Zero-shot coordination：重点是“没见过的队友，能不能立刻协作”。

Ad-hoc teamplay：重点是“临时加入未知团队，能不能观察并适应”。

二者高度相关，所以很多论文和环境会把它们放在一起讨论。JaxMARL 也是这样处理的。

**三、General-sum 场景，一般和博弈场景**

General-sum 是从“奖励结构”角度说的，不是从“是否陌生队友”角度说的。

在多智能体环境中，每个智能体都有自己的收益。不同收益结构可以分成几类：

完全合作，fully cooperative / common-payoff：

所有智能体共享同一个团队奖励。

例如 SMAC、SMACv2 这类 cooperative MARL 通常就是这种设定。大家赢都赢，大家输都输。智能体之间主要问题是协作、分工、信用分配。

零和，zero-sum：

一个智能体的收益增加，另一个智能体的收益就减少。

例如两人对弈游戏中，一方赢就是另一方输。数学上常见形式是：

r_1 + r_2 = 0

或者总收益是常数。

一般和，general-sum：

既不是完全合作，也不是严格零和。

也就是说，智能体之间可能部分合作、部分竞争。它们的利益有时一致，有时冲突。

数学上可以理解为：

每个智能体都有自己的 reward：r_1, r_2, ..., r_n

这些 reward 不完全相同；

它们的和也不一定恒定；

所以不能简单说“你赢我就输”，也不能简单说“大家目标完全一致”。

直观例子：

两家公司可以合作扩大市场，但也会竞争市场份额。

两个机器人可以共同搬运物体，但可能各自有不同能耗成本。

交通场景中，每辆车都想快点到达目的地，但大家也都不想堵车或碰撞。

CoinGame 就很适合说明 general-sum。智能体收集自己的硬币有利于自己，但某些动作可能损害对方收益，整体上不是纯合作也不是纯对抗。JaxMARL 论文把 CoinGame 和 STORM 放在 general-sum literature 中。

**四、三者之间的关系**

这三个概念不是同一个分类维度。

Zero-shot coordination 和 ad-hoc teamplay 主要问：

测试时遇到陌生队友，能不能协作？

General-sum 主要问：

智能体之间的奖励关系是什么？

所以它们可以交叉。

一个环境可以是 cooperative 的，同时研究 zero-shot coordination。比如 Overcooked 通常是合作任务，但可以测试你能不能和没见过的队友合作。

一个环境也可以是 general-sum，同时存在 ad-hoc teamplay 问题。比如你遇到陌生智能体，它既可能和你合作，也可能和你竞争，你还要在线判断它的意图。

**五、放到 MARL 研究里的意义**

如果你研究 SMAC/SMACv2、QMIX、VDN、MAPPO 这类，通常更接近：

cooperative MARL；
CTDE；
共享团队奖励；
训练固定队伍。

如果你研究 Hanabi、Overcooked，尤其是不同策略之间互相配合，通常更接近：

zero-shot coordination；
ad-hoc teamplay；
泛化到陌生队友。

如果你研究 CoinGame、矩阵博弈、社会困境、混合合作竞争，通常更接近：

general-sum MARL；
部分利益一致、部分利益冲突；
需要考虑博弈论、策略稳定性、互惠、欺骗、合作涌现等问题。

**一句话概括：**

Zero-shot coordination：没一起训练过，也要马上配合。

Ad-hoc teamplay：临时加入陌生团队，要边观察边适应。

General-sum：大家的奖励既不完全一致，也不是严格你死我活，而是合作和竞争混在一起。