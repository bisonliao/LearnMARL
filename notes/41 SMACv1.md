**SMACv1** 

NeurIPS'2019

这篇论文提出了 StarCraft Multi-Agent Challenge，简称 SMAC，作为合作型多智能体强化学习的标准化 benchmark。论文认为，部分可观测、合作式、多智能体学习是 MARL 中特别重要也特别困难的一类问题：多个 agent 必须在只能看到自己局部观测的情况下学会协作。相比 general-sum 问题，合作式任务更容易评估，因为所有 agent 共享团队目标，不需要纠结“应该和哪些对手评估”这类问题。

论文指出，当时单智能体强化学习已经有 ALE、MuJoCo 这样的标准环境，但合作式 MARL 缺少同等地位的标准 benchmark。已有多智能体测试环境包括 Poker、Pong、Keepaway Soccer、gridworld-like environments 等，但它们要么过于简单，要么缺少复杂动力学、部分可观测性和高维观测空间。因此，SMAC 的目标是填补这个空缺，用 StarCraft II 构造更复杂、更标准化的合作式多智能体微操任务。

SMAC 不尝试训练 agent 去玩完整的 StarCraft II 游戏，而是专注于 micromanagement，也就是战斗中对单个单位的精细控制。完整 StarCraft II 包含资源采集、建筑建造、造兵、战术和战斗等内容，其中 macromanagement 指经济、资源、建筑和战略层面的高层决策，而 micromanagement 指对单个作战单位的细粒度控制。SMAC 把这个微操过程改造成多智能体任务：我方每个单位由一个独立 learning agent 控制，每个 agent 只能基于自己周围有限视野内的局部观测行动；敌方单位则由 StarCraft II 内置的 scripted AI 集中控制。

论文特别强调，好的微操需要在尽量减少己方受伤的同时最大化对敌方的伤害。典型技巧包括 focus fire，也就是多个单位集中攻击并依次击杀敌方单位；同时还要避免 overkill，即不要对快死的敌人浪费过多火力。其他微操技巧还包括 kiting、利用地形、从不同方向协同进攻等。这说明 SMAC 不只是简单的“所有单位一起攻击最近敌人”，而是要求 agent 学会真正的协作策略。

SMAC 的场景是两支军队之间的对抗。我方军队由学习到的 allied agents 控制，敌方军队由内置 AI 控制。每个 episode 开始时，敌方 AI 会命令敌方单位按照脚本策略攻击我方。episode 在任意一方全部单位死亡时结束；如果达到预设时间限制还没有获胜，则算作我方失败。任务目标是最大化 win rate，也就是获胜场数占总场数的比例。

在训练范式上，SMAC 支持 centralised training with decentralised execution。也就是说，训练时算法可以使用额外的全局状态信息，例如地图上所有单位的信息；但测试/执行时，每个 agent 的策略只能依赖自己的 action-observation history，不能使用全局状态，也不能直接访问其他 agent 的观测。这个设定正好对应很多 MARL 算法关注的 CTDE 范式。

观测方面，每个 agent 在每个 timestep 接收局部观测。这个局部观测来自以自身为中心、半径等于 sight range 的圆形视野范围，因此环境对单个 agent 来说是部分可观测的。agent 只能观察到“活着并且位于自己视野范围内”的其他单位，所以它无法区分一个队友是已经死了，还是只是离自己太远看不见。每个 agent 的观测特征包括视野范围内友方和敌方单位的 distance、relative x、relative y、health、shield 和 unit_type。shield 是 Protoss 单位的额外保护层，需要先被打掉才会损伤 health，并且在一段时间不受伤后可以恢复。

全局状态只在集中训练时可用。它包含地图上所有单位的信息，包括所有 agent 相对于地图中心的坐标，以及观测中出现的单位特征。状态中还包括 Medivac 的能量、其他 allied units 的攻击 cooldown，以及所有 agent 的 last actions。论文还说明，状态和观测中的所有特征都会按最大值归一化；默认 sight range 是 9。

动作空间是离散的。普通单位可以执行 move[direction]、attack[enemy_id]、stop 和 no-op。移动方向包括 north、south、east、west。死亡 agent 只能执行 no-op，活着的 agent 不能执行 no-op。对于 Medivac 这种治疗单位，它使用 heal[agent_id] 而不是 attack[enemy_id]。为了保证去中心化，agent 只能攻击 shooting range 内的敌人。论文中 shooting range 设置为 6，而 sight range 大于 shooting range，这迫使 agent 先移动接近敌人，再开始攻击。

奖励方面，SMAC 的总体目标是最大化每个战斗场景的 win rate。默认使用 shaped reward：agent 会因为造成敌方 hit-point damage、击杀敌方单位、赢得战斗而获得奖励。论文也提供 sparse reward 选项，即胜利 +1、失败 -1。实验设置中，默认 shaped reward 具体包括：每个 timestep 按造成的 hit-point damage 给正奖励，击杀一个敌方单位额外给 10 分，赢得场景额外给 200 分，并将累计奖励缩放到每个场景最大约为 20。

论文还开源了 PyMARL，这是一个面向深度 MARL 的工程框架，基于 PyTorch，模块化设计，包含 QMIX、QTRAN、COMA、VDN、IQL 等算法实现。这个框架的作用不仅是跑 SMAC benchmark，也为研究者开发和比较 MARL 算法提供统一起点。

实验结果表明，SMAC 中很多场景不能靠简单启发式策略解决。论文使用的 heuristic AI 是让全队忽略部分可观测性，集中攻击最近敌人直到其死亡，再转向下一个最近敌人。这是一种基本的 focus fire，但表现仍然较差，说明 SMAC 场景需要比“集火最近敌人”更复杂的协作行为。QMIX 整体表现最好；IQL、VDN、QMIX 这些 off-policy value-based 方法明显优于 COMA，说明在这些任务上样本效率更高。

论文还根据实验表现把场景分为 Easy、Hard 和 Super-Hard。即使在 Easy 场景中，IQL 和 COMA 也会表现不佳，而 QMIX 能在五个 Easy 场景中都超过 95% test win rate，这说明学习 centralised but factored 的 Q_tot 有明显优势。Hard 场景各有难点，例如 2c_vs_64zg 中只有 2 个 allied agents，却有 64 个 enemy units，是 SMAC 中敌人最多的场景，因此动作空间很大；5m_vs_6m 是非对称场景，需要精确控制才能稳定获胜。

论文还比较了带 RNN 和不带 RNN 的 agent network。结论是，在较简单的 3s5z 场景中，RNN 并不是必要的；但在更难的 3s_vs_5z 场景中，利用 action-observation history 对学习 kiting 行为非常关键。这说明部分可观测环境中，历史信息可能直接影响 agent 是否能学到关键微操策略。

总结来说，这篇论文的核心贡献是：提出 SMAC 作为合作式 MARL 的标准 benchmark；把 StarCraft II 微操改造成去中心化、部分可观测、多智能体协作任务；提供多样化战斗场景、统一的观测/状态/动作/奖励设定和评估方法；同时开源 PyMARL 框架和多个主流 MARL baseline。

