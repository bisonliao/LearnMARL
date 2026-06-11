**Dispelling-the-mirage-of-progress-in-offline-marl-through-standardised-baselines-and-evaluation**

NeurIPS'2024

### 1 当前 offline MARL 的方法论问题

这篇论文的核心判断是：offline MARL 领域看起来在持续进步，但其中相当一部分“进步”可能是 mirage，也就是由不可靠的 baseline、不一致的评估协议和不充分的统计报告制造出来的表象。作者最有冲击力的证据是，他们用一些实现良好的简单 baseline，在既有论文使用过的 47 个数据集上重新比较，发现其中 35 个数据集，也就是接近 75% 的情况，可以匹配或超过文献中声称的 SOTA。这说明问题不只是“某个新算法不够强”，而是整个领域用于证明算法进步的实验基础不够稳固。

第一个重要问题是 baseline 命名和实现高度不透明。论文特别用 MACQL / MA-CQL / CQL-MA 作为例子：不同论文都声称比较了“multi-agent CQL”，但这个名字背后可能是完全不同的算法实现，有的基于 value decomposition，有的基于 MADDPG，有的加 Gumbel-Softmax，有的只是笼统地说是 CQL 的多智能体扩展，而且很多论文没有给出完整代码。这样一来，后来论文说“我的方法超过 MACQL”其实没有明确含义，因为被超过的到底是哪一种 MACQL 并不清楚。论文 Figure 2 进一步说明，即使 QMIX+CQL 和 MADDPG+CQL 都可以被称为 MACQL，它们在不同 SMAC 场景上的相对表现也会变化：8m 上 MADDPG+CQL 更好，而 5m_vs_6m 上 QMIX+CQL 更好。因此，baseline 的名字如果不绑定清晰实现，就会直接影响结论的可信度。

第二个问题是不同论文选择的 benchmark 场景不一致，导致跨论文比较很困难。论文统计了 MAICQ、OMAR、MADT、CFCQL 和 OMIGA 等代表性工作在 SMACv1 上使用的场景，发现没有一个场景被所有论文共同使用，有些场景甚至只出现在单篇论文中。这样的问题在 MARL 中尤其严重，因为算法表现高度依赖场景本身；如果每篇论文都选择不同任务，那么新算法的优势可能只是来自实验集合的差异，而不是算法本身的真实提升。更糟的是，作者还发现一些论文虽然表面上使用同名环境，例如 MAMuJoCo、MPE 或 SMACv1，但实际使用了修改过的环境版本。例如有的 MAMuJoCo 设置让所有 agent 都接收 global observation，而不是标准的局部观测；有的 MPE 代码也不同于标准 PettingZoo 版本。这意味着两个看似相同的 “5m_vs_6m” 或 “MPE” 数据集，实际上可能并不兼容。

第三个问题是评估协议本身不统一，包括 evaluation frequency、performance metric、结果呈现方式和随机种子数量都不一致。有的论文报告 episode return，有的报告 normalized score；有的给曲线，有的给表格；有的没有说明评估频率，有的甚至没有报告 seed 数。论文特别指出，online MARL 社区已有使用 10 seeds 的推荐标准，但 offline MARL 论文中常见的是 5 seeds，甚至有论文不报告 seed 数。更关键的是，很多 SOTA claim 只是比较 mean return，而没有认真考虑标准差、置信区间或显著性检验；在许多任务上，所谓提升的误差范围其实相互重叠，并不能支持“显著优于”的结论。

第四个问题是训练预算和 online tuning budget 没有被严肃控制。offline RL/MARL 的基本设定是不能依赖在线交互来调参或选择 checkpoint，但实际实验中，如果频繁在环境中评估并用这些信息选择最优停止点，本质上就偷偷引入了 online tuning。论文用 Figure 3 展示了这一点：在 SMACv1 8m medium 数据集上，QMIX+CQL 在训练前半段优于 BC，但后半段性能下降；如果在 25k steps 停止，会得出 QMIX+CQL 更好的结论，如果在 50k steps 停止，则 BC 更好。这说明训练预算本身就会改变算法排序。如果论文没有固定训练预算、没有说明是否用在线评估选择 checkpoint，就可能无意或有意地产生 cherry-picking。

第五个问题是数据集和代码可访问性不足。作者认为最理想的复现实验应使用原论文数据集和原论文代码，但实际情况很难做到：有的下载链接失效，有的数据没有公开，有的只公开了部分算法代码，尤其是 baseline 代码经常缺失。论文最后采用折中方案：使用 prior work 公开的数据集，训练作者自己实现的 baseline，并把原论文报告的算法结果原样摘录出来比较。这个设计本身也反映了领域现状：如果连数据、环境配置和 baseline 实现都难以获取，那么所谓的可复现、可比较和可积累就很难成立。

### 2 论文在标准化方面的贡献

论文的第一个标准化贡献是提出了一套更清楚的评估逻辑：未来 offline MARL 不应该只在零散任务上报告新算法超过若干旧算法，而应该围绕共同数据集、共同 baseline 和共同 evaluation methodology 建立可比较的实验框架。作者不是单纯批评前人，而是用统一方式重新评估了大量 prior work：他们实现了简单但扎实的 baseline，包括离散动作空间中的 BC、IQL+CQL，以及连续动作空间中的 IDDPG+BC、MADDPG+CQL；训练时在 MPE、SMACv1 和 MAMuJoCo 上分别使用固定训练步数，并在训练结束后用 32 episodes 评估，重复 10 个随机种子，同时用标准差和双侧 t-test 判断显著性。这个过程本身就是对“怎么公平比较 offline MARL 算法”的示范。

第二个贡献是把数据集标准化推进到 OG-MARL 生态中。作者认可 OG-MARL 的一个重要优点：数据集来自标准环境配置，而不是各论文自定义修改版环境，因此更容易保证 dataset 和 environment 匹配。与此同时，他们也认为已有论文的数据集仍然有价值，所以将能获取到的 prior work 数据集转换到 OG-MARL dataset API 下，集中提供给社区，并附上数据统计特征和原始作者 credit。这一点很重要，因为 offline MARL 的实验对象本质上就是固定数据集；如果数据集分散、格式不同、环境版本不明，后续论文就很难建立可靠比较。

第三个贡献是发布高质量 baseline 实现，并强调 baseline 不只是“随便跑一下的陪衬”。论文指出，baseline 的不一致使用是 offline MARL 中被低估的问题，因此他们公开 BC、IQL+CQL、IDDPG+BC、MADDPG+CQL 作为未来研究可直接采用的强 baseline。这些 baseline 的价值不在于算法复杂，而在于它们经过大范围数据集验证，表现能够达到甚至超过许多已有 SOTA；代码逻辑集中在单文件中，便于理解、修改和审查；同时兼容 OG-MARL 数据集，并能利用 JAX/XLA 和 Flashbax replay buffer 获得较高运行效率。换句话说，这篇论文的一个重要态度是：在声称新方法有效之前，必须先打败清楚、强健、可复现的简单 baseline。

第四个贡献是给出了面向 cooperative offline MARL 的具体 evaluation guidelines。论文建议，实验至少覆盖 2–3 个不同环境，例如 SMAC 和 MAMuJoCo，并鼓励加入更多环境以避免过拟合到少数 benchmark；每个环境至少选择 3–4 个场景，优先选择环境作者推荐场景或 prior literature 中常用场景；数据质量要覆盖不同类型，至少包含 good dataset 和 mixed dataset；如果使用自建数据集，必须说明原因并公开给社区。对于 baseline，论文建议至少比较 3–4 个相关 baseline，通常应包含 behavior cloning，尤其是在 good dataset 上，因为这类数据中 BC 往往很难被击败。

第五个贡献是对训练、评估和报告方式提出可操作规范。论文建议对每个环境固定训练预算，并在算法之间保持一致；可以在训练过程中定期 evaluation，用于画 training curve 和事后分析，但不能用这些在线评估信息来影响训练过程，否则会违反 offline setting；每次 evaluation 建议 rollout 32 episodes 并报告 average episode return；每个实验应重复 10 random seeds。结果报告方面，论文要求报告 10 seeds 上的 final evaluation mean 和 standard deviation；如果有训练曲线，还应报告 average 和 maximum episode return，并绘制 sample efficiency curves；还应使用合适的统计显著性检验，而不是只比较均值；除了逐数据集结果，还应汇总跨场景、跨数据类型的 aggregated results，例如先做 normalized score，再用 MARL-eval 画 performance profile。

总的来说，本论文指出当前 offline MARL 的许多 SOTA claim 可能建立在模糊 baseline、不统一场景、不完整报告和不受控 tuning budget 之上，因此进步看起来比实际更乐观。论文提出的标准化方案可以概括为：用标准数据集保证任务一致性，用公开强 baseline 保证比较公平性，用固定训练预算、足够 seeds、32-episode evaluation、显著性检验和 aggregated metrics 保证评估可信性。

代码和数据在[这里](https://github.com/instadeepai/og-marl)



<img src="img/image-20260611123650975.png" alt="image-20260611123650975" style="zoom:80%;" />

**最后两点怎么理解？**

不能只看平均分谁高，就说谁更好。因为 MARL/offline MARL 的结果通常方差很大，同一个算法换不同 random seed，最终 return 可能差很多。所以如果你的算法平均 return 是 16.0，baseline 是 15.2，但两者标准差都很大，比如 ±3，那么这个差异可能只是随机波动，不一定说明你的算法真的更强。因此作者要求使用统计显著性检验，例如 t-test、bootstrap confidence interval、置信区间等，来判断“新算法是否显著优于 baseline”。如果显著性检验不支持，那么更严谨的说法应该是：“我们的算法平均性能更高，但提升不具有统计显著性”，而不是直接说“our method outperforms baseline”。这也是论文批评当前 offline MARL 的重点之一：很多 SOTA claim 只是看 mean return 最高，但误差范围其实重叠，不能可靠支持“显著更好”的结论。

除了逐个任务、逐个数据集报告结果，还应该给一个跨任务的整体评价。因为 MARL 算法很容易在某几个场景上表现很好，但在另一些场景上很差。如果只挑几个表格数字看，读者很难判断这个算法到底是“整体更强”，还是“只在少数任务上更强”。但 aggregated results 是把多个场景、多个数据质量类型综合起来看，比如总体上有多少比例的任务达到较高 normalized score，或者算法在不同阈值下的成功比例。这就是论文 Figure 4 的 performance profile：横轴是 normalized score 阈值，纵轴是有多少比例的 runs 超过这个阈值。曲线越靠右、越靠上，说明算法整体表现越稳定、越强。

所以这最后两点合起来，可以理解为：

第一，不要只看均值，要证明提升是统计上可信的；第二，不要只看单个任务，要报告跨场景、跨数据质量的整体表现。前者防止“随机波动被包装成进步”，后者防止“选择性展示某些任务被包装成普遍进步”。这两点正好对应这篇论文的核心批评：offline MARL 的很多进展看起来很漂亮，但如果缺少显著性检验和整体聚合评价，就很可能只是评估方式制造出来的 mirage。