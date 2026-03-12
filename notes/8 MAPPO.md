**The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games**

### 1 Introduction

近年来，on-policy的方法，例如PPO，在MARL领域相对缺席，没有off-policy方法发展快。主要原因是大家认为其样本效率较低、沿用其single agent场景下的超参数在MARL场景下为能取得SOTA性能。

我们并没有发明新算法，只是通过简单的修改PPO，在MPE / SMAC / GRF / Hanabi四个benchmark下获得了极佳的性能和样本效率。

我们明确了五个关键的实现因素和超参数，给出了详细的调整建议和直觉分析。贡献表现在三方面：

1. 我们展示了PPO，在不需要大的架构调整的情况下，在MARL 合作场景中取得了和off-policy方法相当竞争力的性能
2. 我们展现了PPO，在上述情况下也能获得与off-policy相当的样本效率
3. 我们定位到和分析了五个关键的实现要素，给出了具体的实践建议

**我们的论文其实是研究了两个算法：MAPPO和IPPO**， 前者为主。

### 2 Related Work

### 3 PPO in Multi-Agent Settings

我们研究的场景是**具有共享奖励的去中心化部分可观测**马尔可夫决策过程（DEC-POMDP）。

![image-20260310082106515](img/image-20260310082106515.png)

我们PPO的实现：

1. 共享策略网络Pi和状态价值网络V，遵从CTDE范式：状态价值网络只用于训练时，可以输入部分观测以外的全局信息，策略网络只输入局部观测
2. 只支持 合作场景，不支持竞争和混和场景。奖励函数是共享的全局奖励。
3. 多个agent 是同构的，拥有相同的观测空间和动作空间。个别任务例如MPE中的*comm*不是同构的agent，也不共享神经网络
4. 论文研究了两个算法：MAPPO（状态价值网络输入全局信息）和IPPO（也共享网络，但状态价值网络只输入局部观测）
5. 从下面的算法伪代码可以看出：这篇论文中的 MAPPO 实现是 **Recurrent-MAPPO**。为了处理多智能体环境中的部分可观测性（DEC-POMDP），作者默认使用了 **GRU + BPTT/TBPTT** 的组合。这是该算法实现比单智能体 PPO 复杂的主要原因之一，但也是在 SMAC 等复杂环境中取得 SOTA 性能的关键组件。价值函数中并不总是需要用RNN机制，看具体任务的全局状态是否是fully observable。

![image-20260310095338118](img/image-20260310095338118.png)

注：PopArt是一种**价值函数目标的归一化技术（Value Target Normalization）**。具体的：

1. 使用 running mean/std 对 returns做标准化，作为价值网络的学习目标；
2. 计算 GAE 时，用 running mean 将 V(s) 还原到原始尺度，确保 δ 计算正确；
3. Advantage 通过 GAE 计算得出，其尺度由去归一化后的 V(s) 间接保证，不需要直接归一化。

### 4 Main Result

我们在不同的Testbed环境使用不同的Baselines：

1. MPE：Qmix和maddpg
2. SMAC：Qmix和它的各种变种、QPlex、RODE
3. GRF：Qmix、CDS、TiKick
4. Hanabi：SAD和VDN

计算资源：一台桌面服务器，256GB内存、64核CPU、RTX 3090（24GB版本在6000块左右，我用的起）

主要发现：在大多数环境中，在相当的样本效率下，PPO取得了比off-policy方法更好或者相当的结果。**详细的结果数据见原论文**，下面只给出MPE环境下三个任务的对比作为例子：

![image-20260310085544853](img/image-20260310085544853.png)

### 5 Factors Influential to MAPPO's Performance

包括5个要素：

1. 价值归一化（values normalization）：我们通过使用价值目标的平均值和标准差来标准化价值函数的目标。也就是对GAE输出的returns做归一化后才作为价值函数拟合的目标。
2. 价值函数输入
3. 训练数据的使用：相比单agent，training epochs要少一些才好，一次更新最多执行10次（困难任务）或者15次（容易的任务）training epochs；拆分的mini-batch数量不超过2个，通常不拆分mini-batch更好
4. 策略/价值的截断：控制截断的epsilon不要超过0.2
5. 批次的大小：批次（一次更新前收集的经验时间步数量）稍微大一点有利于梯度方向稳定，但太大会伤害到样本效率。要大一点，但不能太大（晕死）

#### 5.2 价值函数输入的表示

| 排名 | 缩写 | 全称 | 构成 | 性能与特点 |
| :--- | :--- | :--- | :--- | :--- |
| **1** | **FP** | **Feature-Pruned Agent-Specific Global State** | **EP 状态 + 局部观察 $o_i$ - 重复特征**<br>在 AS 的基础上去除了 EP 状态和局部观察之间重叠的特征。 | **性能最佳**。<br>论文指出："FP state outperforming AS states on only several maps"。它既包含了全局和局部信息，又避免了不必要的输入维度增加，减少了冗余。 |
| **2** | **AS** | **Agent-Specific Global State** | **EP 状态 + 局部观察 $o_i$**<br>将环境提供的全局状态与代理的局部观察拼接。 | **性能次优（与 FP 接近）**。<br>论文指出："AS and FP global states both achieve strong performance"。它提供了更全面的环境状态描述，但因为包含重叠信息，输入维度比 FP 大。 |
| **3** | **EP** | **Environment-Provided Global State** | **仅环境提供的全局信息**<br>通常包含对所有代理通用的全局信息（如地图中心距离、敌方血量等）。 | **性能中等**。<br>论文指出："using the EP global state achieves stronger performance [than CL] but notably achieves subpar performance in more difficult maps"。缺失了重要的局部代理特定信息（如 agent ID、可用动作）。 |
| **4** | **CL** | **Concatenation of Local Observations** | **所有代理局部观察的拼接**<br>$[o_1, o_2, ..., o_n]$ | **性能最差**。<br>论文指出："using the CL state... is ineffective, particularly in maps with many agents"。维度随代理数量增长过快，且可能遗漏所有代理都未观察到的重要全局信息。 |

![image-20260310093148388](img/image-20260310093148388.png)

从上图右边三个曲线的标题可以看出，SMAC环境下，可以指定敌我不对等的兵力，以实现不同的任务难度。

**核心建议**：

1. 优先检查环境是否提供全局状态 —— 如果有，将其与局部观察结合
2. 分析特征重叠 —— 识别全局状态和局部观察中的重复信息
3. 剪枝冗余特征 —— 在保持信息完整的前提下降低输入维度
4. 避免维度爆炸 —— 尤其当智能体数量较多时，CL 方式会导致输入维度过高

### 6 Conclusion

1. 核心发现
   - PPO在合作多智能体任务中能达到与SOTA off-policy方法相当的最终回报和样本效率
   - 正确配置的PPO可作为合作MARL任务的强基线

2. 五个关键因素分析
   - 价值归一化（Value Normalization）
   - 价值函数输入表示（Input Representation）
   - 训练数据使用（Training Data Usage）
   - PPO clipping参数
   - 批量大小（Batch Size）
   - 基于实证研究给出了具体的最佳实践建议

3. 工作局限性
   - 基准环境均使用离散动作空间
   - 全部是合作任务
   - 绝大多数情况使用同构智能体

4. 未来方向
   - 扩展到竞争游戏
   - 连续动作空间
   - 异构智能体
   - PPO在MARL中的理论分析

### 代码开放

有，[这里](https://github.com/marlbenchmark/on-policy)

bison使用[epymarl](https://github.com/uoe-agents/epymarl)项目尝试训练MAPPO和IPPO完成SMAC任务（地图：2s3z），可以收敛。红色是MAPPO，绿色是IPPO：

![image-20260310100444413](img/image-20260310100444413.png)

epymarl中，AI根据项目中MAPPO的实现创建了[clean一个文件版本](code/MAPPO.py)。