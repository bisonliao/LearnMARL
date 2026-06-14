# KAN-QMIX 可解释性与信用分配实验设计

## 1. 论文实验章节的核心叙事

KAN-QMIX 的实验章节不能只写“胜率和回报接近 QMIX”。论文真正的卖点应该是：

> 在保持与 QMIX 相近测试性能的同时，KAN-QMIX 把 `Q_tot=f(Q_1,...,Q_n,s)` 中每个 agent 局部 Q 对全局 Q 的非线性贡献显式化为可画、可读、可比较的一维边函数，从而给出更清楚的信用分配解释。

因此实验章节建议围绕两条线展开：

1. **性能线**：KAN-QMIX 在 SMAC 多地图上与 QMIX、VDN 的测试胜率和测试回报相当，说明替换 mixer 后没有明显牺牲性能。
2. **解释线**：KAN-QMIX 能输出 agent-level 的边函数、边际敏感度和状态条件化 gate，说明它比 QMIX / VDN 更适合分析信用分配。

## 2. 与 QMIX / VDN 的可解释性对比角度

### 2.1 VDN 的对比点

VDN 的全局动作价值通常写作：

```text
Q_tot = sum_i Q_i
```

它的优点是形式简单，缺点也正是过于简单：

- 每个 agent 的贡献是固定线性相加。
- 不表达 agent 之间的非线性协同。
- 不随全局状态 `s` 改变信用分配结构。
- 可解释性主要来自“简单”，但不能解释复杂合作任务里“某个 agent 在某类状态下更关键”的现象。

论文中可以说：VDN 可解释但表达力不足；KAN-QMIX 保留了可视化解释能力，同时允许非线性和状态条件化。

### 2.2 QMIX 的对比点

QMIX 的优势是通过 hypernetwork 生成非负 mixer 权重，保证单调性：

```text
dQ_tot / dQ_i >= 0
```

但 QMIX 的解释性问题在于：

- mixer 内部主要是由状态 `s` 生成的多层权重矩阵。
- 权重可以统计范数和分布，但很难直接读出“`Q_i` 增大时 `Q_tot` 如何变化”。
- 它能说明单调约束成立，却不能自然给出每个 agent 的非线性贡献曲线。

论文中可以说：QMIX 的信用分配是隐式的，KAN-QMIX 的信用分配是显式的。KAN-QMIX 仍满足单调性，但把贡献函数拆成可视化的一维 KAN edge。

### 2.3 KAN-QMIX 的优势表达

KAN-QMIX 的 mixer 可以从论文角度描述为：

```text
Q_tot = F_s(phi_1(Q_1), ..., phi_n(Q_n))
```

其中 `phi_i` 或 `phi_{i,h}` 是 agent `i` 的 KAN 边函数。它的解释优势包括：

- 可以直接画 `Q_i -> edge contribution` 曲线。
- 可以比较不同 agent 的曲线斜率，观察谁对 `Q_tot` 更敏感。
- 可以比较训练早期、中期、后期曲线形状，观察信用分配如何形成。
- 可以在不同地图、不同任务阶段或不同状态下比较 gate / sensitivity，解释状态条件化信用分配。
- 单调边函数让“局部 Q 越高，全局 Q 不下降”的约束更直观。

## 3. 建议的实验图表

### 3.1 性能图表

这些图表用于证明 KAN-QMIX 没有用可解释性换掉性能：

- 每个地图一张 `test_battle_won_mean` 曲线图，图内包含 KAN-QMIX、QMIX、VDN，多 seed 均值，阴影为 95% CI。
- 每个地图一张 `test_return_mean` 曲线图，图内同样包含多个方法。
- 最终性能表：列出每个地图最终若干评估点的平均胜率、平均回报和标准差。

### 3.2 KAN 边函数图

这些图是体现论文卖点的核心：

- 对每个地图，在训练结束后画每个 agent 的 `Q_i -> edge contribution` 曲线。
- 如果 hidden channel 较多，可以先对 hidden 维度求平均，得到每个 agent 一条主曲线。
- 也可以补充画若干代表性 hidden channel，展示 KAN 细粒度边函数形状。
- 曲线最好使用相同的 Q 轴范围，便于跨 agent、跨地图比较。

图中重点解读：

- 斜率大的 agent：说明其局部 Q 对全局 Q 更敏感，可能承担更高信用。
- 曲线较平的 agent：说明该 agent 在当前任务或阶段对 `Q_tot` 的边际影响较小。
- 曲线非线性明显：说明贡献不是简单线性相加，优于 VDN 的固定加和解释。

### 3.3 信用分配敏感度图

建议记录和绘制：

```text
dQ_tot / dQ_i
```

它可以作为 agent `i` 的局部信用敏感度。

可做的图：

- 每个 agent 的平均敏感度柱状图。
- 不同训练阶段的敏感度变化曲线。
- 不同地图上的敏感度分布对比。
- 对代表性 episode，画时间步上的 `dQ_tot/dQ_i` 热力图。

这些图可以支撑一句很关键的论文表述：

> KAN-QMIX 不仅给出全局胜率，还能指出在具体状态和训练阶段中，哪些 agent 的局部价值对团队价值影响更大。

### 3.4 Case study

建议在论文中挑 1-2 个典型地图做定性分析，例如 `5m_vs_6m` 或 `2c_vs_64zg`：

- 选一个成功 episode 和一个失败 episode。
- 对若干关键时间步保存状态、agent Q、`Q_tot`、边函数贡献和敏感度。
- 对比成功/失败时，关键 agent 的贡献曲线或敏感度是否有明显差异。

这会比单纯展示一堆曲线更有说服力。

## 4. TensorBoard 需要支持的数据

当前 TensorBoard 已经能支持基础性能曲线，例如：

- `test_battle_won_mean`
- `test_return_mean`
- `test_return_std`
- `loss_td`
- `grad_norm`
- `td_error_abs`
- `q_taken_mean`
- `target_mean`
- `episode`

这些适合支撑“性能相当”和“训练稳定性”。

为了支撑“可解释性/信用分配优势”，建议新增以下 TensorBoard 上报。

### 4.1 KAN 边函数健康度

这些指标用于说明 KAN mixer 本身满足单调约束，且训练没有退化：

- `interpret/monotone_grad_min`：采样点上的最小 `dQ_tot/dQ_i`，应大于等于 0 或接近 0。
- `interpret/monotone_grad_mean`：平均 `dQ_tot/dQ_i`，反映整体敏感度。
- `interpret/kan_slope_min`：KAN edge 的最小分段斜率，检查边函数单调性。
- `interpret/kan_slope_mean`：KAN edge 的平均分段斜率。
- `interpret/kan_slope_std`：不同 edge / segment 的斜率差异。

### 4.2 agent 级信用分配指标

这些指标直接服务论文里的信用分配分析：

- `credit/agent_{i}/grad_mean`：agent `i` 的平均 `dQ_tot/dQ_i`。
- `credit/agent_{i}/grad_std`：agent `i` 的敏感度波动。
- `credit/agent_{i}/grad_max`：agent `i` 的最大敏感度。
- `credit/agent_{i}/edge_mean`：agent `i` 的平均边函数输出。
- `credit/agent_{i}/edge_range`：agent `i` 边函数输出的动态范围。

如果 agent 数量较多，可以先只记录 top-k 或记录聚合统计：

- `credit/grad_agent_entropy`：信用是否集中在少数 agent。
- `credit/grad_agent_max`
- `credit/grad_agent_min`
- `credit/grad_agent_std`

### 4.3 状态条件化 gate / weight 指标

KAN-QMIX 的状态条件化部分很重要，因为它说明不同状态下信用分配会变化：

- `interpret/alpha_mean`
- `interpret/alpha_std`
- `interpret/w_mean`
- `interpret/w_std`
- `interpret/v_mean`

其中 `alpha` 可以理解为 state-conditioned agent-to-hidden gate，`w` 是 hidden-to-output 的非负权重。

建议进一步记录：

- `credit/agent_{i}/alpha_mean`
- `credit/agent_{i}/alpha_std`

这样论文中可以说：KAN-QMIX 的边函数给出 agent 局部 Q 的非线性贡献，而 state-conditioned gate 决定这些贡献在具体状态下被放大或缩小。

### 4.4 曲线快照和图像数据

TensorBoard 的 scalar 不适合保存完整曲线，因此建议同时保存结构化文件和 TensorBoard figure：

- 定期保存 `edge_curves/t_<t_env>.npz`
- 最终保存 `edge_curves/final.npz`
- 文件中包含：
  - `q_grid`
  - `edge_values`
  - 可选：`agent_edge_mean`
  - 可选：`agent_edge_std`

如果写入 TensorBoard figure，建议：

- `figures/edge_curves_all_agents`
- `figures/edge_curves_agent_{i}`
- `figures/credit_sensitivity_heatmap`

但论文制图建议仍以 `.npz` 离线绘制为主，方便统一字体、颜色和排版。

### 4.5 与 QMIX / VDN 的公平对照指标

为了避免审稿人质疑“只给 KAN-QMIX 画了解释图”，建议对 QMIX / VDN 也输出可对照的有限解释指标：

VDN：

- `credit/agent_{i}/vdn_weight = 1`
- `credit/grad_agent_entropy`
- 说明其信用结构固定，不随状态变化。

QMIX：

- `credit/agent_{i}/grad_mean`
- `credit/agent_{i}/grad_std`
- `interpret/qmix_w1_mean`
- `interpret/qmix_w_final_mean`

这能说明 QMIX 可以做敏感度分析，但缺少 KAN-QMIX 那种可直接阅读的边函数。

## 5. 训练代码需要支持的输出计划

建议后续代码改动按优先级分三步。

### Step 1：最小必要支持

目标：先支撑论文主要可解释性图。

- KAN-QMIX 定期保存 `edge_curves/*.npz`。
- TensorBoard 上报 `monotone_grad_min`、`monotone_grad_mean`、`kan_slope_min`。
- TensorBoard 上报 `alpha_mean`、`w_mean`。
- 对每个 agent 上报 `credit/agent_{i}/grad_mean`。

### Step 2：论文增强支持

目标：支撑更强的 credit assignment 分析。

- 增加 `credit/agent_{i}/grad_std`、`grad_max`。
- 增加 `credit/grad_agent_entropy`。
- 增加 `credit/agent_{i}/alpha_mean`。
- 保存固定 probe states 上的敏感度矩阵，用于画 heatmap。

### Step 3：对照算法解释指标

目标：让 QMIX / VDN 的解释性对比更公平。

- 对 QMIX 记录 `dQ_tot/dQ_i` 的 agent 级统计。
- 对 QMIX 记录 hypernetwork 权重统计。
- 对 VDN 记录固定线性信用分配统计。

## 6. 论文中可以使用的结论表达

可以在实验章节中组织成如下结论：

1. KAN-QMIX 在多张 SMAC 地图上的测试胜率和回报与 QMIX 接近，明显优于或不弱于 VDN。
2. 与 VDN 的线性加和不同，KAN-QMIX 学到的 agent 边函数呈现非线性贡献形状，说明团队价值不是简单相加。
3. 与 QMIX 的隐式 hypernetwork 权重不同，KAN-QMIX 可以直接可视化 `Q_i` 对 `Q_tot` 的边际影响。
4. KAN-QMIX 的 `dQ_tot/dQ_i` 和 gate 统计可以指出不同 agent 在不同状态或训练阶段中的信用权重变化。
5. 因此，KAN-QMIX 在不牺牲性能的前提下，为 MARL 中的信用分配提供了更可解释的 mixer 结构。

## 7. 注意事项

- 不要把 KAN-QMIX 描述成一定比 QMIX 性能更强；更稳妥的主张是“性能相当但解释性更好”。
- 不要只画最终边函数；最好补充训练过程中的曲线变化，体现信用分配是学习出来的。
- 不要只展示 scalar；论文核心解释图应该来自 edge curve、sensitivity heatmap 和 case study。
- 如果 seed 数较少，性能图的 95% CI 可以说明使用 `mean +/- 1.96 * std / sqrt(n)` 的正态近似，或改用 t 分布更保守。
