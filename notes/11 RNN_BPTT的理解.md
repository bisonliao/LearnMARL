### RNN + BPTT 下的 batch 与 update：与 MLP 的对比

####  0 背景：为什么 MARL 里常用 RNN + BPTT

MARL 多为**局部观测**，即 Dec-POMDP：去中心化执行的策略网络收到的是**局部观测**，不满足 MDP 的马尔可夫性——下一步的结果不仅依赖当前观测和动作，还依赖**历史观测**；或者说当前观测不能完整反映真实的环境状态。因此，**相同的局部观测可能对应不同的真实状态**，从而会进入不同的下一个真实状态（或得到不同的下一个观测）。

因此 MARL 的策略网络里常嵌入 **RNN**，并用 **BPTT** 更新。要掌握 MARL，就必须对 RNN + BPTT 有深入理解，不能害怕它。

---

#### 1. Tensor 多了一维：从「一批时间步」到「一批完整 episode」

- **MLP 方式**：一个 batch 是「B 个时间步」（每条样本是一个 transition）。  
  - 典型 shape：`(B, n_agents, data_dim)` 或 `(B, data_dim)`。  
  - B 是「transition 的个数」。

- **RNN 方式**：一个 batch 是「B 条完整 episode」，每条 episode 在时间维上对齐为同一长度（如 T+1 步，含最后一个 step 用于 bootstrap）。  
  - 典型 shape：`(B, T+1, n_agents, data_dim)`（或 transition 相关的是 `(B, T, ...)`）。  
  - B 是「episode 条数」，T（或 T+1）是「每条 episode 的时间步数」。

**小结**：MLP 下「一批 = B 个时间步」；RNN 下「一批 = B 个完整 episode，每个 episode 有 T+1 个时间步」，所以所有按 step 索引的 tensor 都多了一维时间维。

---

#### 2. 时间维是否打散、前向次数、其余计算

- **MLP**：  
  - batch 里的时间步**通常随机打散**，刻意打破相邻 step 的相关性，近似 i.i.d.。  
  - update 时前向传播**通常只做一次**：一次 forward 覆盖整批 B 个 transition。

- **RNN**：  
  - **episode 之间**：B 条 episode 是随机采样得到的，彼此独立。  
  - **episode 内部**：每条 episode 的 T+1 步必须**有序、连续、完整**，不能打散，否则无法建立「从 t=0 到 t=T」的时序依赖。  
  - update 时前向传播要对**每个时间步**执行一次：共 T+1 次，从 t=0 到 t=T 依次 forward，这样 hidden state 才能按时间步传递，BPTT 才能正确反传。  
  - 其他计算（TD target、gather、mixer、loss 等）和 MLP 在形式上几乎一样，只是参与运算的 tensor 多了一维时间维，按 `(B, T, ...)` 或 `(B, T+1, ...)` 做整批、逐位置对应的运算即可。

**小结**：RNN 的「复杂性」主要体现在：  
(1) 时间维不能打散，必须整段有序；  
(2) 前向要按 t 循环 T+1 次以维护 hidden；  
(3) 其余都是「多一维时间」的批量 tensor 运算。

---

#### 3. Replay buffer：存与采都要保证 episode 的完整与有序

- **存储**：插入的必须是**整条 episode**（或若干条），不能是零散的 transition。  
  - 每条 episode 在 buffer 里占一个「slot」，时间维上从 t=0 到 t=T（或 T+1）完整保存。

- **采样**：  
  - 抽的是「B 条 episode」，不是 B 个 transition。  
  - 每条被抽到的 episode 在交给 learner 时，其时间步**保持原有顺序**，不重排、不打散。  
  - 这样 learner 拿到的 batch 才是 `(B, T+1, ...)` 的「B 条完整序列」，才能做 RNN 的逐步前向和 BPTT。

**小结**：Replay buffer 的存和采都以「episode」为单位，并保证每条 episode 内部时间步完整、有序；这是 RNN+BPTT 能正确工作的前提。

---

#### 4. 补充点（便于和代码对应）

- **为什么要整段有序**：BPTT 是按时间反传梯度的，若把同一 episode 的 step 打散到不同 batch，或打乱顺序，hidden 的递推关系就被破坏，梯度会错。所以 RNN 必须「整段 episode、按 t 顺序」前向与反传。

- **mask / filled**：不同 episode 长度可能不同，存储时按「最大长度」对齐，短的在末尾用 padding。用 `filled` 标记有效步，训练时只对有效步算 loss（如对时间维截断到 `max_t_filled`），避免 padding 参与梯度。

- **hidden state 的批处理**：`init_hidden(batch_size)` 后，对 t=0,1,…,T 依次 `forward(batch, t=t)`。MAC 内部对 B 条 episode 各自维护一个 hidden，即同一时刻一次 forward 同时推进 B 条序列，所以是「B 条序列、并行按时间步」的 RNN 前向。

- **和 MLP 的对比再概括**：  
  - MLP：batch = 一堆 transition（可打散），一次 forward 一批。  
  - RNN：batch = 一堆完整 episode（episode 内不打散），T+1 次 forward 按步推进，其余公式（TD、loss）只是多了一维时间、按位置对应计算。

---
#### 5. TBPTT（Truncated BPTT）：控制计算图大小

##### 5.1 动机

完整 BPTT 会对整条序列 T+1 步建图并反传，**计算图长度 = O(T)**，显存和计算都随 episode 长度线性涨。长序列时容易 OOM 或过慢。**TBPTT** 把「反传的深度」截断到最多 k 步（k 为超参），使计算图规模由 O(T) 降为 O(k)，便于控制显存和单次 backward 成本。

另外就是梯度反向传递太深，会导致梯度爆炸或者梯度消失，影响训练的稳定性。

##### 5.2 两种常见实现思路

**方式一：前向仍整段、每隔 k 步截断梯度（detach hidden）**

- 前向不变：仍对 t=0..T 依次 `forward(batch, t=t)`，得到整段的 `mac_out`。
- 在**前向循环内部**，每隔 k 步（如 t = k-1, 2k-1, 3k-1, …）对当前 hidden 做 `hidden = hidden.detach()`（或调用 `mac.detach_hidden()`），再继续往后算。
- 最后仍用整段算 TD target 和 loss，只做**一次** `loss.backward()`。
- 效果：梯度**只会在每个长度为 k 的块内**回传，不会穿过 detach 点；计算图在时间维上被「切成」多段，每段最长 k 步。
- **若误以为「只有最后一段贡献了梯度贡献了更新工作」，多半是因为只想到「梯度从最后往最初传」；实际上 loss 对每个 t 都有依赖，所以每个 t 都会往回传梯度，只是传不过 detach 点而已。**

**方式二：按段前向 + 按段反传（每 k 步一段，段间 detach）**

- 把时间轴切成若干段，每段长度 k（最后一段可不足 k）。
- 对每一段：用上一段末尾的 hidden（**detach 后的**）做本段初始 hidden，只对本段做 k 步前向 → 只对本段内的 transition 算 loss → `backward()` → 更新参数；然后 `hidden = hidden.detach()` 作为下一段的初值。
- 效果：任意时刻计算图只有**一段 k 步**，显存与 k 强相关、与 T 无关；但实现上要按段取 batch 的切片（如 `batch[:, seg_start:seg_end]`）并循环，代码改动比方式一大。

方式一改动小、易接入现有「整段前向 + 一次 loss」的流程；方式二显存更省、但需重构成「分段训练循环」。在「改动小、好理解」上方式一明显更占优：前向和 loss 逻辑都不用动，只加「每 k 步 detach hidden」就行。方式二唯一多出来的是显存：方式一虽然梯度被截断，但整段 T 步的激活还在图里，峰值显存仍和 T 有关；方式二按段算、算完就丢，同一时刻只保留约 k 步的图，显存大致是 O(k)。所以只有在 T 很大、显存非常吃紧时，才值得为方式二去改分段循环；一般用方式一就够，也更好维护。

方式一主要收益是截断梯度深度（每段最多回传 k 步），反传计算量更小、数值上更稳定；显存可能略有节省，但不是设计重点。

其实方式二的可读性/改动也还好，就是加多一层循环，这层循环是 for seg in range(seg_number)。

##### 5.3 代码上要改什么（以方式一为例，对应当前 VDN/Epymarl 风格）

1. **超参**：增加 `tbptt_steps`（或 `bptt_k`），即截断长度 k；若为 None 或 k ≥ T，则退化为完整 BPTT。

2. **MAC / Agent**：  
   - 在每步 `forward` 更新完 `self.hidden_states` 后，若由外部或内部判断「当前步数是 k 的整数倍」，则执行 `self.hidden_states = self.hidden_states.detach()`（或提供 `detach_hidden()` 供 learner 在固定步数调用）。  
   - 若 RNN 在 agent 内部，则需保证「对 learner 暴露在需要时 detach hidden」的能力（例如 learner 在 for t in range(...) 里每 k 步调一次 `mac.detach_hidden()`）。

3. **Learner 的前向循环**：  
   - 保持「for t in range(batch.max_seq_length): agent_outs = mac.forward(batch, t=t); ...」的结构。  
   - 在循环内，当 `t > 0` 且 `t % k == 0`（或 `(t+1) % k == 0`，视「截断点」想放在步前还是步后）时调用 `mac.detach_hidden()`。  
   - TD target、mixer、loss 的计算**不变**，仍用整段 `mac_out`；只是 backward 时梯度不会越过 detach 点。

4. **Replay buffer / 采样**：**不需要改**。仍然按整条 episode 存、按整条采；TBPTT 只影响「在一次 update 内梯度回传多长」，不改变「喂进去的序列形状与内容」。

5. **mask / filled**：**不需要改**。仍用 `max_t_filled` 截断无效步；若某段内全是 padding，该段本身不产生有效梯度即可。

##### 5.4 注意点

- **长期依赖**：k 太小会削弱「跨很多步」的信用分配，策略可能更偏短期；k 太大则又接近完整 BPTT，显存/计算压力回升。一般 k 取几十到一两百，按任务和资源调。
- **与「只取最近 k 步」的区别**：TBPTT 仍是「整段前向、整段参与 loss」，只是梯度被截断；若改成「只对最后 k 步算 loss」则等价于只用最近 k 步的 transition，语义不同。
- **方式二**若采用「分段 backward + 每段一次 optimizer.step()」：同一 batch 会被拆成多段、多次更新，等价于同一批数据上做了多步 SGD，和「整段一次 backward、一次 step」的收敛行为可能略有差异，可视为超参或实现选择。

---
以上对应 Epymarl / [VDN 单文件里](code/VDN.py)「带 RNN 的 update」：buffer 按 episode 存与采，batch 为 `(B, T+1, n_agents, ...)`，前向按 t 循环，用 filled 截断，其他与 MLP 的 TD/mixer/loss 一致。