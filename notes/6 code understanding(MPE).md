```shell
https://github.com/openai/multiagent-particle-envs/tree/master # MPE环境的官方实现
https://github.com/openai/maddpg # maddpg算法的官方实现
```



### 1、MPE 动作空间与 MADDPG 策略网络输出层设计

#### 1. MPE 动作空间（以 simple / simple_spread 为例）

##### 1.1 形式

- **场景**：PettingZoo MPE 的 `simple_spread_v3`（本项目 `--scenario simple` 的默认映射）。
- **每个 agent 的动作空间**：`Box(0.0, 1.0, (5,), float32)`，即 **5 维连续向量**，每维取值 `[0, 1]`。

##### 1.2 5 维的含义

5 维与 5 个“方向/选项”一一对应：

| 维度索引 | 含义       |
| -------- | ---------- |
| 0        | no_action  |
| 1        | move_left  |
| 2        | move_right |
| 3        | move_down  |
| 4        | move_up    |

- **离散模式**（`continuous_actions=False`）：从这 5 个里选 1 个，即 `Discrete(5)`。
- **连续模式**（`continuous_actions=True`，本项目所用）：每个维度表示该方向的**强度**（0～1），环境会用这 5 个数做加权或合成，得到实际移动（如 2D 速度）；左、右等可部分抵消。

---

#### 2. MADDPG 策略网络输出层的设计

##### 2.1 设计思路：输出“分布参数”而非“动作本身”

策略网络（Actor / `p_net`）**不直接输出动作**，而是输出**动作分布的参数**；再通过“分布 + 采样”得到动作，必要时再压到环境要求的区间（如 `[0, 1]`）。

- **动作空间**：来自环境，如 `act_space_n[i]` 为第 i 个 agent 的 `Box(low, high, shape)` 或 `Discrete(n)`。
- **分布类型（PdType）**：由 `make_pdtype(ac_space)` 根据动作空间类型决定：
  - `Box(shape=(d,))` → **对角高斯**，需要 `2*d` 个参数（d 个均值 + d 个标准差的对数）；
  - `Discrete(n)` → Softmax（n 个 logits）。
- **输出维度**：`p_param_size = act_pdtype_n[agent_index].param_shape()[0]`。对 `Box(d)` 即为 `2*d`。
- **前向流程**：`obs → p_net → flat (长度 2d) → pdfromflat(flat) → 分布.sample() → [可选] _squash → 环境动作`。

因此，**输出层维度 = 该 agent 动作分布参数的个数**（对角高斯下 = 2×动作维度）。

##### 2.2 与 Q 网络的区分

- **p_net（Actor）**：输入当前 agent 的观测，输出**动作分布参数**（如 mean + logstd）。
- **q_net（Critic）**：输入所有 agent 的 (obs, action) 拼接（或 local 时仅当前 agent），输出标量 Q 值。

---

#### 3. 对角高斯分布（Diagonal Gaussian）

##### 3.1 定义与参数形式

- **对角高斯**：多元高斯的一种，**为动作的每个维度各设一组 (均值, 标准差)**，各维**独立**。
- **协方差矩阵**：为对角阵（非对角元为 0），即各维无协方差、不相关。
- **参数**：d 维动作 → 共 `2*d` 个参数：`[μ_1..μ_d, log(σ_1)..log(σ_d)]`。
- **采样**：对每维独立采样  
  `a_i = μ_i + σ_i * ε_i`，其中 `ε_i ~ N(0,1)` 且各维独立。  
  使用 **logstd** 而非 std，是为了让网络可以无界输出，再通过 `σ = exp(logstd)` 保证 σ > 0。

##### 3.2 与“一般多元高斯”的对比

| 项目       | 一般多元高斯         | 对角高斯                   |
| ---------- | -------------------- | -------------------------- |
| 协方差     | 任意对称正定矩阵 Σ   | 仅对角元，各维独立         |
| 参数个数   | d + d(d+1)/2         | d + d = 2d                 |
| 维度间关系 | 可相关               | 独立                       |
| 实现与训练 | 需正定参数化，较复杂 | 简单、稳定，常用于连续动作 |

---

#### 4. 维度间的“冲突”与对角假设的理解

##### 4.1 问题

例如“左移”与“右移”在语义上冲突，若各维**独立**采样，理论上可能同时采到左、右都偏大，与直觉不符。

##### 4.2 为何仍用对角（不建模协方差）

1. **均值在起主导作用**  
   策略学习的是每个维度的 **μ**。学好后可以是“左高右低”或“右高左低”，从**期望动作**上就避免同时大力左移+右移。冲突主要通过**学好的均值**来化解，而不是靠协方差。

2. **环境会对多维动作做合成**  
   MPE 会把 5 维强度合成为实际移动（如加权得到速度向量）。因此即使偶尔采到“左、右都偏大”，在物理上往往**部分抵消**，不一定会产生荒谬行为。

3. **实现与稳定性上的折中**  
   对角形式参数少、训练稳定；全协方差需要更多参数和正定约束。探索时各维独立加噪，偶尔出现“左、右都大”可视为探索与稳定性之间的折中。

##### 4.3 若需显式建模互斥

可考虑：

- **全协方差多元高斯**（更多参数，需 Cholesky 等参数化）；
- **其他动作表示**：如输出“方向 + 幅值”而不是 5 个独立强度。

当前实现采用常见做法：**对角高斯 + 让策略学好多维均值**，在多数 MPE 任务中已足够。

---

#### 5. 小结（便于记忆）

- **MPE simple 动作空间**：`Box(0, 1, (5,))`，5 维对应 [no_action, 左, 右, 下, 上] 的强度，连续时由环境合成实际移动。
- **MADDPG 策略输出**：输出的是**动作分布的参数**（对角高斯下为 2×动作维度的 mean + logstd），再经采样与可选的 squash 得到环境动作。
- **对角高斯**：每维一组 (μ, σ)，各维独立；不建模维度间协方差，左/右等“冲突”主要靠学好的均值与环境的合成来化解。

### 2、Multi-Agent Particle Environment 观测构成与源码对照

本文档整理各场景下智能体**观测（observation）**的构成及对应源代码，便于 MARL（如 MADDPG）实验时理解输入维度。  
约定：`world.dim_p=2`（平面位置），`world.dim_color=3`（RGB），`dim_c` 为通信维度，由各场景在 `make_world()` 中设置。  
观测均在**智能体自身参考系**下给出：相对位置为 `entity.state.p_pos - agent.state.p_pos`。

---

#### 1. simple（单智能体调试）

| 项目         | 内容                                                         |
| ------------ | ------------------------------------------------------------ |
| **场景**     | 单智能体、1 个地标，无通信、无竞争                           |
| **智能体**   | 1 个，无角色区分                                             |
| **观测构成** | `[自身速度 p_vel]` + `[各地标相对位置]` → 维度：2 + 2×1 = **4** |
| **源码位置** | `multiagent/scenarios/simple.py` 第 45–49 行                 |

```python
# 观测 = 自身速度 + 所有地标相对位置
return np.concatenate([agent.state.p_vel] + entity_pos)
```

---

#### 2. simple_adversary（Physical deception）

| 项目               | 内容                                                         |
| ------------------ | ------------------------------------------------------------ |
| **场景**           | 1 个 adversary（红）、2 个 good（绿）、2 个地标（其一为目标），好智能体需分散覆盖以欺骗对手 |
| **智能体**         | **Good**：知目标；**Adversary**：不知目标                    |
| **Good 观测**      | `[目标地标相对位置]` + `[各地标相对位置]` + `[其他智能体相对位置]` → 2 + 4 + 4 = **10** |
| **Adversary 观测** | `[各地标相对位置]` + `[其他智能体相对位置]` → 4 + 4 = **8**  |
| **源码位置**       | `multiagent/scenarios/simple_adversary.py` 第 121–186 行     |

```python
# Good: 含目标相对位置；Adversary: 不含目标
if not agent.adversary:
    return np.concatenate([agent.goal_a.state.p_pos - agent.state.p_pos] + entity_pos + other_pos)
else:
    return np.concatenate(entity_pos + other_pos)
```

---

#### 3. simple_spread（Cooperative navigation）

| 项目         | 内容                                                         |
| ------------ | ------------------------------------------------------------ |
| **场景**     | 3 智能体、3 地标，协作覆盖地标并避免碰撞，无通信语义（有 dim_c 但未在观测中区分用途） |
| **智能体**   | 无角色区分                                                   |
| **观测构成** | `[自身速度]` + `[自身位置]` + `[各地标相对位置]` + `[其他智能体相对位置]` + `[其他智能体通信 c]` → 2 + 2 + 6 + 4 + 4 = **18**（dim_c=2） |
| **源码位置** | `multiagent/scenarios/simple_spread.py` 第 84–99 行          |

```python
return np.concatenate([agent.state.p_vel] + [agent.state.p_pos] + entity_pos + other_pos + comm)
```

---

#### 4. simple_push（Keep-away）

| 项目               | 内容                                                         |
| ------------------ | ------------------------------------------------------------ |
| **场景**           | 1 个 good、1 个 adversary、2 个地标，good 要靠近目标地标，adversary 要推开 good |
| **智能体**         | **Good**：知目标；**Adversary**：不知目标                    |
| **Good 观测**      | `[自身速度]` + `[目标地标相对位置]` + `[自身颜色]` + `[各地标相对位置]` + `[各地标颜色]` + `[其他智能体相对位置]` → 2 + 2 + 3 + 4 + 6 + 2 = **19** |
| **Adversary 观测** | `[自身速度]` + `[各地标相对位置]` + `[其他智能体相对位置]` → 2 + 4 + 2 = **8** |
| **源码位置**       | `multiagent/scenarios/simple_push.py` 第 76–95 行            |

```python
if not agent.adversary:
    return np.concatenate([agent.state.p_vel] + [agent.goal_a.state.p_pos - agent.state.p_pos] + [agent.color] + entity_pos + entity_color + other_pos)
else:
    return np.concatenate([agent.state.p_vel] + entity_pos + other_pos)
```

---

#### 5. simple_speaker_listener（Cooperative communication）

| 项目              | 内容                                                         |
| ----------------- | ------------------------------------------------------------ |
| **场景**          | 1 个 speaker（不移动）、1 个 listener，3 个地标；speaker 观察 listener 的目标地标并“说”给 listener |
| **智能体**        | **Speaker**：仅目标颜色；**Listener**：地标相对位置 + 通信   |
| **Speaker 观测**  | `[目标地标颜色 goal_color]` → **3**                          |
| **Listener 观测** | `[自身速度]` + `[各地标相对位置]` + `[其他智能体通信]` → 2 + 6 + 3 = **11**（dim_c=3） |
| **源码位置**      | `multiagent/scenarios/simple_speaker_listener.py` 第 69–91 行 |

```python
if not agent.movable:   # speaker
    return np.concatenate([goal_color])
if agent.silent:        # listener
    return np.concatenate([agent.state.p_vel] + entity_pos + comm)
```

---

#### 6. simple_reference（双向协作指路）

| 项目         | 内容                                                         |
| ------------ | ------------------------------------------------------------ |
| **场景**     | 2 智能体、3 地标，各自有目标地标且仅对方知道，需通过通信告知对方目标 |
| **智能体**   | 无角色区分，均为“说者+听者”                                  |
| **观测构成** | `[自身速度]` + `[各地标相对位置]` + `[自身目标地标颜色]` + `[其他智能体通信]` → 2 + 6 + 3 + 10 = **21**（dim_c=10） |
| **源码位置** | `multiagent/scenarios/simple_reference.py` 第 61–79 行       |

```python
return np.concatenate([agent.state.p_vel] + entity_pos + [goal_color[1]] + comm)
```

---

#### 7. simple_crypto（Covert communication）

| 项目                     | 内容                                                         |
| ------------------------ | ------------------------------------------------------------ |
| **场景**                 | Alice（说者）、Bob（听者）、Eve（对手）；Alice 用私钥加密目标传给 Bob，Eve 只能看到密文 |
| **智能体**               | **Speaker (Alice)**：目标颜色 + 私钥；**Listener (Bob)**：私钥 + 通信；**Adversary (Eve)**：仅通信 |
| **Speaker 观测**         | `[目标地标颜色 goal_color]` + `[私钥 key]` → 4 + 4 = **8**（dim_c=4） |
| **Listener (Bob) 观测**  | `[私钥 key]` + `[说者通信]` → 4 + 4 = **8**                  |
| **Adversary (Eve) 观测** | `[说者通信]` → **4**                                         |
| **源码位置**             | `multiagent/scenarios/simple_crypto.py` 第 124–169 行        |

```python
if agent.speaker:
    return np.concatenate([goal_color] + [key])
if not agent.speaker and not agent.adversary:  # Bob
    return np.concatenate([key] + comm)
if not agent.speaker and agent.adversary:      # Eve
    return np.concatenate(comm)
```

---

#### 8. simple_tag（Predator-prey）

| 项目         | 内容                                                         |
| ------------ | ------------------------------------------------------------ |
| **场景**     | 1 个 good（猎物）、3 个 adversary（捕食者）、2 个障碍地标    |
| **智能体**   | 无通信；所有智能体观测结构相同                               |
| **观测构成** | `[自身速度]` + `[自身位置]` + `[非边界地标相对位置]` + `[其他智能体相对位置]` + `[其他 good 智能体速度]` → 2 + 2 + 4 + 6 + 2 = **16**（1 good + 3 adv，other_vel 仅 good 的 1 个） |
| **源码位置** | `multiagent/scenarios/simple_tag.py` 第 131–146 行           |

```python
return np.concatenate([agent.state.p_vel] + [agent.state.p_pos] + entity_pos + other_pos + other_vel)
```

---

#### 9. simple_world_comm（带食物/森林/领导的 Tag）

| 项目                           | 内容                                                         |
| ------------------------------ | ------------------------------------------------------------ |
| **场景**                       | 2 good、4 adversary（其中 agent0 为 leader，可通信）、1 地标、2 食物、2 森林；森林内不可见；good 吃食物得分 |
| **智能体**                     | **Leader (adv)**：全信息 + 通信；**普通 Adversary**：实体/其他智能体 + 森林内可见性 + 领导通信；**Good**：无通信，结构略简 |
| **Adversary（含 Leader）观测** | `[自身速度]` + `[自身位置]` + `[所有实体相对位置]` + `[其他智能体相对位置]`（森林遮挡时为零）+ `[其他 good 速度]` + `[自身是否在森林 in_forest×2]` + `[leader 通信]`；实体含 1 地标+2 食物+2 森林 → 维度随实体与遮挡变化 |
| **Good 观测**                  | 同上但不含 comm（或仅环境信息），结构为 `p_vel + p_pos + entity_pos + other_pos + in_forest + other_vel` |
| **源码位置**                   | `multiagent/scenarios/simple_world_comm.py` 第 224–286 行    |

```python
# 森林内仅当同森林或均为森林外时可见其他智能体；leader 的 c 作为 comm
if agent.adversary and not agent.leader:
    return np.concatenate([agent.state.p_vel] + [agent.state.p_pos] + entity_pos + other_pos + other_vel + in_forest + comm)
if agent.leader:
    return np.concatenate([agent.state.p_vel] + [agent.state.p_pos] + entity_pos + other_pos + other_vel + in_forest + comm)
else:  # good
    return np.concatenate([agent.state.p_vel] + [agent.state.p_pos] + entity_pos + other_pos + in_forest + other_vel)
```

---

#### 观测获取流程（环境侧）

观测在环境 `step()` / `reset()` 中统一通过场景的 `observation()` 回调得到：

| 步骤 | 说明                                                         | 源码位置                                  |
| ---- | ------------------------------------------------------------ | ----------------------------------------- |
| 1    | 环境将 `observation_callback` 设为场景的 `observation`       | `make_env.py` 第 42 行                    |
| 2    | 每步/重置时对每个 agent 调用 `_get_obs(agent)`               | `multiagent/environment.py` 第 92、114 行 |
| 3    | `_get_obs` 内部调用 `observation_callback(agent, self.world)` | `multiagent/environment.py` 第 125–128 行 |
| 4    | 观测空间维度在构造时由 `len(observation_callback(agent, self.world))` 确定 | `multiagent/environment.py` 第 67–68 行   |

---

#### 符号与维度速查

| 符号                    | 含义                                 | 典型维度                 |
| ----------------------- | ------------------------------------ | ------------------------ |
| `p_vel`                 | 自身速度                             | 2（dim_p）               |
| `p_pos`                 | 自身位置（全局）                     | 2                        |
| `entity_pos`            | 地标/实体相对位置列表                | n_entity × 2             |
| `entity_color`          | 地标颜色列表                         | n_entity × 3             |
| `other_pos`             | 其他智能体相对位置列表               | (n_agent−1) × 2          |
| `other_vel`             | 部分其他智能体速度（如 good 的 vel） | 视场景                   |
| `comm`                  | 其他智能体的 `state.c`（通信）       | (n_agent−1 或 1) × dim_c |
| `goal_color` / `goal_a` | 目标地标颜色或相对位置               | 3 或 2                   |
| `in_forest`             | 是否在某个森林内                     | 2（两个标量）            |

以上表格可直接拷贝到读书笔记中使用；实现细节以仓库内源码为准。

---

#### 速查总表（拷贝用）

| 场景                        | 智能体类型       | 观测构成                                                     | 典型维度 | 源码（observation 函数）           |
| --------------------------- | ---------------- | ------------------------------------------------------------ | -------- | ---------------------------------- |
| **simple**                  | 通用             | 自身速度 + 地标相对位置                                      | 4        | `simple.py:45-49`                  |
| **simple_adversary**        | Good             | 目标相对位置 + 地标相对位置 + 其他智能体相对位置             | 10       | `simple_adversary.py:121-186`      |
| **simple_adversary**        | Adversary        | 地标相对位置 + 其他智能体相对位置                            | 8        | 同上                               |
| **simple_spread**           | 通用             | 自身速度 + 自身位置 + 地标相对位置 + 其他智能体相对位置 + 其他智能体通信 | 18       | `simple_spread.py:84-99`           |
| **simple_push**             | Good             | 自身速度 + 目标相对位置 + 自身颜色 + 地标相对位置 + 地标颜色 + 其他智能体相对位置 | 19       | `simple_push.py:76-95`             |
| **simple_push**             | Adversary        | 自身速度 + 地标相对位置 + 其他智能体相对位置                 | 8        | 同上                               |
| **simple_speaker_listener** | Speaker          | 目标地标颜色                                                 | 3        | `simple_speaker_listener.py:69-91` |
| **simple_speaker_listener** | Listener         | 自身速度 + 地标相对位置 + 说者通信                           | 11       | 同上                               |
| **simple_reference**        | 通用             | 自身速度 + 地标相对位置 + 自身目标颜色 + 其他智能体通信      | 21       | `simple_reference.py:61-79`        |
| **simple_crypto**           | Speaker (Alice)  | 目标颜色 + 私钥                                              | 8        | `simple_crypto.py:124-169`         |
| **simple_crypto**           | Listener (Bob)   | 私钥 + 说者通信                                              | 8        | 同上                               |
| **simple_crypto**           | Adversary (Eve)  | 说者通信                                                     | 4        | 同上                               |
| **simple_tag**              | 通用             | 自身速度 + 自身位置 + 地标相对位置 + 其他智能体相对位置 + 其他 good 速度 | 16       | `simple_tag.py:131-146`            |
| **simple_world_comm**       | Leader/Adversary | 自身速度 + 自身位置 + 实体相对位置 + 其他智能体相对位置（含森林遮挡）+ 其他 good 速度 + 是否在森林×2 + 领导通信 | 变长     | `simple_world_comm.py:224-286`     |
| **simple_world_comm**       | Good             | 同上但无领导通信                                             | 变长     | 同上                               |

### 3、MPE（PettingZoo）多智能体通信机制

> 目标：回答“每个 agent 掌握的私有信息，如何通过通信传给其他 agent，并在后续决策中发生作用？”

---


#### 1. 整体框架：通信信息如何流转并起作用

##### 1.1 通信在 MPE 里“是什么”

在 MPE（PettingZoo 的 `mpe` 场景）里，**通信不是独立 API / 独立通道**，而是被建模为**动作向量的一部分**。对 agent \(i\) 在时刻 \(t\) 的动作常写作：

$$
a_i^t = (u_i^t, c_i^t)
$$


- u: 物理动作（移动/推力等）
- c: 通信动作（要“说”的信息向量），是策略（例如神经网络）整体输出的一部分，环境不会把“真实目标”等情报手工拼到动作后面。
- 知情者神经网络的输入端里，已经拼了“真实情报”的明文（在 simple_reference 里就是 goal_b.color）。因果/关联是这样建立的：观测里给明文 → 网络学“如何编码成 c” → 对方观测里收到 c → 对方网络学“如何根据 c 行动” → 奖励把整条链串起来。

环境对通信做的事可以概括成两步：

- **写入（Send 的落地）**：从 action 中取出 
  $$
  c_i^t
  $$
  写入agent 的状态（例如 `agent.action.c`/`agent.state.c` 一类字段，具体字段名由 MPE 实现决定）。

- **暴露（Receive 的实现）**：在构造下一步观测 
  $$
  o_j^{t+1}
  $$
  时，把其他 agent 的通信信息拼进来，使 agent \(j\) 能“听到”别人刚才说了什么。

> 重要：环境不会替你“理解消息语义”。通信语义完全由策略学习决定（也就是“协议”）。

##### 1.2 通信要解决的问题

- **私有信息**：每个 agent 拥有部分仅自己知道、但需要让其他 agent 知道的信息（例如“你的目标地标是哪个”）。
- **信道**：环境不规定语义，只提供**固定维度的通信向量**；编码与解码完全由策略（如神经网络）在训练中学习。
- **目标**：通过集体奖励等设计，使 agent 学会“发出有用信息”和“根据收到的信息行动”，从而协作完成任务。

##### 1.3 数据流总览

```
  [策略输出]                    [环境内部]                      [下一拍观测]
  action_n[i]  ──►  action.c  ──►  state.c  ──►  其他 agent 的 obs 中的 comm
       │                 │              │
       │            _set_action    World.step
       │                 │         update_agent_state
       │                 │              │
       └─────────────────┴──────────────┘
```

- **发出**：策略输出的动作中包含“通信分量” → 环境写入 `agent.action.c` → `World.step()` 末尾根据 `action.c` 更新 `agent.state.c`（可加噪声）。
- **接收**：每个 agent 的观测由场景的 `observation(agent, world)` 构造，其中会把**其他 agent 的 `state.c`** 拼进观测（如 `comm = [other.state.c for other in agents if other is not me]`）。
- **生效**：接收方策略根据观测（含 `comm`）输出下一拍的物理动作与自己的通信；发送方策略根据观测（含己方已知的私有信息）输出要发出的 `c`。语义与有效性均由学习得到。

##### 1.4 关键数据结构与角色

| 名称       | 含义                                             | 谁写入                                     | 谁读取                                            |
| ---------- | ------------------------------------------------ | ------------------------------------------ | ------------------------------------------------- |
| `action.c` | 本步策略“想发出的”通信向量，形状 `(dim_c,)`      | 环境根据策略动作写入                       | 仅环境内部使用                                    |
| `state.c`  | 本步对外可见的通信内容，通常 `= action.c + 噪声` | `World.update_agent_state()`               | 场景的 `observation()` 中作为其他 agent 的 `comm` |
| `dim_c`    | 通信通道维度                                     | 场景在 `make_world()` 里设置 `world.dim_c` | 环境用于定义动作空间与观测维度                    |

- **同一拍内**：先 `_set_action` 写满各 agent 的 `action.c`，再 `world.step()` 里统一把 `action.c` 同步到 `state.c`，再计算本步的 `obs_n`。因此**本步发出的通信，会在本步的观测里被对方看到**（无一步延迟）。

##### 1.5 单步时间顺序（带通信的场景）

1. 策略根据当前 `obs_n`（含上一步的 `other.state.c`）输出 `action_n`（含物理 + 通信）。
2. 环境对每个 agent 调用 `_set_action`，将通信分量写入 `agent.action.c`。
3. 调用 `world.step()`：先物理（力、碰撞、积分），再对每个 agent 调用 `update_agent_state(agent)`，令 `state.c = action.c + 噪声`。
4. 环境对每个 agent 调用 `_get_obs(agent)` → 场景的 `observation(agent, world)`，其中使用 `other.state.c` 拼成该 agent 观测里的 `comm`。
5. 返回 `obs_n, reward_n, done_n, info_n`；下一拍策略看到的观测里已包含对方本步发出的通信。


##### 1.6 两句关键结论（对应你的疑问）

- **信息怎么传**：把私有信息编码进 \(c_i^t\)（通信动作维度）→ 环境把它并入其他 agent 的下一步观测。
- **怎么发生作用**：他人的策略输入包含 comm → 改变动作 → 改变回报 → 通过 critic/梯度把“该怎么说”学出来。
- 因此只要环境把其他 agent 的通信信息拼进了观测，这个信息就会自然地出现在：

$$
o_j^{t+1} \rightarrow \pi_j(o_j^{t+1}) \rightarrow a_j^{t+1}
$$



#### 2. 以 simple_reference 为例的具体实现

##### 2.1 场景设定与“谁知道什么”

- **设定**：2 个 agent，3 个地标（红/绿/蓝）。每个 agent 的“目标地标”仅由**对方**知道，自己不知道；集体奖励希望两人都到达各自目标。
- **私有信息**：Agent 0 知道“Agent 1 该去哪个地标”（存在 Agent 0 的 `goal_b`）；Agent 1 知道“Agent 0 该去哪个地标”（存在 Agent 1 的 `goal_b`）。需要靠通信把“你的目标是哪个”传给对方，并靠对方发来的通信知道自己该去哪个。

##### 2.2 代码位置与信息流

###### （1）通信维度与“可通信”的打开

- **文件**：`multiagent/scenarios/simple_reference.py`
- **位置**：`make_world()` 内（约第 24–26 行）
- **内容**：`world.dim_c = 10`，且不设置 `agent.silent`，故两 agent 都有长度为 10 的通信动作与 `state.c`。

```python
world.dim_c = 10
world.agents = [Agent() for i in range(2)]
# 未设置 agent.silent，故默认 False，可通信
```

###### （2）私有信息的设定（谁该去哪个地标）

- **文件**：`multiagent/scenarios/simple_reference.py`
- **位置**：`reset_world()` 内（约第 50–54 行）
- **含义**：`goal_a` = 对方 agent，`goal_b` = 对方的目标地标（即“我”要告诉对方、对方该去的那一个）。观测里会用 `goal_b.color` 等，让“我”的策略有输入以便编码成通信。

```python
world.agents[0].goal_a = world.agents[1]
world.agents[0].goal_b = np.random.choice(world.landmarks)   # Agent 1 该去的
world.agents[1].goal_a = world.agents[0]
world.agents[1].goal_b = np.random.choice(world.landmarks)   # Agent 0 该去的
```

###### （3）观测中“收到”的通信：`comm = other.state.c`

- **文件**：`multiagent/scenarios/simple_reference.py`
- **位置**：`observation()` 内（约第 102–108 行）
- **含义**：每个 agent 的观测里包含**其他 agent 的 `state.c`**，即本步对方对外可见的通信；策略用其解码“我该去哪个地标”并移动。同时观测里包含 `goal_color[1] = agent.goal_b.color`，即己方已知的对方目标颜色，供策略编码成自己要发出的 `c`。

```python
comm = []
for other in world.agents:
    if other is agent:
        continue
    comm.append(other.state.c)
return np.concatenate([agent.state.p_vel] + entity_pos + [goal_color[1]] + comm)
```

###### （4）动作空间中的通信分量

- **文件**：`multiagent/environment.py`
- **位置**：`MultiAgentEnv.__init__()` 内（约第 54–70 行）
- **含义**：若 `not agent.silent`，则为该 agent 增加长度为 `world.dim_c` 的通信动作空间（离散或连续），并与物理动作一起组成联合动作空间（如 `MultiDiscrete`）。策略输出的动作里对应一段即“通信分量”。

###### （5）策略输出 → `action.c` 的写入

- **文件**：`multiagent/environment.py`
- **位置**：`_set_action()` 内（约第 217–224 行）
- **含义**：解析出通信分量后，写入 `agent.action.c`（离散时为 one-hot，连续时为向量）。本步随后会由 `world.step()` 同步到 `state.c`。

```python
if not agent.silent:
    if self.discrete_action_input:
        agent.action.c = np.zeros(self.world.dim_c)
        agent.action.c[action[0]] = 1.0
    else:
        agent.action.c = action[0]
```

###### （6）`action.c` → `state.c`：对外可见的通信内容

- **文件**：`multiagent/core.py`
- **位置**：`World.update_agent_state()`（约第 195–204 行）
- **含义**：在 `world.step()` 末尾对每个 agent 调用；若非 `silent`，则 `state.c = action.c + 噪声`（若有 `c_noise`）。之后本步或下一步的 `observation()` 里，其他 agent 读到的就是 `state.c`。

```python
def update_agent_state(self, agent):
    if agent.silent:
        agent.state.c = np.zeros(self.dim_c)
    else:
        noise = ...  # 可选
        agent.state.c = agent.action.c + noise
```

###### （7）单步调用顺序（保证本步发出的通信本步被看到）

- **文件**：`multiagent/environment.py`
- **位置**：`step()`（约第 108–114 行）
- **顺序**：先对所有 agent `_set_action(action_n[i], ...)`（写满 `action.c`），再 `self.world.step()`（物理更新 + `update_agent_state` 写满 `state.c`），再对每个 agent `_get_obs(agent)`（观测里用 `other.state.c`）。因此本步发出的通信会在本步返回的 `obs_n` 中作为对方的 `comm` 出现。

##### 2.3 simple_reference 中的信息流小结

| 角色    | 私有信息（己知、他不知）       | 通过通信发出                          | 通过观测接收                                | 行为                       |
| ------- | ------------------------------ | ------------------------------------- | ------------------------------------------- | -------------------------- |
| Agent 0 | Agent 1 的目标地标（`goal_b`） | 将“目标”编码进 `action.c` → `state.c` | 从观测中的 `comm` 得到 Agent 1 的 `state.c` | 解码后移动到自己该去的地标 |
| Agent 1 | Agent 0 的目标地标（`goal_b`） | 将“目标”编码进 `action.c` → `state.c` | 从观测中的 `comm` 得到 Agent 0 的 `state.c` | 解码后移动到自己该去的地标 |

- **编码**：观测里有 `goal_b.color`（对方目标颜色），策略学习把其编码成 `dim_c` 维向量发出。
- **解码**：观测里有对方的 `state.c`，策略学习根据其与地标位置/颜色输出移动方向，使己方靠近正确地标。
- **奖励**：集体奖励 = 对方离对方目标越近，己方奖励越高，从而鼓励正确指路与正确移动，通信语义由学习涌现。

---

#### 3. 可保存的要点摘要

1. **信道**：`dim_c` 维向量；内容由策略输出，环境只做“写入 `action.c` → 同步到 `state.c` → 在观测中暴露给其他 agent”。
2. **发出**：策略输出通信分量 → `_set_action` 写 `action.c` → `World.update_agent_state` 写 `state.c`。
3. **接收**：场景在 `observation()` 里把 `other.state.c` 拼进 `comm`，策略从观测中读取并解码。
4. **无协议**：环境不定义“第几维表示什么”；谁该知道什么、怎么编码解码，完全由场景设计（谁进观测、谁进奖励）与策略学习决定。
5. **simple_reference**：两人互相知道对方目标、自己目标未知；观测里既有己方已知的对方目标信息（用于编码），也有对方发来的 `state.c`（用于解码移动），通信机制通过上述数据流在代码中实现。