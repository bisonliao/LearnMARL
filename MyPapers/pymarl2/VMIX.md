# VMIX 算法代码导读

本文档基于 PyMARL2 仓库源码整理，以 **VMIX** 为入口，说明其在项目中的实现位置、关键类/函数及推荐阅读顺序。

---

## 1. VMIX 在本项目中的定位

**VMIX 没有单独的 `vmix.py` 模块**。它是通过配置文件 `src/config/algs/vmix.yaml` 将若干已有组件组合而成的一种 **基于价值的混合（Value-MIX）策略梯度** 方法：


| 配置项               | VMIX 取值              | 含义                                  |
| ----------------- | -------------------- | ----------------------------------- |
| `learner`         | `policy_gradient_v2` | 学习器：`PGLearner_v2`                  |
| `mac`             | `ppo_mac`            | 多智能体控制器：`PPOMAC`                    |
| `agent`           | `rnn_ppo`            | 智能体网络：`RNNPPOAgent`（双头：策略 π + 个体 Q） |
| `mixer`           | `qmix`               | 价值混合器：`QMixer`（与 QMIX 相同）           |
| `action_selector` | `multinomial`        | 训练时 ε-混合 + 多项式采样                    |


**核心思想（与 COMA 对比）**：

- **COMA**（`coma_learner`）：独立 Critic 网络估计 Q，用反事实基线做优势函数。
- **VMIX**（`policy_gradient_v2`）：每个 agent 的 RNN **自带 Q 头**（`fc3`），经 **QMIX** 混合为团队 Q_tot，再用 **TD(λ)** 回报作为基线，做策略梯度 + 价值回归 + 熵正则。

README 复现实验表中 VMIX 作为 **Policy-based** 基线之一（见 `README.md` Re-Evaluation 表）。

---

## 2. 如何运行 VMIX

```bash
# 示例：在 SMAC 地图 3s_vs_5z 上训练 VMIX
python src/main.py --config=vmix --env-config=sc2 with env_args.map_name=3s_vs_5z
```

配置加载流程（`src/main.py`）：

1. 读取 `src/config/default.yaml`
2. 合并 `--env-config`（如 `sc2` → `src/config/envs/sc2.yaml`）
3. 合并 `--config=vmix` → `src/config/algs/vmix.yaml`
4. 调用 `run_REGISTRY[args.run]`，默认 `run: "default"` → `src/run/run.py`

---

## 3. 整体数据流

```mermaid
flowchart TB
    subgraph Entry
        M[main.py 加载配置]
        R[run.py run_sequential]
    end

    subgraph Collect
        PR[ParallelRunner 并行采样]
        MAC[PPOMAC.select_actions]
        SEL[MultinomialActionSelector]
        BUF[ReplayBuffer]
    end

    subgraph Train
        L[PGLearner_v2.train]
        FWD[PPOMAC.forward → RNNPPOAgent]
        MIX[QMixer 混合个体 Q]
        TD[build_td_lambda_targets]
        LOSS[PG + vf_coef*VF - ent_coef*Entropy]
    end

    M --> R --> PR
    PR --> MAC --> SEL
    PR --> BUF
    BUF --> L
    L --> FWD --> MIX --> TD --> LOSS
```



**训练循环**（`src/run/run.py` → `run_sequential`）：

1. `runner.run()` 收集 `batch_size_run` 条并行 episode
2. 写入 `ReplayBuffer`，当 `buffer.can_sample(batch_size)` 时采样
3. `learner.train(episode_sample, t_env, episode)` 更新 **MAC（agent）+ Mixer** 同一组参数

---

## 4. 关键文件一览


| 优先级 | 文件路径                                  | 作用                              |
| --- | ------------------------------------- | ------------------------------- |
| ★★★ | `src/config/algs/vmix.yaml`           | VMIX 超参数与组件选型                   |
| ★★★ | `src/learners/policy_gradient_v2.py`  | 训练逻辑、损失、优势函数                    |
| ★★★ | `src/controllers/ppo_controller.py`   | 前向、动作选择、观测拼接                    |
| ★★★ | `src/modules/agents/rnn_ppo_agent.py` | RNN 双头网络（π + Q）                 |
| ★★★ | `src/modules/mixers/qmix.py`          | QMIX 单调价值混合                     |
| ★★☆ | `src/run/run.py`                      | 实验主循环、组件装配                      |
| ★★☆ | `src/main.py`                         | 配置合并与 Sacred 入口                 |
| ★★☆ | `src/runners/parallel_runner.py`      | 8 环境并行 rollout                  |
| ★★☆ | `src/components/action_selectors.py`  | Multinomial + ε 调度采样            |
| ★★☆ | `src/utils/rl_utils.py`               | `build_td_lambda_targets`       |
| ★☆☆ | `src/components/episode_buffer.py`    | `EpisodeBatch` / `ReplayBuffer` |
| ★☆☆ | `src/learners/__init__.py`            | Learner 注册表                     |
| ★☆☆ | `src/controllers/__init__.py`         | MAC 注册表                         |
| ★☆☆ | `src/modules/agents/__init__.py`      | Agent 注册表                       |


---

## 5. 各文件详解

### 5.1 `src/config/algs/vmix.yaml`

**功能**：声明 VMIX 使用的 runner、learner、网络结构及 SMAC 相关 trick。

**与 COMA 配置的主要差异**：


| 项                            | VMIX                  | COMA (`coma.yaml`)                 |
| ---------------------------- | --------------------- | ---------------------------------- |
| `learner`                    | `policy_gradient_v2`  | `coma_learner`                     |
| `mac` / `agent`              | `ppo_mac` / `rnn_ppo` | 默认 `basic_mac` / `rnn` + 独立 critic |
| `mixer`                      | `qmix`                | 无                                  |
| `buffer_size` / `batch_size` | 8 / 8                 | 5000 / 128                         |
| `epsilon_finish`             | 0.0                   | 0.01                               |
| `ent_coef` / `vf_coef`       | 0.01 / 0.1            | 使用 `entropy` 字段                    |


**注意**：`target_update_interval`、`q_nstep`、`lam`、`critic_lr` 在 `PGLearner_v2` 中 **未被使用**（无 target network 更新逻辑）；`optim: rmsprop` 会覆盖默认 Adam（若 default 未指定 optim）。

---

### 5.2 `src/learners/policy_gradient_v2.py`

**功能**：VMIX 的核心训练器。文件头注释写明面向 IAC/VDN 类方法，VMIX 通过 `mixer: qmix` 扩展为团队价值。

#### 类：`PGLearner_v2`


| 方法                                     | 说明                                                                                                                          |
| -------------------------------------- | --------------------------------------------------------------------------------------------------------------------------- |
| `__init__(mac, scheme, logger, args)`  | 深拷贝 `target_mac`（**当前 train 流程未使用**）；按 `args.mixer` 实例化 `VDNMixer` 或 `QMixer`；`params = mac + mixer`；`Adam` 或 `RMSprop` 优化器 |
| `train(batch, t_env, episode_num)`     | 解析 reward/action/mask → `_calculate_advs` → 计算 `coma_loss`（命名沿用 COMA 风格）并反向传播                                               |
| `_calculate_advs(...)`                 | 整段 episode 前向；混合 Q；TD(λ) 目标；返回 advantage、td_error、log_π、entropy                                                             |
| `cuda` / `save_models` / `load_models` | 设备迁移与 checkpoint（`agent.th`、`mixer.th`、`opt.th`）                                                                            |


#### 损失函数（`train` 内）

```text
pg_loss   = - mean( advantages.detach() * log_pi_taken )
vf_loss   =   mean( td_error^2 )
entropy_loss = mean( entropy )
loss      = pg_loss + vf_coef * vf_loss - ent_coef * entropy_loss
```

#### `_calculate_advs` 关键步骤

1. 对每个时间步 `t`：`mac.forward(batch, t)` → 策略概率 `mac_out`、个体 Q `q_out`
2. `pi_taken = gather(π, actions)`，`log_pi_taken = log(pi_taken)`
3. `targets_taken = mixer(q_out.squeeze(-1), state)` → 团队 Q_tot，形状 `[B, T, 1]`
4. `targets = build_td_lambda_targets(rewards, terminated, mask, targets_taken, ...)`
5. `advantages = targets - targets_taken[:, :-1]`，再 **广播到每个 agent** 展平为 `[B*(T-1)*n_agents]`
6. `td_error` 用于价值项：`targets_taken[:, :-1] - targets.detach()`（同样广播）

**算法要点**：优势函数在 **团队混合 Q** 上计算，所有 agent 共享同一标量优势（经 repeat 复制），而非 COMA 的反事实 per-action 基线。

---

### 5.3 `src/controllers/ppo_controller.py`

**功能**：参数共享的多智能体控制器，连接 agent 网络与动作选择器。

#### 类：`PPOMAC`


| 方法                                                     | 说明                                                                                       |
| ------------------------------------------------------ | ---------------------------------------------------------------------------------------- |
| `__init__(scheme, groups, args)`                       | `_build_agents` → `RNNPPOAgent`；注册 `action_selector`                                     |
| `select_actions(ep_batch, t_ep, t_env, bs, test_mode)` | `forward` 后交给 selector 采样离散动作                                                            |
| `forward(ep_batch, t, test_mode)`                      | 拼输入 → `agent(inputs, hidden)` → 对不可用动作 mask（`-1e5`）→ **softmax** 得 π；返回 `(π, Q, hidden)` |
| `init_hidden(batch_size)`                              | GRU 隐状态 `[B, n_agents, hidden_dim]`                                                      |
| `_build_inputs(batch, t)`                              | `obs` + 可选 `obs_last_action` + `obs_agent_id`                                            |
| `_get_input_shape(scheme)`                             | 计算 MLP 输入维度                                                                              |


**与 `BasicMAC` 差异**：`forward` 要求 `agent_output_type == 'pi_logits'`，且返回 **两个** 输出（策略 + Q），供 learner 同时使用。

---

### 5.4 `src/modules/agents/rnn_ppo_agent.py`

**功能**：带 GRU 的共享策略-价值双头网络。

#### 类：`RNNPPOAgent(nn.Module)`


| 成员 / 方法                         | 说明                                             |
| ------------------------------- | ---------------------------------------------- |
| `fc1`                           | `input_shape → rnn_hidden_dim`                 |
| `rnn`                           | `GRUCell`                                      |
| `fc2`                           | 隐藏态 → `n_actions`（**策略 logits**，MAC 侧 softmax） |
| `fc3`                           | 隐藏态 → `1`（**个体 Q**，VMIX 混合前）                   |
| `init_hidden()`                 | 返回 `[1, rnn_hidden_dim]` 零向量                   |
| `forward(inputs, hidden_state)` | 返回 `(pi, q, h)`                                |


---

### 5.5 `src/modules/mixers/qmix.py`

**功能**：与 QMIX 论文一致的状态条件 hypernetwork，将个体 Q 单调混合为 Q_tot。

#### 类：`QMixer(nn.Module)`


| 方法                          | 说明                                                                                                    |
| --------------------------- | ----------------------------------------------------------------------------------------------------- |
| `__init__(args)`            | 根据 `hypernet_layers`（VMIX 为 2）构建 `hyper_w_1`、`hyper_w_final`、`hyper_b_1`、`V`；`abs=True` 时对权重取绝对值保证单调性 |
| `forward(agent_qs, states)` | `agent_qs`: `[B, T, n_agents]` → `q_tot`: `[B, T, 1]`；两层 ELU + 双线性混合                                  |
| `k(states)` / `b(states)`   | 分解混合权重（其他算法如 QMIX 分析用，VMIX 训练路径未调用）                                                                   |


VMIX 中 **mixer 与 agent 的 Q 头一起端到端训练**，无独立 target mixer（与 `q_learner` 不同）。

---

### 5.6 `src/run/run.py`

**功能**：标准训练入口，负责环境、缓冲区、MAC、Learner 的组装与主循环。

#### 关键函数


| 函数                             | 说明                                                                                                    |
| ------------------------------ | ----------------------------------------------------------------------------------------------------- |
| `run(_run, _config, _log)`     | Sacred 回调；`args_sanity_check` 后调用 `run_sequential`                                                    |
| `run_sequential(args, logger)` | 创建 `ParallelRunner`、`ReplayBuffer`、`PPOMAC`、`PGLearner_v2`；`while t_env <= t_max` 采样与 `learner.train` |
| `evaluate_sequential`          | 仅评估模式                                                                                                 |
| `args_sanity_check`            | CUDA 可用性、`test_nepisode` 对齐 `batch_size_run`                                                          |


**装配代码（阅读时可定位行号）**：

```python
mac = mac_REGISTRY[args.mac](buffer.scheme, groups, args)
learner = le_REGISTRY[args.learner](mac, buffer.scheme, logger, args)
```

---

### 5.7 `src/main.py`

**功能**：解析命令行 `--config` / `--env-config`，递归合并 YAML，启动 Sacred 实验。


| 函数                                         | 说明                                             |
| ------------------------------------------ | ---------------------------------------------- |
| `my_main`                                  | 设随机种子，调用 `run_REGISTRY[config['run']]`         |
| `_get_config(params, arg_name, subfolder)` | 加载 `config/algs/*.yaml` 或 `config/envs/*.yaml` |
| `recursive_dict_update`                    | 深度合并配置字典                                       |


---

### 5.8 `src/runners/parallel_runner.py`

**功能**：`batch_size_run` 个子进程并行运行 SC2，聚合为 `EpisodeBatch`。

#### 类：`ParallelRunner`


| 方法                                       | 说明                                                                 |
| ---------------------------------------- | ------------------------------------------------------------------ |
| `__init__`                               | 启动多进程 env；`get_env_info` 获取 `n_agents`、`n_actions`、`state_shape` 等 |
| `setup(scheme, groups, preprocess, mac)` | 绑定 MAC 与 batch 构造函数                                                |
| `run(test_mode)`                         | 循环：`mac.select_actions` → env `step` → `batch.update`；累加 `t_env`   |
| `reset`                                  | 并行 reset，写入 `obs/state/avail_actions`                              |


VMIX 配置 `runner: "parallel"`、`batch_size_run: 8`，与 buffer `batch_size: 8` 对齐，实现 **on-policy 式小批量** 更新。

---

### 5.9 `src/components/action_selectors.py`

**功能**：将 MAC 输出的概率分布转为环境动作。

#### 类：`MultinomialActionSelector`（`REGISTRY["multinomial"]`）


| 方法                                                             | 说明                                                      |
| -------------------------------------------------------------- | ------------------------------------------------------- |
| `__init__(args)`                                               | `DecayThenFlatSchedule` 控制 ε                            |
| `select_action(agent_inputs, avail_actions, t_env, test_mode)` | 训练：ε-贪婪混合 + `Categorical` 采样；测试且 `test_greedy`：取 argmax |


#### 函数：`categorical_entropy(probs)`

- `PGLearner_v2` 用于熵 bonus，输入为 softmax 后的 π。

---

### 5.10 `src/utils/rl_utils.py`

#### 函数：`build_td_lambda_targets(rewards, terminated, mask, target_qs, n_agents, gamma, td_lambda)`

- **输入** `target_qs`：VMIX 中为混合后的 Q_tot `[B, T, 1]`
- **输出**：`[B, T-1, 1]` 的 λ-return，作为策略优势中的 `targets`
- VMIX 使用 `td_lambda: 0.8`（`vmix.yaml`）

---

### 5.11 注册表（快速跳转）

`**src/learners/__init__.py`**

```python
REGISTRY["policy_gradient_v2"] = PGLearner_v2
```

`**src/controllers/__init__.py**`

```python
REGISTRY["ppo_mac"] = PPOMAC
```

`**src/modules/agents/__init__.py**`

```python
REGISTRY["rnn_ppo"] = RNNPPOAgent
```

`**src/runners/__init__.py**`

```python
REGISTRY["parallel"] = ParallelRunner
```

---

## 6. VMIX 核心公式与代码对应


| 概念          | 公式/含义                                        | 代码位置                       |
| ----------- | -------------------------------------------- | -------------------------- |
| 个体 Q        | Q^a(s, u^a)                                  | `RNNPPOAgent.fc3`          |
| 团队 Q        | Q_{tot} = \text{QMIX}(Q^1,\ldots,Q^n, s)     | `QMixer.forward`           |
| λ-return 目标 | G_t^\lambda                                  | `build_td_lambda_targets`  |
| 优势          | A_t = G_t^\lambda - Q_{tot}(s_t)（广播到各 agent） | `_calculate_advs` L124-125 |
| 策略梯度        | -\mathbb{E}[A \log \pi(a                     | s)]                        |
| 价值损失        | \mathbb{E}[(Q_{tot} - G^\lambda)^2]          | `train` L62（`td_error`）    |
| 熵正则         | -\text{entcoef} \cdot H(\pi)                 | `train` L67-68             |


---

## 7. 推荐阅读顺序

1. `**vmix.yaml**` — 弄清用了哪些组件与超参
2. `**run.py` `run_sequential**` — 训练循环骨架
3. `**ppo_controller.py` + `rnn_ppo_agent.py**` — 环境交互与前向输出
4. `**policy_gradient_v2.py**` — 重点 `_calculate_advs` 与 `train`
5. `**qmix.py**` — 理解 Q_tot 如何构造
6. `**parallel_runner.py**` — 并行采样如何填入 buffer
7. **（对比）`coma_learner.py` + `modules/critics/coma.py`** — 理解 VMIX 与 COMA 基线差异

---

## 8. 与相近算法的关系


| 算法       | Learner              | Critic / 价值      | 策略             | 混合   |
| -------- | -------------------- | ---------------- | -------------- | ---- |
| **QMIX** | `q_learner`          | 独立 Q 网络 + target | ε-greedy on Q  | QMIX |
| **COMA** | `coma_learner`       | 独立 COMACritic    | π + 反事实优势      | 无    |
| **VMIX** | `policy_gradient_v2` | Agent Q 头 + QMIX | π + TD(λ) 团队优势 | QMIX |
| **IPPO** | `ppo_learner`        | 独立 NMAC critic   | PPO clip       | 无    |


---

## 9. 调参提示（来自配置注释）

- `ent_coef`：对不同地图敏感（如 `3s_vs_5z` 用 0.02，`3s5z_vs_3s6z` 用 0.005）  
- `epsilon_anneal_time`：README 提到 `6h_vs_8z` 可用 500000 步退火  
- `buffer_size` / `batch_size` 较小（8）：高方差、更新频繁，与 QMIX 大批量 off-policy 不同  
- `state_last_action: False`：全局 state 不在 env 中拼接 last action（注释说明 critic 侧处理；VMIX 实际由 mixer 消费 `batch["state"]`）

---

## 10. Checkpoint 文件结构

保存路径（`learner.save_models`）：

```text
{save_path}/agent.th   # RNNPPOAgent 权重（经 PPOMAC）
{save_path}/mixer.th   # QMixer 权重
{save_path}/opt.th     # 联合优化器状态
```

---

*文档生成自 PyMARL2 源码分析。若仓库后续新增独立 VMIX 模块，以实际代码为准更新第 4–5 节。*