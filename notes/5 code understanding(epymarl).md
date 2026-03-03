# 1 命令行解析

## Sacred 是什么？

**Sacred** 是一个做「实验管理」的 Python 库（[sacred](https://github.com/IDSIA/sacred)）：帮你把**配置、日志、随机种子、结果路径**等统一管起来，并支持用**命令行覆盖配置**，而不改代码或 YAML。

在本项目里它主要做三件事：

1. **配置入口**：用 `ex.add_config(config_dict)` 注册一个“基础配置”，并支持在命令行里用 `with key=value` 再覆盖。
2. **主入口**：用 `@ex.main` 标记“默认要跑的函数”（这里是 `my_main`），Sacred 会先解析命令行、合并配置，再调用这个函数，并注入 `_run`、`_config`、`_log`。
3. **记录实验**：通过 `FileStorageObserver` 把每次运行的配置、日志等存到 `results/sacred/...`。

所以：**Sacred 负责「解析带 `with` 的命令行 + 合并配置 + 调用你的训练逻辑」**；Bash 只负责把一整行命令拆成多个参数交给 Python。

---

## 从 Bash 到 Sacred：参数与解析的层级递进

假设你执行：

```bash
python src/main.py --config=qmix --env-config=sc2 with env_args.map_name="3s5z"
```

整体可以看成 **三层**：Bash → Python（main.py）→ Sacred。

### 第 1 层：Bash 解析

Bash 只做「按空格分词 + 处理引号」，不关心 `--config`、`with` 的含义。

- **输入**：一整行字符串  
  `python src/main.py --config=qmix --env-config=sc2 with env_args.map_name="3s5z"`
- **规则**：空格分词；`"3s5z"` 的引号保证 `3s5z` 和前面的 `=` 连在一起成一个词，引号本身不进入程序。
- **输出**：传给 `python` 的 **argv**（字符串列表）：

```
argv[0] = "python"
argv[1] = "src/main.py"
argv[2] = "--config=qmix"
argv[3] = "--env-config=sc2"
argv[4] = "with"
argv[5] = "env_args.map_name=3s5z"
```

到这里，Bash 的职责就结束了：**只产生并传递这一串字符串，不做任何「配置」「实验」层面的解析**。

---

### 第 2 层：Python main.py 解析

`main.py` 里 `params = deepcopy(sys.argv)`，所以拿到的就是上面那一串。这一层只做「从命令行里拿**算法/环境配置文件名**」和「拼出最终要交给 Sacred 的**基础 config**」，**不解析 `with`**。

步骤可以概括为：

1. **用 `params` 取 `--config` / `--env-config` 的值（并从 params 里删掉这两项）**
   - `_get_config(params, "--config", "algs")`  
     → 找到 `"--config=qmix"`，得到 `config_name="qmix"`，读 `config/algs/qmix.yaml` → `alg_config`，并从 `params` 里删掉 `"--config=qmix"`。
   - `_get_config(params, "--env-config", "envs")`  
     → 找到 `"--env-config=sc2"`，得到 `config_name="sc2"`，读 `config/envs/sc2.yaml` → `env_config`，并从 `params` 里删掉 `"--env-config=sc2"`。

2. **拼 config_dict**
   - 先读 `config/default.yaml` → `config_dict`。
   - 再用 `recursive_dict_update` 依次把 `env_config`、`alg_config` 合并进去。

3. **把「当前拼好的配置」交给 Sacred**
   - `ex.add_config(config_dict)`  
     相当于告诉 Sacred：“默认配置是这一个字典。”

4. **（可选）再从当前 params 里读 map_name**
   - 遍历 `params`，若某项 `startswith("env_args.map_name")`，就 `split("=")[1]` 得到 `map_name`，用来拼 Sacred 的日志路径等。  
   这里会看到 `env_args.map_name=3s5z`（来自原来的 argv[5]），所以能拿到 `map_name="3s5z"`。

5. **把「整份 argv」交给 Sacred**
   - `ex.run_commandline(params)`  
     注意：这里的 `params` 已经被删掉了 `--config=qmix` 和 `--env-config=sc2`，但 **仍然包含 `"with"` 和 `"env_args.map_name=3s5z"`**。

所以：

- **Bash 给的值**：就是上面那份 argv（字符串列表）。
- **main.py 从这些参数里得到的「值」**：
  - `--config` → 算法配置文件名 `qmix`，以及对应的 YAML 内容；
  - `--env-config` → 环境配置文件名 `sc2`，以及对应的 YAML 内容；
  - `env_args.map_name=3s5z` → 只用来取 `map_name` 做路径；**真正的「配置覆盖」留给下一层 Sacred 做**。

---

### 第 3 层：Sacred 解析

`ex.run_commandline(params)` 内部会**再次解析**这份参数列表。Sacred 的约定大致是：

- 第一个“看起来像子命令”的 token（如 `run`、`print_config` 等）会被当作**命令**；若没有，就相当于默认命令（你这里就是跑 `@ex.main` 的 `my_main`）。
- **`with` 是一个保留词**：表示后面跟着的是「配置覆盖」。
- 形式：`key=value`（支持多层 key，如 `env_args.map_name=3s5z`）。

所以 Sacred 在这一层会：

1. **扫一遍 `params`**
   - 认出 `"with"`，把其后的参数都当作 `key=value` 覆盖项。
   - 例如 `"env_args.map_name=3s5z"` → key = `env_args.map_name`，value = `3s5z`。

2. **合并配置**
   - 已有配置 = 你通过 `ex.add_config(config_dict)` 注册的那份（default + env + alg）。
   - 用命令行里 `with` 后面的每一项去**覆盖**对应 key（支持嵌套，如 `env_args.map_name` 会写进 `config["env_args"]["map_name"]`）。

3. **调用入口函数**
   - 执行默认命令时，Sacred 会调用被 `@ex.main` 装饰的 `my_main(_run, _config, _log)`。
   - 这里的 **`_config`** 就是上面合并后的**最终配置**（已包含 `env_args.map_name="3s5z"`）。

所以：

- **Sacred 拿到的「参数」**：仍然是同一份字符串列表（只是 main.py 已删掉了 `--config` / `--env-config`）。
- **Sacred 解析出来的「值」**：
  - 来自 `ex.add_config(config_dict)` 的整份基础配置；
  - 来自 `with` 后面的每一对 `key=value`，用来覆盖/添加进最终 `_config`。

---

## 合在一起：谁在什么时候拿到什么

可以简化为一张递进表：

| 层级 | 谁在解析 | 拿到的「参数」 | 解析出的「值」 |
|------|----------|----------------|----------------|
| 1. Bash | Shell | 一整行字符串 | 拆成多个字符串：`python`, `src/main.py`, `--config=qmix`, `--env-config=sc2`, `with`, `env_args.map_name=3s5z` |
| 2. main.py | Python 脚本 | `sys.argv`（即上面那份列表） | `--config` → 读 qmix.yaml；`--env-config` → 读 sc2.yaml；拼成 `config_dict`；`env_args.map_name=3s5z` 仅用于取 `map_name`；最后 `ex.add_config(config_dict)` + `ex.run_commandline(params)` |
| 3. Sacred | Sacred 库 | 同一份 `params`（已去掉两个 `--config`） | 认出 `with` 和 `env_args.map_name=3s5z`，把 `env_args.map_name=3s5z` 合并进已有 config，得到最终 `_config` 并传给 `my_main(_run, _config, _log)` |

所以：

- **Bash** 只负责「分词 + 传参」，不关心含义。
- **main.py** 只从参数里拿「要加载哪几个 YAML」和「当前 map 名」，拼出基础 `config_dict` 交给 Sacred，并把**整份参数**再交给 Sacred。
- **Sacred** 再根据 `with` 和后面的 `key=value` 做**最后一层配置覆盖**，得到最终 `_config` 并执行你的实验逻辑。

这就是「Bash 和 Sacred 依次获得了怎样的参数和值，以及层级递进的解析过程」的完整链条。

# 2 梳理关键代码、配置与调用关系 

以 **QMIX 算法 + StarCraft II 环境** 为例，整理 epymarl 中的关键文件、配置项和调用链，便于阅读与调试。

---

## 1. 关键代码文件

| 文件 | 作用 |
|------|------|
| `src/main.py` | 入口：Sacred 实验、合并 default/env/alg 配置，调用 `run()` |
| `src/run.py` | 主流程：`run()` → `run_sequential()`，创建 Runner / MAC / Learner / Buffer，训练循环 |
| `src/runners/episode_runner.py` | 按 episode 运行：创建 SC2 环境，与 MAC 交互收集 `EpisodeBatch` |
| `src/envs/__init__.py` | 环境注册：`register_smac()` 注册 `sc2` → `SMACWrapper` |
| `src/envs/smac_wrapper.py` | SC2 封装：包装 `smac.env.StarCraft2Env`，实现 `MultiAgentEnv` 接口 |
| `src/controllers/basic_controller.py` | 多智能体控制器：`BasicMAC`，共享参数的 agents + 动作选择器 |
| `src/learners/q_learner.py` | Q 学习器：QMIX/VDN 的 loss、target 更新、优化器 |
| `src/modules/mixers/qmix.py` | QMIX 混合网络：用 state 生成超网络权重，将各 agent Q 混合成 \(Q_{tot}\) |
| `src/modules/agents/rnn_agent.py` | 单 agent 网络：RNNAgent（MLP+GRU/Linear），输出 Q 值 |
| `src/components/action_selectors.py` | 动作选择：如 `epsilon_greedy`，用于探索/评估 |
| `src/components/episode_buffer.py` | 经验回放：`ReplayBuffer`、`EpisodeBatch`，按 episode 存、按 batch 采样 |

```shell
你: python src/main.py --config=qmix --env-config=sc2 with env_args.map_name="2s3z"
        │
        ▼
┌─────────────────────────────────────────────────────────────────┐
│  if __name__ == "__main__":   （只跑一次）                        │
│    params = sys.argv 的拷贝                                      │
│    读 default.yaml → 用 _get_config 读 env/alg yaml → 合并 config_dict  │
│    ex.add_config(config_dict)   # 把“基础配置”交给 Sacred         │
│    设置 FileStorageObserver、结果路径                             │
│    ex.run_commandline(params)   # 把控制权交给 Sacred             │
└─────────────────────────────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────────────────────────────┐
│  Sacred 内部：                                                   │
│    解析 params 里的 "with env_args.map_name=2s3z" 等              │
│    把覆盖项合并进 config → 得到最终 _config                         │
│    选“默认命令” → 就是 @ex.main 标记的函数                          │
│    调用 my_main(_run, _config, _log)                             │
└─────────────────────────────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────────────────────────────┐
│  my_main(_run, _config, _log):   （Sacred 调用的入口）            │
│    用 _config 设随机种子、把 seed 写进 env_args                    │
│    run(_run, config, _log)   # 你真正的训练/评估逻辑               │
└─────────────────────────────────────────────────────────────────┘
```



## 2. 关键配置文件

- **`src/config/default.yaml`**：默认项（runner、mac、env、common_reward、env_args、t_max、lr、gamma、buffer_size、agent、hidden_dim、obs_agent_id、obs_last_action 等）。
- **`src/config/envs/sc2.yaml`**：环境设为 `env: sc2`，并提供 `env_args`（map_name、difficulty、reward_*、obs_*、step_mul 等）。
- **`src/config/algs/qmix.yaml`**：算法相关：`learner: q_learner`、`mixer: qmix`、`agent_output_type: q`、epsilon 调度、mixing_embed_dim、hypernet_*、double_q、target_update_interval_or_tau、standardise_rewards 等。

配置合并顺序：`default.yaml` ← `envs/sc2.yaml` ← `algs/qmix.yaml`（递归合并），命令行 `with env_args.map_name=...` 再覆盖。

---

## 3. 关键配置项（QMIX + SC2）

| 配置项 | 典型来源 | 含义 |
|--------|----------|------|
| `runner` | default / qmix | `"episode"` → EpisodeRunner |
| `mac` | default | `"basic_mac"` → BasicMAC |
| `env` | default / sc2 | `"sc2"` → SMACWrapper(StarCraft2Env) |
| `learner` | qmix | `"q_learner"` → QLearner |
| `mixer` | qmix | `"qmix"` → QMixer（在 QLearner 内实例化） |
| `agent` | default | `"rnn"` → RNNAgent |
| `action_selector` | qmix | `"epsilon_greedy"` → EpsilonGreedyActionSelector |
| `env_args.map_name` | sc2 / 命令行 | 地图名，如 `3m`、`3s5z` |
| `common_reward` | default | True（SMAC 要求） |
| `n_agents` / `n_actions` / `state_shape` / `obs_shape` | 运行时 | 由 `env.get_env_info()` 提供，用于 scheme、buffer、MAC、mixer |
| `epsilon_start/finish/anneal_time` | qmix | ε-greedy 探索调度 |
| `mixing_embed_dim` / `hypernet_layers` / `hypernet_embed` | qmix | QMixer 超网络结构 |
| `target_update_interval_or_tau` | qmix | 目标网络硬更新间隔或软更新 τ |
| `double_q` | qmix | 是否用 Double DQN 选 target 动作 |

---

## 4. 关键函数与调用关系

### 4.1 程序入口与主循环

- **`main.py`**  
  - `my_main(_run, _config, _log)`：设置种子，`config["env_args"]["seed"] = config["seed"]`，调用 `run(_run, config, _log)`。  
  - 此前已通过 `ex.add_config(config_dict)` 和 Sacred 的 `with` 得到最终 `_config`。

- **`run.py`**  
  - `run(_run, _config, _log)`：`args_sanity_check` → 转成 `args = SN(**_config)` → 建 Logger、TensorBoard/Sacred/W&B → **`run_sequential(args, logger)`**。  
  - `run_sequential(args, logger)`：  
    1. **创建 Runner**：`runner = r_REGISTRY[args.runner](args, logger)` → `EpisodeRunner`。  
    2. **环境信息**：`env_info = runner.get_env_info()`（来自 `self.env.get_env_info()`），得到 `n_agents, n_actions, state_shape, obs_shape, episode_limit`。  
    3. **定义 scheme / groups / preprocess**，创建 **ReplayBuffer**。  
    4. **创建 MAC**：`mac = mac_REGISTRY[args.mac](buffer.scheme, groups, args)` → `BasicMAC`。  
    5. **Runner 绑定**：`runner.setup(scheme, groups, preprocess, mac)`。  
    6. **创建 Learner**：`learner = le_REGISTRY[args.learner](mac, buffer.scheme, logger, args)` → `QLearner`（内部根据 `args.mixer` 创建 `QMixer`）。  
    7. **训练循环**：`while runner.t_env <= args.t_max`：  
       - `episode_batch = runner.run(test_mode=False)`；  
       - `buffer.insert_episode_batch(episode_batch)`；  
       - 若 `buffer.can_sample(args.batch_size)`，则采样 `episode_sample`，截断到 `max_t_filled`，**`learner.train(episode_sample, runner.t_env, episode)`**；  
       - 按间隔做测试、保存模型、打日志。

### 4.2 环境与 Runner（SC2）

- **`envs/__init__.py`**  
  - `register_smac()`：注册 `REGISTRY["sc2"] = smac_fn`；`smac_fn(**kwargs)` 里对 kwargs 做 `__check_and_prepare_smac_kwargs`（要求 common_reward、map_name 等），然后 `return SMACWrapper(**kwargs)`。

- **`runners/episode_runner.py`**  
  - `__init__`：若 `args.env == "sc2"` 则 `register_smac()`，再 `self.env = env_REGISTRY[args.env](**self.args.env_args, common_reward=..., reward_scalarisation=...)`，即创建 **SMACWrapper**。  
  - `get_env_info()`：直接 `return self.env.get_env_info()`。  
  - **`run(self, test_mode=False)`**：  
    - `reset()` → `self.batch = self.new_batch()`, `self.env.reset()`, `t=0`；  
    - `self.mac.init_hidden(batch_size=self.batch_size)`；  
    - **while not terminated**：  
      - 收集 `pre_transition_data`（state, avail_actions, obs），`self.batch.update(pre_transition_data, ts=self.t)`；  
      - **`actions = self.mac.select_actions(self.batch, t_ep=self.t, t_env=self.t_env, test_mode=test_mode)`**；  
      - **`_, reward, terminated, truncated, env_info = self.env.step(actions[0])`**；  
      - `post_transition_data`（actions, terminated, reward），`self.batch.update(post_transition_data, ts=self.t)`；  
      - `t += 1`；  
    - 最后再存一步 state/obs 并再选一次 last 步的 actions，更新统计与 `t_env`，**return self.batch**（一个 episode 的 `EpisodeBatch`）。

- **`envs/smac_wrapper.py`**  
  - 封装 `smac.env.StarCraft2Env`，实现 `step`（返回 obss, reward, terminated, truncated, info）、`get_obs`、`get_state`、`get_avail_actions`、`reset`、`get_env_info` 等，与 `run.py` 里 scheme 的 state/obs/avail_actions/reward/terminated 对应。

### 4.3 多智能体控制器（MAC）与 Agent

- **`controllers/basic_controller.py`**  
  - **BasicMAC**：  
    - `_get_input_shape(scheme)`：obs +（可选）obs_last_action + obs_agent_id。  
    - `_build_agents(input_shape)`：`self.agent = agent_REGISTRY[args.agent](input_shape, args)` → **RNNAgent**。  
    - `self.action_selector = action_REGISTRY[args.action_selector](args)` → 如 **EpsilonGreedyActionSelector**。  
  - **`select_actions(ep_batch, t_ep, t_env, bs, test_mode)`**：  
    - `agent_outputs = self.forward(ep_batch, t_ep, test_mode)`（即各 agent 的 Q）；  
    - `chosen_actions = self.action_selector.select_action(agent_outputs[bs], avail_actions[bs], t_env, test_mode)`；  
    - return chosen_actions。  
  - **`forward(ep_batch, t, test_mode)`**：  
    - `agent_inputs = self._build_inputs(ep_batch, t)`；  
    - `agent_outs, self.hidden_states = self.agent(agent_inputs, self.hidden_states)`；  
    - 若 `agent_output_type == "pi_logits"` 会做 mask+softmax，QMIX 为 `"q"` 则直接返回 `agent_outs.view(batch_size, n_agents, -1)`。

- **`modules/agents/rnn_agent.py`**  
  - **RNNAgent**：`fc1 → ReLU`；再 `GRUCell`（若 `use_rnn`）或 `Linear`；再 `fc2` 出 Q。  
  - `init_hidden()` 返回零向量；`forward(inputs, hidden_state)` 返回 `(q, h)`。

- **`components/action_selectors.py`**  
  - **EpsilonGreedyActionSelector**：按 `epsilon` 随机选或贪心选最大 Q（mask 掉不可用动作）；epsilon 由外部按 `epsilon_start/finish/anneal_time` 更新（在 runner 的 log 里可看到）。

### 4.4 Learner 与 QMIX 混合网络

- **`learners/q_learner.py`**  
  - **QLearner.__init__**：  
    - 若 `args.mixer == "qmix"`，则 `self.mixer = QMixer(args)`，`self.target_mixer = copy.deepcopy(self.mixer)`；  
    - `self.params = list(mac.parameters()) + list(mixer.parameters())`，`self.optimiser = Adam(params, lr=args.lr)`；  
    - `self.target_mac = copy.deepcopy(mac)`；  
    - 若 `standardise_rewards`，建 `RunningMeanStd` 用于 reward 标准化。  
  - **`train(batch, t_env, episode_num)`**：  
    - 取 rewards, actions, terminated, mask, avail_actions；可选 reward 标准化；  
    - **当前 MAC**：对整条序列 `mac.forward(batch, t)` 得到 `mac_out`，用 `th.gather` 取 **chosen_action_qvals**；  
    - **Target MAC**：同样得到 `target_mac_out`，mask 不可用动作；若 `double_q` 用当前 MAC 选动作再在 target 上取 Q，否则 max；得到 **target_max_qvals**；  
    - **Mix**：`chosen_action_qvals = self.mixer(chosen_action_qvals, batch["state"][:, :-1])`，`target_max_qvals = self.target_mixer(target_max_qvals, batch["state"][:, 1:])`；  
    - targets = rewards + gamma * (1 - terminated) * target_max_qvals；  
    - td_error = chosen_action_qvals - targets；mask 后 **loss = (masked_td_error**2).sum() / mask.sum()**；  
    - backward、clip_grad_norm_、step；  
    - 按 `target_update_interval_or_tau` 做 **硬更新**（`target_mac.load_state(mac)`，`target_mixer.load_state_dict(mixer.state_dict())`）或 **软更新**（τ 加权）。

- **`modules/mixers/qmix.py`**  
  - **QMixer.forward(agent_qs, states)**：  
    - 用 state 经超网络得到 `w1, b1, w_final`（并 `abs` 保证单调性），以及 `V(s)`；  
    - 第一层：`hidden = elu(agent_qs @ w1 + b1)`；  
    - 第二层：`q_tot = hidden @ w_final + V(s)`；  
    - 返回 `q_tot`，即 \(Q_{tot}\)，用于 TD target 和当前 Q 的 loss。

---

## 5. 调用关系简图（QMIX + SC2）

```
main.py: my_main(_config)
    → run(_run, config, _log)

run.py: run()
    → run_sequential(args, logger)
        → EpisodeRunner(args, logger)   [env: register_smac(); env = SMACWrapper(**env_args)]
        → runner.get_env_info()         [env.get_env_info()]
        → ReplayBuffer(scheme, groups, ...)
        → BasicMAC(scheme, groups, args) [agent=RNNAgent, action_selector=EpsilonGreedy]
        → runner.setup(scheme, groups, preprocess, mac)
        → QLearner(mac, scheme, logger, args)  [mixer=QMixer, target_mac, target_mixer]
        → while t_env <= t_max:
               episode_batch = runner.run(test_mode=False)
                    → env.reset(); mac.init_hidden()
                    → while not terminated:
                           batch.update(state, avail_actions, obs)
                           actions = mac.select_actions(batch, ...)  [RNNAgent Q + epsilon_greedy]
                           env.step(actions[0])
                           batch.update(actions, terminated, reward)
                    → return batch
               buffer.insert_episode_batch(episode_batch)
               if buffer.can_sample(): learner.train(episode_sample, ...)
                    → mac.forward / target_mac.forward → mixer / target_mixer → td_error → loss.backward()
```

---

## 6. 小结

- **配置**：default + envs/sc2 + algs/qmix 递归合并，再经 Sacred `with` 覆盖；SC2 的 `n_agents/state_shape/obs_shape` 等来自 `get_env_info()`。  
- **数据流**：EpisodeRunner 用 BasicMAC（RNNAgent + epsilon_greedy）与 SMACWrapper 交互，得到按 episode 的 batch；ReplayBuffer 按 batch 采样；QLearner 用 QMixer 算 \(Q_{tot}\) 和 target，做 TD 更新并更新 target 网络。  
- **关键组件**：环境（SMACWrapper）、Runner（EpisodeRunner）、MAC（BasicMAC + RNNAgent）、Learner（QLearner + QMixer）、Buffer（ReplayBuffer / EpisodeBatch）与配置（default / sc2 / qmix）的对应关系如上表与简图所示，便于定位阅读和修改。

# 3 任务与空间说明

本文档从代码与 SMAC 官方文档出发，说明在使用 `--env-config=sc2 with env_args.map_name="2s3z"` 时，**任务目标**、**状态/观测空间**、**动作空间**及其**物理含义**，便于不熟悉游戏的读者做笔记和对照代码。

---

## 1. 环境与地图来源

- 本仓库通过 **SMAC**（StarCraft Multi-Agent Challenge）与 StarCraft II 交互。
- 入口：`src/envs/smac_wrapper.py` 中的 `SMACWrapper` 封装了 `smac.env.StarCraft2Env`，所有 `get_obs`、`get_state`、`get_avail_actions`、`step` 等均转发给该环境。
- 地图名 `2s3z` 在 SMAC 的 map 注册表中对应：**2 个 Stalker（追猎者）+ 3 个 Zealot（狂热者）**，我方与敌方均为该组合，即 **5v5 对称异质** 对局。

---

## 2. 任务目标

- **形式**：一局 **微操（micromanagement）** 小规模对战。我方 5 个单位由 5 个独立智能体控制，敌方 5 个单位由游戏内置脚本 AI 控制。
- **胜利条件**：在限定步数内 **全灭敌方** 且己方至少存活。
- **失败条件**：己方全灭，或 **超时未全灭敌方**（算我方输）。
- **训练目标**：最大化 **胜率**（多局中“我方赢”的比例）。  
  为便于学习，环境还提供 **shaped reward**（见下），但最终评价仍是“是否赢下这一局”。

因此：**任务 = 合作多智能体在局部观测下，通过移动与集火等微操，尽快消灭对方 5 个单位并减少己方伤亡。**

### 2.1 微操（micromanagement）具体指什么？

在 RTS 游戏里通常分两层：

- **宏观（macro）**：造建筑、采资源、出兵、整体战略。SMAC **完全不涉及**，没有经济、没有造兵。
- **微操（micro）**：对**已经存在的单位**做**逐帧、逐单位的精细控制**——往哪走、打谁、何时停、谁先集火谁。

在 SMAC 里，“微操”就是指：每个时间步，你只负责给每个己方单位下**一条**指令（移动 / 攻击某敌人 / 停 / 无操作）。  
例如：让 Stalker 往右挪一步进入射程、让 Zealot 集火残血敌人、让血少的单位后撤等。**不**包含“选哪个兵营出兵”这类宏观决策。  
所以文档里说的“微操”= **小规模接战时的走位与集火等即时控制**，不涉及运营和造兵。

---

## 3. 动作空间

### 3.1 总体结构

- **类型**：离散；每个 agent 每步从 **有限个动作** 中选一。
- **数量**：由地图与敌方数量决定。2s3z 中敌方 5 个单位，SMAC 文档写明动作集为：
  - **move[direction]**：向 4 个方向之一移动（东/南/西/北）；
  - **attack[enemy_id]**：对「敌方单位 id」发起攻击（id 从 0 到 n_enemies-1）；
  - **stop**：停止当前行为；
  - **no-op**：无操作。  
  因此 **n_actions = 4 + n_enemies + 1 + 1**。2s3z 为 **4 + 5 + 1 + 1 = 11**（具体以 `env.get_env_info()["n_actions"]` 为准）。

### 3.2 物理含义

| 动作类型        | 含义 |
|-----------------|------|
| 移动（4 个）    | 控制己方这一个单位向上下左右之一走一小段距离，用于走位、拉扯、集火前靠近等。 |
| 攻击（5 个）    | 对 5 个敌方单位中的某一个进行“攻击”指令；只有该单位在**射击范围**内时该动作才可用（`avail_actions` 会标 0/1）。 |
| stop            | 取消当前移动/攻击，停在原地。 |
| no-op           | 不做任何事；**阵亡单位只能选 no-op**，活单位不能选 no-op。 |

### 3.3 与代码的对应

- `run.py` 里用 `env_info["n_actions"]` 建 scheme 的 `avail_actions` 和 `actions` 的维度。
- 每步 `env.get_avail_actions()` 返回每个 agent 的 **可用动作 mask**（0/1），例如：超出射击范围时，对应的 `attack[enemy_id]` 为 0；阵亡 agent 只有 no-op 为 1。
- **射击范围**（SMAC 默认 6）小于 **视野范围**（默认 9），所以 agent 常需要先 **move** 进入射程再 **attack**，体现“移动+开火”的微操。

---

## 4. 状态与观测空间

### 4.1 两个概念

- **observation（obs）**：每个 agent **局部、不完全** 的观测，只包含「视野内」的信息，用于 **去中心化决策**（每个 agent 只用自己的 obs 选动作）。
- **state**：**全局** 信息，包含地图上所有单位等；在本项目中只用于 **中心化训练**（如 QMIX 的 mixer 用 state 混合各 agent 的 Q），**不**给单个 agent 做决策。

### 4.2 观测（observation）— 每个 agent 的局部向量

- **来源**：SMAC 在 **以该单位为中心、视野半径（sight range = 9）** 的圆内收集信息；视野外的己方/敌方单位 **不会** 出现在该 agent 的 obs 里（因此是**部分可观测**）。
- **内容**（根据 SMAC 文档与常见实现，具体维度以 `get_env_info()["obs_shape"]` 为准）：
  - 对 **视野内每个己方/敌方单位** 的一串特征（可配置，如 `obs_all_health`、`obs_own_health` 等）：
    - **distance**：与该单位的距离；
    - **relative_x, relative_y**：相对坐标；
    - **health**：生命值；
    - **shield**：护盾（神族单位特有，先扣盾再扣血）；
    - **unit_type**：单位类型（2s3z 中区分 Stalker / Zealot 等）。
  - 可选：己方单位**上一拍动作**（`obs_last_action`）、**地形**（路径/高度）等，由 `env_args` 里 `obs_*` 开关控制。
- **物理含义**：agent 只知道“我周围谁在、谁血少、谁是什么兵种”，不知道视野外队友是否还活着、敌人在哪，需要靠策略与协作（如集火、走位）来赢。

本项目在 `config/envs/sc2.yaml` 中与观测相关的部分示例：`obs_all_health: True`、`obs_own_health: True`、`obs_last_action: False` 等，会直接影响 obs 的维度和内容。

### 4.3 全局状态（state）— 用于中心化训练

- **内容**（SMAC 文档）：所有单位的**相对地图中心的坐标** + 与 obs 中类似的**单位特征**（血量、护盾、类型等）；以及己方单位的 **energy**（如 Medivac）/ **cooldown**（攻击冷却）；以及**所有 agent 的上一拍动作**（若 `state_last_action: True`）。
- **物理含义**：相当于“上帝视角”的战场摘要，用于 mixer/critic 等做联合价值估计，**不**暴露给单个 agent 的策略网络。
- 维度由 `env.get_env_info()["state_shape"]` 给出，在 `run.py` 里写入 `args.state_shape`，供 QMIX 的 `QMixer` 等使用。

### 4.4 与代码的对应

- `run.py`：用 `env_info["obs_shape"]`、`env_info["state_shape"]` 定义 buffer 的 `scheme["obs"]`、`scheme["state"]`。
- `episode_runner` 每步收集：`get_obs()` → 列表，长度为 n_agents；`get_state()` → 一个全局向量。
- 若配置了 `obs_agent_id` / `obs_last_action`，是在 **MAC（如 BasicMAC）** 里把 agent id、上一拍动作 one-hot 等 **拼到** 从 env 拿到的 obs 后面，不改变 SMAC 本身返回的 obs 内容，只扩展输入特征。

### 4.5 兵种需要区分吗？攻击有差异吗？

**需要区分，且攻击/属性有差异。** 2s3z 里两种单位在引擎里的设定大致是：

| 单位 | 类型 | 攻击方式 | 大致特点（游戏内） |
|------|------|----------|--------------------|
| **Stalker（追猎）** | 远程 | 对单目标射击 | 射程较远、有护盾、血较少，适合边退边打（kiting） |
| **Zealot（狂热者）** | 近战 | 贴脸挥砍 | 血/盾较厚、必须靠近才能打，适合顶前排、集火 |

SMAC 的观测里对**视野内每个单位**都带 **unit_type**（以及 health、shield 等），所以网络能区分“这个友军/敌军是 Stalker 还是 Zealot”。  
**攻击差异**由游戏引擎实现：你下 `attack[enemy_id]` 后，引擎按该单位的真实射程、伤害、攻速等结算，不同兵种造成的伤害和可攻击距离不同。  
因此：**兵种在观测里已被区分（unit_type），在环境动力学里也有不同攻击/移动特性**；算法不需要自己再“手动区分兵种”，只要学会利用 obs 里的类型信息即可。

---

## 5. 奖励

- **稀疏**（`reward_sparse: True`）：仅在一局结束时 +1（赢）/ -1（输）。
- **稠密**（本项目默认，`reward_sparse: False`）：在 `config/envs/sc2.yaml` 中可配置：
  - 对敌方/己方造成伤害、击杀敌方/己方单位给予正/负 reward；
  - `reward_win` / `reward_defeat`：终局胜负的额外奖励；
  - `reward_scale` / `reward_scale_rate`：缩放，便于学习。
- 本仓库要求 **common_reward=True**（SMAC 只支持共同奖励），即所有 agent 共享同一个标量 reward，用于 QMIX 等算法。

---

## 6. 2s3z 小结表

| 项目       | 2s3z 含义 |
|------------|-----------|
| 己方单位   | 2 Stalker + 3 Zealot，共 5 个 → **n_agents = 5** |
| 敌方单位   | 2 Stalker + 3 Zealot，共 5 个 |
| 任务类型   | 对称、异质（两种兵种），合作微操 |
| 动作数     | 4 移动 + 5 攻击 + stop + no-op → **n_actions = 11**（以 env_info 为准） |
| 观测       | 每 agent 一维向量，仅视野内单位信息，**部分可观测** |
| 状态       | 一维全局向量，**仅训练时用于 mixer/critic** |
| 步数上限   | 每局最多 120 步（SMAC map 里 `limit: 120`） |
| 胜负判定   | 先全灭对方则胜；己方全灭或超时则负 |

---

## 7. QMIX 的策略网络：参数共享，不是“每个 agent 一个独立网络”

容易产生的误解：**“每个 agent 一个独立神经网络，各自学自己兵种的最优策略”**。

在本项目里（BasicMAC + QMIX）：

- **5 个 agent 共用同一套策略网络参数**（一个 `RNNAgent`，见 `BasicMAC._build_agents` 里只 `self.agent = agent_REGISTRY[...](...)` 一次）。  
  也就是说：**只有一个神经网络**，每个时间步被调用 5 次，每次输入**不同 agent 的 obs**，输出该 agent 的 Q 或动作。
- **兵种差异如何体现？**  
  - 每个 agent 的 **obs 不同**：包含自己的血量/护盾/相对位置、视野内友军和敌军的 **unit_type**、以及若开启 `obs_agent_id` 则还有“我是第几个 agent”的 one-hot。  
  - 同一套网络看到“当前我是谁、周围是谁、谁是什么兵种”后，可以学到**条件化**的策略：例如“当我的 obs 显示我是 Stalker 且敌人近身时多选移动”“当我是 Zealot 且敌人在射程内时选攻击”等。  
  所以**不是**“Stalker 一个网络、Zealot 另一个网络”，而是**一个网络 + 不同输入（obs）**，自然学到“对不同兵种、不同战况给出不同动作”，即你所说的“学习到对应兵种的最佳策略”的效果，但实现方式是**参数共享 + 观测区分兵种**。

总结：**微操** = 只做单位级的移动/攻击/停等即时控制；**兵种**在 obs 的 unit_type 和环境动力学里都有区分；**QMIX 这里**是**一个共享网络**根据各自 obs（含兵种信息）为每个 agent 选动作，从而在效果上学会不同兵种的最佳策略。

---

## 8. 代码调用链

- **环境创建**：`main.py` 合并配置 → `run.py` 的 `run_sequential` → `EpisodeRunner.__init__` 里 `register_smac()` 后 `env = env_REGISTRY["sc2"](**env_args, ...)` → `SMACWrapper(StarCraft2Env(map_name="2s3z", ...))`。
- **每步数据**：`EpisodeRunner.run()` 内：
  - `pre_transition_data`: `state` = `env.get_state()`，`avail_actions` = `env.get_avail_actions()`，`obs` = `env.get_obs()`；
  - `actions` = `mac.select_actions(...)`（每个 agent 基于自己的 obs 与 avail_actions 选一个动作 id）；
  - `reward, terminated, info` = `env.step(actions)`。
- **维度**：`n_agents`、`n_actions`、`state_shape`、`obs_shape`、`episode_limit` 均来自 `runner.get_env_info()`，即 SMAC 的 `get_env_info()`。

## 9. 训练收敛情况

执行

```shell
python src/main.py --config=qmix --env-config=sc2 with env_args.map_name="2s3z"
```

![image-20260303135032730](img/image-20260303135032730.png)