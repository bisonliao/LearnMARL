"""
MADDPG PyTorch 训练脚本，与 train.py 一一对应。
使用 pettingzoo[mpe] 作为 MPE 环境，不再使用官方已过时的 multiagent-particle-envs。

渲染可视化（弹窗看 MPE）：
  python experiments/train_torch.py --display --load-dir <模型根目录> --scenario simple
  实际从 load-dir/<scenario>/ 加载（如 /tmp/policy/simple/）。可加 --eval-episodes N。

评测与胜负指标：
  - 协作场景（如 simple_spread）：总回报 episode_reward 越高越好。
  - 对抗场景（如 simple_tag）：good agents 回报越高越好（少被抓住），adversaries 回报越高越好（多抓住）。
  - TensorBoard 中 reward/episode_reward、reward/agent*_episode_reward 即上述指标。
"""
import argparse
import numpy as np
import time
import pickle
import os
from datetime import datetime

import torch
from torch.utils.tensorboard import SummaryWriter
from maddpg.common.tf_util_torch import get_device, load_state, save_state
from maddpg.trainer.maddpg_torch import MADDPGAgentTrainer


def parse_args():
    parser = argparse.ArgumentParser("Reinforcement Learning experiments for multiagent environments")
    # Environment
    parser.add_argument("--scenario", type=str, default="simple", help="name of the scenario (maps to pettingzoo MPE env)")
    parser.add_argument("--max-episode-len", type=int, default=25, help="maximum episode length")
    parser.add_argument("--num-episodes", type=int, default=200000, help="number of episodes")
    parser.add_argument("--num-adversaries", type=int, default=0, help="number of adversaries")
    parser.add_argument("--good-policy", type=str, default="maddpg", help="policy for good agents")
    parser.add_argument("--adv-policy", type=str, default="maddpg", help="policy of adversaries")
    # Core training parameters
    parser.add_argument("--lr", type=float, default=1e-2, help="learning rate for Adam optimizer")
    parser.add_argument("--gamma", type=float, default=0.95, help="discount factor")
    parser.add_argument("--batch-size", type=int, default=1024, help="number of episodes to optimize at the same time")
    parser.add_argument("--num-units", type=int, default=64, help="number of units in the mlp")
    # Checkpointing
    parser.add_argument("--exp-name", type=str, default=None, help="name of the experiment")
    parser.add_argument("--save-dir", type=str, default="../chkpt/",
                        help="根目录，实际保存路径为 save-dir/<scenario>/，多场景互不覆盖")
    parser.add_argument("--save-rate", type=int, default=1000, help="save model once every time this many episodes are completed")
    parser.add_argument("--load-dir", type=str, default="",
                        help="根目录，实际加载路径为 load-dir/<scenario>/（默认与 save-dir 一致）")
    # Evaluation / 渲染与评测
    parser.add_argument("--restore", action="store_true", default=False)
    parser.add_argument("--display", action="store_true", default=False,
                        help="渲染可视化：弹窗显示 MPE 环境，需配合 --load-dir 加载已训练策略")
    parser.add_argument("--eval-episodes", type=int, default=10,
                        help="仅在与 --display 同时使用时生效：跑满该数量 episode 后退出并打印评测回报（0=不限制）")
    parser.add_argument("--benchmark", action="store_true", default=False)
    parser.add_argument("--benchmark-iters", type=int, default=100000, help="number of iterations run for benchmarking")
    parser.add_argument("--benchmark-dir", type=str, default="./benchmark_files/", help="directory where benchmark data is saved")
    parser.add_argument("--plots-dir", type=str, default="./learning_curves/", help="directory where plot data is saved")
    parser.add_argument("--seed", type=int, default=0,
                        help="当前未传入 env.reset()，与官方 train.py 一致以保证布局多样；保留参数供后续扩展")
    parser.add_argument("--no-cuda", action="store_true", default=False, help="disable CUDA")
    return parser.parse_args()


# pettingzoo MPE 场景名到模块的映射（使用 pettingzoo[mpe]，不用官方 MPE）
# simple/simple_spread 下每个 agent 动作空间为 Box(0, 1, (5,))：5 维对应
# [no_action, move_left, move_right, move_down, move_up]，连续时为这 5 个方向的“强度”（[0,1]），
# 环境内部会据此合成移动（如加权组合），离散时则为 5 选 1。
SCENARIO_TO_ENV = {
    "simple": "simple_spread_v3",
    "simple_spread": "simple_spread_v3",
    "simple_tag": "simple_tag_v3",
    "simple_adversary": "simple_adversary_v3",
    "simple_push": "simple_push_v3",
    "simple_reference": "simple_reference_v3",
    "simple_crypto": "simple_crypto_v3",
    "simple_speaker_listener": "simple_speaker_listener_v3",
    "simple_world_comm": "simple_world_comm_v3",
}


def make_env(scenario_name, arglist, benchmark=False):
    """使用 pettingzoo[mpe] 创建 parallel 环境，连续动作以配合 MADDPG。"""
    import importlib
    env_name = SCENARIO_TO_ENV.get(scenario_name, scenario_name)
    if not env_name.endswith("_v3"):
        env_name = env_name + "_v3"
    try:
        env_module = importlib.import_module(f"pettingzoo.mpe.{env_name}")
    except ImportError as e:
        raise ImportError("请安装 pettingzoo 与 MPE： pip install 'pettingzoo[mpe]'") from e
    if hasattr(env_module, "parallel_env"):
        env = env_module.parallel_env(
            max_cycles=arglist.max_episode_len,
            continuous_actions=True,
            render_mode="human" if arglist.display else None,
        )
    else:
        env = env_module.env(
            max_cycles=arglist.max_episode_len,
            continuous_actions=True,
            render_mode="human" if arglist.display else None,
        )
    return env


def _get_agent_order(env):
    """Parallel env 首次 reset 后返回的 agents 顺序。"""
    obs_dict, _ = env.reset()
    return list(obs_dict.keys())


def get_trainers(env, agent_list, obs_shape_n, act_space_n, num_adversaries, arglist, device):
    trainers = []
    # MPE 中通常有两类智能体：对抗方(adversaries)与协作方(good agents)，可配置不同策略。
    # 第一类用 --adv-policy（如 maddpg/ddpg），第二类用 --good-policy，故分两段创建。
    for i in range(num_adversaries): # 前 num_adversaries 个智能体（对抗方）
        trainers.append(
            MADDPGAgentTrainer(
                "agent_%d" % i,
                None,
                obs_shape_n,
                act_space_n,
                i,
                arglist,
                local_q_func=(arglist.adv_policy == "ddpg"),
                device=device,
            )
        )
    for i in range(num_adversaries, len(agent_list)): # 其余智能体（协作方 / good agents）
        trainers.append(
            MADDPGAgentTrainer(
                "agent_%d" % i,
                None,
                obs_shape_n,
                act_space_n,
                i,
                arglist,
                local_q_func=(arglist.good_policy == "ddpg"),
                device=device,
            )
        )
    return trainers


def train(arglist):
    device = get_device(use_cuda=not arglist.no_cuda)

    # 保存/加载路径自动加上 scenario 子目录，多场景训练时互不覆盖
    save_dir = os.path.join(arglist.save_dir.rstrip(os.sep), arglist.scenario)
    load_dir = os.path.join(
        (arglist.load_dir if arglist.load_dir else arglist.save_dir).rstrip(os.sep),
        arglist.scenario,
    )

    # 创建环境（pettingzoo parallel_env）
    env = make_env(arglist.scenario, arglist, arglist.benchmark)
    if hasattr(env, "parallel_env"):
        # 若返回的是 raw_env，需要 parallel_env
        pass
    # 与官方 train.py 一致：不传 seed，保证每局初始布局多样（官方为 env.reset() 无参）
    obs_dict, _ = env.reset()
    agent_list = list(obs_dict.keys())
    n_agents = len(agent_list)
    obs_shape_n = []
    act_space_n = []
    for a in agent_list:
        obs_shape_n.append(env.observation_space(a).shape)
        act_space_n.append(env.action_space(a))

    num_adversaries = min(n_agents, arglist.num_adversaries)
    trainers = get_trainers(env, agent_list, obs_shape_n, act_space_n, num_adversaries, arglist, device)
    print("Using good policy {} and adv policy {}".format(arglist.good_policy, arglist.adv_policy))

    # 加载已保存状态（从 load_dir = 根目录/scenario 下加载）
    if arglist.display or arglist.restore or arglist.benchmark:
        print("Loading previous state from {}...".format(load_dir))
        ckpt = load_state(load_dir, map_location=device)
        # DDPG/MADDPG 中：p_net = Actor（策略网络，obs -> action），q_net = Critic（Q 网络，(obs,action) -> Q 值）
        if isinstance(ckpt, dict) and "trainers" in ckpt:
            for i, tr in enumerate(trainers):
                if i < len(ckpt["trainers"]):
                    state = ckpt["trainers"][i]
                    if hasattr(tr, "p_net") and "p_net" in state:
                        tr.p_net.load_state_dict(state["p_net"])
                        tr.target_p_net.load_state_dict(state["target_p_net"])
                        tr.q_net.load_state_dict(state["q_net"])
                        tr.target_q_net.load_state_dict(state["target_q_net"])
        else:
            for tr in trainers:
                if hasattr(tr, "p_net"):
                    tr.p_net.load_state_dict(ckpt.get("p_net", ckpt))
                    if "target_p_net" in ckpt:
                        tr.target_p_net.load_state_dict(ckpt["target_p_net"])
                    tr.q_net.load_state_dict(ckpt.get("q_net", ckpt))
                    if "target_q_net" in ckpt:
                        tr.target_q_net.load_state_dict(ckpt["target_q_net"])

    # TensorBoard：仅训练时写日志，评测（display/benchmark）不产生
    writer = None
    if not arglist.display and not arglist.benchmark:
        log_dir = os.path.join(
            "runs",
            "{}_{}".format(arglist.scenario, datetime.now().strftime("%Y%m%d_%H%M%S")),
        )
        writer = SummaryWriter(log_dir=log_dir)
        print("TensorBoard log_dir: {}".format(os.path.abspath(log_dir)))

    episode_rewards = [0.0]
    agent_rewards = [[0.0] for _ in range(n_agents)]
    final_ep_rewards = []
    final_ep_ag_rewards = []
    agent_info = [[[]]]
    obs_dict, _ = env.reset()
    obs_n = [np.asarray(obs_dict[a]) for a in agent_list]
    episode_step = 0
    train_step = 0
    t_start = time.time()

    print("Starting iterations...")
    while True:
        # 固定使用 agent_list 顺序
        action_n = [trainers[i].action(obs_n[i]) for i in range(n_agents)]
        action_dict = {agent_list[i]: action_n[i] for i in range(n_agents)}

        result = env.step(action_dict)
        next_obs_dict, rew_dict, term_dict, trunc_dict = result[0], result[1], result[2], result[3]
        info_dict = result[4] if len(result) > 4 else {}

        next_obs_n = [np.asarray(next_obs_dict.get(a, obs_n[i]), dtype=np.float32) for i, a in enumerate(agent_list)]
        rew_n = [float(rew_dict.get(a, 0.0)) for a in agent_list]
        done_n = [term_dict.get(a, False) or trunc_dict.get(a, False) for a in agent_list]

        episode_step += 1
        done = all(done_n) if done_n else False
        terminal = episode_step >= arglist.max_episode_len

        for i, agent in enumerate(trainers): #把经验写入replay buffer
            if i < len(obs_n) and i < len(next_obs_n):
                agent.experience(obs_n[i], action_n[i], rew_n[i], next_obs_n[i], done_n[i], terminal)
        obs_n = next_obs_n

        for i, rew in enumerate(rew_n):
            if i < len(episode_rewards):
                episode_rewards[-1] += rew
            if i < len(agent_rewards):
                agent_rewards[i][-1] += rew

        # 在重置前保存本回合的回报与长度，供后面 TensorBoard 上报（重置后会被覆盖）
        if done or terminal:
            _ep_rew_just_ended = episode_rewards[-1]
            _ep_len_just_ended = episode_step
            # display 模式下可选：跑满 --eval-episodes 后退出并打印评测指标
            if arglist.display and arglist.eval_episodes > 0 and len(episode_rewards) >= arglist.eval_episodes:
                n_ep = min(len(episode_rewards), arglist.eval_episodes)
                rews = episode_rewards[-n_ep:] if n_ep > 0 else []
                print("[Eval] {} episodes, mean episode reward: {:.2f}, std: {:.2f}".format(
                    n_ep, np.mean(rews), np.std(rews) if len(rews) > 1 else 0.0))
                if num_adversaries > 0 and agent_rewards:
                    for i in range(n_agents):
                        ar = agent_rewards[i][-n_ep:] if len(agent_rewards[i]) >= n_ep else agent_rewards[i]
                        if ar:
                            print("  agent{} mean reward: {:.2f}".format(i, np.mean(ar)))
                break

        if done or terminal:
            obs_dict, _ = env.reset()
            obs_n = [np.asarray(obs_dict[a]) for a in agent_list]
            episode_step = 0
            episode_rewards.append(0.0)
            for a in agent_rewards:
                a.append(0.0)
            agent_info.append([[]])

        train_step += 1

        if arglist.benchmark:
            if train_step > arglist.benchmark_iters and (done or terminal):
                os.makedirs(arglist.benchmark_dir, exist_ok=True)
                file_name = os.path.join(arglist.benchmark_dir, (arglist.exp_name or "benchmark") + ".pkl")
                with open(file_name, "wb") as fp:
                    pickle.dump(agent_info[:-1], fp)
                print("Finished benchmarking, saved to", file_name)
                break
            continue

        if arglist.display:
            time.sleep(0.1)
            continue

        update_results = []
        for agent in trainers:
            agent.preupdate()
        for agent in trainers:
            res = agent.update(trainers, train_step)
            if res is not None:
                update_results.append(res)

        # TensorBoard：汇总本次 step 的 DDPG 指标（多 agent 取平均），8～20 项（仅训练时有 writer）
        if update_results and writer is not None:
            agg = {}
            for k in update_results[0].keys():
                agg[k] = np.mean([r[k] for r in update_results])
            writer.add_scalar("loss/q_loss", agg["q_loss"], train_step)
            writer.add_scalar("loss/p_loss", agg["p_loss"], train_step)
            writer.add_scalar("loss/pg_loss", agg["pg_loss"], train_step)
            writer.add_scalar("loss/p_reg", agg["p_reg"], train_step)
            writer.add_scalar("q/mean_q", agg["mean_q"], train_step)
            writer.add_scalar("q/mean_target_q", agg["mean_target_q"], train_step)
            writer.add_scalar("q/mean_target_q_next", agg["mean_target_q_next"], train_step)
            writer.add_scalar("q/std_target_q", agg["std_target_q"], train_step)
            writer.add_scalar("reward/step_batch_reward", agg["mean_batch_rew"], train_step)
            writer.add_scalar("policy/action_entropy", agg["action_entropy"], train_step)
            writer.add_scalar("policy/action_std_mean", agg["action_std_mean"], train_step)
            writer.add_scalar("grad/q_grad_norm", agg["q_grad_norm"], train_step)
            writer.add_scalar("grad/p_grad_norm", agg["p_grad_norm"], train_step)
            if n_agents > 1:
                for i, r in enumerate(update_results):
                    writer.add_scalar("loss/q_loss_agent{}".format(i), r["q_loss"], train_step)
                    writer.add_scalar("policy/action_entropy_agent{}".format(i), r["action_entropy"], train_step)

        if terminal and writer is not None:
            # 使用重置前保存的“刚结束回合”的回报与长度（重置后 episode_step=0、episode_rewards[-1]=0）
            writer.add_scalar("reward/episode_reward", _ep_rew_just_ended, train_step)
            writer.add_scalar("env/episode_length", _ep_len_just_ended, train_step)
            if len(episode_rewards) >= 10:
                # 刚 append(0.0)，最近 10 个已结束回合为 episode_rewards[-11:-1]
                roll = np.mean(episode_rewards[-11:-1])
                writer.add_scalar("reward/episode_reward_roll10", roll, train_step)
            if num_adversaries > 0:
                for i in range(n_agents):
                    # 刚 append(0.0)，当前 agent 的上一回合回报在 agent_rewards[i][-2]
                    ar = agent_rewards[i][-2] if len(agent_rewards[i]) >= 2 else agent_rewards[i][-1]
                    writer.add_scalar("reward/agent{}_episode_reward".format(i), ar, train_step)

        if terminal and (len(episode_rewards) % arglist.save_rate == 0):
            save_state(
                save_dir,
                {
                    "trainers": [
                        {
                            "p_net": tr.p_net.state_dict(),
                            "target_p_net": tr.target_p_net.state_dict(),
                            "q_net": tr.q_net.state_dict(),
                            "target_q_net": tr.target_q_net.state_dict(),
                        }
                        for tr in trainers
                    ]
                },
            )
            if num_adversaries == 0:
                print(
                    "steps: {}, episodes: {}, mean episode reward: {}, time: {}".format(
                        train_step,
                        len(episode_rewards),
                        np.mean(episode_rewards[-arglist.save_rate :]),
                        round(time.time() - t_start, 3),
                    )
                )
            else:
                print(
                    "steps: {}, episodes: {}, mean episode reward: {}, agent episode reward: {}, time: {}".format(
                        train_step,
                        len(episode_rewards),
                        np.mean(episode_rewards[-arglist.save_rate :]),
                        [np.mean(rew[-arglist.save_rate :]) for rew in agent_rewards],
                        round(time.time() - t_start, 3),
                    )
                )
            t_start = time.time()
            mean_rew_save = np.mean(episode_rewards[-arglist.save_rate :])
            if writer is not None:
                writer.add_scalar("reward/episode_reward_mean_save_interval", mean_rew_save, train_step)
            final_ep_rewards.append(mean_rew_save)
            for rew in agent_rewards:
                final_ep_ag_rewards.append(np.mean(rew[-arglist.save_rate :]))

        if len(episode_rewards) > arglist.num_episodes:
            os.makedirs(arglist.plots_dir, exist_ok=True)
            exp_name = arglist.exp_name or "exp"
            rew_file_name = os.path.join(arglist.plots_dir, exp_name + "_rewards.pkl")
            with open(rew_file_name, "wb") as fp:
                pickle.dump(final_ep_rewards, fp)
            agrew_file_name = os.path.join(arglist.plots_dir, exp_name + "_agrewards.pkl")
            with open(agrew_file_name, "wb") as fp:
                pickle.dump(final_ep_ag_rewards, fp)
            print("...Finished total of {} episodes.".format(len(episode_rewards)))
            break

    if writer is not None:
        writer.close()
    if hasattr(env, "close"):
        env.close()


if __name__ == "__main__":
    arglist = parse_args()
    train(arglist)
