import os

import numpy as np
import torch as th


def maybe_log_interpretation(args, learner, test_batches, logger, t_env, final=False):
    if not getattr(args, "interpret_enable", False):
        return
    if learner is None or not hasattr(learner, "mixer") or learner.mixer is None:
        logger.console_logger.info("Interpretation logging skipped: learner has no mixer.")
        return
    if learner is None or not hasattr(learner, "mac"):
        logger.console_logger.info("Interpretation logging skipped: learner has no mac.")
        return
    if not test_batches:
        logger.console_logger.info("Interpretation logging skipped: no test batches.")
        return

    mixer = learner.mixer
    was_training = _agent_is_training(learner)

    try:
        grad_rows = []
        q_rows = []
        state_rows = []

        for batch in test_batches:
            if batch.device != args.device:
                batch.to(args.device)
            chosen_qs, states, mask = _chosen_action_qs(args, learner, batch)
            if chosen_qs is None:
                continue

            q_input = chosen_qs.detach().requires_grad_(True)
            q_tot = mixer(q_input, states)
            valid_q_tot = (q_tot * mask).sum()
            grads = th.autograd.grad(valid_q_tot, q_input, retain_graph=False, create_graph=False)[0]

            row_mask = mask.squeeze(-1).bool()
            if row_mask.any():
                grad_rows.append(grads.detach()[row_mask])
                q_rows.append(chosen_qs.detach()[row_mask])
                state_rows.append(states.detach()[row_mask])

        if not grad_rows:
            logger.console_logger.info("Interpretation logging skipped: no valid test transitions.")
            return

        grads = th.cat(grad_rows, dim=0)
        agent_qs = th.cat(q_rows, dim=0)
        states = th.cat(state_rows, dim=0)

        _log_gradient_stats(args, logger, grads, t_env)
        _log_mixer_specific_stats(args, logger, mixer, agent_qs, states, t_env)
        _save_edge_curves(args, mixer, t_env, final)

    finally:
        _restore_agent_mode(learner, was_training)


def _chosen_action_qs(args, learner, batch):
    if "actions" not in batch.scheme:
        return None, None, None

    max_t = int(batch.max_t_filled().item())
    if max_t <= 1:
        return None, None, None

    with th.no_grad():
        _set_agent_eval(learner)
        learner.mac.init_hidden(batch.batch_size)
        mac_out = []
        for t in range(max_t):
            mac_out.append(learner.mac.forward(batch, t=t, test_mode=True))
        mac_out = th.stack(mac_out, dim=1)

    actions = batch["actions"][:, :max_t - 1]
    chosen_qs = th.gather(mac_out[:, :max_t - 1], dim=3, index=actions).squeeze(3)
    states = batch["state"][:, :max_t - 1]

    mask = batch["filled"][:, :max_t - 1].float()
    terminated = batch["terminated"][:, :max_t - 1].float()
    mask[:, 1:] = mask[:, 1:] * (1 - terminated[:, :-1])
    return chosen_qs, states, mask


def _log_gradient_stats(args, logger, grads, t_env):
    logger.log_stat("interpret/monotone_grad_min", grads.min().item(), t_env)
    logger.log_stat("interpret/monotone_grad_mean", grads.mean().item(), t_env)

    agent_means = grads.mean(dim=0)
    logger.log_stat("credit/grad_agent_max", agent_means.max().item(), t_env)
    logger.log_stat("credit/grad_agent_min", agent_means.min().item(), t_env)
    logger.log_stat("credit/grad_agent_std", agent_means.std(unbiased=False).item(), t_env)
    logger.log_stat("credit/grad_agent_entropy", _normalized_entropy(agent_means), t_env)

    max_agents = min(getattr(args, "interpret_max_tb_agents", 5), grads.shape[1])
    for agent_id in range(max_agents):
        agent_grads = grads[:, agent_id]
        logger.log_stat("credit/agent_{}/grad_mean".format(agent_id), agent_grads.mean().item(), t_env)
        logger.log_stat("credit/agent_{}/grad_std".format(agent_id), agent_grads.std(unbiased=False).item(), t_env)
        logger.log_stat("credit/agent_{}/grad_max".format(agent_id), agent_grads.max().item(), t_env)


def _log_mixer_specific_stats(args, logger, mixer, agent_qs, states, t_env):
    mixer_name = getattr(args, "mixer", "")
    max_agents = min(getattr(args, "interpret_max_tb_agents", 5), agent_qs.shape[1])
    sample_limit = min(getattr(args, "interpret_probe_limit", 512), agent_qs.shape[0])
    agent_qs = agent_qs[:sample_limit]
    states = states[:sample_limit]

    if mixer_name == "vdn":
        for agent_id in range(max_agents):
            logger.log_stat("credit/agent_{}/vdn_weight".format(agent_id), 1.0, t_env)
        return

    if mixer_name == "qmix":
        _log_qmix_weight_stats(logger, mixer, states, t_env)
        return

    if mixer_name != "kan_qmix":
        return

    _log_kan_stats(args, logger, mixer, agent_qs, states, t_env)


def _log_qmix_weight_stats(logger, mixer, states, t_env):
    flat_states = states.reshape(-1, mixer.state_dim)

    with th.no_grad():
        if hasattr(mixer, "hyper_w1"):
            w1 = mixer.hyper_w1(flat_states)
            w2 = mixer.hyper_w2(flat_states)
            if getattr(mixer, "abs", True):
                w1 = mixer.pos_func(w1)
                w2 = mixer.pos_func(w2)
            logger.log_stat("interpret/qmix_w1_mean", w1.mean().item(), t_env)
            logger.log_stat("interpret/qmix_w_final_mean", w2.mean().item(), t_env)
        elif hasattr(mixer, "hyper_w_1"):
            w1 = mixer.hyper_w_1(flat_states)
            w_final = mixer.hyper_w_final(flat_states)
            if getattr(mixer, "abs", True):
                w1 = w1.abs()
                w_final = w_final.abs()
            logger.log_stat("interpret/qmix_w1_mean", w1.mean().item(), t_env)
            logger.log_stat("interpret/qmix_w_final_mean", w_final.mean().item(), t_env)


def _log_kan_stats(args, logger, mixer, agent_qs, states, t_env):
    max_agents = min(getattr(args, "interpret_max_tb_agents", 5), agent_qs.shape[1])
    flat_states = states.reshape(-1, mixer.state_dim)

    with th.no_grad():
        slopes = th.nn.functional.softplus(mixer.edges.raw_slopes, beta=mixer.edges.slope_beta)
        logger.log_stat("interpret/kan_slope_min", slopes.min().item(), t_env)
        logger.log_stat("interpret/kan_slope_mean", slopes.mean().item(), t_env)
        logger.log_stat("interpret/kan_slope_std", slopes.std(unbiased=False).item(), t_env)

        edge_vals = mixer.edges(agent_qs.reshape(-1, mixer.n_agents)) * mixer.edge_scale
        agent_edges = edge_vals.mean(dim=-1)
        for agent_id in range(max_agents):
            values = agent_edges[:, agent_id]
            logger.log_stat("credit/agent_{}/edge_mean".format(agent_id), values.mean().item(), t_env)
            logger.log_stat(
                "credit/agent_{}/edge_range".format(agent_id),
                (values.max() - values.min()).item(),
                t_env,
            )

        alpha = mixer._pos(mixer.hyper_alpha(flat_states).view(-1, mixer.n_agents, mixer.embed_dim))
        w = mixer._pos(mixer.hyper_w(flat_states))
        v = mixer.v(flat_states)
        logger.log_stat("interpret/alpha_mean", alpha.mean().item(), t_env)
        logger.log_stat("interpret/alpha_std", alpha.std(unbiased=False).item(), t_env)
        logger.log_stat("interpret/w_mean", w.mean().item(), t_env)
        logger.log_stat("interpret/w_std", w.std(unbiased=False).item(), t_env)
        logger.log_stat("interpret/v_mean", v.mean().item(), t_env)

        agent_alpha = alpha.mean(dim=(0, 2))
        for agent_id in range(max_agents):
            logger.log_stat("credit/agent_{}/alpha_mean".format(agent_id), agent_alpha[agent_id].item(), t_env)


def _save_edge_curves(args, mixer, t_env, final):
    if not getattr(args, "interpret_save_npz", True):
        return
    if not hasattr(mixer, "save_edge_curves"):
        return

    output_dir = os.path.join(args.local_results_path, "interpret", args.unique_token, "edge_curves")
    os.makedirs(output_dir, exist_ok=True)
    points = getattr(args, "interpret_curve_points", 201)
    mixer.save_edge_curves(os.path.join(output_dir, "t_{}.npz".format(t_env)), points=points)
    if final:
        mixer.save_edge_curves(os.path.join(output_dir, "final.npz"), points=points)


def _normalized_entropy(values):
    weights = values.clamp(min=0)
    total = weights.sum()
    if total.item() <= 0:
        return 0.0
    probs = weights / total
    entropy = -(probs * (probs + 1e-12).log()).sum()
    if values.numel() <= 1:
        return 0.0
    return float((entropy / np.log(values.numel())).item())


def _agent_is_training(learner):
    if hasattr(learner, "mac") and hasattr(learner.mac, "agent"):
        return learner.mac.agent.training
    return None


def _set_agent_eval(learner):
    if hasattr(learner, "mac") and hasattr(learner.mac, "agent"):
        learner.mac.agent.eval()


def _restore_agent_mode(learner, was_training):
    if was_training is None:
        return
    if hasattr(learner, "mac") and hasattr(learner.mac, "agent"):
        learner.mac.agent.train(was_training)
