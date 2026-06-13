import copy
from components.episode_buffer import EpisodeBatch
from modules.mixers.vdn import VDNMixer
from modules.mixers.qmix import QMixer
from utils.rl_utils import build_td_lambda_targets
from components.action_selectors import categorical_entropy
import torch as th
from torch.optim import Adam, RMSprop

"""
IAC and VDNs, this class should use ppo agents and ppo mac
"""

class PGLearner_v2:
    def __init__(self, mac, scheme, logger, args):
        self.args = args
        self.n_agents = args.n_agents
        self.n_actions = args.n_actions
        self.mac = mac
        self.logger = logger

        self.last_target_update_step = 0
        self.critic_training_steps = 0

        self.log_stats_t = -self.args.learner_log_interval - 1
        self.invalid_update_count = 0
        self.max_consecutive_invalid_updates = getattr(args, "max_consecutive_invalid_updates", 2)
        self.prob_eps = getattr(args, "policy_prob_eps", 1e-10)

        self.target_mac = copy.deepcopy(mac)
        self.params = list(self.mac.parameters())

        if args.mixer is not None:
            if args.mixer == "vdn":
                self.mixer = VDNMixer()
            elif args.mixer == "qmix":
                self.mixer = QMixer(args)
            else:
                raise ValueError("Mixer {} not recognised.".format(args.mixer))
            self.params += list(self.mixer.parameters())

        if self.args.optim == 'adam':
            self.optimiser = Adam(params=self.params, lr=args.lr)
        else:
            self.optimiser = RMSprop(params=self.params, lr=args.lr)

    def train(self, batch: EpisodeBatch, t_env: int, episode_num: int):
        if not self._parameters_are_finite():
            self._handle_invalid_update(t_env, "model parameters contain NaN/Inf before update")
            return

        # Get the relevant quantities
        rewards = batch["reward"][:, :-1]
        actions = batch["actions"][:, :]
        terminated = batch["terminated"][:, :-1].float()
        mask = batch["filled"][:, :-1].float()
        mask[:, 1:] = mask[:, 1:] * (1 - terminated[:, :-1])
        avail_actions = batch["avail_actions"][:, :]

        critic_mask = mask.clone()
        mask = mask.repeat(1, 1, self.n_agents).view(-1)
        mask_sum = mask.sum()
        if mask_sum.item() <= 0 or not self._is_finite(mask_sum):
            self._handle_invalid_update(t_env, "empty or non-finite training mask")
            return

        adv_data = self._calculate_advs(batch, rewards, terminated, actions, avail_actions,
                                        critic_mask)
        if adv_data is None:
            self._handle_invalid_update(t_env, self.last_invalid_update_reason)
            return
        advantages, td_error, targets_taken, log_pi_taken, entropy = adv_data

        pg_loss = - ((advantages.detach() * log_pi_taken) * mask).sum() / mask_sum
        vf_loss = ((td_error ** 2) * mask).sum() / mask_sum
        entropy[mask == 0] = 0
        entropy_loss = (entropy * mask).sum() / mask_sum

        coma_loss = pg_loss + self.args.vf_coef * vf_loss
        if self.args.ent_coef:
            coma_loss -= self.args.ent_coef * entropy_loss
        if not self._all_finite(pg_loss, vf_loss, entropy_loss, coma_loss):
            self._handle_invalid_update(t_env, "loss contains NaN/Inf")
            return

        # Optimise agents
        self.optimiser.zero_grad()
        coma_loss.backward()
        grad_norm = th.nn.utils.clip_grad_norm_(self.params, self.args.grad_norm_clip)
        if not self._is_finite(grad_norm) or not self._gradients_are_finite():
            self.optimiser.zero_grad()
            self._handle_invalid_update(t_env, "gradients contain NaN/Inf")
            return
        if not self._optimiser_state_is_finite():
            self.optimiser.zero_grad()
            self._handle_invalid_update(t_env, "optimiser state contains NaN/Inf")
            return

        param_backup = [p.detach().clone() for p in self.params]
        optimiser_state_backup = self._clone_optimiser_state()
        self.optimiser.step()
        if not self._parameters_are_finite() or not self._optimiser_state_is_finite():
            self._restore_parameters(param_backup)
            self._restore_optimiser_state(optimiser_state_backup)
            self.optimiser.zero_grad()
            self._handle_invalid_update(t_env, "optimiser step produced NaN/Inf state")
            return
        self._mark_valid_update(t_env)


        if t_env - self.log_stats_t >= self.args.learner_log_interval:
            mask_elems = mask_sum.item()
            self.logger.log_stat("critic_loss", ((td_error ** 2) * mask).sum().item() / mask_elems, t_env)
            self.logger.log_stat("td_error_abs", (td_error.abs() * mask).sum().item() / mask_elems, t_env)
            self.logger.log_stat("q_taken_mean", (targets_taken * mask).sum().item() / mask_elems, t_env)
            self.logger.log_stat("target_mean", ((targets_taken + advantages) * mask).sum().item() / mask_elems, t_env)
            self.logger.log_stat("pg_loss", - ((advantages.detach() * log_pi_taken) * mask).sum().item() / mask_elems, t_env)
            self.logger.log_stat("advantage_mean", (advantages * mask).sum().item() / mask_elems, t_env)
            self.logger.log_stat("coma_loss", coma_loss.item(), t_env)
            self.logger.log_stat("entropy_loss", entropy_loss.item(), t_env)
            self.logger.log_stat("agent_grad_norm", float(grad_norm), t_env)
            # self.logger.log_stat("pi_max", (pi.max(dim=1)[0] * mask).sum().item() / mask.sum().item(), t_env)
            self.log_stats_t = t_env

    def _calculate_advs(self, batch, rewards, terminated, actions, avail_actions, mask):
        mac_out = []
        q_outs = []
        # Roll out experiences
        self.mac.init_hidden(batch.batch_size)
        for t in range(batch.max_seq_length):
            agent_out, q_out = self.mac.forward(batch, t=t)
            mac_out.append(agent_out)
            q_outs.append(q_out)
        mac_out = th.stack(mac_out, dim=1)  # Concat over time
        q_outs = th.stack(q_outs, dim=1)  # Concat over time
        if not self._all_finite(mac_out, q_outs):
            self.last_invalid_update_reason = "network outputs contain NaN/Inf"
            return None

        # Mask out unavailable actions, renormalise (as in action selection)
        # mac_out[avail_actions == 0] = 0
        # mac_out = mac_out/(mac_out.sum(dim=-1, keepdim=True) + 1e-5)

        # Calculated baseline
        pi = mac_out[:, :-1]  #[bs, t, n_agents, n_actions]
        pi = self._normalise_available_probs(pi, avail_actions[:, :-1])
        pi_taken = th.gather(pi, dim=-1, index=actions[:, :-1]).squeeze(-1)    #[bs, t, n_agents]
        action_mask = mask.repeat(1, 1, self.n_agents)
        pi_taken[action_mask == 0] = 1.0
        pi_taken = pi_taken.clamp_min(self.prob_eps)
        log_pi_taken = th.log(pi_taken).reshape(-1)

        # Calculate entropy
        entropy = categorical_entropy(pi).reshape(-1)  #[bs, t, n_agents, 1]

        # Calculate q targets
        targets_taken = q_outs.squeeze(-1)   #[bs, t, n_agents]
        if self.args.mixer:
            targets_taken = self.mixer(targets_taken, batch["state"][:, :]) #[bs, t, 1]
        if not self._all_finite(targets_taken, log_pi_taken, entropy):
            self.last_invalid_update_reason = "advantage inputs contain NaN/Inf"
            return None

        # Calculate td-lambda targets
        targets = build_td_lambda_targets(rewards, terminated, mask, targets_taken, self.n_agents, self.args.gamma, self.args.td_lambda)

        advantages = targets - targets_taken[:, :-1]
        advantages = advantages.unsqueeze(2).repeat(1, 1, self.n_agents, 1).reshape(-1)

        td_error = targets_taken[:, :-1] - targets.detach()
        td_error = td_error.unsqueeze(2).repeat(1, 1, self.n_agents, 1).reshape(-1)
        if not self._all_finite(advantages, td_error, targets):
            self.last_invalid_update_reason = "advantages or TD targets contain NaN/Inf"
            return None


        return advantages, td_error, targets_taken[:, :-1].unsqueeze(2).repeat(1, 1, self.n_agents, 1).reshape(-1), log_pi_taken, entropy

    def _normalise_available_probs(self, probs, avail_actions):
        avail_actions = avail_actions.float()
        probs = probs.clamp_min(0.0) * avail_actions
        probs_sum = probs.sum(dim=-1, keepdim=True)
        avail_sum = avail_actions.sum(dim=-1, keepdim=True)
        uniform = avail_actions / avail_sum.clamp_min(1.0)
        first_action = th.zeros_like(uniform)
        first_action[..., 0] = 1.0
        uniform = th.where(avail_sum > 0, uniform, first_action)
        return th.where(probs_sum > self.prob_eps, probs / probs_sum.clamp_min(self.prob_eps), uniform)

    def _handle_invalid_update(self, t_env, reason):
        self.invalid_update_count += 1
        self.logger.console_logger.warning(
            "Skipping VMIX update at t_env {} because {} (consecutive invalid updates: {}/{})".format(
                t_env, reason, self.invalid_update_count, self.max_consecutive_invalid_updates))
        self.logger.log_stat("skipped_update", 1, t_env)
        self.logger.log_stat("consecutive_invalid_updates", self.invalid_update_count, t_env)
        if self.invalid_update_count > self.max_consecutive_invalid_updates:
            raise RuntimeError(
                "Stopping training after {} consecutive invalid VMIX updates. Last reason: {}".format(
                    self.invalid_update_count, reason))

    def _mark_valid_update(self, t_env):
        if self.invalid_update_count > 0:
            self.logger.log_stat("skipped_update", 0, t_env)
            self.logger.log_stat("consecutive_invalid_updates", 0, t_env)
        self.invalid_update_count = 0

    def _is_finite(self, tensor):
        return bool(th.isfinite(tensor).all().item())

    def _all_finite(self, *tensors):
        return all(self._is_finite(tensor) for tensor in tensors)

    def _parameters_are_finite(self):
        return all(self._is_finite(param) for param in self.params)

    def _gradients_are_finite(self):
        return all(param.grad is None or self._is_finite(param.grad) for param in self.params)

    def _optimiser_state_is_finite(self):
        for state in self.optimiser.state.values():
            for value in state.values():
                if th.is_tensor(value) and not self._is_finite(value):
                    return False
        return True

    def _clone_optimiser_state(self):
        state_backup = {}
        for param, state in self.optimiser.state.items():
            state_backup[param] = {}
            for key, value in state.items():
                if th.is_tensor(value):
                    state_backup[param][key] = value.detach().clone()
                else:
                    state_backup[param][key] = copy.deepcopy(value)
        return state_backup

    def _restore_parameters(self, param_backup):
        for param, backup in zip(self.params, param_backup):
            param.data.copy_(backup)

    def _restore_optimiser_state(self, state_backup):
        self.optimiser.state.clear()
        self.optimiser.state.update(state_backup)


    def cuda(self):
        self.mac.cuda()
        if self.args.mixer:
            self.mixer.cuda()

    def save_models(self, path):
        self.mac.save_models(path)
        if self.args.mixer:
            th.save(self.mixer.state_dict(), "{}/mixer.th".format(path))
        th.save(self.optimiser.state_dict(), "{}/opt.th".format(path))

    def load_models(self, path):
        self.mac.load_models(path)
        if self.args.mixer:
            self.mixer.load_state_dict(th.load("{}/mixer.th".format(path), map_location=lambda storage, loc: storage))
        self.optimiser.load_state_dict(th.load("{}/opt.th".format(path), map_location=lambda storage, loc: storage))
