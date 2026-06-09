import os
from typing import Tuple

import numpy as np
import torch as th
import torch.nn as nn
import torch.nn.functional as F

from utils.th_utils import orthogonal_init_


def _positive(x, kind, eps=0.0, beta=1.0):
    if kind == "softplus":
        return F.softplus(x, beta=beta) + eps
    if kind == "quadratic":
        return 0.5 * x.pow(2) + eps
    if kind == "abs":
        return x.abs() + eps
    raise ValueError("Unknown KAN-QMIX positive function {}".format(kind))


class MonotonePWLEdges(nn.Module):
    """Monotone piecewise-linear edge functions phi_i,h(Q_i)."""

    def __init__(self, n_agents, embed_dim, grid_size, q_min, q_max, slope_beta, init_scale):
        super(MonotonePWLEdges, self).__init__()
        if grid_size < 3:
            raise ValueError("kan_grid_size must be >= 3")
        if q_max <= q_min:
            raise ValueError("kan_q_max must be larger than kan_q_min")

        self.n_agents = n_agents
        self.embed_dim = embed_dim
        self.grid_size = grid_size
        self.q_min = float(q_min)
        self.q_max = float(q_max)
        self.slope_beta = float(slope_beta)

        self.base = nn.Parameter(th.zeros(n_agents, embed_dim))
        self.raw_slopes = nn.Parameter(th.randn(n_agents, embed_dim, grid_size - 1) * init_scale)

    def knot_values(self):
        slopes = F.softplus(self.raw_slopes, beta=self.slope_beta)
        dx = (self.q_max - self.q_min) / (self.grid_size - 1)
        increments = slopes * dx
        left_value = self.base.unsqueeze(-1)
        values = th.cat([left_value, left_value + increments.cumsum(dim=-1)], dim=-1)
        return values - values.mean(dim=-1, keepdim=True)

    def forward(self, qvals):
        q = qvals.clamp(self.q_min, self.q_max)
        scaled = (q - self.q_min) / (self.q_max - self.q_min) * (self.grid_size - 1)
        left = th.floor(scaled).long().clamp(0, self.grid_size - 2)
        frac = (scaled - left.float()).unsqueeze(-1)

        values = self.knot_values()
        left_idx = left.unsqueeze(-1).expand(-1, -1, self.embed_dim).unsqueeze(-1)
        values = values.unsqueeze(0).expand(q.shape[0], -1, -1, -1)
        v0 = th.gather(values, 3, left_idx).squeeze(-1)
        v1 = th.gather(values, 3, left_idx + 1).squeeze(-1)
        return v0 * (1.0 - frac) + v1 * frac

    @th.no_grad()
    def min_slope(self):
        return float(F.softplus(self.raw_slopes, beta=self.slope_beta).min().item())

    @th.no_grad()
    def curves(self, points=201) -> Tuple[np.ndarray, np.ndarray]:
        q_grid = th.linspace(self.q_min, self.q_max, points, device=self.raw_slopes.device)
        q = q_grid[:, None].expand(points, self.n_agents)
        vals = self.forward(q).detach().cpu().numpy()
        return q_grid.cpu().numpy(), vals


class KANQMixer(nn.Module):
    """KAN-QMIX mixer with the same public forward interface as nmix.Mixer."""

    def __init__(self, args):
        super(KANQMixer, self).__init__()
        self.args = args
        self.n_agents = args.n_agents
        self.embed_dim = args.mixing_embed_dim
        self.state_dim = int(np.prod(args.state_shape))

        self.grid_size = getattr(args, "kan_grid_size", 17)
        self.q_min = getattr(args, "kan_q_min", -10.0)
        self.q_max = getattr(args, "kan_q_max", 10.0)
        self.slope_beta = getattr(args, "kan_slope_beta", 1.0)
        self.positive_func = getattr(args, "kan_positive_func", "softplus")
        self.positive_beta = getattr(args, "kan_positive_beta", 1.0)
        self.edge_scale = getattr(args, "kan_edge_scale", 0.05)
        self.gate_eps = getattr(args, "kan_gate_eps", 1e-4)

        edge_init_scale = getattr(args, "kan_edge_init_scale", 0.02)
        hypernet_embed = args.hypernet_embed

        self.edges = MonotonePWLEdges(
            self.n_agents,
            self.embed_dim,
            self.grid_size,
            self.q_min,
            self.q_max,
            self.slope_beta,
            edge_init_scale,
        )
        self.hyper_alpha = nn.Sequential(
            nn.Linear(self.state_dim, hypernet_embed),
            nn.ReLU(inplace=True),
            nn.Linear(hypernet_embed, self.n_agents * self.embed_dim),
        )
        self.hyper_b = nn.Linear(self.state_dim, self.embed_dim)
        self.hyper_w = nn.Sequential(
            nn.Linear(self.state_dim, hypernet_embed),
            nn.ReLU(inplace=True),
            nn.Linear(hypernet_embed, self.embed_dim),
        )
        self.v = nn.Sequential(
            nn.Linear(self.state_dim, self.embed_dim),
            nn.ReLU(inplace=True),
            nn.Linear(self.embed_dim, 1),
        )

        self._last_alpha_mean = 0.0
        self._last_w_mean = 0.0

        if getattr(args, "use_orthogonal", False):
            for m in self.modules():
                orthogonal_init_(m)

    def _pos(self, x):
        return _positive(x, self.positive_func, self.gate_eps, self.positive_beta)

    def forward(self, qvals, states):
        b, t, _ = qvals.size()
        qvals = qvals.reshape(b * t, self.n_agents)
        states = states.reshape(b * t, self.state_dim)

        edge_vals = self.edges(qvals) * self.edge_scale
        alpha = self._pos(self.hyper_alpha(states).view(-1, self.n_agents, self.embed_dim))
        hidden = F.elu((alpha * edge_vals).sum(dim=1) + self.hyper_b(states))

        w = self._pos(self.hyper_w(states)).view(-1, self.embed_dim, 1)
        y = th.bmm(hidden.unsqueeze(1), w) + self.v(states).view(-1, 1, 1)

        self._last_alpha_mean = float(alpha.detach().mean().item())
        self._last_w_mean = float(w.detach().mean().item())
        return y.view(b, t, -1)

    def monotonicity_probe(self, states, q_min=None, q_max=None):
        with th.enable_grad():
            b = min(states.shape[0], 16)
            q_min = self.q_min if q_min is None else q_min
            q_max = self.q_max if q_max is None else q_max
            s = states[:b].detach().unsqueeze(1).expand(-1, self.n_agents + 1, -1)
            s = s.reshape(b * (self.n_agents + 1), 1, self.state_dim)
            base = th.linspace(q_min, q_max, self.n_agents + 1, device=states.device)
            q = base.view(1, -1, 1).expand(b, -1, self.n_agents).clone()
            q = q.reshape(b * (self.n_agents + 1), 1, self.n_agents).requires_grad_(True)
            out = self.forward(q, s).sum()
            grad = th.autograd.grad(out, q, retain_graph=False, create_graph=False)[0]
        return {
            "monotone_grad_min": float(grad.min().item()),
            "monotone_grad_mean": float(grad.mean().item()),
            "kan_slope_min": self.edges.min_slope(),
            "alpha_mean": self._last_alpha_mean,
            "w_mean": self._last_w_mean,
        }

    @th.no_grad()
    def save_edge_curves(self, path, points=201):
        directory = os.path.dirname(path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        q_grid, vals = self.edges.curves(points)
        np.savez(path, q_grid=q_grid, edge_values=vals)
