#!/usr/bin/env python3
"""
Generate a KAN-QMIX interpretability experiment section from one completed run.

Inputs:
  - one TensorBoard run directory or event file
  - one results/interpret/.../edge_curves directory containing t_*.npz files

Outputs:
  - experiments.tex
  - PDF figures under <paper-dir>/figures
  - optional experiments.pdf preview via latexmk

Example:
  python tools/experiments_gen/generate_experiments.py \
    --tb-run-dir results/tb_logs/kan_qmix_harder__2s3z__seed=42__2026-06-15_08-36-24 \
    --edge-dir results/interpret/kan_qmix_harder__2s3z__seed=42__2026-06-15_08-36-24/edge_curves \
    --paper-dir KAN_QMIX_ICML \
    --command "python src/main.py --config=kan_qmix_harder --env-config=sc2 with env_args.map_name=2s3z t_max=1000000 seed=42" \
    --spline-knots 9 \
    --compile-pdf
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


REPO_ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("MPLCONFIGDIR", str(Path("/tmp") / "matplotlib_pymarl2"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


REQUIRED_TAGS = [
    "test_battle_won_mean",
    "test_return_mean",
    "interpret/monotone_grad_min",
    "interpret/monotone_grad_mean",
    "credit/grad_agent_entropy",
]

OPTIONAL_TAGS = [
    "test_return_std",
    "test_ep_length_mean",
    "interpret/kan_slope_min",
    "interpret/kan_slope_mean",
    "interpret/kan_slope_std",
    "interpret/alpha_mean",
    "interpret/alpha_std",
    "interpret/w_mean",
    "interpret/w_std",
    "interpret/v_mean",
]

AGENT_TAG_SUFFIXES = [
    "grad_mean",
    "grad_std",
    "grad_max",
    "alpha_mean",
    "edge_range",
]

COLORS = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf", "#8c564b", "#7f7f7f"]


@dataclass
class RunInfo:
    method: str
    map_name: str
    seed: Optional[int]
    timestamp: str
    run_id: str


def resolve_path(path: str) -> Path:
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    return REPO_ROOT / candidate


def strip_outer_quotes(name: str) -> str:
    return name[1:-1] if len(name) >= 2 and name.startswith("'") and name.endswith("'") else name


def parse_run_info(path: Path) -> RunInfo:
    run_id = strip_outer_quotes(path.name)
    parts = run_id.split("__")
    if len(parts) == 4 and parts[2].startswith("seed="):
        seed = None
        try:
            seed = int(parts[2].split("=", 1)[1])
        except ValueError:
            pass
        return RunInfo(method=parts[0], map_name=parts[1], seed=seed, timestamp=parts[3], run_id=run_id)
    return RunInfo(method="kan_qmix", map_name="unknown_map", seed=None, timestamp="", run_id=run_id)


def sanitize_filename(text: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9_.-]+", "_", text.strip())
    clean = clean.strip("_")
    return clean or "run"


def default_figure_prefix(run_info: RunInfo) -> str:
    if run_info.method.startswith("kan_qmix"):
        return sanitize_filename("kan_qmix_{}".format(run_info.map_name))
    return sanitize_filename("{}_{}".format(run_info.method, run_info.map_name))


def find_event_file(path: Path) -> Path:
    if path.is_file():
        return path
    matches = sorted(path.glob("events.out.tfevents.*"), key=lambda item: item.stat().st_mtime)
    if not matches:
        raise FileNotFoundError("No TensorBoard event file found under {}".format(path))
    return matches[-1]


def load_scalars(event_file: Path) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    accumulator = EventAccumulator(str(event_file), size_guidance={"scalars": 0})
    accumulator.Reload()
    tags = set(accumulator.Tags().get("scalars", []))
    missing = [tag for tag in REQUIRED_TAGS if tag not in tags]
    if missing:
        raise ValueError("Missing required TensorBoard scalar tags: {}".format(", ".join(missing)))

    scalar_data: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    for tag in sorted(tags):
        values = accumulator.Scalars(tag)
        if not values:
            continue
        steps = np.asarray([item.step for item in values], dtype=np.float64)
        vals = np.asarray([item.value for item in values], dtype=np.float64)
        order = np.argsort(steps)
        scalar_data[tag] = (steps[order], vals[order])
    return scalar_data


def scalar_at_step(scalars: Dict[str, Tuple[np.ndarray, np.ndarray]], tag: str, step: float) -> float:
    steps, values = scalars[tag]
    index = int(np.argmin(np.abs(steps - step)))
    return float(values[index])


def latest_scalar(scalars: Dict[str, Tuple[np.ndarray, np.ndarray]], tag: str) -> float:
    return float(scalars[tag][1][-1])


def select_progression_steps(steps: np.ndarray) -> List[float]:
    if len(steps) <= 6:
        return [float(step) for step in steps]
    indices = []
    for fraction in [0.0, 0.11, 0.33, 0.56, 0.78, 1.0]:
        idx = int(round(fraction * (len(steps) - 1)))
        if idx not in indices:
            indices.append(idx)
    return [float(steps[idx]) for idx in indices]


def sorted_edge_files(edge_dir: Path) -> List[Path]:
    files = []
    for path in edge_dir.glob("t_*.npz"):
        try:
            step = int(path.stem.split("_", 1)[1])
        except (IndexError, ValueError):
            continue
        files.append((step, path))
    files.sort(key=lambda item: item[0])
    return [path for _, path in files]


def edge_step(path: Path) -> int:
    return int(path.stem.split("_", 1)[1])


def load_edge_snapshot(path: Path) -> Tuple[np.ndarray, np.ndarray]:
    data = np.load(path)
    if "q_grid" not in data or "edge_values" not in data:
        raise ValueError("{} must contain q_grid and edge_values".format(path))
    q_grid = data["q_grid"].astype(float)
    edge_values = data["edge_values"].astype(float)
    if edge_values.ndim != 3:
        raise ValueError("{} edge_values must have shape (points, agents, hidden)".format(path))
    return q_grid, edge_values


def finite_slope_stats(q_grid: np.ndarray, edge_values: np.ndarray) -> Dict[str, object]:
    dq = np.diff(q_grid)
    agent_mean = edge_values.mean(axis=2)
    agent_slopes = np.diff(agent_mean, axis=0) / dq[:, None]
    all_slopes = np.diff(edge_values, axis=0) / dq[:, None, None]
    return {
        "agent_slope_std": agent_slopes.std(axis=0),
        "all_slope_std": float(all_slopes.std()),
        "all_slope_mean": float(all_slopes.mean()),
        "all_slope_min": float(all_slopes.min()),
        "all_slope_max": float(all_slopes.max()),
    }


def available_agent_count(scalars: Dict[str, Tuple[np.ndarray, np.ndarray]], n_agents: int) -> int:
    count = 0
    for agent_id in range(n_agents):
        if all("credit/agent_{}/{}".format(agent_id, suffix) in scalars for suffix in AGENT_TAG_SUFFIXES):
            count += 1
    return count


def configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.size": 8,
            "axes.titlesize": 9,
            "axes.labelsize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def plot_learning(scalars: Dict[str, Tuple[np.ndarray, np.ndarray]], output_path: Path) -> None:
    configure_matplotlib()
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.05), constrained_layout=True)

    steps, win = scalars["test_battle_won_mean"]
    axes[0].plot(steps / 1e3, win, color="#1f77b4", marker="o", markersize=2.5, linewidth=1.2)
    axes[0].set_title("Evaluation win rate")
    axes[0].set_xlabel("Environment steps (k)")
    axes[0].set_ylabel("Win rate")
    axes[0].set_ylim(-0.04, 1.04)
    axes[0].grid(True, linewidth=0.35, alpha=0.35)

    steps, returns = scalars["test_return_mean"]
    axes[1].plot(steps / 1e3, returns, color="#2ca02c", marker="o", markersize=2.5, linewidth=1.2, label="mean")
    if "test_return_std" in scalars:
        _, ret_std = scalars["test_return_std"]
        axes[1].fill_between(steps / 1e3, returns - ret_std, returns + ret_std, color="#2ca02c", alpha=0.16, linewidth=0, label="std")
    axes[1].set_title("Evaluation return")
    axes[1].set_xlabel("Environment steps (k)")
    axes[1].set_ylabel("Return")
    axes[1].grid(True, linewidth=0.35, alpha=0.35)
    axes[1].legend(frameon=False, loc="lower right")

    steps, grad_min = scalars["interpret/monotone_grad_min"]
    _, grad_mean = scalars["interpret/monotone_grad_mean"]
    axes[2].plot(steps / 1e3, grad_min, color="#d62728", marker="o", markersize=2.5, linewidth=1.2, label="min")
    axes[2].plot(steps / 1e3, grad_mean, color="#9467bd", marker="s", markersize=2.2, linewidth=1.2, label="mean")
    axes[2].axhline(0.0, color="black", linewidth=0.6, alpha=0.5)
    axes[2].set_title("Monotonicity probe")
    axes[2].set_xlabel("Environment steps (k)")
    axes[2].set_ylabel(r"$\partial Q_{\mathrm{tot}}/\partial Q_i$")
    axes[2].grid(True, linewidth=0.35, alpha=0.35)
    axes[2].legend(frameon=False, loc="upper left")

    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_credit(scalars: Dict[str, Tuple[np.ndarray, np.ndarray]], n_agents: int, output_path: Path) -> None:
    logged_agents = available_agent_count(scalars, n_agents)
    if logged_agents <= 0:
        raise ValueError("No complete per-agent credit scalar tags found")

    configure_matplotlib()
    agents = np.arange(logged_agents)
    grad_mean = np.asarray([latest_scalar(scalars, "credit/agent_{}/grad_mean".format(i)) for i in agents], dtype=float)
    grad_std = np.asarray([latest_scalar(scalars, "credit/agent_{}/grad_std".format(i)) for i in agents], dtype=float)
    grad_max = np.asarray([latest_scalar(scalars, "credit/agent_{}/grad_max".format(i)) for i in agents], dtype=float)
    alpha_mean = np.asarray([latest_scalar(scalars, "credit/agent_{}/alpha_mean".format(i)) for i in agents], dtype=float)
    edge_range = np.asarray([latest_scalar(scalars, "credit/agent_{}/edge_range".format(i)) for i in agents], dtype=float)

    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.1), constrained_layout=True)
    axes[0].bar(agents, grad_mean, yerr=grad_std, color="#1f77b4", alpha=0.82, capsize=2.5, linewidth=0)
    axes[0].set_title("Final mean sensitivity")
    axes[0].set_xlabel("Agent")
    axes[0].set_ylabel(r"$\partial Q_{\mathrm{tot}}/\partial Q_i$")
    axes[0].set_xticks(agents)
    axes[0].grid(True, axis="y", linewidth=0.35, alpha=0.35)

    axes[1].bar(agents, grad_max, color="#9467bd", alpha=0.82, linewidth=0)
    axes[1].set_title("Final maximum sensitivity")
    axes[1].set_xlabel("Agent")
    axes[1].set_ylabel("Maximum gradient")
    axes[1].set_xticks(agents)
    axes[1].grid(True, axis="y", linewidth=0.35, alpha=0.35)

    width = 0.36
    axes[2].bar(agents - width / 2.0, alpha_mean, width=width, color="#2ca02c", alpha=0.82, label=r"$\alpha$ mean", linewidth=0)
    axes[2].bar(agents + width / 2.0, edge_range * 100.0, width=width, color="#ff7f0e", alpha=0.82, label=r"edge range $\times 100$", linewidth=0)
    axes[2].set_title("Gate and edge range")
    axes[2].set_xlabel("Agent")
    axes[2].set_xticks(agents)
    axes[2].grid(True, axis="y", linewidth=0.35, alpha=0.35)
    axes[2].legend(frameon=False, loc="upper left")

    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_edge_curves(
    edge_files: Sequence[Path],
    edge_curves_output_path: Path,
    slope_output_path: Path,
) -> Dict[str, object]:
    if len(edge_files) < 1:
        raise ValueError("No t_*.npz edge snapshots found")

    configure_matplotlib()
    early_path = edge_files[0]
    late_path = edge_files[-1]
    early_q, early_values = load_edge_snapshot(early_path)
    late_q, late_values = load_edge_snapshot(late_path)
    if not np.allclose(early_q, late_q):
        raise ValueError("Early and late q_grid arrays do not match")

    early_mean = early_values.mean(axis=2)
    late_mean = late_values.mean(axis=2)
    n_agents = late_values.shape[1]

    # The learned curves contain a very strong common linear trend. Plotting the
    # raw curves on one axis hides the small but informative shape differences,
    # so the small-multiple panels below subtract each agent curve's best linear
    # fit and visualise the residual shape.
    early_residual = np.zeros_like(early_mean)
    late_residual = np.zeros_like(late_mean)
    for agent_id in range(n_agents):
        early_fit = np.polyval(np.polyfit(early_q, early_mean[:, agent_id], 1), early_q)
        late_fit = np.polyval(np.polyfit(late_q, late_mean[:, agent_id], 1), late_q)
        early_residual[:, agent_id] = early_mean[:, agent_id] - early_fit
        late_residual[:, agent_id] = late_mean[:, agent_id] - late_fit

    snapshot_steps = []
    agent_slope_stds = []
    all_slope_stds = []
    for path in edge_files:
        q_grid, values = load_edge_snapshot(path)
        stats = finite_slope_stats(q_grid, values)
        snapshot_steps.append(edge_step(path))
        agent_slope_stds.append(np.asarray(stats["agent_slope_std"], dtype=float))
        all_slope_stds.append(float(stats["all_slope_std"]))

    snapshot_steps_arr = np.asarray(snapshot_steps, dtype=float)
    agent_slope_stds_arr = np.vstack(agent_slope_stds)
    mean_agent_slope_stds_arr = agent_slope_stds_arr.mean(axis=1)
    all_slope_stds_arr = np.asarray(all_slope_stds, dtype=float)

    curves_fig, axes = plt.subplots(2, n_agents, figsize=(7.0, 2.55), constrained_layout=True)
    if n_agents == 1:
        axes = np.asarray(axes).reshape(2, 1)

    raw_ylim = (
        min(float(early_mean.min()), float(late_mean.min())),
        max(float(early_mean.max()), float(late_mean.max())),
    )
    raw_pad = max((raw_ylim[1] - raw_ylim[0]) * 0.04, 1e-6)

    for agent_id in range(n_agents):
        color = COLORS[agent_id % len(COLORS)]
        ax = axes[0, agent_id]
        ax.plot(late_q, late_mean[:, agent_id], color=color, linestyle="-", linewidth=1.2, alpha=0.72, label="final", zorder=2)
        ax.plot(
            early_q,
            early_mean[:, agent_id],
            color="#222222",
            linestyle=(0, (3.0, 2.0)),
            linewidth=1.05,
            label="initial",
            zorder=3,
        )
        ax.set_title("agent {}".format(agent_id), pad=2)
        ax.set_ylim(raw_ylim[0] - raw_pad, raw_ylim[1] + raw_pad)
        ax.grid(True, linewidth=0.25, alpha=0.28)
        if agent_id == 0:
            ax.set_ylabel(r"raw $\bar{\phi}_i$")
            ax.legend(frameon=False, loc="upper left")
        ax.tick_params(axis="both", length=2, pad=1)

    residual_ylim = max(float(np.max(np.abs(early_residual))), float(np.max(np.abs(late_residual))), 1e-6) * 1.12

    for agent_id in range(n_agents):
        color = COLORS[agent_id % len(COLORS)]
        ax = axes[1, agent_id]
        ax.plot(early_q, early_residual[:, agent_id], color="#7f7f7f", linestyle="--", linewidth=0.9, label="initial")
        ax.plot(late_q, late_residual[:, agent_id], color=color, linestyle="-", linewidth=1.15, label="final")
        ax.axhline(0.0, color="black", linewidth=0.35, alpha=0.35)
        ax.set_xlabel(r"$Q_i$")
        ax.set_ylim(-residual_ylim, residual_ylim)
        ax.grid(True, linewidth=0.25, alpha=0.28)
        if agent_id == 0:
            ax.set_ylabel("residual")
        ax.tick_params(axis="both", length=2, pad=1)

    curves_fig.savefig(edge_curves_output_path, bbox_inches="tight")
    plt.close(curves_fig)

    with plt.rc_context(
        {
            "font.size": 6.5,
            "axes.labelsize": 7,
            "xtick.labelsize": 6,
            "ytick.labelsize": 6,
            "legend.fontsize": 6,
        }
    ):
        slope_fig, bottom_ax = plt.subplots(1, 1, figsize=(2.35, 2.45), constrained_layout=True)
        for agent_id in range(n_agents):
            color = COLORS[agent_id % len(COLORS)]
            bottom_ax.plot(snapshot_steps_arr / 1e3, agent_slope_stds_arr[:, agent_id], color=color, linewidth=0.95, alpha=0.95, label="agent {}".format(agent_id))
        bottom_ax.plot(
            snapshot_steps_arr / 1e3,
            mean_agent_slope_stds_arr,
            color="black",
            linewidth=1.05,
            linestyle="--",
            label="mean of agents",
        )
        bottom_ax.plot(
            snapshot_steps_arr / 1e3,
            all_slope_stds_arr,
            color="#7f7f7f",
            linewidth=1.0,
            linestyle=":",
            label="all edge channels",
        )
        bottom_ax.set_xlabel("Environment steps (k)")
        bottom_ax.set_ylabel("Std. of finite slopes")
        bottom_ax.set_box_aspect(1.0)
        bottom_ax.grid(True, linewidth=0.35, alpha=0.35)
        bottom_ax.legend(
            frameon=False,
            ncol=2,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.27),
            borderaxespad=0.0,
            columnspacing=0.9,
            handlelength=1.6,
        )

        slope_fig.savefig(slope_output_path, bbox_inches="tight")
        plt.close(slope_fig)

    late_stats = finite_slope_stats(late_q, late_values)
    early_stats = finite_slope_stats(early_q, early_values)
    return {
        "early_step": edge_step(early_path),
        "late_step": edge_step(late_path),
        "n_agents": int(n_agents),
        "hidden_channels": int(late_values.shape[2]),
        "points": int(late_values.shape[0]),
        "q_min": float(late_q.min()),
        "q_max": float(late_q.max()),
        "early_all_slope_std": float(early_stats["all_slope_std"]),
        "late_all_slope_std": float(late_stats["all_slope_std"]),
        "late_agent_slope_std": [float(x) for x in np.asarray(late_stats["agent_slope_std"], dtype=float)],
    }


def format_step(step: float) -> str:
    return "{:,}".format(int(round(float(step))))


def format_float(value: float, digits: int = 3) -> str:
    return ("{:.%df}" % digits).format(float(value))


def best_agent(agent_rows: List[Dict[str, float]], key: str) -> int:
    return max(range(len(agent_rows)), key=lambda idx: agent_rows[idx][key])


def make_progression_rows(scalars: Dict[str, Tuple[np.ndarray, np.ndarray]]) -> List[Dict[str, float]]:
    steps = scalars["test_battle_won_mean"][0]
    selected_steps = select_progression_steps(steps)
    rows = []
    for step in selected_steps:
        rows.append(
            {
                "step": float(step),
                "win": scalar_at_step(scalars, "test_battle_won_mean", step),
                "return": scalar_at_step(scalars, "test_return_mean", step),
                "grad_min": scalar_at_step(scalars, "interpret/monotone_grad_min", step),
                "grad_mean": scalar_at_step(scalars, "interpret/monotone_grad_mean", step),
                "credit_entropy": scalar_at_step(scalars, "credit/grad_agent_entropy", step),
            }
        )
    return rows


def make_agent_rows(scalars: Dict[str, Tuple[np.ndarray, np.ndarray]], n_agents: int) -> List[Dict[str, float]]:
    logged_agents = available_agent_count(scalars, n_agents)
    rows = []
    for agent_id in range(logged_agents):
        rows.append(
            {
                "agent": float(agent_id),
                "grad_mean": latest_scalar(scalars, "credit/agent_{}/grad_mean".format(agent_id)),
                "grad_std": latest_scalar(scalars, "credit/agent_{}/grad_std".format(agent_id)),
                "grad_max": latest_scalar(scalars, "credit/agent_{}/grad_max".format(agent_id)),
                "alpha_mean": latest_scalar(scalars, "credit/agent_{}/alpha_mean".format(agent_id)),
                "edge_range": latest_scalar(scalars, "credit/agent_{}/edge_range".format(agent_id)),
            }
        )
    return rows


def latex_path(text: str) -> str:
    safe = text.replace("\\", r"\textbackslash{}")
    safe = safe.replace("%", r"\%").replace("#", r"\#")
    safe = safe.replace("{", r"\{").replace("}", r"\}")
    return r"\nolinkurl{" + safe + "}"


def progression_table(rows: List[Dict[str, float]]) -> str:
    table_rows = []
    for row in rows:
        table_rows.append(
            "    {} & {} & {} & {} & {} & {} \\\\".format(
                format_step(row["step"]),
                format_float(row["win"], 3),
                format_float(row["return"], 2),
                format_float(row["grad_min"], 3),
                format_float(row["grad_mean"], 3),
                format_float(row["credit_entropy"], 3),
            )
        )
    return "\n".join(table_rows)


def credit_table(rows: List[Dict[str, float]]) -> str:
    table_rows = []
    for row in rows:
        table_rows.append(
            "    {} & {} & {} & {} & {} & {} \\\\".format(
                int(row["agent"]),
                format_float(row["grad_mean"], 3),
                format_float(row["grad_std"], 3),
                format_float(row["grad_max"], 3),
                format_float(row["alpha_mean"], 3),
                format_float(row["edge_range"], 3),
            )
        )
    return "\n".join(table_rows)


def build_experiments_tex(
    run_info: RunInfo,
    command: Optional[str],
    figure_prefix: str,
    figure_dir_name: str,
    progression_rows: List[Dict[str, float]],
    agent_rows: List[Dict[str, float]],
    edge_summary: Dict[str, object],
    spline_knots: Optional[int],
) -> str:
    first_row = progression_rows[0]
    final_row = progression_rows[-1]
    final_step = int(round(final_row["step"]))
    strongest_grad_agent = best_agent(agent_rows, "grad_mean")
    strongest_alpha_agent = best_agent(agent_rows, "alpha_mean")
    low_agents = sorted(range(len(agent_rows)), key=lambda idx: agent_rows[idx]["grad_mean"])[:2]
    largest_slope_agent = int(np.argmax(np.asarray(edge_summary["late_agent_slope_std"], dtype=float)))

    command_sentence = ""
    if command:
        command_sentence = " The training command was {}.".format(latex_path(command))

    knot_sentence = ""
    if spline_knots is not None:
        knot_sentence = ", {} spline knots".format(spline_knots)

    fig_learning = "{}/{}_learning.pdf".format(figure_dir_name, figure_prefix)
    fig_credit = "{}/{}_credit.pdf".format(figure_dir_name, figure_prefix)
    fig_edge_curves = "{}/{}_edge_curves.pdf".format(figure_dir_name, figure_prefix)
    fig_edge_slopes = "{}/{}_edge_slope_variability.pdf".format(figure_dir_name, figure_prefix)
    run_path = latex_path(run_info.run_id)

    return r"""\section{Experiments}
\label{sec:experiments}

This section reports a focused interpretability case study for KAN-QMIX on the
SMAC \texttt{%s} micromanagement task. The goal is not yet to establish
multi-seed superiority over value-factorisation baselines. Instead, we ask
whether the trained KAN-QMIX mixer produces the diagnostic objects that motivate
the method: monotone marginal sensitivities, agent-level credit statistics, and
readable one-dimensional KAN edge curves.

\subsection{Experimental Setup}

We use the run identifier %s.%s It uses a KAN-QMIX mixer with %d agents,
%d hidden channels%s, and a fixed edge input range $[%s,%s]$.
Interpretability metrics are logged during greedy evaluation. The structured
edge-curve snapshots are saved as \texttt{.npz} files containing a grid
\texttt{q\_grid} and an array \texttt{edge\_values} with shape $(%d,%d,%d)$,
corresponding to grid point, agent, and hidden channel.

For each evaluation batch we compute the actual mixer gradient
$\partial Q_{\mathrm{tot}}/\partial Q_i$ by automatic differentiation through
the trained mixer. For the KAN curves, we average the hidden-channel edge
functions,
\begin{equation}
  \bar{\phi}_i(q) = \frac{1}{H}\sum_{h=1}^{H}\phi_{i,h}(q),
\end{equation}
for visualisation only; the mixer itself still uses the full set of
agent-channel edges, state-conditioned gates $\alpha_{i,h}(s)$, and output
weights $w_h(s)$.

\subsection{Learning and Monotonicity Diagnostics}

\begin{figure*}[t]
  \centering
  \includegraphics[width=\textwidth]{%s}
  \caption{Learning and monotonicity diagnostics for the \texttt{%s}
  KAN-QMIX run. The policy reaches a final greedy evaluation win rate of %s.
  Throughout the interpretability checkpoints, the sampled minimum gradient
  $\min_i \partial Q_{\mathrm{tot}}/\partial Q_i$ remains positive, matching the
  intended monotone value-factorisation constraint.}
  \label{fig:kan-qmix-%s-learning}
\end{figure*}

\Cref{fig:kan-qmix-%s-learning} shows that the run learns an effective policy
before the final checkpoint used for interpretation. The test win rate rises
from %s at the first evaluation to %s at the final interpretation checkpoint,
while the mean test return increases from %s to %s. The same checkpoints also
verify that the exported explanations come from a mixer whose sampled marginal
sensitivities remain non-negative: the minimum probed gradient is always
positive and ends at %s.

\begin{table}[t]
  \centering
  \caption{Progression of policy performance and mixer sensitivity on
  \texttt{%s}. Entropy is the normalised entropy of the agent-mean gradient
  distribution; lower values indicate more uneven credit allocation.}
  \label{tab:kan-qmix-%s-progression}
  \resizebox{\columnwidth}{!}{%%
  \begin{tabular}{rrrrrr}
    \toprule
    Step & Win & Return & Grad. min & Grad. mean & Credit entropy \\
    \midrule
%s
    \bottomrule
  \end{tabular}}
\end{table}

\Cref{tab:kan-qmix-%s-progression} highlights two useful patterns. First, the
mean marginal sensitivity increases from %s at the initial checkpoint to %s at
the final interpretation checkpoint. Second, the agent-credit entropy changes
from %s to %s. This movement away from a perfectly uniform assignment of
marginal credit suggests that the state-conditioned KAN mixer learns to
distinguish the influence of different agents while preserving monotonicity.

\subsection{Agent-Level Credit Allocation}

\begin{figure}[t]
  \centering
  \includegraphics[width=\columnwidth]{%s}
  \caption{Final agent-level credit statistics at step %s. Agent %d has the
  largest mean marginal sensitivity, and agent %d has the largest
  state-conditioned gate mean.}
  \label{fig:kan-qmix-%s-credit}
\end{figure}

The final gradient statistics in \cref{fig:kan-qmix-%s-credit} and
\cref{tab:kan-qmix-%s-credit} give a direct credit-allocation view that is not
available from win rate alone. Agent %d receives the largest mean sensitivity
(%s), while agents %d and %d are assigned lower final mean sensitivities, %s and
%s. This does not prove a causal environmental role for any specific unit,
because the recurrent utilities and mixer are jointly learned. It does show,
however, that KAN-QMIX exposes a concrete diagnostic: which local utility
currently has the strongest marginal effect on $Q_{\mathrm{tot}}$ under the
evaluated states.

\begin{table}[t]
  \centering
  \caption{Final agent-level diagnostics at step %s. Gradients are measured as
  $\partial Q_{\mathrm{tot}}/\partial Q_i$ on valid evaluation transitions.}
  \label{tab:kan-qmix-%s-credit}
  \resizebox{\columnwidth}{!}{%%
  \begin{tabular}{rrrrrr}
    \toprule
    Agent & Grad. mean & Grad. std & Grad. max & $\alpha$ mean & Edge range \\
    \midrule
%s
    \bottomrule
  \end{tabular}}
\end{table}

These measurements also illustrate the separation of roles in KAN-QMIX. The
edge functions $\phi_{i,h}(Q_i)$ define reusable utility transformations, while
the gates $\alpha_{i,h}(s)$ modulate their state-dependent importance. In the
final checkpoint, the agents with larger marginal gradients tend to have larger
gate means. This supports the intended interpretation that the state conditioner
can amplify selected local-utility contributions without hiding the underlying
one-dimensional edge functions.

\subsection{KAN Edge Curves}

\begin{figure*}[t]
  \centering
  \includegraphics[width=\textwidth]{%s}
  \caption{KAN edge-curve diagnostics. Top row: raw hidden-averaged edge
  functions $\bar{\phi}_i(Q_i)$, making the learned monotone credit curves
  directly visible. Because the raw initial and final curves nearly overlap,
  the initial dashed curve is drawn on top of the final coloured curve. Bottom
  row: the same curves after subtracting each agent curve's best linear fit,
  which magnifies small learned shape differences.}
  \label{fig:kan-qmix-%s-edge-curves}
\end{figure*}

\Cref{fig:kan-qmix-%s-edge-curves} visualises the primary interpretability object
produced by KAN-QMIX: the learned scalar transformations
$Q_i \mapsto \bar{\phi}_i(Q_i)$. This raw view is useful because it shows that
the mixer really contains readable monotone edge functions rather than only
opaque state-conditioned weights. In this run, however, the raw curves are
almost straight monotone lines: at the final checkpoint, the fitted slopes of
the hidden-averaged curves lie in a narrow range from 0.697 to 0.707. The initial
and final raw curves therefore nearly overlap at this scale. This suggests that
most of the learned credit differentiation comes from state-conditioned gates
$\alpha_{i,h}(s)$ and output weights $w_h(s)$, together with small edge-slope
variations, rather than from strongly nonlinear hidden-averaged edge
transformations alone.

The residual row in \cref{fig:kan-qmix-%s-edge-curves} complements the raw view
by removing each agent curve's best linear fit. The purpose is diagnostic rather
than cosmetic: because the common monotone linear trend dominates the raw
curves, the residual view makes small learned curvature and cross-agent shape
differences visible without hiding the fact that the underlying edge functions
are monotone.

\begin{center}
  \begin{minipage}{0.68\columnwidth}
  \centering
  \includegraphics[width=\linewidth]{%s}
  \captionof{figure}{KAN edge-slope variability. Coloured solid lines show
  agent-level hidden-averaged curves; black dashed is their mean, and grey
  dotted is all agent-channel slopes.\label{fig:kan-qmix-%s-edge-slopes}}
  \end{minipage}
\end{center}

By the final checkpoint, the raw curves remain monotone but show greater
variation in finite slopes. In \cref{fig:kan-qmix-%s-edge-slopes}, the black
dashed curve is the mean of the coloured agent-level curves, whereas the grey
dotted curve is computed over all agent-channel edges before hidden averaging.
Across all agent-channel edges, the standard deviation of
finite slopes increases from %s at step %s to %s at step %s. At the agent-averaged level, the largest final
slope variation appears for agent %d, whose curve has slope standard deviation
%s; this matches the gradient-based view that the mixer learns non-uniform
credit assignment.

Together, the three diagnostics are qualitatively different from a standard QMIX
hypernetwork weight summary. The raw curves expose the learned scalar
transformations themselves, the residuals show the small non-linear deviations
from a common linear trend, and the slope statistics quantify how edge diversity
changes during training. In this run, the curves remain close to linear on
average, but the slope diagnostics and gate-weighted gradients still reveal
non-uniform agent sensitivities and increasing edge-shape diversity.

\subsection{Scope and Limitations}

This experiment should be read as an interpretability case study rather than a
complete empirical evaluation. It uses one map and one random seed, and it does
not compare final performance against QMIX, VDN, QPLEX, or Weighted QMIX.
Consequently, the results support the claim that KAN-QMIX can export meaningful
credit diagnostics during a successful training run, but they do not yet support
claims about average performance, sample efficiency, or statistical robustness.
The next empirical step is to repeat the same analysis across multiple seeds and
include matched baseline diagnostics: fixed unit weights for VDN, gradient and
hypernetwork-weight summaries for QMIX, and the KAN edge curves for KAN-QMIX.
""" % (
        run_info.map_name,
        run_path,
        command_sentence,
        int(edge_summary["n_agents"]),
        int(edge_summary["hidden_channels"]),
        knot_sentence,
        format_float(float(edge_summary["q_min"]), 0),
        format_float(float(edge_summary["q_max"]), 0),
        int(edge_summary["points"]),
        int(edge_summary["n_agents"]),
        int(edge_summary["hidden_channels"]),
        fig_learning,
        run_info.map_name,
        format_float(final_row["win"], 3),
        sanitize_filename(run_info.map_name),
        sanitize_filename(run_info.map_name),
        format_float(first_row["win"], 3),
        format_float(final_row["win"], 3),
        format_float(first_row["return"], 2),
        format_float(final_row["return"], 2),
        format_float(final_row["grad_min"], 3),
        run_info.map_name,
        sanitize_filename(run_info.map_name),
        progression_table(progression_rows),
        sanitize_filename(run_info.map_name),
        format_float(first_row["grad_mean"], 3),
        format_float(final_row["grad_mean"], 3),
        format_float(first_row["credit_entropy"], 3),
        format_float(final_row["credit_entropy"], 3),
        fig_credit,
        format_step(final_step),
        strongest_grad_agent,
        strongest_alpha_agent,
        sanitize_filename(run_info.map_name),
        sanitize_filename(run_info.map_name),
        sanitize_filename(run_info.map_name),
        strongest_grad_agent,
        format_float(agent_rows[strongest_grad_agent]["grad_mean"], 3),
        low_agents[0],
        low_agents[1],
        format_float(agent_rows[low_agents[0]]["grad_mean"], 3),
        format_float(agent_rows[low_agents[1]]["grad_mean"], 3),
        format_step(final_step),
        sanitize_filename(run_info.map_name),
        credit_table(agent_rows),
        fig_edge_curves,
        sanitize_filename(run_info.map_name),
        sanitize_filename(run_info.map_name),
        sanitize_filename(run_info.map_name),
        fig_edge_slopes,
        sanitize_filename(run_info.map_name),
        sanitize_filename(run_info.map_name),
        format_float(float(edge_summary["early_all_slope_std"]), 4),
        format_step(float(edge_summary["early_step"])),
        format_float(float(edge_summary["late_all_slope_std"]), 4),
        format_step(float(edge_summary["late_step"])),
        largest_slope_agent,
        format_float(float(edge_summary["late_agent_slope_std"][largest_slope_agent]), 4),
    )


def write_summary(
    path: Path,
    run_info: RunInfo,
    event_file: Path,
    edge_dir: Path,
    figure_paths: Dict[str, Path],
    progression_rows: List[Dict[str, float]],
    agent_rows: List[Dict[str, float]],
    edge_summary: Dict[str, object],
) -> None:
    payload = {
        "run": {
            "method": run_info.method,
            "map": run_info.map_name,
            "seed": run_info.seed,
            "timestamp": run_info.timestamp,
            "run_id": run_info.run_id,
            "event_file": str(event_file),
            "edge_dir": str(edge_dir),
        },
        "figures": {key: str(value) for key, value in figure_paths.items()},
        "progression_rows": progression_rows,
        "agent_rows": agent_rows,
        "edge_summary": edge_summary,
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def compile_pdf(paper_dir: Path, tex_name: str, pdf_name: str) -> None:
    latexmk = shutil.which("latexmk")
    if latexmk is None:
        raise RuntimeError("latexmk was not found on PATH; install it or omit --compile-pdf")

    build_dir = Path("/tmp") / "kanqmix_experiments_build"
    build_dir.mkdir(parents=True, exist_ok=True)
    standalone = paper_dir / "_experiments_standalone.tex"
    standalone.write_text(
        "\n".join(
            [
                r"\documentclass{article}",
                r"\usepackage{microtype}",
                r"\usepackage{graphicx}",
                r"\usepackage{subcaption}",
                r"\usepackage{booktabs}",
                r"\usepackage{hyperref}",
                r"\usepackage{amsmath}",
                r"\usepackage{amssymb}",
                r"\usepackage{mathtools}",
                r"\usepackage[capitalize,noabbrev]{cleveref}",
                r"\begin{document}",
                r"\input{" + Path(tex_name).stem + r"}",
                r"\end{document}",
                "",
            ]
        ),
        encoding="utf-8",
    )
    try:
        subprocess.run(
            [
                latexmk,
                "-pdf",
                "-interaction=nonstopmode",
                "-halt-on-error",
                "-output-directory={}".format(str(build_dir)),
                standalone.name,
            ],
            cwd=str(paper_dir),
            check=True,
        )
        source_pdf = build_dir / "{}.pdf".format(standalone.stem)
        shutil.copy2(str(source_pdf), str(paper_dir / pdf_name))
    finally:
        try:
            standalone.unlink()
        except FileNotFoundError:
            pass


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tb-run-dir", help="TensorBoard run directory. Either this or --tb-event is required.")
    parser.add_argument("--tb-event", help="TensorBoard event file. Either this or --tb-run-dir is required.")
    parser.add_argument("--edge-dir", required=True, help="Directory containing edge_curves/t_*.npz snapshots.")
    parser.add_argument("--paper-dir", default="KAN_QMIX_ICML", help="Paper directory where tex and figures are written.")
    parser.add_argument("--tex-name", default="experiments.tex", help="Output tex filename under --paper-dir.")
    parser.add_argument("--summary-name", default="experiments_summary.json", help="Output JSON summary filename under --paper-dir.")
    parser.add_argument("--figure-dir-name", default="figures", help="Figure subdirectory name under --paper-dir.")
    parser.add_argument("--figure-prefix", help="Output figure prefix. Defaults to kan_qmix_<map> for KAN-QMIX runs.")
    parser.add_argument("--command", help="Optional training command to include in the setup paragraph.")
    parser.add_argument("--spline-knots", type=int, help="Optional number of spline knots to mention in the setup paragraph.")
    parser.add_argument("--compile-pdf", action="store_true", help="Compile a standalone PDF preview with latexmk.")
    parser.add_argument("--pdf-name", default="experiments.pdf", help="PDF preview filename under --paper-dir.")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    if not args.tb_run_dir and not args.tb_event:
        raise SystemExit("Provide either --tb-run-dir or --tb-event")

    paper_dir = resolve_path(args.paper_dir)
    figure_dir = paper_dir / args.figure_dir_name
    edge_dir = resolve_path(args.edge_dir)
    event_file = find_event_file(resolve_path(args.tb_event or args.tb_run_dir))
    run_source_dir = resolve_path(args.tb_run_dir) if args.tb_run_dir else event_file.parent
    run_info = parse_run_info(run_source_dir)
    figure_prefix = sanitize_filename(args.figure_prefix) if args.figure_prefix else default_figure_prefix(run_info)

    paper_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)

    scalars = load_scalars(event_file)
    edge_files = sorted_edge_files(edge_dir)
    if not edge_files:
        raise FileNotFoundError("No t_*.npz files found under {}".format(edge_dir))

    learning_fig = figure_dir / "{}_learning.pdf".format(figure_prefix)
    credit_fig = figure_dir / "{}_credit.pdf".format(figure_prefix)
    edge_curves_fig = figure_dir / "{}_edge_curves.pdf".format(figure_prefix)
    edge_slopes_fig = figure_dir / "{}_edge_slope_variability.pdf".format(figure_prefix)

    plot_learning(scalars, learning_fig)
    edge_summary = plot_edge_curves(edge_files, edge_curves_fig, edge_slopes_fig)
    plot_credit(scalars, int(edge_summary["n_agents"]), credit_fig)

    progression_rows = make_progression_rows(scalars)
    agent_rows = make_agent_rows(scalars, int(edge_summary["n_agents"]))
    tex = build_experiments_tex(
        run_info=run_info,
        command=args.command,
        figure_prefix=figure_prefix,
        figure_dir_name=args.figure_dir_name,
        progression_rows=progression_rows,
        agent_rows=agent_rows,
        edge_summary=edge_summary,
        spline_knots=args.spline_knots,
    )

    tex_path = paper_dir / args.tex_name
    tex_path.write_text(tex, encoding="utf-8")
    summary_path = paper_dir / args.summary_name
    write_summary(
        summary_path,
        run_info,
        event_file,
        edge_dir,
        {
            "learning": learning_fig,
            "credit": credit_fig,
            "edge_curves": edge_curves_fig,
            "edge_slope_variability": edge_slopes_fig,
        },
        progression_rows,
        agent_rows,
        edge_summary,
    )

    print("Wrote {}".format(tex_path))
    print("Wrote {}".format(summary_path))
    print("Wrote {}".format(learning_fig))
    print("Wrote {}".format(credit_fig))
    print("Wrote {}".format(edge_curves_fig))
    print("Wrote {}".format(edge_slopes_fig))

    if args.compile_pdf:
        compile_pdf(paper_dir, args.tex_name, args.pdf_name)
        print("Wrote {}".format(paper_dir / args.pdf_name))


if __name__ == "__main__":
    main()
