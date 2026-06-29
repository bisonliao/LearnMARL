"""
汇总多随机种子的 TensorBoard 评估结果，并输出均值曲线图。

日志目录约定：
    results/tb_logs/<方法名>__<地图名>__seed=<随机种子>__<日期和时间>

例如：
    results/tb_logs/kan_qmix_harder__5m_vs_6m__seed=42__2026-06-09_21-30-00

有些历史目录名可能首尾带有单引号，本脚本只会去掉这对外层单引号；
方法名和地图名本身使用严格全文匹配，不做下划线、省略字符等模糊匹配。

处理流程：
    1. 通过 METHODS 和 MAPS 指定需要统计的方法和地图。
    2. 对每个（方法，地图）组合，读取该组合下所有 seed 的 TensorBoard scalar。
    3. 当前统计指标为 test_battle_won_mean 和 test_return_mean。
    4. 不同 seed 的记录步数可能略有差异，因此先把每条曲线插值到所有 seed 的 step 并集上。
    5. 在每个 step 上计算跨 seed 的均值、样本标准差，以及 95% CI。
    6. 额外把每个方法的所有（地图，seed）run 合并，输出全场景均值曲线和 95% CI。

95% CI 当前采用常见的正态近似：
    mean +/- 1.96 * std / sqrt(n)

其中 std 是跨 seed 的样本标准差（ddof=1），n 是 seed 数量。
如果 seed 数量很少并希望更保守，可将 1.96 改为 t 分布对应的临界值；
例如 n=5 时，自由度为 4，双侧 95% 的系数约为 2.776。

输出：
    - 中间统计结果：
        results/figures/average_evaluation_summary.json
    - 矢量图：
        每个地图单独生成一张图，图中叠加多个方法的曲线。
        results/figures/<地图名>_test_battle_won_mean.svg/.pdf
        results/figures/<地图名>_test_return_mean.svg/.pdf
        results/figures/all_scenarios_test_battle_won_mean.svg/.pdf
        results/figures/all_scenarios_test_return_mean.svg/.pdf

关于横坐标点位并不完全对齐的情况下的处理方式：
- 先把某个 (方法, 地图) 组合下所有 seeds 的 runs的横坐标 step 取并集，得到一个更密、更长的统一横轴。
- 对每个 run，把它自己的曲线映射到这个统一横轴上。
- 如果某个统一 step 在这个 run 原本的两个已有点之间，就用两边点做线性插值。
"""

from __future__ import annotations

import json
import math
import os
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


REPO_ROOT = Path(__file__).resolve().parents[1]
TB_LOG_ROOT = REPO_ROOT / "results" / "tb_logs"
FIGURE_ROOT = REPO_ROOT / "results" / "figures"
os.environ.setdefault("MPLCONFIGDIR", str(Path("/tmp") / "matplotlib_pymarl2"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

METHODS = ["kan_qmix_harder", "qmix", "kan_qmix_2c_edge"] #, "vdn", "vmix", "iql"
#MAPS = ["5m_vs_6m", "2c_vs_64zg", "bane_vs_bane", "MMM2", "academy_3_vs_1_with_keeper"]#
MAPS = ["academy_3_vs_1_with_keeper"]
COLORS = [
    "#e41a1c",  # red
    "#ff7f00",  # orange
    "#ffd92f",  # yellow
    "#4daf4a",  # green
    "#377eb8",  # blue
    "#4b0082",  # indigo
    "#984ea3",  # violet
]

METRICS = ["test_battle_won_mean", "test_return_mean"]
SUMMARY_PATH = FIGURE_ROOT / "average_evaluation_summary.json"
ALL_SCENARIOS_KEY = "all_scenarios"


def strip_outer_quotes(name: str) -> str:
    return name[1:-1] if len(name) >= 2 and name.startswith("'") and name.endswith("'") else name


def parse_run_dir(dirname: str) -> Tuple[str, str, int, str] | None:
    clean = strip_outer_quotes(dirname)
    parts = clean.split("__")
    if len(parts) != 4:
        return None

    method, map_name, seed_part, time_part = parts
    if not seed_part.startswith("seed="):
        return None

    try:
        seed = int(seed_part.split("=", 1)[1])
    except ValueError:
        return None

    return method, map_name, seed, time_part


def load_scalar_series(event_dir: Path, tag: str) -> Tuple[np.ndarray, np.ndarray]:
    accumulator = EventAccumulator(str(event_dir))
    accumulator.Reload()
    scalars = accumulator.Scalars(tag)
    if not scalars:
        raise ValueError(f"no scalar data for tag '{tag}' in {event_dir}")

    steps = np.array([item.step for item in scalars], dtype=np.float64)
    values = np.array([item.value for item in scalars], dtype=np.float64)
    order = np.argsort(steps)
    return steps[order], values[order]


def align_series(series_by_run: Dict[object, Tuple[np.ndarray, np.ndarray]]) -> Tuple[np.ndarray, np.ndarray]:
    all_steps = sorted({float(step) for steps, _ in series_by_run.values() for step in steps})
    common_steps = np.array(all_steps, dtype=np.float64)

    aligned = []
    for _, (steps, values) in sorted(series_by_run.items()):
        aligned.append(np.interp(common_steps, steps, values))

    return common_steps, np.stack(aligned, axis=0)


def aggregate_metric(series_by_run: Dict[object, Tuple[np.ndarray, np.ndarray]]) -> Dict[str, object]:
    steps, aligned = align_series(series_by_run)
    mean = aligned.mean(axis=0)
    std = aligned.std(axis=0, ddof=1) if aligned.shape[0] > 1 else np.zeros_like(mean)
    ci95 = 1.96 * std / math.sqrt(aligned.shape[0]) if aligned.shape[0] > 0 else np.zeros_like(mean)

    return {
        "steps": steps.tolist(),
        "mean": mean.tolist(),
        "std": std.tolist(),
        "ci95": ci95.tolist(),
        "num_series": int(aligned.shape[0]),
    }


def collect_results() -> Dict[str, Dict[str, Dict[str, object]]]:
    run_dirs = [path for path in TB_LOG_ROOT.iterdir() if path.is_dir()]
    grouped: Dict[Tuple[str, str], Dict[int, Tuple[str, str]]] = defaultdict(dict)

    for run_dir in run_dirs:
        parsed = parse_run_dir(run_dir.name)
        if parsed is None:
            continue
        method, map_name, seed, _ = parsed
        key = (method, map_name)
        current = grouped[key].get(seed)
        if current is None or run_dir.name > current[0]:
            grouped[key][seed] = (run_dir.name, str(run_dir), map_name)

    results: Dict[str, Dict[str, Dict[str, object]]] = {}
    for method in METHODS:
        results[method] = {}
        all_scenarios_by_metric: Dict[str, Dict[Tuple[str, int], Tuple[np.ndarray, np.ndarray]]] = {
            metric: {} for metric in METRICS
        }
        for map_name in MAPS:
            key = (method, map_name)
            seed_dirs = grouped.get(key, {})
            if not seed_dirs:
                raise FileNotFoundError(f"no tensorboard runs found for ({method}, {map_name}) under {TB_LOG_ROOT}")

            per_metric: Dict[str, Dict[int, Tuple[np.ndarray, np.ndarray]]] = {
                metric: {} for metric in METRICS
            }
            for seed, (_, run_path, _) in sorted(seed_dirs.items()):
                event_dir = Path(run_path)
                for metric in METRICS:
                    per_metric[metric][seed] = load_scalar_series(event_dir, metric)

            results[method][map_name] = {
                metric: aggregate_metric(series_by_seed) for metric, series_by_seed in per_metric.items()
            }
            results[method][map_name]["seeds"] = sorted(seed_dirs.keys())

            for metric, series_by_seed in per_metric.items():
                for seed, series in series_by_seed.items():
                    all_scenarios_by_metric[metric][(map_name, seed)] = series

        results[method][ALL_SCENARIOS_KEY] = {
            metric: aggregate_metric(series_by_run)
            for metric, series_by_run in all_scenarios_by_metric.items()
        }
        results[method][ALL_SCENARIOS_KEY]["maps"] = list(MAPS)
        results[method][ALL_SCENARIOS_KEY]["runs"] = [
            {"map": map_name, "seed": seed}
            for map_name, seed in sorted(next(iter(all_scenarios_by_metric.values())).keys())
        ]

    return results


def save_summary(results: Dict[str, Dict[str, Dict[str, object]]]) -> None:
    FIGURE_ROOT.mkdir(parents=True, exist_ok=True)
    with SUMMARY_PATH.open("w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)


def plot_metric(results: Dict[str, Dict[str, Dict[str, object]]], metric: str) -> None:
    FIGURE_ROOT.mkdir(parents=True, exist_ok=True)

    for map_name in MAPS:
        fig, ax = plt.subplots(figsize=(7.2, 4.6))
        for idx, method in enumerate(METHODS):
            metric_data = results[method][map_name][metric]
            steps = np.asarray(metric_data["steps"], dtype=np.float64)
            mean = np.asarray(metric_data["mean"], dtype=np.float64)
            ci95 = np.asarray(metric_data["ci95"], dtype=np.float64)
            color = COLORS[idx % len(COLORS)]

            ax.plot(steps, mean, color=color, linewidth=2.0, label=method)
            ax.fill_between(steps, mean - ci95, mean + ci95, color=color, alpha=0.18, linewidth=0)

        ax.set_title(f"{metric} on {map_name}")
        ax.set_xlabel("t_env")
        ax.set_ylabel(metric)
        ax.grid(True, alpha=0.25)
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(FIGURE_ROOT / f"{map_name}_{metric}.svg", bbox_inches="tight")
        fig.savefig(FIGURE_ROOT / f"{map_name}_{metric}.pdf", bbox_inches="tight")
        plt.close(fig)


def plot_all_scenarios_metric(results: Dict[str, Dict[str, Dict[str, object]]], metric: str) -> None:
    FIGURE_ROOT.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    for idx, method in enumerate(METHODS):
        metric_data = results[method][ALL_SCENARIOS_KEY][metric]
        steps = np.asarray(metric_data["steps"], dtype=np.float64)
        mean = np.asarray(metric_data["mean"], dtype=np.float64)
        ci95 = np.asarray(metric_data["ci95"], dtype=np.float64)
        num_series = int(metric_data["num_series"])
        color = COLORS[idx % len(COLORS)]

        ax.plot(steps, mean, color=color, linewidth=2.0, label=f"{method} (n={num_series})")
        ax.fill_between(steps, mean - ci95, mean + ci95, color=color, alpha=0.18, linewidth=0)

    ax.set_title(f"{metric} across all scenarios")
    ax.set_xlabel("t_env")
    ax.set_ylabel(metric)
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIGURE_ROOT / f"{ALL_SCENARIOS_KEY}_{metric}.svg", bbox_inches="tight")
    fig.savefig(FIGURE_ROOT / f"{ALL_SCENARIOS_KEY}_{metric}.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    results = collect_results()
    save_summary(results)
    for metric in METRICS:
        plot_metric(results, metric)
        plot_all_scenarios_metric(results, metric)
    print(f"Saved summary to {SUMMARY_PATH}")
    print(f"Saved figures to {FIGURE_ROOT}")


if __name__ == "__main__":
    main()
