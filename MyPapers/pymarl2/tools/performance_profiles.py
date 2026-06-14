"""
绘制不同方法的 performance profile。

日志目录约定：
    results/tb_logs/<方法名>__<地图名>__seed=<随机种子>__<日期和时间>

有些历史目录名可能首尾带有单引号，本脚本只去掉这对外层单引号。

统计规则：
    对每个方法，遍历 results/tb_logs 下该方法的所有 TensorBoard run。
    对每个 run 读取 test_battle_won_mean。
    如果一轮训练中超过 MIN_POINTS_ABOVE 个点大于阈值 v，则认为该 run 达到了胜率 v。
    v 默认为 0.05, 0.10, ..., 1.00。

输出：
    results/figures/performance_profiles_summary.json
    results/figures/performance_profiles_test_battle_won_mean.svg
    results/figures/performance_profiles_test_battle_won_mean.pdf
"""

from __future__ import annotations

import json
import os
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


METHODS = ["kan_qmix_harder", "vdn"]
COLORS = [
    "#e41a1c",  # red
    "#ff7f00",  # orange
    "#ffd92f",  # yellow
    "#4daf4a",  # green
    "#377eb8",  # blue
    "#4b0082",  # indigo
    "#984ea3",  # violet
]

METRIC = "test_battle_won_mean"
MIN_POINTS_ABOVE = 5
THRESHOLDS = np.arange(0.05, 1.0001, 0.05)
SUMMARY_PATH = FIGURE_ROOT / "performance_profiles_summary.json"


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


def load_scalar_values(event_dir: Path, tag: str) -> np.ndarray:
    accumulator = EventAccumulator(str(event_dir))
    accumulator.Reload()
    scalars = accumulator.Scalars(tag)
    if not scalars:
        raise ValueError("no scalar data for tag '{}' in {}".format(tag, event_dir))

    steps = np.asarray([item.step for item in scalars], dtype=np.float64)
    values = np.asarray([item.value for item in scalars], dtype=np.float64)
    return values[np.argsort(steps)]


def collect_runs() -> Dict[str, List[Dict[str, object]]]:
    if not TB_LOG_ROOT.exists():
        raise FileNotFoundError("TensorBoard log root does not exist: {}".format(TB_LOG_ROOT))

    runs_by_method: Dict[str, List[Dict[str, object]]] = {method: [] for method in METHODS}
    for run_dir in sorted(path for path in TB_LOG_ROOT.iterdir() if path.is_dir()):
        parsed = parse_run_dir(run_dir.name)
        if parsed is None:
            continue

        method, map_name, seed, time_part = parsed
        if method not in runs_by_method:
            continue

        try:
            values = load_scalar_values(run_dir, METRIC)
        except Exception as exc:
            print("Skipping {}: {}".format(run_dir, exc))
            continue

        runs_by_method[method].append(
            {
                "path": str(run_dir),
                "map": map_name,
                "seed": seed,
                "time": time_part,
                "values": values,
            }
        )

    for method, runs in runs_by_method.items():
        if not runs:
            raise FileNotFoundError("no TensorBoard runs found for method '{}' under {}".format(method, TB_LOG_ROOT))

    return runs_by_method


def build_profiles(runs_by_method: Dict[str, List[Dict[str, object]]]) -> Dict[str, Dict[str, object]]:
    profiles: Dict[str, Dict[str, object]] = {}

    for method, runs in runs_by_method.items():
        fractions = []
        achieved_counts = []

        for threshold in THRESHOLDS:
            achieved = 0
            for run in runs:
                values = run["values"]
                assert isinstance(values, np.ndarray)
                if int(np.sum(values >= threshold)) >= MIN_POINTS_ABOVE:
                    achieved += 1

            achieved_counts.append(achieved)
            fractions.append(achieved / len(runs))

        profiles[method] = {
            "thresholds": THRESHOLDS.tolist(),
            "fractions": fractions,
            "achieved_counts": achieved_counts,
            "num_runs": len(runs),
            "runs": [
                {
                    "path": str(run["path"]),
                    "map": str(run["map"]),
                    "seed": int(run["seed"]),
                    "time": str(run["time"]),
                    "num_points": int(len(run["values"])),
                    "max_value": float(np.max(run["values"])),
                }
                for run in runs
            ],
            "min_points_above": MIN_POINTS_ABOVE,
            "metric": METRIC,
        }

    return profiles


def save_summary(profiles: Dict[str, Dict[str, object]]) -> None:
    FIGURE_ROOT.mkdir(parents=True, exist_ok=True)
    with SUMMARY_PATH.open("w", encoding="utf-8") as f:
        json.dump(profiles, f, ensure_ascii=False, indent=2)


def plot_profiles(profiles: Dict[str, Dict[str, object]]) -> None:
    FIGURE_ROOT.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    for idx, method in enumerate(METHODS):
        profile = profiles[method]
        thresholds = np.asarray(profile["thresholds"], dtype=np.float64)
        fractions = np.asarray(profile["fractions"], dtype=np.float64)
        color = COLORS[idx % len(COLORS)]
        label = "{} (n={})".format(method, profile["num_runs"])

        ax.plot(thresholds, fractions, color=color, linewidth=2.0, marker="o", markersize=3.5, label=label)

    ax.set_xlabel("Win rate threshold v")
    ax.set_ylabel("Fraction of Runs with win rate above v")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xticks(np.arange(0.0, 1.01, 0.1))
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False)
    fig.tight_layout()

    svg_path = FIGURE_ROOT / "performance_profiles_{}.svg".format(METRIC)
    pdf_path = FIGURE_ROOT / "performance_profiles_{}.pdf".format(METRIC)
    fig.savefig(svg_path, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    runs_by_method = collect_runs()
    profiles = build_profiles(runs_by_method)
    save_summary(profiles)
    plot_profiles(profiles)
    print("Saved summary to {}".format(SUMMARY_PATH))
    print("Saved figures to {}".format(FIGURE_ROOT))


if __name__ == "__main__":
    main()
