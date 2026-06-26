"""
按 testbed 分类绘制不同方法的 performance profile。

日志目录约定：
    results/tb_logs/<方法名>__<地图名>__seed=<随机种子>__<日期和时间>

有些历史目录名可能首尾带有单引号，本脚本只去掉这对外层单引号。

统计规则：
    对每个 testbed 和方法，遍历 results/tb_logs 下对应方法和地图的 TensorBoard run。
    对每个 run 读取 test_battle_won_mean。
    如果一轮训练中超过 MIN_POINTS_ABOVE 个点大于阈值 v，则认为该 run 达到了胜率 v。
    v 默认为 0.05, 0.10, ..., 1.00。

场景分类规则：
    - SC2/SMAC: 显式列在 SC2_MAPS 中的地图，例如 5m_vs_6m。
    - GFootball: 地图名前缀为 academy_ 或 11_vs_11_。
    - 未来新增 testbed 时，只需要在 TESTBED_RULES 中新增一条规则。
    - 未匹配的地图会归入 uncategorized，并在终端打印 warning。

输出：
    results/figures/performance_profiles_summary.json
    results/figures/performance_profiles_<testbed>_test_battle_won_mean.svg
    results/figures/performance_profiles_<testbed>_test_battle_won_mean.pdf
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


REPO_ROOT = Path(__file__).resolve().parents[1]
TB_LOG_ROOT = REPO_ROOT / "results" / "tb_logs"
FIGURE_ROOT = REPO_ROOT / "results" / "figures"
os.environ.setdefault("MPLCONFIGDIR", str(Path("/tmp") / "matplotlib_pymarl2"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


METHODS = ["kan_qmix_harder", "qmix", "vdn", "vmix", "iql"]

SC2_MAPS = (
    "5m_vs_6m",
    "2c_vs_64zg",
    "bane_vs_bane",
    "MMM2",
    "27m_vs_30m",
    "3s_vs_5z",
)


@dataclass(frozen=True)
class TestbedRule:
    name: str
    maps: Tuple[str, ...] = ()
    prefixes: Tuple[str, ...] = ()


TESTBED_RULES = (
    TestbedRule(name="sc2", maps=SC2_MAPS),
    TestbedRule(name="gfootball", prefixes=("academy_", "11_vs_11_")),
)

TESTBED_LABELS = {
    "sc2": "SC2",
    "gfootball": "GFootball",
    "uncategorized": "Uncategorized",
}
UNCATEGORIZED_TESTBED = "uncategorized"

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


def parse_run_dir(dirname: str) -> Optional[Tuple[str, str, int, str]]:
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


def classify_map(map_name: str) -> str:
    for rule in TESTBED_RULES:
        if map_name in rule.maps:
            return rule.name
        if any(map_name.startswith(prefix) for prefix in rule.prefixes):
            return rule.name
    return UNCATEGORIZED_TESTBED


def ordered_testbeds(testbeds: List[str]) -> List[str]:
    preferred_order = [rule.name for rule in TESTBED_RULES] + [UNCATEGORIZED_TESTBED]
    order_index = {name: idx for idx, name in enumerate(preferred_order)}
    return sorted(testbeds, key=lambda name: (order_index.get(name, len(order_index)), name))


def display_testbed(testbed: str) -> str:
    return TESTBED_LABELS.get(testbed, testbed)


def load_scalar_values(event_dir: Path, tag: str) -> np.ndarray:
    accumulator = EventAccumulator(str(event_dir))
    accumulator.Reload()
    scalars = accumulator.Scalars(tag)
    if not scalars:
        raise ValueError("no scalar data for tag '{}' in {}".format(tag, event_dir))

    steps = np.asarray([item.step for item in scalars], dtype=np.float64)
    values = np.asarray([item.value for item in scalars], dtype=np.float64)
    return values[np.argsort(steps)]


def collect_runs() -> Dict[str, Dict[str, List[Dict[str, object]]]]:
    if not TB_LOG_ROOT.exists():
        raise FileNotFoundError("TensorBoard log root does not exist: {}".format(TB_LOG_ROOT))

    runs_by_testbed: Dict[str, Dict[str, List[Dict[str, object]]]] = {}
    unclassified_maps = set()
    for run_dir in sorted(path for path in TB_LOG_ROOT.iterdir() if path.is_dir()):
        parsed = parse_run_dir(run_dir.name)
        if parsed is None:
            continue

        method, map_name, seed, time_part = parsed
        if method not in METHODS:
            continue

        testbed = classify_map(map_name)
        if testbed == UNCATEGORIZED_TESTBED:
            unclassified_maps.add(map_name)

        try:
            values = load_scalar_values(run_dir, METRIC)
        except Exception as exc:
            print("Skipping {}: {}".format(run_dir, exc))
            continue

        runs_by_method = runs_by_testbed.setdefault(testbed, {method_name: [] for method_name in METHODS})
        runs_by_method[method].append(
            {
                "path": str(run_dir),
                "map": map_name,
                "seed": seed,
                "time": time_part,
                "values": values,
            }
        )

    if not any(runs for runs_by_method in runs_by_testbed.values() for runs in runs_by_method.values()):
        raise FileNotFoundError("no TensorBoard runs found for methods {} under {}".format(METHODS, TB_LOG_ROOT))

    if unclassified_maps:
        print(
            "Warning: maps grouped as '{}': {}".format(
                UNCATEGORIZED_TESTBED,
                ", ".join(sorted(unclassified_maps)),
            )
        )

    for testbed in ordered_testbeds(list(runs_by_testbed.keys())):
        missing_methods = [method for method, runs in runs_by_testbed[testbed].items() if not runs]
        if missing_methods:
            print(
                "Warning: no {} runs found for methods: {}".format(
                    display_testbed(testbed),
                    ", ".join(missing_methods),
                )
            )

    return runs_by_testbed


def build_profiles(
    runs_by_testbed: Dict[str, Dict[str, List[Dict[str, object]]]]
) -> Dict[str, Dict[str, Dict[str, object]]]:
    profiles: Dict[str, Dict[str, Dict[str, object]]] = {}

    for testbed in ordered_testbeds(list(runs_by_testbed.keys())):
        profiles[testbed] = {}
        runs_by_method = runs_by_testbed[testbed]

        for method in METHODS:
            runs = runs_by_method.get(method, [])
            if not runs:
                continue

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

            profiles[testbed][method] = {
                "testbed": testbed,
                "thresholds": THRESHOLDS.tolist(),
                "fractions": fractions,
                "achieved_counts": achieved_counts,
                "num_runs": len(runs),
                "maps": sorted({str(run["map"]) for run in runs}),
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


def save_summary(profiles: Dict[str, Dict[str, Dict[str, object]]]) -> None:
    FIGURE_ROOT.mkdir(parents=True, exist_ok=True)
    with SUMMARY_PATH.open("w", encoding="utf-8") as f:
        json.dump(profiles, f, ensure_ascii=False, indent=2)


def profile_figure_path(testbed: str, suffix: str) -> Path:
    return FIGURE_ROOT / "performance_profiles_{}_{}.{}".format(testbed, METRIC, suffix)


def plot_profiles(profiles: Dict[str, Dict[str, Dict[str, object]]]) -> List[Path]:
    FIGURE_ROOT.mkdir(parents=True, exist_ok=True)

    output_paths = []
    for testbed in ordered_testbeds(list(profiles.keys())):
        method_profiles = profiles[testbed]
        if not method_profiles:
            continue

        fig, ax = plt.subplots(figsize=(7.2, 4.6))
        for idx, method in enumerate(METHODS):
            profile = method_profiles.get(method)
            if profile is None:
                continue

            thresholds = np.asarray(profile["thresholds"], dtype=np.float64)
            fractions = np.asarray(profile["fractions"], dtype=np.float64)
            color = COLORS[idx % len(COLORS)]
            label = "{} (n={})".format(method, profile["num_runs"])

            ax.plot(thresholds, fractions, color=color, linewidth=2.0, marker="o", markersize=3.5, label=label)

        ax.set_title("{} performance profile".format(display_testbed(testbed)))
        ax.set_xlabel("Win rate threshold v")
        ax.set_ylabel("Fraction of Runs with win rate above v")
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(-0.02, 1.02)
        ax.set_xticks(np.arange(0.0, 1.01, 0.1))
        ax.grid(True, alpha=0.25)
        ax.legend(frameon=False)
        fig.tight_layout()

        svg_path = profile_figure_path(testbed, "svg")
        pdf_path = profile_figure_path(testbed, "pdf")
        fig.savefig(svg_path, bbox_inches="tight")
        fig.savefig(pdf_path, bbox_inches="tight")
        plt.close(fig)
        output_paths.extend([svg_path, pdf_path])

    return output_paths


def main() -> None:
    runs_by_testbed = collect_runs()
    profiles = build_profiles(runs_by_testbed)
    save_summary(profiles)
    figure_paths = plot_profiles(profiles)
    print("Saved summary to {}".format(SUMMARY_PATH))
    for path in figure_paths:
        print("Saved figure to {}".format(path))


if __name__ == "__main__":
    main()
