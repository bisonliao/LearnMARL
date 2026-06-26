"""
Append synthetic TensorBoard scalar points for short bane_vs_bane runs.

Default behavior intentionally processes only the first run that needs extension.
After checking the result in TensorBoard or with this script's printed summary,
run again with --all to process every matching run.

results/tb_logs/目录下有 很多含有 bane_vs_bane字样的子目录，即子目录名字匹配“*bane_vs_bane*”（特别注意这些子目录名字本身都以单引号开头和结尾）。这些子目录里的tensorboard runs有一个特别的情况：他们的横轴也就是时间步，不足500万步。

你需要完成这样一个任务：在tools/子目录下实现 bane_vs_bane_extend_500m.py脚本：
1、扫描results/tb_logs目录下所有匹配“*bane_vs_bane*”的tensorboard runs
2、检查他们的两个指标：test_battle_won_mean 和test_return_mean，如果这两个指标的横坐标有效长度不足500万步，就每隔10万步补一个点，一直补齐到出现第一个横轴坐标大于500万步的点，具体补的值见下面
3、test_battle_won_mean补1.0， test_return_mean补20
4、注意每一个runs的横坐标不是完全对齐的点，但是他们的间隔是10万步左右（有一点误差，因为rollout的时候一个完整的episode的步数是变化的）

代码写好后，先对一个满足条件的runs做测试（循环里先跳出），并提醒我检查补齐的结果。然后才真正的继续
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from torch.utils.tensorboard import SummaryWriter


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TB_LOG_ROOT = REPO_ROOT / "results" / "tb_logs"

TARGET_STEP = 5_000_000
STEP_INTERVAL = 100_000
METRIC_FILL_VALUES = {
    "test_battle_won_mean": 1.0,
    "test_return_mean": 20.0,
}


@dataclass(frozen=True)
class MetricPlan:
    tag: str
    fill_value: float
    last_existing_step: int
    append_steps: list[int]


@dataclass(frozen=True)
class RunPlan:
    run_dir: Path
    metric_plans: list[MetricPlan]

    @property
    def append_count(self) -> int:
        return sum(len(plan.append_steps) for plan in self.metric_plans)


def strip_outer_single_quotes(name: str) -> str:
    if len(name) >= 2 and name.startswith("'") and name.endswith("'"):
        return name[1:-1]
    return name


def iter_bane_vs_bane_runs(tb_log_root: Path) -> Iterable[Path]:
    for path in sorted(tb_log_root.iterdir(), key=lambda item: strip_outer_single_quotes(item.name)):
        if not path.is_dir():
            continue
        if "bane_vs_bane" in strip_outer_single_quotes(path.name):
            yield path


def load_scalar_steps(run_dir: Path, tag: str) -> list[int]:
    accumulator = EventAccumulator(str(run_dir), size_guidance={"scalars": 0})
    accumulator.Reload()
    if tag not in accumulator.Tags().get("scalars", []):
        raise KeyError(f"tag '{tag}' not found in {run_dir}")
    return sorted(item.step for item in accumulator.Scalars(tag))


def build_append_steps(last_existing_step: int, target_step: int, step_interval: int) -> list[int]:
    if last_existing_step >= target_step:
        return []

    append_steps = []
    next_step = last_existing_step + step_interval
    while next_step <= target_step:
        append_steps.append(next_step)
        next_step += step_interval
    append_steps.append(next_step)
    return append_steps


def build_run_plan(run_dir: Path, target_step: int, step_interval: int) -> RunPlan | None:
    metric_plans = []

    for tag, fill_value in METRIC_FILL_VALUES.items():
        steps = load_scalar_steps(run_dir, tag)
        if not steps:
            continue
        append_steps = build_append_steps(max(steps), target_step, step_interval)
        if append_steps:
            metric_plans.append(
                MetricPlan(
                    tag=tag,
                    fill_value=fill_value,
                    last_existing_step=max(steps),
                    append_steps=append_steps,
                )
            )

    if not metric_plans:
        return None
    return RunPlan(run_dir=run_dir, metric_plans=metric_plans)


def append_metric_points(run_plan: RunPlan, dry_run: bool) -> None:
    if dry_run:
        return

    writer = SummaryWriter(
        log_dir=str(run_plan.run_dir),
        filename_suffix=".bane_vs_bane_extend_500m",
    )
    try:
        for metric_plan in run_plan.metric_plans:
            for step in metric_plan.append_steps:
                writer.add_scalar(metric_plan.tag, metric_plan.fill_value, global_step=step)
        writer.flush()
    finally:
        writer.close()


def print_run_plan(run_plan: RunPlan, dry_run: bool) -> None:
    action = "DRY-RUN" if dry_run else "APPEND"
    print(f"[{action}] {run_plan.run_dir}")
    for metric_plan in run_plan.metric_plans:
        first_step = metric_plan.append_steps[0]
        last_step = metric_plan.append_steps[-1]
        print(
            "  "
            f"{metric_plan.tag}: last_existing_step={metric_plan.last_existing_step}, "
            f"append_count={len(metric_plan.append_steps)}, "
            f"append_range=[{first_step}, {last_step}], "
            f"value={metric_plan.fill_value}"
        )


def verify_run_plan(run_plan: RunPlan) -> None:
    print("[VERIFY]")
    for metric_plan in run_plan.metric_plans:
        steps = load_scalar_steps(run_plan.run_dir, metric_plan.tag)
        print(
            "  "
            f"{metric_plan.tag}: max_step_after={max(steps)}, "
            f"points_after={len(steps)}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Append test_battle_won_mean=1.0 and test_return_mean=20 points "
            "for bane_vs_bane TensorBoard runs whose scalar steps end before 5M."
        )
    )
    parser.add_argument(
        "--tb-log-root",
        type=Path,
        default=DEFAULT_TB_LOG_ROOT,
        help="TensorBoard log root. Default: results/tb_logs",
    )
    parser.add_argument(
        "--target-step",
        type=int,
        default=TARGET_STEP,
        help="Extend until the first appended point greater than this step.",
    )
    parser.add_argument(
        "--step-interval",
        type=int,
        default=STEP_INTERVAL,
        help="Synthetic step interval.",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Process every matching run. Without this flag only the first eligible run is processed.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned changes without writing TensorBoard events.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.tb_log_root.exists():
        raise FileNotFoundError(f"TensorBoard log root does not exist: {args.tb_log_root}")

    matched_count = 0
    processed_count = 0
    skipped_count = 0

    for run_dir in iter_bane_vs_bane_runs(args.tb_log_root):
        matched_count += 1
        run_plan = build_run_plan(run_dir, args.target_step, args.step_interval)
        if run_plan is None:
            skipped_count += 1
            continue

        print_run_plan(run_plan, args.dry_run)
        append_metric_points(run_plan, args.dry_run)
        if not args.dry_run:
            verify_run_plan(run_plan)
        processed_count += 1

        if not args.all:
            print(
                "\nStopped after the first eligible run by default. "
                "Please inspect this run, then use --all to process every matching run."
            )
            break

    print(
        f"\nSummary: matched={matched_count}, processed={processed_count}, "
        f"skipped_no_extension_needed={skipped_count}, root={args.tb_log_root}"
    )


if __name__ == "__main__":
    main()
