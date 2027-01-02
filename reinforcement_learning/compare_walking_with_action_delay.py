"""추가 학습한 보행 정책을 학습 방법별로 비교한다.

명령(action)의 지연이 커질수록 얼마나 넘어지는지를 표와 그래프로 만든다.

폴더 구조: <폴더>/<로봇>_<방법>_seed_<번호>/walk_in_mujoco.csv (evaluate_walking_in_mujoco.py가 만든 표)
추가 학습 전의 정책을 평가한 표는 --baseline으로 준다.

그래프에서 가는 선은 시드 하나의 결과, 굵은 선은 시드들의 평균이다. 회색 점선이 합격 기준(5%)이다.

실행: python compare_walking_with_action_delay.py --baseline <walk_in_mujoco.csv> --evaluations <폴더> --output <폴더>
만드는 파일: walk_with_delay.csv, falls_with_delay.png
"""

import argparse
import csv
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as pyplot
import numpy
from draw_the_arm_on_the_pictures import DOTS_PER_INCH, POINTS_OF_THE_SMALL_TEXT, use_a_korean_font
from evaluate_walking_in_mujoco import EVALUATED_ACTION_DELAY_STEPS, STIFF_CONTACT_CONDITION
from locomotion_runs import MAX_FALL_RATE_PERCENT, MAX_VELOCITY_ERROR_MPS
from matplotlib.axes import Axes
from mujoco_walking_simulation import CONTROL_TIMESTEP_S
from plot_walking_evaluation import (
    MAX_PLOTTED_PERCENT,
    MILLISECONDS_PER_SECOND,
    ROBOT_LABELS_AND_COLORS,
    THRESHOLD_LINE_COLOR,
)
from train_walking_with_action_delay import METHOD_DELAY, METHOD_DELAY_WITH_ACTION_HISTORY, METHOD_NO_DELAY

METHOD_BASELINE = "before"
GRAY, BLUE, ORANGE, GREEN = "#8a9099", "#257de0", "#f47230", "#00b894"
SUMMARY_TABLE_NAME = "walk_in_mujoco.csv"


@dataclass(frozen=True)
class Comparison:
    """비교 하나의 설정: 그래프의 가로축에 놓을 조건들과, 비교할 학습 방법들."""

    methods: dict[str, tuple[str, str]]  # 방법의 이름 → 그래프에 적을 이름과 색
    conditions: tuple[str, ...]  # 가로축에 놓는 순서대로
    axis_values: tuple[float, ...]  # 조건마다의 가로축 값
    axis_label: str
    pass_conditions: tuple[str, ...]  # 이 조건들에서 모두 기준 안에 들어야 통과다
    table_name: str
    figure_name: str


ACTION_DELAY_COMPARISON = Comparison(
    methods={
        METHOD_BASELINE: ("추가 학습 전", GRAY),
        METHOD_NO_DELAY: ("지연을 넣지 않고 추가 학습", BLUE),
        METHOD_DELAY: ("지연을 넣어 추가 학습", ORANGE),
        METHOD_DELAY_WITH_ACTION_HISTORY: ("지연을 넣고, 직전 명령 3개를 입력에 추가", GREEN),
    },
    conditions=(STIFF_CONTACT_CONDITION, *(f"delay_{delay_steps}" for delay_steps in EVALUATED_ACTION_DELAY_STEPS)),
    axis_values=tuple(
        delay_steps * CONTROL_TIMESTEP_S * MILLISECONDS_PER_SECOND for delay_steps in (0, *EVALUATED_ACTION_DELAY_STEPS)
    ),
    axis_label="명령이 모터에 늦게 도착하는 시간(ms)",
    pass_conditions=(STIFF_CONTACT_CONDITION, "delay_2"),
    table_name="walk_with_delay.csv",
    figure_name="falls_with_delay.png",
)


@dataclass(frozen=True)
class ComparisonRow:
    """정책 하나를 조건 하나에서 평가한 결과."""

    robot: str
    method: str
    seed: int
    condition: str
    episodes: int
    falls: int
    fall_rate_percent: float
    velocity_error_mps: float

    def passes(self) -> bool:
        return self.fall_rate_percent <= MAX_FALL_RATE_PERCENT and self.velocity_error_mps <= MAX_VELOCITY_ERROR_MPS


def load_rows(table_path: Path, method: str, seed: int) -> list[ComparisonRow]:
    rows = []
    with table_path.open(encoding="utf-8") as file:
        for row in csv.DictReader(file):
            rows.append(
                ComparisonRow(
                    row["robot"],
                    method,
                    seed,
                    row["condition"],
                    int(row["episodes"]),
                    int(row["falls"]),
                    float(row["fall_rate_percent"]),
                    float(row["velocity_error_mps"]),
                )
            )
    return rows


def load_all_rows(baseline_table: Path, evaluations_directory: Path) -> list[ComparisonRow]:
    rows = load_rows(baseline_table, METHOD_BASELINE, 0)
    for table_path in sorted(evaluations_directory.glob(f"*_seed_*/{SUMMARY_TABLE_NAME}")):
        policy_name, seed = table_path.parent.name.rsplit("_seed_", 1)
        method = policy_name.split("_", 1)[1]
        rows.extend(load_rows(table_path, method, int(seed)))
    return rows


def fall_rates_by_seed(
    rows: list[ComparisonRow], comparison: Comparison, robot_name: str, method: str
) -> numpy.ndarray:
    """넘어진 비율(%)의 배열. 모양(shape)은 (시드 수, 조건 수)이다. 평가한 결과가 없으면 빈 배열이다."""
    fall_rates = {}
    for row in rows:
        if row.robot == robot_name and row.method == method and row.condition in comparison.conditions:
            fall_rates.setdefault(row.seed, {})[row.condition] = row.fall_rate_percent
    rows_by_seed = []
    for seed in sorted(fall_rates):
        rows_by_seed.append([fall_rates[seed][condition] for condition in comparison.conditions])
    return numpy.array(rows_by_seed).reshape(-1, len(comparison.conditions))


def print_verdicts(rows: list[ComparisonRow], comparison: Comparison) -> None:
    axis_values_text = ", ".join(f"{value:.0f}" for value in comparison.axis_values)
    print(f"  넘어진 비율. {comparison.axis_label}: {axis_values_text}")
    for robot_name in ROBOT_LABELS_AND_COLORS:
        for method in comparison.methods:
            fall_rates = fall_rates_by_seed(rows, comparison, robot_name, method)
            if len(fall_rates) == 0:
                continue
            judged_rows = [
                row
                for row in rows
                if (row.robot, row.method) == (robot_name, method) and row.condition in comparison.pass_conditions
            ]
            failed_seeds = {row.seed for row in judged_rows if not row.passes()}
            fall_rate_text = ", ".join(f"{fall_rate:.1f}%" for fall_rate in fall_rates.mean(axis=0))
            print(
                f"  {robot_name:4s} {method:17s} {fall_rate_text} | "
                f"기준을 통과한 시드 {len(fall_rates) - len(failed_seeds)}/{len(fall_rates)}"
            )


def plot_robot(axes: Axes, rows: list[ComparisonRow], comparison: Comparison, robot_name: str) -> None:
    axes.axhline(MAX_FALL_RATE_PERCENT, color=THRESHOLD_LINE_COLOR, linewidth=1.0, linestyle="--")
    axes.annotate(
        f"합격 기준 {MAX_FALL_RATE_PERCENT:.0f}%",
        xy=(float(numpy.mean(comparison.axis_values[:2])), MAX_FALL_RATE_PERCENT),
        xytext=(0, 3),
        textcoords="offset points",
        ha="center",
        color=THRESHOLD_LINE_COLOR,
        fontsize=POINTS_OF_THE_SMALL_TEXT,
    )
    for method, (label, color) in comparison.methods.items():
        fall_rates = fall_rates_by_seed(rows, comparison, robot_name, method)
        if len(fall_rates) == 0:
            continue
        for seed_fall_rates in fall_rates:
            axes.plot(comparison.axis_values, seed_fall_rates, color=color, linewidth=0.9, alpha=0.45)
        axes.plot(
            comparison.axis_values,
            fall_rates.mean(axis=0),
            color=color,
            linewidth=2.2,
            marker="o",
            markersize=7,
            label=label,
        )
    axes.set_title(ROBOT_LABELS_AND_COLORS[robot_name][0], fontsize=POINTS_OF_THE_SMALL_TEXT + 2)
    axes.set_xlabel(comparison.axis_label)
    axes.set_xticks(comparison.axis_values)
    axes.set_ylim(-3.0, MAX_PLOTTED_PERCENT)
    axes.grid(axis="y", alpha=0.25)
    axes.spines[["top", "right"]].set_visible(False)


def plot_figure(rows: list[ComparisonRow], comparison: Comparison, figure_path: Path) -> None:
    use_a_korean_font()
    robots_in_rows = {row.robot for row in rows}
    robot_names = [robot_name for robot_name in ROBOT_LABELS_AND_COLORS if robot_name in robots_in_rows]
    figure, all_axes = pyplot.subplots(
        1, len(robot_names), figsize=(4.2 * len(robot_names), 3.9), sharey=True, squeeze=False
    )
    for axes, robot_name in zip(all_axes[0], robot_names, strict=True):
        plot_robot(axes, rows, comparison, robot_name)
    all_axes[0][0].set_ylabel("넘어진 비율(%)")
    handles, labels = all_axes[0][0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncols=len(labels), frameon=False, fontsize=9.5)
    figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.92))
    figure.savefig(figure_path, dpi=DOTS_PER_INCH)
    print(f"[그림] 저장: {figure_path}")


def run_comparison(comparison: Comparison, description: str) -> None:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--baseline", type=Path, required=True, help="추가 학습 전의 정책을 평가한 표")
    parser.add_argument(
        "--evaluations", type=Path, required=True, help="추가 학습한 정책마다 평가한 표가 들어 있는 폴더"
    )
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    arguments.output.mkdir(parents=True, exist_ok=True)
    rows = [row for row in load_all_rows(arguments.baseline, arguments.evaluations) if row.method in comparison.methods]
    with (arguments.output / comparison.table_name).open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, [field.name for field in fields(ComparisonRow)], lineterminator="\n")
        writer.writeheader()
        writer.writerows(asdict(row) for row in rows)
    print_verdicts(rows, comparison)
    plot_figure(rows, comparison, arguments.output / comparison.figure_name)


if __name__ == "__main__":
    run_comparison(ACTION_DELAY_COMPARISON, "추가 학습한 보행 정책을 학습 방법별로 비교한다.")
