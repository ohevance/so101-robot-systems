"""세 계층의 평가 결과를 그림 한 장에 그린다.

- 왼쪽: 지시 가운데 끝까지 수행한 것의 비율. 파란색은 정답으로 만든 계획을 써서 하위 계층만 평가한 것이고, 주황색은
  언어 모델까지 세 계층을 모두 연결한 것이다. 세로 점선은 평가하기 전에 정한 합격 기준(80%)이다.
- 가운데: 카메라 위치의 오차(mm)가 커질 때 정책의 성공률이 어떻게 줄어드는가. 가로 점선은 정책의 합격 기준(85%)이다.
- 오른쪽: 블록마다의 위치 오차(실제 위치까지의 거리). 왼쪽 열은 언어 모델이 답한 경계 상자의 중심이고, 오른쪽 열은
  검출한 위치다. 속이 빈 점은 상자 안에 있는 블록이다. 검출할 때는 블록이 책상 위에 놓여 있다고 보고 위치를 계산하므로,
  상자의 바닥 위에 있어서 그만큼 높은 블록은 오차가 더 크다.

실행: python plot_three_layer_results.py --results <결과 폴더> --figure <그림 파일>
"""

import argparse
import csv
from pathlib import Path

import numpy
from compare_the_reach_learning_of_ppo_and_sac import (
    COLOR_OF_THE_GRID,
    COLOR_OF_THE_SECONDARY_TEXT,
    COLOR_OF_THE_TEXT,
    DOTS_PER_INCH,
)
from evaluate_localization_error_tolerance import CAMERA_ERRORS_MM
from evaluate_three_layer_system import INSTRUCTION_RESULTS_CSV_NAME, MIN_COMPLETED_RATE
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from real_table_environment import MIN_SUCCESS_RATE

BLUE = "#2a78d6"
ORANGE = "#eb6834"
GREEN = "#1baf7a"
VIOLET = "#4a3aa7"
PERCENT = 100.0
MILLIMETERS_PER_CENTIMETER = 10.0
ERROR_TICKS_MM = (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)
# 결과 폴더 안의 폴더 이름, 그림에 표시할 이름, 색. 정답으로 만든 계획을 쓴 것은 파란색, 언어 모델을 쓴 것은 주황색이다.
EVALUATION_RUNS = (
    ("answer_act", "oracle plan\nACT", BLUE),
    ("answer_act_and_rl", "oracle plan\nACT + RL", BLUE),
    ("answer_rl", "oracle plan\nRL", BLUE),
    ("model_act_and_rl", "language model\nACT + RL", ORANGE),
    ("model_rl", "language model\nRL", ORANGE),
)
# 가운데 그림에 그릴 정책: 이름, 색, 점의 모양, 그리고 두 선이 겹쳐도 보이도록 옆으로 옮겨서 그리는 거리(mm).
TOLERANCE_POLICIES = (("ACT + RL", GREEN, "o", -0.2), ("RL", VIOLET, "s", 0.2))


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8") as file:
        return list(csv.DictReader(file))


def style_axes(axes: Axes, title: str) -> None:
    axes.set_title(title, fontsize=11, color=COLOR_OF_THE_TEXT, loc="left")
    axes.tick_params(colors=COLOR_OF_THE_SECONDARY_TEXT, labelsize=8.5)
    for spine_name, spine in axes.spines.items():
        spine.set_visible(spine_name in ("left", "bottom"))
        spine.set_color(COLOR_OF_THE_GRID)
    axes.set_axisbelow(True)


def plot_completed_instructions(axes: Axes, results_directory: Path) -> None:
    available_runs = [
        run for run in EVALUATION_RUNS if (results_directory / run[0] / INSTRUCTION_RESULTS_CSV_NAME).is_file()
    ]
    instruction_count = 0
    for bar_index, (directory_name, _, color) in enumerate(available_runs):
        rows = read_rows(results_directory / directory_name / INSTRUCTION_RESULTS_CSV_NAME)
        instruction_count = len(rows)
        completed_percent = sum(row["is_completed"] == "True" for row in rows) / len(rows) * PERCENT
        axes.barh(bar_index, completed_percent, height=0.55, color=color)
        axes.text(
            completed_percent + 1.5,
            bar_index,
            f"{completed_percent:.0f}",
            va="center",
            fontsize=9,
            color=COLOR_OF_THE_TEXT,
        )
    axes.axvline(MIN_COMPLETED_RATE * PERCENT, color=COLOR_OF_THE_SECONDARY_TEXT, linewidth=1.1, linestyle="--")
    axes.set_yticks(
        range(len(available_runs)), [label for _, label, _ in available_runs], fontsize=9, color=COLOR_OF_THE_TEXT
    )
    axes.invert_yaxis()
    axes.set_xlim(0, 112)
    axes.set_xticks(range(0, 101, 20))
    axes.grid(axis="x", color=COLOR_OF_THE_GRID, linewidth=0.8)
    axes.set_xlabel(
        f"instructions completed (%), {instruction_count} instructions", fontsize=9.5, color=COLOR_OF_THE_TEXT
    )
    style_axes(axes, "Three layers together")


def plot_error_tolerance(axes: Axes, results_directory: Path) -> None:
    for policy_name, color, marker, offset_mm in TOLERANCE_POLICIES:
        camera_errors_mm = []
        success_percents = []
        for path in sorted(results_directory.glob("error_the_policy_takes_*.csv")):
            for row in read_rows(path):
                if row["policy"] == policy_name:
                    camera_errors_mm.append(int(row["camera_error_mm"]) + offset_mm)
                    success_percents.append(float(row["success_rate"]) * PERCENT)
        if camera_errors_mm:
            axes.plot(
                camera_errors_mm,
                success_percents,
                color=color,
                marker=marker,
                markersize=6,
                linewidth=2.0,
                label=policy_name,
            )
    axes.axhline(MIN_SUCCESS_RATE * PERCENT, color=COLOR_OF_THE_SECONDARY_TEXT, linewidth=1.1, linestyle="--")
    axes.set_xticks(CAMERA_ERRORS_MM)
    axes.set_ylim(-2, 104)
    axes.grid(axis="y", color=COLOR_OF_THE_GRID, linewidth=0.8)
    axes.set_xlabel("camera position error (mm)", fontsize=9.5, color=COLOR_OF_THE_TEXT)
    axes.set_ylabel("pick success rate (%)", fontsize=9.5, color=COLOR_OF_THE_TEXT)
    axes.legend(fontsize=8.5, frameon=False, loc="lower left")
    style_axes(axes, "Camera position error the policy tolerates")


def plot_blocks_on_table(axes: Axes, x_positions: numpy.ndarray, plotted_errors_mm: numpy.ndarray, color: str) -> None:
    axes.scatter(x_positions, plotted_errors_mm, s=18, color=color, alpha=0.7, linewidths=0)


def plot_blocks_in_box(axes: Axes, x_positions: numpy.ndarray, plotted_errors_mm: numpy.ndarray, color: str) -> None:
    axes.scatter(x_positions, plotted_errors_mm, s=18, facecolors="none", edgecolors=color, linewidths=1.1)


def make_marker_legend_handles() -> list[Line2D]:
    gray = COLOR_OF_THE_SECONDARY_TEXT
    on_table_handle = Line2D([], [], linestyle="none", marker="o", markersize=4.5, color=gray, label="on the table")
    in_box_handle = Line2D([], [], linestyle="none", marker="o", markersize=4.5, color=gray, label="in the box")
    in_box_handle.set_markerfacecolor("none")
    return [on_table_handle, in_box_handle]


def plot_position_errors(axes: Axes, results_directory: Path) -> None:
    csv_path = results_directory / "what_the_upper_layer_sees.csv"
    if not csv_path.is_file():
        return
    rows = read_rows(csv_path)
    error_columns = (
        ("bounding_box_error_cm", "bounding box from\nthe language model", ORANGE),
        ("detection_error_cm", "after the\ndetector", BLUE),
    )
    random_generator = numpy.random.default_rng(1)
    for column_index, (column_name, _, color) in enumerate(error_columns):
        rows_with_value = [row for row in rows if row[column_name]]
        errors_mm = numpy.array([float(row[column_name]) * MILLIMETERS_PER_CENTIMETER for row in rows_with_value])
        plotted_errors_mm = numpy.maximum(errors_mm, ERROR_TICKS_MM[0])
        x_positions = column_index + random_generator.uniform(-0.16, 0.16, len(rows_with_value))
        is_in_box = numpy.array([row["is_in_box"] == "True" for row in rows_with_value])
        plot_blocks_on_table(axes, x_positions[~is_in_box], plotted_errors_mm[~is_in_box], color)
        plot_blocks_in_box(axes, x_positions[is_in_box], plotted_errors_mm[is_in_box], color)
    axes.legend(handles=make_marker_legend_handles(), fontsize=8.5, frameon=False, loc="upper right", handletextpad=0.2)
    axes.set_yscale("log")
    axes.set_yticks(ERROR_TICKS_MM, [f"{tick:g}" for tick in ERROR_TICKS_MM])
    axes.set_ylim(ERROR_TICKS_MM[0] / 1.5, ERROR_TICKS_MM[-1])
    axes.minorticks_off()
    axes.set_xticks(
        range(len(error_columns)), [label for _, label, _ in error_columns], fontsize=9, color=COLOR_OF_THE_TEXT
    )
    axes.set_xlim(-0.6, len(error_columns) - 0.4)
    axes.grid(axis="y", color=COLOR_OF_THE_GRID, linewidth=0.8)
    axes.set_ylabel("block position error (mm)", fontsize=9.5, color=COLOR_OF_THE_TEXT)
    style_axes(axes, "Block position error, one dot per block")


def main() -> None:
    parser = argparse.ArgumentParser(description="세 계층의 평가 결과를 그린다.")
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--figure", type=Path, required=True)
    arguments = parser.parse_args()
    figure = Figure(figsize=(12.6, 4.3), layout="constrained")
    left_axes, middle_axes, right_axes = figure.subplots(1, 3, width_ratios=(1.15, 1.0, 0.9))
    plot_completed_instructions(left_axes, arguments.results)
    plot_error_tolerance(middle_axes, arguments.results)
    plot_position_errors(right_axes, arguments.results)
    figure.savefig(arguments.figure, dpi=DOTS_PER_INCH)
    print(f"[그림] 저장: {arguments.figure}")


if __name__ == "__main__":
    main()
