"""설정을 하나씩 바꾼 SAC의 학습마다, 튄 구간의 비율과 학습을 마친 정책의 오차를 점 하나씩으로 그린다.

- 한 줄이 설정 하나(기본값과 변형들)이고, 점 하나가 시드 하나의 학습이다. 비율의 중앙값이 작은 설정부터 위에서 아래로
  놓는다
- 왼쪽: 학습 기록 표의 줄 가운데 튄 구간(오차가 5cm 이하로 내려온 뒤에 10cm를 넘은 구간) 안에 있는 줄의 비율(%)
- 오른쪽: 학습을 마친 정책의 평균 오차(목표 300개, cm). 로그 눈금이고 점선이 합격 기준(1.5cm)이다
- 채운 점은 합격 기준을 통과한 학습이고, 빈 점은 통과하지 못한 학습이다. 짧은 세로줄은 중앙값이다

그림과 함께, 튄 구간의 비율에 따라 학습들을 네 묶음으로 나눠 묶음마다 통과한 수를 출력한다.
오차가 한 번도 5cm 이하로 내려오지 않은 학습은 튄 구간을 셀 수 없으므로 뺀다.

실행: python plot_sac_instability_and_error.py --default <기본값의 시드 폴더들이 있는 폴더>
      --variants <변형의 폴더들이 있는 폴더> --image <그림을 저장할 파일>
"""

import argparse
import statistics
from dataclasses import dataclass
from pathlib import Path

from analyze_sac_variant_trainings import (
    FINAL_ERROR_COLUMN,
    analyze_training,
    read_discount,
)
from compare_ppo_and_sac import (
    DOTS_PER_INCH,
    EVALUATION_TABLE_NAME,
    GRID_COLOR,
    LOG_FILE_NAME,
    SECONDARY_TEXT_COLOR,
    SEED_DIRECTORY_PATTERN,
    SUCCESS_THRESHOLD_CM,
    TEXT_COLOR,
    format_short_number,
    read_rows,
)
from count_error_excursions import (
    ERROR_COLUMN,
    LEARNED_ERROR_THRESHOLD_CM,
    read_rows_with_error,
)
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, NullFormatter

DEFAULT_NAME = "default"
POINT_COLOR = "#257de0"
MEDIAN_COLOR = "#191919"
FIGURE_SIZE_INCHES = (10.4, 5.6)
MARKER_SIZE = 44
# 같은 줄에서 시드 5개의 점이 겹치지 않게, 시드마다 위아래로 조금씩 옮겨 그린다.
SEED_OFFSET = 0.13
MEDIAN_MARK_HALF_LENGTH = 0.36
PERCENTAGE_TICKS = (0, 20, 40, 60, 80)
ERROR_TICKS = (0.5, 1.0, 2.0, 5.0, 10.0, 20.0)
MAX_PANEL_PERCENTAGE = 90.0
# 비율로 나눈 네 묶음의 경계(%): 0, 0보다 크고 10 미만, 10 이상 30 미만, 30 이상.
GROUP_BOUNDARIES_PERCENT = (10.0, 30.0)


@dataclass
class TrainingPoint:
    """시드 하나의 학습."""

    excursion_row_percentage: float
    error_cm: float
    has_learned_once: bool


@dataclass
class SettingRow:
    """설정 하나(기본값 또는 변형 하나)의 학습들."""

    name: str
    points: list[TrainingPoint]


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="SAC의 학습마다 튄 구간의 비율과 학습을 마친 정책의 오차를 점으로 그린다."
    )
    parser.add_argument("--default", type=Path, required=True, help="기본값으로 학습한 시드 폴더들이 있는 폴더")
    parser.add_argument("--variants", type=Path, required=True, help="변형의 폴더들이 있는 폴더")
    parser.add_argument("--image", type=Path, required=True, help="그림을 저장할 파일")
    return parser.parse_args()


def read_setting_row(directory: Path, name: str) -> SettingRow:
    """폴더의 시드마다, 튄 구간의 비율과 목표 300개의 평균 오차를 읽는다."""
    points = []
    for seed_directory in sorted(directory.glob(SEED_DIRECTORY_PATTERN)):
        log_rows = read_rows_with_error(seed_directory / LOG_FILE_NAME)
        evaluation_rows = read_rows(seed_directory / EVALUATION_TABLE_NAME)
        analysis = analyze_training(log_rows, evaluation_rows, read_discount(seed_directory))
        error_cm = statistics.mean(float(row[FINAL_ERROR_COLUMN]) for row in evaluation_rows)
        min_training_error_cm = min(float(row[ERROR_COLUMN]) for row in log_rows)
        points.append(
            TrainingPoint(
                excursion_row_percentage=analysis.excursion_row_percentage,
                error_cm=error_cm,
                has_learned_once=min_training_error_cm <= LEARNED_ERROR_THRESHOLD_CM,
            )
        )
    return SettingRow(name, points)


def compute_median_percentage(row: SettingRow) -> float:
    return statistics.median(point.excursion_row_percentage for point in row.points)


def compute_median_error(row: SettingRow) -> float:
    return statistics.median(point.error_cm for point in row.points)


def count_passed(points: list[TrainingPoint]) -> int:
    passed_count = 0
    for point in points:
        if point.error_cm <= SUCCESS_THRESHOLD_CM:
            passed_count += 1
    return passed_count


def sort_rows_for_figure(rows: list[SettingRow]) -> list[SettingRow]:
    """비율의 중앙값이 작은 것부터 정렬한다. 같으면 오차의 중앙값이 작은 것부터다."""
    keys = []
    for index, row in enumerate(rows):
        keys.append((compute_median_percentage(row), compute_median_error(row), index))
    ordered_rows = []
    for _fraction, _error, index in sorted(keys):
        ordered_rows.append(rows[index])
    return ordered_rows


def draw_row_points(panel: Axes, row_position: float, values: list[float], points: list[TrainingPoint]) -> None:
    """한 줄의 점들을 그린다. 통과한 학습은 채운 점으로, 통과하지 못한 학습은 빈 점으로 그린다."""
    for index, value in enumerate(values):
        seed_height = row_position + (index - (len(values) - 1) / 2.0) * SEED_OFFSET
        face_color = "white"
        if points[index].error_cm <= SUCCESS_THRESHOLD_CM:
            face_color = POINT_COLOR
        panel.scatter(
            [value],
            [seed_height],
            s=MARKER_SIZE,
            facecolors=face_color,
            edgecolors=POINT_COLOR,
            linewidths=1.4,
            zorder=3,
        )
    median_value = statistics.median(values)
    panel.plot(
        [median_value, median_value],
        [row_position - MEDIAN_MARK_HALF_LENGTH, row_position + MEDIAN_MARK_HALF_LENGTH],
        color=MEDIAN_COLOR,
        linewidth=1.6,
        zorder=2,
    )


def style_panel(panel: Axes, title: str, row_count: int) -> None:
    panel.set_title(title, fontsize=10, color=TEXT_COLOR, loc="left")
    panel.set_ylim(row_count - 0.4, -0.6)
    panel.tick_params(labelsize=8.5, length=0)
    panel.grid(visible=True, which="major", axis="x", color=GRID_COLOR, linewidth=0.8)
    panel.set_axisbelow(True)
    for row_position in range(row_count):
        panel.axhline(row_position + 0.5, color=GRID_COLOR, linewidth=0.6)
    for side in ("top", "right", "left"):
        panel.spines[side].set_visible(False)


def format_percentage(value: float, _position: int) -> str:
    return f"{value:g}%"


def draw_figure(rows: list[SettingRow], figure_file: Path) -> None:
    figure = Figure(figsize=FIGURE_SIZE_INCHES)
    left, right = figure.subplots(1, 2, sharey=True)
    for row_position, row in enumerate(rows):
        fractions = [point.excursion_row_percentage for point in row.points]
        errors_cm = [point.error_cm for point in row.points]
        draw_row_points(left, float(row_position), fractions, row.points)
        draw_row_points(right, float(row_position), errors_cm, row.points)
    style_panel(left, "fraction of training with error excursions", len(rows))
    style_panel(right, "mean distance of the trained policy, 300 targets (cm)", len(rows))
    left.set_yticks(range(len(rows)))
    left.set_yticklabels([row.name for row in rows], fontsize=8.5, color=TEXT_COLOR)
    left.set_xlim(-4.0, MAX_PANEL_PERCENTAGE)
    left.set_xticks(PERCENTAGE_TICKS)
    left.xaxis.set_major_formatter(FuncFormatter(format_percentage))
    right.set_xscale("log")
    right.set_xticks(ERROR_TICKS)
    right.xaxis.set_major_formatter(FuncFormatter(format_short_number))
    right.xaxis.set_minor_formatter(NullFormatter())
    right.axvline(SUCCESS_THRESHOLD_CM, color=SECONDARY_TEXT_COLOR, linestyle=(0, (4, 3)), linewidth=1.0)
    right.annotate(
        "criterion 1.5 cm",
        xy=(SUCCESS_THRESHOLD_CM, 1.0),
        xycoords=("data", "axes fraction"),
        xytext=(4, -2),
        textcoords="offset points",
        ha="left",
        va="top",
        fontsize=8.5,
        color=SECONDARY_TEXT_COLOR,
    )
    legend_handles = [
        Line2D([], [], linestyle="", marker="o", markerfacecolor=POINT_COLOR, markeredgecolor=POINT_COLOR),
        Line2D([], [], linestyle="", marker="o", markerfacecolor="white", markeredgecolor=POINT_COLOR),
        Line2D([], [], color=MEDIAN_COLOR, linewidth=1.6),
    ]
    figure.legend(
        legend_handles,
        ["one seed, passed (1.5 cm or less)", "one seed, not passed", "median of 5 seeds"],
        loc="lower center",
        ncols=3,
        fontsize=8.5,
        frameon=False,
    )
    figure.tight_layout(rect=(0.0, 0.05, 1.0, 1.0))
    figure.savefig(figure_file, dpi=DOTS_PER_INCH)


def get_percentage_group(fraction: float) -> str:
    """비율이 속한 묶음의 이름."""
    if fraction == 0.0:
        return "0%"
    if fraction < GROUP_BOUNDARIES_PERCENT[0]:
        return f"0%보다 크고 {GROUP_BOUNDARIES_PERCENT[0]:.0f}% 미만"
    if fraction < GROUP_BOUNDARIES_PERCENT[1]:
        return f"{GROUP_BOUNDARIES_PERCENT[0]:.0f}% 이상 {GROUP_BOUNDARIES_PERCENT[1]:.0f}% 미만"
    return f"{GROUP_BOUNDARIES_PERCENT[1]:.0f}% 이상"


def print_percentage_groups(rows: list[SettingRow]) -> None:
    """오차가 한 번이라도 5cm 이하로 내려온 학습들을 비율로 나눠, 묶음마다 통과한 수를 출력한다."""
    group_names = [get_percentage_group(0.0), get_percentage_group(1.0), get_percentage_group(20.0)]
    group_names.append(get_percentage_group(50.0))
    points_by_group: dict[str, list[TrainingPoint]] = {}
    for name in group_names:
        points_by_group[name] = []
    excluded_count = 0
    for row in rows:
        for point in row.points:
            if not point.has_learned_once:
                excluded_count += 1
                continue
            points_by_group[get_percentage_group(point.excursion_row_percentage)].append(point)
    print("[튄 구간의 비율로 나눈 묶음]")
    for name in group_names:
        points = points_by_group[name]
        if len(points) == 0:
            print(f"  {name:<22} | 학습 0번")
            continue
        median_value = statistics.median(point.error_cm for point in points)
        print(
            f"  {name:<22} | 학습 {len(points):>2}번 | 통과 {count_passed(points):>2}번"
            f" | 오차의 중앙값 {median_value:5.2f} cm"
        )
    print(f"  오차가 한 번도 {LEARNED_ERROR_THRESHOLD_CM:.0f}cm 이하로 내려오지 않아 뺀 학습: {excluded_count}번")


def main() -> None:
    arguments = parse_arguments()
    rows = [read_setting_row(arguments.default, DEFAULT_NAME)]
    for directory in sorted(arguments.variants.iterdir()):
        if directory.is_dir():
            rows.append(read_setting_row(directory, directory.name))
    ordered_rows = sort_rows_for_figure(rows)
    draw_figure(ordered_rows, arguments.image)
    print(f"[그림] 저장: {arguments.image}")
    width = max(len(row.name) for row in ordered_rows)
    for row in ordered_rows:
        print(
            f"  {row.name:<{width}} | 튄 구간의 비율의 중앙값 {compute_median_percentage(row):5.1f}%"
            f" | 통과 {count_passed(row.points)}/{len(row.points)}"
            f" | 오차의 중앙값 {compute_median_error(row):5.2f} cm"
        )
    print_percentage_groups(ordered_rows)


if __name__ == "__main__":
    main()
