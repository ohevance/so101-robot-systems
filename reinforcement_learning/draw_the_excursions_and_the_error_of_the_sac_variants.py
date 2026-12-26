"""하나씩 바꾼 SAC의 학습마다, 튄 구간에 든 학습의 비율과 학습을 마친 정책의 오차를 점 하나씩으로 그린다.

- 줄 하나가 설정 하나(기본값과 변형들)이고, 점 하나가 시드 하나의 학습이다. 줄은 비율의 가운데값이 작은 것부터 놓는다
- 왼쪽: 학습의 표의 줄 가운데 튄 구간(오차가 5cm 이하로 내려온 뒤에 10cm를 넘은 구간) 안에 있는 줄의 비율(%)
- 오른쪽: 학습을 마친 정책의 평균 오차(목표 300개, cm). 로그 눈금이고 점선이 기준 오차(1.5cm)다
- 채운 점은 판정을 통과한 학습(평균 오차 1.5cm 이하)이고, 빈 점은 통과하지 못한 학습이다. 짧은 세로줄은 가운데값이다

그림과 함께, 비율의 크기로 학습들을 네 묶음으로 나눠 묶음마다 통과한 수를 찍는다.
오차가 한 번도 5cm 이하로 내려오지 않은 학습은 튄 구간을 셀 수 없으므로 이 묶음에서 뺀다.

실행: python draw_the_excursions_and_the_error_of_the_sac_variants.py --default <기본값의 시드 폴더들이 있는 폴더>
      --variants <변형의 폴더들이 있는 폴더> --picture <그림 파일>
"""

import argparse
import statistics
from dataclasses import dataclass
from pathlib import Path

from compare_the_reach_learning_of_ppo_and_sac import (
    COLOR_OF_THE_GRID,
    COLOR_OF_THE_SECONDARY_TEXT,
    COLOR_OF_THE_TEXT,
    CRITERION_IN_CENTIMETERS,
    DOTS_PER_INCH,
    NAME_OF_THE_LOG,
    NAME_OF_THE_TABLE_OF_THE_EVALUATION,
    PATTERN_OF_THE_FOLDERS_OF_THE_SEEDS,
    rows_of,
    short_text_of_a_number,
)
from count_the_excursions_of_the_error import (
    COLUMN_OF_THE_ERROR,
    ERROR_THAT_COUNTS_AS_LEARNED_CM,
    rows_with_an_error,
)
from look_inside_the_sac_trainings_of_the_variants import (
    COLUMN_OF_THE_DISTANCE_AT_THE_END,
    discount_used_in,
    inside_of_the_training,
)
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, NullFormatter

NAME_OF_THE_DEFAULT = "default"
COLOR_OF_THE_POINTS = "#257de0"
COLOR_OF_THE_MIDDLE = "#191919"
SIZE_OF_THE_FIGURE_IN_INCHES = (10.4, 5.6)
SIZE_OF_A_MARKER = 44
# 같은 줄의 시드 다섯 개가 같은 자리에 겹치지 않게, 시드마다 위아래로 조금씩 옮겨 그린다.
SHIFT_BETWEEN_SEEDS = 0.13
HALF_LENGTH_OF_THE_MARK_OF_THE_MIDDLE = 0.36
TICKS_OF_THE_SHARE = (0, 20, 40, 60, 80)
TICKS_OF_THE_ERROR = (0.5, 1.0, 2.0, 5.0, 10.0, 20.0)
LARGEST_SHARE_OF_THE_PANEL = 90.0
# 비율로 나눈 네 묶음의 경계(%). 0, 0보다 크고 10 미만, 10 이상 30 미만, 30 이상.
BORDERS_OF_THE_GROUPS = (10.0, 30.0)


@dataclass
class PointOfOneTraining:
    """시드 하나의 학습."""

    percent_of_rows_in_excursions: float
    error_in_centimeters: float
    has_learned_once: bool


@dataclass
class RowOfOneSetting:
    """설정 하나(기본값 또는 변형 하나)의 학습들."""

    name: str
    points: list[PointOfOneTraining]


def parsed_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SAC의 학습마다 튄 구간에 든 비율과 끝의 오차를 점으로 그린다.")
    parser.add_argument("--default", type=Path, required=True, help="기본값으로 학습한 시드 폴더들이 있는 폴더")
    parser.add_argument("--variants", type=Path, required=True, help="변형의 폴더들이 있는 폴더")
    parser.add_argument("--picture", type=Path, required=True, help="그림을 저장할 파일")
    return parser.parse_args()


def row_of_the_setting_in(folder: Path, name: str) -> RowOfOneSetting:
    """폴더의 시드마다, 튄 구간에 든 비율과 목표 300개의 평균 오차를 읽는다."""
    points = []
    for folder_of_a_seed in sorted(folder.glob(PATTERN_OF_THE_FOLDERS_OF_THE_SEEDS)):
        rows_of_the_log = rows_with_an_error(folder_of_a_seed / NAME_OF_THE_LOG)
        rows_of_the_evaluation = rows_of(folder_of_a_seed / NAME_OF_THE_TABLE_OF_THE_EVALUATION)
        inside = inside_of_the_training(rows_of_the_log, rows_of_the_evaluation, discount_used_in(folder_of_a_seed))
        error = statistics.mean(float(row[COLUMN_OF_THE_DISTANCE_AT_THE_END]) for row in rows_of_the_evaluation)
        smallest_error_while_training = min(float(row[COLUMN_OF_THE_ERROR]) for row in rows_of_the_log)
        points.append(
            PointOfOneTraining(
                percent_of_rows_in_excursions=inside.percent_of_rows_in_excursions,
                error_in_centimeters=error,
                has_learned_once=smallest_error_while_training <= ERROR_THAT_COUNTS_AS_LEARNED_CM,
            )
        )
    return RowOfOneSetting(name, points)


def middle_share_of(row: RowOfOneSetting) -> float:
    return statistics.median(point.percent_of_rows_in_excursions for point in row.points)


def middle_error_of(row: RowOfOneSetting) -> float:
    return statistics.median(point.error_in_centimeters for point in row.points)


def number_passed_in(points: list[PointOfOneTraining]) -> int:
    number_passed = 0
    for point in points:
        if point.error_in_centimeters <= CRITERION_IN_CENTIMETERS:
            number_passed += 1
    return number_passed


def rows_in_the_order_of_the_picture(rows: list[RowOfOneSetting]) -> list[RowOfOneSetting]:
    """비율의 가운데값이 작은 것부터. 같으면 오차의 가운데값이 작은 것부터."""
    keys = []
    for index, row in enumerate(rows):
        keys.append((middle_share_of(row), middle_error_of(row), index))
    ordered_rows = []
    for _share, _error, index in sorted(keys):
        ordered_rows.append(rows[index])
    return ordered_rows


def draw_the_points_of_one_row(
    panel: Axes, height: float, values: list[float], points: list[PointOfOneTraining]
) -> None:
    """한 줄의 점들을 그린다. 통과한 학습은 채우고, 통과하지 못한 학습은 비운다."""
    for index, value in enumerate(values):
        height_of_this_seed = height + (index - (len(values) - 1) / 2.0) * SHIFT_BETWEEN_SEEDS
        color_of_the_face = "white"
        if points[index].error_in_centimeters <= CRITERION_IN_CENTIMETERS:
            color_of_the_face = COLOR_OF_THE_POINTS
        panel.scatter(
            [value],
            [height_of_this_seed],
            s=SIZE_OF_A_MARKER,
            facecolors=color_of_the_face,
            edgecolors=COLOR_OF_THE_POINTS,
            linewidths=1.4,
            zorder=3,
        )
    middle = statistics.median(values)
    panel.plot(
        [middle, middle],
        [height - HALF_LENGTH_OF_THE_MARK_OF_THE_MIDDLE, height + HALF_LENGTH_OF_THE_MARK_OF_THE_MIDDLE],
        color=COLOR_OF_THE_MIDDLE,
        linewidth=1.6,
        zorder=2,
    )


def dress_the_panel(panel: Axes, title: str, number_of_rows: int) -> None:
    panel.set_title(title, fontsize=10, color=COLOR_OF_THE_TEXT, loc="left")
    panel.set_ylim(number_of_rows - 0.4, -0.6)
    panel.tick_params(labelsize=8.5, length=0)
    panel.grid(visible=True, which="major", axis="x", color=COLOR_OF_THE_GRID, linewidth=0.8)
    panel.set_axisbelow(True)
    for height in range(number_of_rows):
        panel.axhline(height + 0.5, color=COLOR_OF_THE_GRID, linewidth=0.6)
    for side in ("top", "right", "left"):
        panel.spines[side].set_visible(False)


def text_of_a_percent(value: float, _position: int) -> str:
    return f"{value:g}%"


def draw_the_picture(rows: list[RowOfOneSetting], file_of_the_picture: Path) -> None:
    figure = Figure(figsize=SIZE_OF_THE_FIGURE_IN_INCHES)
    left, right = figure.subplots(1, 2, sharey=True)
    for height, row in enumerate(rows):
        shares = [point.percent_of_rows_in_excursions for point in row.points]
        errors = [point.error_in_centimeters for point in row.points]
        draw_the_points_of_one_row(left, float(height), shares, row.points)
        draw_the_points_of_one_row(right, float(height), errors, row.points)
    dress_the_panel(left, "share of the training inside excursions", len(rows))
    dress_the_panel(right, "mean distance of the finished policy, 300 targets (cm)", len(rows))
    left.set_yticks(range(len(rows)))
    left.set_yticklabels([row.name for row in rows], fontsize=8.5, color=COLOR_OF_THE_TEXT)
    left.set_xlim(-4.0, LARGEST_SHARE_OF_THE_PANEL)
    left.set_xticks(TICKS_OF_THE_SHARE)
    left.xaxis.set_major_formatter(FuncFormatter(text_of_a_percent))
    right.set_xscale("log")
    right.set_xticks(TICKS_OF_THE_ERROR)
    right.xaxis.set_major_formatter(FuncFormatter(short_text_of_a_number))
    right.xaxis.set_minor_formatter(NullFormatter())
    right.axvline(CRITERION_IN_CENTIMETERS, color=COLOR_OF_THE_SECONDARY_TEXT, linestyle=(0, (4, 3)), linewidth=1.0)
    right.annotate(
        "criterion 1.5 cm",
        xy=(CRITERION_IN_CENTIMETERS, 1.0),
        xycoords=("data", "axes fraction"),
        xytext=(4, -2),
        textcoords="offset points",
        ha="left",
        va="top",
        fontsize=8.5,
        color=COLOR_OF_THE_SECONDARY_TEXT,
    )
    marks_of_the_legend = [
        Line2D(
            [], [], linestyle="", marker="o", markerfacecolor=COLOR_OF_THE_POINTS, markeredgecolor=COLOR_OF_THE_POINTS
        ),
        Line2D([], [], linestyle="", marker="o", markerfacecolor="white", markeredgecolor=COLOR_OF_THE_POINTS),
        Line2D([], [], color=COLOR_OF_THE_MIDDLE, linewidth=1.6),
    ]
    figure.legend(
        marks_of_the_legend,
        ["one seed, passed (1.5 cm or less)", "one seed, not passed", "median of the five seeds"],
        loc="lower center",
        ncols=3,
        fontsize=8.5,
        frameon=False,
    )
    figure.tight_layout(rect=(0.0, 0.05, 1.0, 1.0))
    figure.savefig(file_of_the_picture, dpi=DOTS_PER_INCH)


def name_of_the_group_of(share: float) -> str:
    """비율이 든 묶음의 이름."""
    if share == 0.0:
        return "0%"
    if share < BORDERS_OF_THE_GROUPS[0]:
        return f"0%보다 크고 {BORDERS_OF_THE_GROUPS[0]:.0f}% 미만"
    if share < BORDERS_OF_THE_GROUPS[1]:
        return f"{BORDERS_OF_THE_GROUPS[0]:.0f}% 이상 {BORDERS_OF_THE_GROUPS[1]:.0f}% 미만"
    return f"{BORDERS_OF_THE_GROUPS[1]:.0f}% 이상"


def print_the_groups_by_the_share(rows: list[RowOfOneSetting]) -> None:
    """한 번이라도 5cm 이하로 내려온 학습들을 비율로 나눠, 묶음마다 통과한 수를 찍는다."""
    names_of_the_groups = [name_of_the_group_of(0.0), name_of_the_group_of(1.0), name_of_the_group_of(20.0)]
    names_of_the_groups.append(name_of_the_group_of(50.0))
    points_of_the_groups: dict[str, list[PointOfOneTraining]] = {}
    for name in names_of_the_groups:
        points_of_the_groups[name] = []
    number_left_out = 0
    for row in rows:
        for point in row.points:
            if not point.has_learned_once:
                number_left_out += 1
                continue
            points_of_the_groups[name_of_the_group_of(point.percent_of_rows_in_excursions)].append(point)
    print("[튄 구간에 든 학습의 비율로 나눈 묶음]")
    for name in names_of_the_groups:
        points = points_of_the_groups[name]
        if len(points) == 0:
            print(f"  {name:<22} | 학습 0번")
            continue
        middle = statistics.median(point.error_in_centimeters for point in points)
        print(
            f"  {name:<22} | 학습 {len(points):>2}번 | 통과 {number_passed_in(points):>2}번"
            f" | 오차의 가운데값 {middle:5.2f} cm"
        )
    print(f"  오차가 한 번도 {ERROR_THAT_COUNTS_AS_LEARNED_CM:.0f}cm 이하로 내려오지 않아 뺀 학습: {number_left_out}번")


def main() -> None:
    arguments = parsed_arguments()
    rows = [row_of_the_setting_in(arguments.default, NAME_OF_THE_DEFAULT)]
    for folder in sorted(arguments.variants.iterdir()):
        if folder.is_dir():
            rows.append(row_of_the_setting_in(folder, folder.name))
    ordered_rows = rows_in_the_order_of_the_picture(rows)
    draw_the_picture(ordered_rows, arguments.picture)
    print(f"[그림] 저장: {arguments.picture}")
    width = max(len(row.name) for row in ordered_rows)
    for row in ordered_rows:
        print(
            f"  {row.name:<{width}} | 튄 구간에 든 학습의 가운데값 {middle_share_of(row):5.1f}%"
            f" | 통과 {number_passed_in(row.points)}/{len(row.points)}"
            f" | 오차의 가운데값 {middle_error_of(row):5.2f} cm"
        )
    print_the_groups_by_the_share(ordered_rows)


if __name__ == "__main__":
    main()
