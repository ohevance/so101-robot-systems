"""한 번 고칠 때 정책이 바뀐 크기와, 학습을 마친 정책의 오차를 시드마다 점 하나로 그린다.

PPO의 설정값 가운데 넷(학습률, 되풀이, 묶음의 수, 클리핑 범위)은 모두 '한 번 고칠 때 정책이 얼마나 바뀌는가'를
정한다. 넷을 한 장에 놓고, 바뀐 크기가 커지면 오차가 어떻게 되는지를 본다.

- 가로: 바뀐 크기(approximate_divergence)의, 학습의 앞쪽 절반에서의 가운데값. 로그 눈금
- 세로: 목표 300개의 평균 오차(cm). 로그 눈금. 점선은 기준 오차(1.5cm)
- 점 하나가 시드 하나의 학습이다. 색과 모양은 바꾼 설정값이고, 무리 옆의 글자는 그 값이다. 검은 점은 기본값이다

실행: python draw_the_change_of_the_policy_and_the_error.py --default <기본값의 시드 폴더들이 있는 폴더>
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
from look_inside_the_trainings_of_the_variants import COLUMN_OF_THE_DISTANCE_AT_THE_END, inside_of_the_training
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, NullFormatter
from variants_of_the_trainings import VARIANTS_OF_PPO

# 한 번 고칠 때 정책이 바뀌는 크기를 정하는 설정값들. 그림에는 이 넷의 변형만 넣는다.
SETTINGS_THAT_SET_THE_SIZE_OF_AN_UPDATE = ("learning_rate", "number_of_epochs", "number_of_minibatches", "clip_range")
COLORS_OF_THE_SETTINGS = ("#257de0", "#f47230", "#00b894", "#f2a600")
MARKERS_OF_THE_SETTINGS = ("o", "s", "^", "D")
COLOR_OF_THE_DEFAULT = "#191919"
MARKER_OF_THE_DEFAULT = "X"
LABEL_OF_THE_DEFAULT = "default"
SIZE_OF_THE_FIGURE_IN_INCHES = (8.6, 5.4)
SIZE_OF_A_MARKER = 46
TICKS_OF_THE_CHANGE = (0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0)
TICKS_OF_THE_ERROR = (0.2, 0.5, 1.0, 2.0, 5.0, 10.0)
# 무리 옆에 값을 적는 자리. 같은 자리에 겹치는 무리(학습률 1e-4와 되풀이 3번)가 있어,
# 설정값마다 위와 아래를 번갈아 쓴다.
LABELS_GO_ABOVE_THE_POINTS = (False, True, False, True)
# 무리의 가장 큰(또는 가장 작은) 오차에서 이 배수만큼 떨어진 곳에 글자를 적는다.
SHIFT_OF_A_LABEL = 1.16
HIGHEST_ERROR_OF_THE_PANEL = 14.0


@dataclass
class PointsOfOneValue:
    """설정값 하나를 한 값으로 놓은 학습들. 시드마다 점 하나다."""

    name_of_the_setting: str
    text_of_the_value: str
    changes_of_the_policy: list[float]
    errors_in_centimeters: list[float]


def parsed_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="한 번 고칠 때 정책이 바뀐 크기와 끝의 오차를 시드마다 점으로 그린다.")
    parser.add_argument("--default", type=Path, required=True, help="기본값으로 학습한 시드 폴더들이 있는 폴더")
    parser.add_argument("--variants", type=Path, required=True, help="변형의 폴더들이 있는 폴더")
    parser.add_argument("--picture", type=Path, required=True, help="그림을 저장할 파일")
    return parser.parse_args()


def points_in(folder: Path, name_of_the_setting: str, text_of_the_value: str) -> PointsOfOneValue:
    """폴더의 시드마다, 바뀐 크기와 목표 300개의 평균 오차를 읽는다."""
    changes = []
    errors = []
    for folder_of_a_seed in sorted(folder.glob(PATTERN_OF_THE_FOLDERS_OF_THE_SEEDS)):
        rows_of_the_evaluation = rows_of(folder_of_a_seed / NAME_OF_THE_TABLE_OF_THE_EVALUATION)
        inside = inside_of_the_training(rows_of(folder_of_a_seed / NAME_OF_THE_LOG), rows_of_the_evaluation)
        changes.append(inside.change_of_the_policy)
        errors.append(statistics.mean(float(row[COLUMN_OF_THE_DISTANCE_AT_THE_END]) for row in rows_of_the_evaluation))
    return PointsOfOneValue(name_of_the_setting, text_of_the_value, changes, errors)


def points_of_the_variants_in(folder: Path) -> list[PointsOfOneValue]:
    """그림에 넣을 설정값들의 변형 가운데, 학습한 폴더가 있는 것만 모은다."""
    all_points = []
    for variant in VARIANTS_OF_PPO:
        folder_of_the_variant = folder / variant.name_of_the_folder()
        if variant.name_of_the_setting in SETTINGS_THAT_SET_THE_SIZE_OF_AN_UPDATE and folder_of_the_variant.is_dir():
            all_points.append(points_in(folder_of_the_variant, variant.name_of_the_setting, variant.text_of_the_value))
    return all_points


def draw_the_points(panel: Axes, default: PointsOfOneValue, all_points: list[PointsOfOneValue]) -> None:
    for name, color, marker, label_goes_above in zip(
        SETTINGS_THAT_SET_THE_SIZE_OF_AN_UPDATE,
        COLORS_OF_THE_SETTINGS,
        MARKERS_OF_THE_SETTINGS,
        LABELS_GO_ABOVE_THE_POINTS,
        strict=True,
    ):
        label_of_the_legend: str | None = name
        for points in all_points:
            if points.name_of_the_setting != name:
                continue
            panel.scatter(
                points.changes_of_the_policy,
                points.errors_in_centimeters,
                s=SIZE_OF_A_MARKER,
                color=color,
                marker=marker,
                edgecolors="white",
                linewidths=0.8,
                label=label_of_the_legend,
                zorder=3,
            )
            label_of_the_legend = None
            write_the_value_next_to(panel, points, label_goes_above=label_goes_above)
    panel.scatter(
        default.changes_of_the_policy,
        default.errors_in_centimeters,
        s=SIZE_OF_A_MARKER + 10,
        color=COLOR_OF_THE_DEFAULT,
        marker=MARKER_OF_THE_DEFAULT,
        edgecolors="white",
        linewidths=0.8,
        label=LABEL_OF_THE_DEFAULT,
        zorder=4,
    )


def write_the_value_next_to(panel: Axes, points: PointsOfOneValue, *, label_goes_above: bool) -> None:
    """무리의 위나 아래에 설정값의 값을 적는다."""
    if label_goes_above:
        height = max(points.errors_in_centimeters) * SHIFT_OF_A_LABEL
        vertical_alignment = "bottom"
    else:
        height = min(points.errors_in_centimeters) / SHIFT_OF_A_LABEL
        vertical_alignment = "top"
    panel.annotate(
        points.text_of_the_value,
        xy=(statistics.median(points.changes_of_the_policy), height),
        ha="center",
        va=vertical_alignment,
        fontsize=9,
        color=COLOR_OF_THE_TEXT,
    )


def dress_the_panel(panel: Axes) -> None:
    panel.axhline(CRITERION_IN_CENTIMETERS, color=COLOR_OF_THE_SECONDARY_TEXT, linestyle=(0, (4, 3)), linewidth=1.0)
    panel.annotate(
        "criterion 1.5 cm",
        xy=(1.0, CRITERION_IN_CENTIMETERS),
        xycoords=("axes fraction", "data"),
        xytext=(-4, 3),
        textcoords="offset points",
        ha="right",
        va="bottom",
        fontsize=8.5,
        color=COLOR_OF_THE_SECONDARY_TEXT,
    )
    panel.set_xscale("log")
    panel.set_yscale("log")
    panel.set_ylim(top=HIGHEST_ERROR_OF_THE_PANEL)
    panel.set_xticks(TICKS_OF_THE_CHANGE)
    panel.set_yticks(TICKS_OF_THE_ERROR)
    panel.xaxis.set_major_formatter(FuncFormatter(text_of_a_small_number))
    panel.yaxis.set_major_formatter(FuncFormatter(short_text_of_a_number))
    for axis in (panel.xaxis, panel.yaxis):
        axis.set_minor_formatter(NullFormatter())
    panel.set_xlabel(
        "change of the policy in one update (approximate divergence, median of the first half)",
        fontsize=9,
        color=COLOR_OF_THE_TEXT,
    )
    panel.set_ylabel("mean distance at the end, 300 targets (cm)", fontsize=9, color=COLOR_OF_THE_TEXT)
    panel.tick_params(labelsize=8.5)
    panel.grid(visible=True, which="major", color=COLOR_OF_THE_GRID, linewidth=0.8)
    panel.set_axisbelow(True)
    panel.legend(fontsize=8.5, frameon=False, loc="lower right", title="one point: one seed", title_fontsize=8.5)
    for side in ("top", "right"):
        panel.spines[side].set_visible(False)


def text_of_a_small_number(value: float, _position: int) -> str:
    return f"{value:g}"


def main() -> None:
    arguments = parsed_arguments()
    default = points_in(arguments.default, LABEL_OF_THE_DEFAULT, LABEL_OF_THE_DEFAULT)
    all_points = points_of_the_variants_in(arguments.variants)
    figure = Figure(figsize=SIZE_OF_THE_FIGURE_IN_INCHES)
    panel = figure.subplots()
    draw_the_points(panel, default, all_points)
    dress_the_panel(panel)
    figure.tight_layout()
    figure.savefig(arguments.picture, dpi=DOTS_PER_INCH)
    print(f"[그림] 저장: {arguments.picture}")
    for points in [default, *all_points]:
        name = f"{points.name_of_the_setting}={points.text_of_the_value}"
        change = statistics.median(points.changes_of_the_policy)
        error = statistics.median(points.errors_in_centimeters)
        print(f"  {name:<28} | 바뀐 크기의 가운데값 {change:7.4f} | 오차의 가운데값 {error:5.2f} cm")


if __name__ == "__main__":
    main()
