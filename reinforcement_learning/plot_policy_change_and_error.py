"""신경망을 한 번 업데이트할 때 정책이 바뀐 크기와, 학습을 마친 정책의 오차를 시드마다 점 하나로 그린다.

PPO의 설정값 가운데 4개(학습률, 에포크의 수, 미니배치의 수, 클리핑 범위)는 모두 '신경망을 한 번 업데이트할 때 정책이
얼마나 바뀌는가'를 정한다. 4개를 한 그림에 모아, 정책이 크게 바뀔수록 오차가 어떻게 되는지를 본다.

- 가로축: 정책이 바뀐 크기(approximate_kl_divergence). 학습의 앞쪽 절반의 중앙값이고 로그 눈금이다
- 세로축: 목표 300개의 평균 오차(cm). 로그 눈금이고, 점선은 합격 기준(1.5cm)이다
- 점 하나가 시드 하나의 학습이다. 색과 모양은 바꾼 설정값이고, 점들 옆의 글자는 그 값이다. 검은 점은 기본값이다

실행: python plot_policy_change_and_error.py --default <기본값의 시드 폴더들이 있는 폴더>
      --variants <변형의 폴더들이 있는 폴더> --image <그림을 저장할 파일>
"""

import argparse
import statistics
from dataclasses import dataclass
from pathlib import Path

from analyze_ppo_variant_trainings import FINAL_ERROR_COLUMN, analyze_training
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
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, NullFormatter
from training_variants import PPO_VARIANTS

# 신경망을 한 번 업데이트할 때 정책이 바뀌는 크기를 정하는 설정값들. 그림에는 이 4개의 변형만 넣는다.
UPDATE_SIZE_SETTINGS = ("learning_rate", "epoch_count", "minibatch_count", "clip_range")
SETTING_COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600")
SETTING_MARKERS = ("o", "s", "^", "D")
DEFAULT_COLOR = "#191919"
DEFAULT_MARKER = "X"
DEFAULT_LABEL = "default"
FIGURE_SIZE_INCHES = (8.6, 5.4)
MARKER_SIZE = 46
CHANGE_TICKS = (0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0)
ERROR_TICKS = (0.2, 0.5, 1.0, 2.0, 5.0, 10.0)
# 점들 옆에 값을 적는 위치. 같은 위치에 겹치는 점들(학습률 1e-4와 에포크 3번)이 있어서,
# 설정값마다 위와 아래를 번갈아 쓴다.
ARE_LABELS_ABOVE_POINTS = (False, True, False, True)
# 점들 가운데 최대(또는 최소) 오차에서 이 배수만큼 떨어진 곳에 글자를 적는다.
LABEL_OFFSET_RATIO = 1.16
MAX_PANEL_ERROR_CM = 14.0


@dataclass
class ValuePoints:
    """설정값 하나를 한 값으로 정하고 학습한 결과들. 시드마다 점 하나다."""

    setting_name: str
    value_text: str
    policy_changes: list[float]
    errors_cm: list[float]


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="신경망을 한 번 업데이트할 때 정책이 바뀐 크기와 학습을 마친 정책의 오차를 시드마다 점으로 그린다."
    )
    parser.add_argument("--default", type=Path, required=True, help="기본값으로 학습한 시드 폴더들이 있는 폴더")
    parser.add_argument("--variants", type=Path, required=True, help="변형의 폴더들이 있는 폴더")
    parser.add_argument("--image", type=Path, required=True, help="그림을 저장할 파일")
    return parser.parse_args()


def read_value_points(directory: Path, setting_name: str, value_text: str) -> ValuePoints:
    """폴더의 시드마다, 정책이 바뀐 크기와 목표 300개의 평균 오차를 읽는다."""
    policy_changes = []
    errors_cm = []
    for seed_directory in sorted(directory.glob(SEED_DIRECTORY_PATTERN)):
        evaluation_rows = read_rows(seed_directory / EVALUATION_TABLE_NAME)
        analysis = analyze_training(read_rows(seed_directory / LOG_FILE_NAME), evaluation_rows)
        policy_changes.append(analysis.policy_change)
        errors_cm.append(statistics.mean(float(row[FINAL_ERROR_COLUMN]) for row in evaluation_rows))
    return ValuePoints(setting_name, value_text, policy_changes, errors_cm)


def read_variant_points(directory: Path) -> list[ValuePoints]:
    """그림에 넣을 설정값들의 변형 가운데, 학습 결과 폴더가 있는 것만 모은다."""
    all_points = []
    for variant in PPO_VARIANTS:
        variant_directory = directory / variant.get_directory_name()
        if variant.setting_name in UPDATE_SIZE_SETTINGS and variant_directory.is_dir():
            all_points.append(read_value_points(variant_directory, variant.setting_name, variant.value_text))
    return all_points


def draw_points(panel: Axes, default: ValuePoints, all_points: list[ValuePoints]) -> None:
    for name, color, marker, is_label_above in zip(
        UPDATE_SIZE_SETTINGS,
        SETTING_COLORS,
        SETTING_MARKERS,
        ARE_LABELS_ABOVE_POINTS,
        strict=True,
    ):
        legend_label: str | None = name
        for points in all_points:
            if points.setting_name != name:
                continue
            panel.scatter(
                points.policy_changes,
                points.errors_cm,
                s=MARKER_SIZE,
                color=color,
                marker=marker,
                edgecolors="white",
                linewidths=0.8,
                label=legend_label,
                zorder=3,
            )
            legend_label = None
            annotate_value(panel, points, is_label_above=is_label_above)
    panel.scatter(
        default.policy_changes,
        default.errors_cm,
        s=MARKER_SIZE + 10,
        color=DEFAULT_COLOR,
        marker=DEFAULT_MARKER,
        edgecolors="white",
        linewidths=0.8,
        label=DEFAULT_LABEL,
        zorder=4,
    )


def annotate_value(panel: Axes, points: ValuePoints, *, is_label_above: bool) -> None:
    """점들의 위나 아래에 설정값을 적는다."""
    if is_label_above:
        height = max(points.errors_cm) * LABEL_OFFSET_RATIO
        vertical_alignment = "bottom"
    else:
        height = min(points.errors_cm) / LABEL_OFFSET_RATIO
        vertical_alignment = "top"
    panel.annotate(
        points.value_text,
        xy=(statistics.median(points.policy_changes), height),
        ha="center",
        va=vertical_alignment,
        fontsize=9,
        color=TEXT_COLOR,
    )


def style_panel(panel: Axes) -> None:
    panel.axhline(SUCCESS_THRESHOLD_CM, color=SECONDARY_TEXT_COLOR, linestyle=(0, (4, 3)), linewidth=1.0)
    panel.annotate(
        "criterion 1.5 cm",
        xy=(1.0, SUCCESS_THRESHOLD_CM),
        xycoords=("axes fraction", "data"),
        xytext=(-4, 3),
        textcoords="offset points",
        ha="right",
        va="bottom",
        fontsize=8.5,
        color=SECONDARY_TEXT_COLOR,
    )
    panel.set_xscale("log")
    panel.set_yscale("log")
    panel.set_ylim(top=MAX_PANEL_ERROR_CM)
    panel.set_xticks(CHANGE_TICKS)
    panel.set_yticks(ERROR_TICKS)
    panel.xaxis.set_major_formatter(FuncFormatter(format_small_number))
    panel.yaxis.set_major_formatter(FuncFormatter(format_short_number))
    for axis in (panel.xaxis, panel.yaxis):
        axis.set_minor_formatter(NullFormatter())
    panel.set_xlabel(
        "policy change per update (approximate KL divergence, median of the first half)",
        fontsize=9,
        color=TEXT_COLOR,
    )
    panel.set_ylabel("mean final distance, 300 targets (cm)", fontsize=9, color=TEXT_COLOR)
    panel.tick_params(labelsize=8.5)
    panel.grid(visible=True, which="major", color=GRID_COLOR, linewidth=0.8)
    panel.set_axisbelow(True)
    panel.legend(fontsize=8.5, frameon=False, loc="lower right", title="one point: one seed", title_fontsize=8.5)
    for side in ("top", "right"):
        panel.spines[side].set_visible(False)


def format_small_number(value: float, _position: int) -> str:
    return f"{value:g}"


def main() -> None:
    arguments = parse_arguments()
    default = read_value_points(arguments.default, DEFAULT_LABEL, DEFAULT_LABEL)
    all_points = read_variant_points(arguments.variants)
    figure = Figure(figsize=FIGURE_SIZE_INCHES)
    panel = figure.subplots()
    draw_points(panel, default, all_points)
    style_panel(panel)
    figure.tight_layout()
    figure.savefig(arguments.image, dpi=DOTS_PER_INCH)
    print(f"[그림] 저장: {arguments.image}")
    for points in [default, *all_points]:
        name = f"{points.setting_name}={points.value_text}"
        change = statistics.median(points.policy_changes)
        error = statistics.median(points.errors_cm)
        print(f"  {name:<28} | 바뀐 크기의 중앙값 {change:7.4f} | 오차의 중앙값 {error:5.2f} cm")


if __name__ == "__main__":
    main()
