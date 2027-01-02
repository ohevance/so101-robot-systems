"""Isaac Lab에서 실행한 보행 학습들을 한 표로 출력하고, 학습하는 과정을 그림 한 장에 그린다.

  1. 학습마다 한 줄씩 출력한다: 시드, 반복 수, 몸통 높이 보상의 목표와 가중치, 넘어진 비율, 명령한 속도와 실제 속도의
     차이, 성공률, 판정.
  2. 같은 표를 locomotion_trainings.csv로 저장한다.
  3. locomotion_trainings.png를 그린다. 위는 학습 중에 넘어져서 끝난 비율, 아래는 명령한 속도와 실제 속도의 차이다.

판정 기준은 locomotion_runs.py의 맨 위에 적혀 있다.
그림의 글은 영어로 적는다(한글 글꼴이 없는 PC에서도 같은 그림이 나오게).

실행: python summarize_locomotion_trainings.py --runs-directory <runs 폴더> [--runs-directory <다른 runs 폴더>]
      --output-directory <폴더> [--task <그림에 그릴 과제 이름의 일부>]
"""

import argparse
import csv
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as pyplot
from locomotion_runs import (
    MAX_VELOCITY_ERROR_MPS,
    MISSING_VALUE_TEXT,
    STANDING_VELOCITY_ERROR_MPS,
    TRAINING_DIRECTORY_SUFFIX,
    TRAINING_FALL_METRIC,
    VELOCITY_ERROR_METRIC,
    LocomotionRun,
    find_training_names,
    get_metric_curve,
    parse_iteration_values,
    read_run,
)
from matplotlib.axes import Axes

LINE_COLORS = ("#257de0", "#f47230", "#00b894", "#8e44ad", "#c9a227", "#191919", "#d6336c", "#7f8c8d")
TEXT_COLOR = "#191919"
GRID_COLOR = "#dddddd"
THRESHOLD_LINE_COLOR = "#666666"
FIGURE_SIZE_IN = (9.0, 6.6)
DOTS_PER_INCH = 160
PANELS_TOP_HEIGHT = 0.88
LEGEND_COLUMN_COUNT = 3
# 가로 기준선의 설명은 그래프의 오른쪽 바깥에 적는다(곡선과 겹치지 않는다). 그래프의 너비를 1로 볼 때의 위치다.
LABEL_X_BESIDE_PANEL = 1.01


@dataclass(frozen=True)
class RunLocation:
    """읽은 학습 기록과, 그 기록이 있는 runs 폴더."""

    run: LocomotionRun
    runs_directory: Path


def format_value(value: float | None, decimal_count: int) -> str:
    if value is None:
        return MISSING_VALUE_TEXT
    return f"{value:.{decimal_count}f}"


def print_table(runs: list[RunLocation]) -> None:
    print("이름                 | 과제                          | 시드 | 반복 | 목표 높이 | 가중치 | ", end="")
    print("넘어짐(밀지 않음) | 넘어짐(밂) | 속도의 차이 | 성공률 | 걷는가")
    for location in runs:
        run = location.run
        print(
            f"{run.name:20s} | {run.task:29s} | {run.seed:>4s} | {run.iterations:>4s} | {run.target_height:>9s} | "
            f"{run.height_reward_weight:>6s} | {format_value(run.fall_rate_without_pushes_percent, 2):>16s}% | "
            f"{format_value(run.fall_rate_with_pushes_percent, 2):>9s}% | "
            f"{format_value(run.velocity_error_mps, 3):>8s}m/s | "
            f"{format_value(run.success_rate, 3):>9s} | {run.walking_verdict}"
        )


def save_table_as_csv(runs: list[RunLocation], path: Path) -> None:
    column_names = [field.name for field in fields(LocomotionRun)]
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=column_names, lineterminator="\n")
        writer.writeheader()
        for location in runs:
            writer.writerow(asdict(location.run))
    print(f"[표] 저장: {path}")


def style_panel(panel: Axes, y_label: str) -> None:
    panel.set_ylabel(y_label, fontsize=9, color=TEXT_COLOR)
    panel.set_ylim(bottom=0.0)
    panel.grid(visible=True, color=GRID_COLOR, linewidth=0.6)
    panel.set_axisbelow(True)
    panel.tick_params(labelsize=8, colors=TEXT_COLOR)
    for side in ("top", "right"):
        panel.spines[side].set_visible(False)


def draw_threshold_line(panel: Axes, threshold: float, label_text: str) -> None:
    """가로 기준선을 긋고, 그래프의 오른쪽 바깥에 설명을 적는다."""
    panel.axhline(threshold, color=THRESHOLD_LINE_COLOR, linewidth=1.0, linestyle="--")
    panel.annotate(
        label_text,
        (LABEL_X_BESIDE_PANEL, threshold),
        xycoords=("axes fraction", "data"),
        ha="left",
        va="center",
        fontsize=8,
        color=TEXT_COLOR,
    )


def plot_trainings(runs: list[RunLocation], path: Path) -> None:
    figure, (upper, lower) = pyplot.subplots(2, 1, figsize=FIGURE_SIZE_IN, sharex=True)
    for location, color in zip(runs, LINE_COLORS, strict=False):
        values = parse_iteration_values(location.runs_directory / (location.run.name + TRAINING_DIRECTORY_SUFFIX))
        iterations, fall_rates = get_metric_curve(values, TRAINING_FALL_METRIC)
        upper.plot(iterations, fall_rates, color=color, linewidth=1.4, label=location.run.name)
        iterations, velocity_errors_mps = get_metric_curve(values, VELOCITY_ERROR_METRIC)
        lower.plot(iterations, velocity_errors_mps, color=color, linewidth=1.4)
    style_panel(upper, "share of episodes ended by a fall (in training)")
    style_panel(lower, "error of the linear velocity (m/s)")
    lower.set_xlabel("learning iteration", fontsize=9, color=TEXT_COLOR)
    draw_threshold_line(lower, MAX_VELOCITY_ERROR_MPS, f"{MAX_VELOCITY_ERROR_MPS} m/s\nlimit")
    draw_threshold_line(lower, STANDING_VELOCITY_ERROR_MPS, f"{STANDING_VELOCITY_ERROR_MPS} m/s\nstanding still")
    figure.legend(fontsize=8, frameon=False, loc="upper center", ncol=LEGEND_COLUMN_COUNT, labelcolor=TEXT_COLOR)
    figure.tight_layout(rect=(0.0, 0.0, 1.0, PANELS_TOP_HEIGHT))
    figure.savefig(path, dpi=DOTS_PER_INCH)
    pyplot.close(figure)
    print(f"[그림] 저장: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="보행 학습들을 한 표로 출력하고 그림 한 장에 그린다.")
    parser.add_argument("--runs-directory", type=Path, action="append", required=True, help="runs 폴더(여러 번 가능)")
    parser.add_argument("--output-directory", type=Path, required=True)
    parser.add_argument("--task", default="", help="이름에 이 글이 들어 있는 과제의 학습만 그림에 그린다")
    arguments = parser.parse_args()

    runs = []
    for runs_directory in arguments.runs_directory:
        for name in find_training_names(runs_directory):
            runs.append(RunLocation(read_run(runs_directory, name), runs_directory))
    print_table(runs)
    arguments.output_directory.mkdir(parents=True, exist_ok=True)
    save_table_as_csv(runs, arguments.output_directory / "locomotion_trainings.csv")
    plotted_runs = []
    for location in runs:
        if arguments.task in location.run.task:
            plotted_runs.append(location)
    if len(plotted_runs) > len(LINE_COLORS):
        raise SystemExit(f"그림 한 장에는 {len(LINE_COLORS)}개까지 그릴 수 있습니다. --task로 줄이세요.")
    plot_trainings(plotted_runs, arguments.output_directory / "locomotion_trainings.png")


if __name__ == "__main__":
    main()
