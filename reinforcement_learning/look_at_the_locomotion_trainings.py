"""Isaac Lab으로 돌린 보행 학습들을 한 표로 찍고, 그 흐름을 한 그림에 그린다.

  1. 학습마다 한 줄: 시드, 반복 수, 몸통 높이 보상의 목표와 가중치, 넘어진 비율, 선속도 오차, 성공 비율, 판정.
  2. 같은 표를 locomotion_trainings.csv로 저장한다.
  3. locomotion_trainings.png를 그린다. 위 칸은 학습 중에 넘어져 끝난 비율, 아래 칸은 선속도 오차다.

판정의 기준은 locomotion_runs.py의 머리글에 있다.
그림의 글은 영어로 적는다(한글 글꼴이 없는 PC에서도 같은 그림이 나오게).

사용:  python look_at_the_locomotion_trainings.py --runs-folder <runs 폴더> [--runs-folder <다른 runs 폴더>]
           --output-folder <폴더> [--task <그림에 그릴 과제의 이름의 일부>]
"""

import argparse
import csv
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as pyplot
from locomotion_runs import (
    END_OF_THE_NAME_OF_A_TRAINING,
    MOST_VELOCITY_ERROR,
    NAME_OF_THE_FALLS_IN_TRAINING,
    NAME_OF_THE_VELOCITY_ERROR,
    VELOCITY_ERROR_WHEN_STANDING_STILL,
    WORD_FOR_A_MISSING_VALUE,
    LocomotionRun,
    curve_of,
    names_of_the_trainings,
    read_the_run,
    values_of_each_iteration,
)
from matplotlib.axes import Axes

COLORS_OF_THE_LINES = ("#257de0", "#f47230", "#00b894", "#8e44ad", "#c9a227", "#191919", "#d6336c", "#7f8c8d")
INK = "#191919"
GRAY_OF_THE_GRID = "#dddddd"
GRAY_OF_A_LEVEL = "#666666"
SIZE_OF_THE_FIGURE_IN_INCHES = (9.0, 6.6)
DOTS_PER_INCH = 160
TOP_END_OF_THE_PANELS = 0.88
COLUMNS_OF_THE_LEGEND = 3
# 가로로 그은 선의 글은 칸의 오른쪽 바깥에 적는다(선들과 겹치지 않게). 칸의 가로를 1로 볼 때의 자리다.
PLACE_OF_THE_WORDS_BESIDE_THE_PANEL = 1.01


@dataclass(frozen=True)
class RunAndItsFolder:
    """읽은 실행과, 그 실행이 있는 runs 폴더."""

    run: LocomotionRun
    folder_of_the_runs: Path


def words_of(value: float | None, decimals: int) -> str:
    if value is None:
        return WORD_FOR_A_MISSING_VALUE
    return f"{value:.{decimals}f}"


def print_the_table(runs: list[RunAndItsFolder]) -> None:
    print("이름                 | 과제                          | 시드 | 반복 | 목표 높이 | 가중치 | ", end="")
    print("넘어짐(밀지 않음) | 넘어짐(밂) | 선속도 오차 | 성공 비율 | 걷는가")
    for item in runs:
        run = item.run
        print(
            f"{run.name:20s} | {run.task:29s} | {run.seed:>4s} | {run.iterations:>4s} | {run.target_height:>9s} | "
            f"{run.weight_of_the_height:>6s} | {words_of(run.falls_without_pushes, 2):>16s}% | "
            f"{words_of(run.falls_with_pushes, 2):>9s}% | {words_of(run.velocity_error, 3):>8s}m/s | "
            f"{words_of(run.success_rate, 3):>9s} | {run.walks}"
        )


def save_the_table(runs: list[RunAndItsFolder], path: Path) -> None:
    names_of_the_columns = [field.name for field in fields(LocomotionRun)]
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=names_of_the_columns, lineterminator="\n")
        writer.writeheader()
        for item in runs:
            writer.writerow(asdict(item.run))
    print(f"[표] 저장: {path}")


def dress_the_panel(panel: Axes, label_of_y: str) -> None:
    panel.set_ylabel(label_of_y, fontsize=9, color=INK)
    panel.set_ylim(bottom=0.0)
    panel.grid(visible=True, color=GRAY_OF_THE_GRID, linewidth=0.6)
    panel.set_axisbelow(True)
    panel.tick_params(labelsize=8, colors=INK)
    for side in ("top", "right"):
        panel.spines[side].set_visible(False)


def draw_a_level(panel: Axes, level: float, words: str) -> None:
    """가로로 선 하나를 긋고, 칸의 오른쪽 바깥에 글을 적는다."""
    panel.axhline(level, color=GRAY_OF_A_LEVEL, linewidth=1.0, linestyle="--")
    panel.annotate(
        words,
        (PLACE_OF_THE_WORDS_BESIDE_THE_PANEL, level),
        xycoords=("axes fraction", "data"),
        ha="left",
        va="center",
        fontsize=8,
        color=INK,
    )


def draw_the_trainings(runs: list[RunAndItsFolder], path: Path) -> None:
    figure, (upper, lower) = pyplot.subplots(2, 1, figsize=SIZE_OF_THE_FIGURE_IN_INCHES, sharex=True)
    for item, color in zip(runs, COLORS_OF_THE_LINES, strict=False):
        values = values_of_each_iteration(item.folder_of_the_runs / (item.run.name + END_OF_THE_NAME_OF_A_TRAINING))
        iterations, falls = curve_of(values, NAME_OF_THE_FALLS_IN_TRAINING)
        upper.plot(iterations, falls, color=color, linewidth=1.4, label=item.run.name)
        iterations, errors = curve_of(values, NAME_OF_THE_VELOCITY_ERROR)
        lower.plot(iterations, errors, color=color, linewidth=1.4)
    dress_the_panel(upper, "share of episodes ended by a fall (in training)")
    dress_the_panel(lower, "error of the linear velocity (m/s)")
    lower.set_xlabel("learning iteration", fontsize=9, color=INK)
    draw_a_level(lower, MOST_VELOCITY_ERROR, f"{MOST_VELOCITY_ERROR} m/s\nlimit")
    draw_a_level(lower, VELOCITY_ERROR_WHEN_STANDING_STILL, f"{VELOCITY_ERROR_WHEN_STANDING_STILL} m/s\nstanding still")
    figure.legend(fontsize=8, frameon=False, loc="upper center", ncol=COLUMNS_OF_THE_LEGEND, labelcolor=INK)
    figure.tight_layout(rect=(0.0, 0.0, 1.0, TOP_END_OF_THE_PANELS))
    figure.savefig(path, dpi=DOTS_PER_INCH)
    pyplot.close(figure)
    print(f"[그림] 저장: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="보행 학습들을 한 표로 찍고 한 그림에 그린다.")
    parser.add_argument("--runs-folder", type=Path, action="append", required=True, help="실행 폴더들이 든 폴더")
    parser.add_argument("--output-folder", type=Path, required=True)
    parser.add_argument("--task", default="", help="그림에는 과제의 이름에 이 글이 든 학습만 그린다")
    arguments = parser.parse_args()

    runs = []
    for folder_of_the_runs in arguments.runs_folder:
        for name in names_of_the_trainings(folder_of_the_runs):
            runs.append(RunAndItsFolder(read_the_run(folder_of_the_runs, name), folder_of_the_runs))
    print_the_table(runs)
    arguments.output_folder.mkdir(parents=True, exist_ok=True)
    save_the_table(runs, arguments.output_folder / "locomotion_trainings.csv")
    runs_to_draw = []
    for item in runs:
        if arguments.task in item.run.task:
            runs_to_draw.append(item)
    if len(runs_to_draw) > len(COLORS_OF_THE_LINES):
        raise SystemExit(f"한 그림에는 {len(COLORS_OF_THE_LINES)}개까지 그린다. --task로 줄인다.")
    draw_the_trainings(runs_to_draw, arguments.output_folder / "locomotion_trainings.png")


if __name__ == "__main__":
    main()
