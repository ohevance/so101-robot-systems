"""손이 정육면체 돌리기를 학습하는 과정과, 학습한 뒤의 결과를 그림 한 장에 그린다.

- 왼쪽: 학습한 스텝에 따른, 25초에 돌린 바퀴 수. 가는 선은 시드 하나이고, 굵은 선은 시드들의 중앙값이다.
- 가운데: 그때 떨어뜨린 비율. 왼쪽과 가운데는 학습 도중에 명령에 무작위 변화를 넣지 않고 에피소드 128개로 평가한
  것이다. 마찰과 무게와 모터의 값이 서로 다른 손들이다.
- 오른쪽: 학습한 뒤에 평가한 결과. 점은 중앙값이고, 선은 10%에서 90%까지다. 점선은 평가하기 전에 정한 합격
  기준(2바퀴)이다.
파란색은 정육면체를 보지 않고 학습한 것, 주황색은 카메라로 본 정육면체의 위치와 방향을 받고 학습한 것이다.

실행: python plot_cube_rotation_learning.py --results <결과 폴더> --figure <그림 파일>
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
from evaluate_cube_rotation_policies import (
    CONDITION_NOMINAL,
    MIN_REVOLUTIONS,
    RESULTS_TABLE_NAME,
)
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from train_cube_rotation_with_ppo import TRAINING_LOG_NAME

BLUE = "#2a78d6"
ORANGE = "#eb6834"
MILLION = 1_000_000
PERCENT = 100.0
# 정책 폴더의 이름은 <학습 방법>_seed_<번호>다. 학습 방법마다 그림에 적을 말과 색.
VARIANTS = {
    "by_feel": ("does not see the cube", BLUE),
    "by_sight": ("sees the cube", ORANGE),
}


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8") as file:
        return list(csv.DictReader(file))


def style_axes(panel: Axes, title: str, x_label: str) -> None:
    panel.set_title(title, fontsize=11, color=COLOR_OF_THE_TEXT, loc="left")
    panel.set_xlabel(x_label, fontsize=9.5, color=COLOR_OF_THE_TEXT)
    panel.tick_params(colors=COLOR_OF_THE_SECONDARY_TEXT, labelsize=8.5)
    for side, line in panel.spines.items():
        line.set_visible(side in ("left", "bottom"))
        line.set_color(COLOR_OF_THE_GRID)
    panel.grid(color=COLOR_OF_THE_GRID, linewidth=0.8)
    panel.set_axisbelow(True)


def get_variant_name(policy_name: str) -> str:
    return policy_name.rsplit("_seed_", 1)[0]


def read_log_column(log: list[dict[str, str]], column: str) -> numpy.ndarray:
    return numpy.array([float(row[column]) for row in log])


def plot_learning_curves(panel: Axes, results: Path, column: str, scale: float) -> None:
    for variant, (_, color) in VARIANTS.items():
        logs = [
            read_rows(directory / TRAINING_LOG_NAME)
            for directory in sorted((results / "policies").glob(f"{variant}_seed_*"))
        ]
        if not logs:
            continue
        curves = numpy.array([read_log_column(log, column) for log in logs]) * scale
        steps = [int(row["environment_steps"]) / MILLION for row in logs[0]]
        for curve in curves:
            panel.plot(steps, curve, color=color, linewidth=0.9, alpha=0.4)
        panel.plot(steps, numpy.median(curves, axis=0), color=color, linewidth=2.2)


def plot_policy_results(panel: Axes, results: Path) -> None:
    rows = [row for row in read_rows(results / RESULTS_TABLE_NAME) if row["condition"] == CONDITION_NOMINAL]
    policy_labels = []
    for row_index, row in enumerate(rows):
        color = COLOR_OF_THE_SECONDARY_TEXT
        policy_label = row["policy"]
        if get_variant_name(policy_label) in VARIANTS:
            color = VARIANTS[get_variant_name(policy_label)][1]
            policy_label = "seed " + policy_label.rsplit("_seed_", 1)[1]
        percentile_10, median, percentile_90 = (
            float(row[column])
            for column in ("revolutions_percentile_10", "median_revolutions", "revolutions_percentile_90")
        )
        panel.plot(
            [percentile_10, percentile_90], [row_index, row_index], color=color, linewidth=2.0, solid_capstyle="round"
        )
        panel.plot([median], [row_index], color=color, marker="o", markersize=7)
        drop_percent = float(row["drop_rate"]) * PERCENT
        drop_label = f"drops {drop_percent:.0f}%"
        panel.annotate(
            drop_label,
            (percentile_90, row_index),
            xytext=(8, 0),
            textcoords="offset points",
            va="center",
            fontsize=8.5,
            color=COLOR_OF_THE_TEXT,
        )
        policy_labels.append(policy_label)
    panel.axvline(MIN_REVOLUTIONS, color=COLOR_OF_THE_SECONDARY_TEXT, linewidth=1.1, linestyle="--")
    panel.set_yticks(range(len(policy_labels)), policy_labels, fontsize=9, color=COLOR_OF_THE_TEXT)
    panel.invert_yaxis()
    panel.margins(x=0.18)
    style_axes(panel, f"After learning, {int(rows[0]['episode_count']):,} episodes each", "revolutions in 25 s")


def main() -> None:
    parser = argparse.ArgumentParser(description="손이 학습하는 과정과 학습한 뒤의 결과를 그린다.")
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--figure", type=Path, required=True)
    arguments = parser.parse_args()
    figure = Figure(figsize=(12.6, 4.4), layout="constrained")
    left, center, right = figure.subplots(1, 3)
    plot_learning_curves(left, arguments.results, "evaluation_median_revolutions", 1.0)
    style_axes(left, "Revolutions in 25 s, 128 episodes", "steps (million)")
    plot_learning_curves(center, arguments.results, "evaluation_drop_rate", PERCENT)
    style_axes(center, "Drops (%), 128 episodes", "steps (million)")
    plot_policy_results(right, arguments.results)
    legend_handles = [Line2D([], [], color=color, linewidth=2.2, label=label) for label, color in VARIANTS.values()]
    figure.legend(
        handles=legend_handles, loc="outside lower center", ncols=len(legend_handles), fontsize=9, frameon=False
    )
    figure.savefig(arguments.figure, dpi=DOTS_PER_INCH)
    print(f"[그림] 저장: {arguments.figure}")


if __name__ == "__main__":
    main()
