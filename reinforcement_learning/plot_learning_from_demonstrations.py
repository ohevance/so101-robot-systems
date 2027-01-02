"""시범에서 시작한 강화학습과 시범 없이 한 강화학습의 결과를 한 장에 그린다.

- 왼쪽: 학습하는 동안의 성공률. 가로축은 환경의 스텝 수, 세로축은 시범의 위치들 사이에서 평가한
  에피소드 100개의 성공률(%)이다.
  가는 선은 시드 하나의 결과이고, 굵은 선은 시드들의 중앙값이다.
- 오른쪽: 학습을 마친 뒤 에피소드 300개로 평가한 성공률. 점 하나가 시드 하나다.
  파랑은 시범의 위치 주변(near), 주황은 시범의 위치들 사이(wide)다.
  세로 점선은 평가하기 전에 정한 합격 기준(85%)이다.

    python plot_learning_from_demonstrations.py --policies <정책 폴더> \
        --summary <policies_on_the_real_desk.csv> --figure <그림 파일>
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
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from real_table_environment import (
    AREA_BETWEEN_DEMONSTRATIONS,
    AREA_NEAR_DEMONSTRATIONS,
    MIN_SUCCESS_RATE,
)

TRAINING_LOG_NAME = "training_log.csv"
FIGURE_SIZE_INCHES = (10.4, 4.8)
MILLION = 1_000_000
PERCENT = 100.0
MAX_PLOTTED_PERCENT = 103.0
# 정책의 이름(폴더와 표에 쓰인 이름), 그림의 범례에 쓰는 말, 색
TRAINING_CURVES = (
    ("corrected", "imitation + RL residual, success reward only", "#257de0"),
    ("scratch_stages", "no demonstrations, five hand-designed reward stages", "#f2a600"),
    ("scratch_success", "no imitation, success reward only", "#191919"),
)
POLICY_LABELS = (
    ("replay", "nearest demonstration,\nreplayed"),
    ("imitation", "imitation (ACT)"),
    ("corrected", "imitation + RL residual"),
    ("follower", "RL, demonstration\ntracking reward"),
    ("scratch_stages", "RL, no demonstrations,\nfive hand-designed reward stages"),
    ("scratch_success", "RL, no imitation,\nsuccess reward only"),
)
AREA_STYLES = (
    (AREA_NEAR_DEMONSTRATIONS, "near the demonstrations", "#257de0", -0.14),
    (AREA_BETWEEN_DEMONSTRATIONS, "between the demonstrations", "#f47230", 0.14),
)


def read_success_curve(log_path: Path) -> tuple[list[float], list[float]]:
    """평가를 한 갱신들의 (환경 스텝 수, 성공률 %)."""
    million_steps = []
    percents = []
    with log_path.open(encoding="utf-8") as file:
        for row in csv.DictReader(file):
            if row["evaluation_success_rate"]:
                million_steps.append(int(row["environment_steps"]) / MILLION)
                percents.append(float(row["evaluation_success_rate"]) * PERCENT)
    return million_steps, percents


def plot_training_curves(axes: Axes, policies_directory: Path) -> None:
    for policy_name, label, color in TRAINING_CURVES:
        curves = []
        million_steps: list[float] = []
        for log_path in sorted((policies_directory / policy_name).glob(f"seed_*/{TRAINING_LOG_NAME}")):
            million_steps, percents = read_success_curve(log_path)
            curves.append(percents)
            axes.plot(million_steps, percents, color=color, linewidth=0.8, alpha=0.45)
        if curves:
            axes.plot(million_steps, numpy.median(curves, axis=0), color=color, linewidth=2.4, label=label)
    axes.set_ylim(-2.0, MAX_PLOTTED_PERCENT)
    axes.set_xlabel("environment steps (million)", fontsize=9.5, color=COLOR_OF_THE_TEXT)
    axes.set_ylabel("success rate (%), 100 evaluation episodes", fontsize=9.5, color=COLOR_OF_THE_TEXT)
    axes.set_title("During training", fontsize=11.5, color=COLOR_OF_THE_TEXT, loc="left")
    axes.legend(fontsize=8.5, frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.14))


def plot_evaluation(axes: Axes, summary_path: Path) -> None:
    with summary_path.open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    for area, label, color, vertical_offset in AREA_STYLES:
        percents = []
        y_positions = []
        for row_index, (policy_name, _) in enumerate(POLICY_LABELS):
            for row in rows:
                if row["area"] == area and row["policy"] == policy_name:
                    percents.append(float(row["success_rate"]) * PERCENT)
                    y_positions.append(row_index + vertical_offset)
        axes.scatter(
            percents, y_positions, s=34, color=color, edgecolors="white", linewidths=0.7, label=label, zorder=3
        )
    axes.axvline(MIN_SUCCESS_RATE * PERCENT, color=COLOR_OF_THE_SECONDARY_TEXT, linestyle=(0, (4, 3)), linewidth=1.0)
    labels = [label for _, label in POLICY_LABELS]
    axes.set_yticks(range(len(labels)), labels, fontsize=9, color=COLOR_OF_THE_TEXT)
    axes.invert_yaxis()
    axes.set_xlim(-2.0, MAX_PLOTTED_PERCENT)
    axes.set_xlabel("success rate (%), 300 evaluation episodes; dashed: 85%", fontsize=9.5, color=COLOR_OF_THE_TEXT)
    axes.set_title("After training, one dot per seed", fontsize=11.5, color=COLOR_OF_THE_TEXT, loc="left")
    axes.legend(fontsize=8.5, frameon=False, loc="upper center", bbox_to_anchor=(0.4, -0.14), ncols=2)


def main() -> None:
    parser = argparse.ArgumentParser(description="시범에서 시작한 강화학습과 시범 없이 한 강화학습을 그린다.")
    parser.add_argument("--policies", type=Path, required=True)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--figure", type=Path, required=True)
    arguments = parser.parse_args()
    figure = Figure(figsize=FIGURE_SIZE_INCHES, dpi=DOTS_PER_INCH, layout="constrained")
    left_axes, right_axes = figure.subplots(1, 2, width_ratios=(1.0, 1.1))
    plot_training_curves(left_axes, arguments.policies)
    plot_evaluation(right_axes, arguments.summary)
    for axes in (left_axes, right_axes):
        axes.set_axisbelow(True)
        axes.grid(visible=True, color=COLOR_OF_THE_GRID, linewidth=0.8)
        axes.spines[["top", "right"]].set_visible(False)
        axes.tick_params(labelsize=9, colors=COLOR_OF_THE_TEXT)
    arguments.figure.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(arguments.figure)
    print(f"[그림] 저장: {arguments.figure}")


if __name__ == "__main__":
    main()
