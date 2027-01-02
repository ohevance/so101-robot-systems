"""에이전트가 한 실험의 결과를 그림 한 장에 그린다.

- 왼쪽: 회차마다 에이전트가 쓴 후보들의 성공률(에피소드 100개). 점 하나가 후보 하나이고,
  선은 그때까지 가장 높았던 성공률이다.
- 가운데: 에이전트가 고른 후보와 사람이 설계한 보상으로 각각 1,000만 스텝을 학습한 정책들. 점 하나가 정책 하나다.
  점선은 합격 기준(85%)이다.
- 오른쪽: 로봇 파일의 모터 값에서 학습한 정책을 다른 팔에 맞추는 동안, 그 팔에서의 성공률. 선 하나가 정책 하나다.

    python plot_agent_experiment.py --results <결과 폴더> --figure <그림 파일>
"""

import argparse
import csv
from pathlib import Path

from compare_agent_and_human_rewards import AGENT_REWARD_LABEL, HUMAN_REWARD_LABEL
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

FIGURE_SIZE_IN = (12.6, 4.4)
PERCENT = 100.0
MILLION = 1_000_000
MAX_PANEL_PERCENT = 103.0
BLUE = "#257de0"
ORANGE = "#f47230"
ROUND_DOT_JITTER = 0.12
AREA_STYLES = (
    (AREA_NEAR_DEMONSTRATIONS, "near the demonstrations", BLUE, -0.12),
    (AREA_BETWEEN_DEMONSTRATIONS, "between the demonstrations", ORANGE, 0.12),
)
REWARD_TICK_LABELS = (
    (AGENT_REWARD_LABEL, "reward written\nby the agent"),
    (HUMAN_REWARD_LABEL, "reward designed\nby a person"),
)


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8") as file:
        return list(csv.DictReader(file))


def plot_candidates(axes: Axes, candidates_csv_path: Path) -> None:
    round_percents: dict[int, list[float]] = {}
    training_steps = 0
    for row in read_rows(candidates_csv_path):
        if row["success_rate"]:
            percents = round_percents.setdefault(int(row["round"]), [])
            percents.append(float(row["success_rate"]) * PERCENT)
            training_steps = max(training_steps, int(row["environment_steps"]))
    best_so_far = []
    max_percent = 0.0
    for round_number, percents in sorted(round_percents.items()):
        for index, percent in enumerate(percents):
            offset = (index - (len(percents) - 1) / 2) * ROUND_DOT_JITTER
            axes.scatter(round_number + offset, percent, s=36, color=BLUE, edgecolors="white", linewidths=0.7, zorder=3)
        max_percent = max(max_percent, *percents)
        best_so_far.append(max_percent)
    axes.plot(sorted(round_percents), best_so_far, color=BLUE, linewidth=2.0, label="best so far")
    axes.set_xticks(sorted(round_percents))
    axes.set_xlabel("agent round", fontsize=9.5, color=COLOR_OF_THE_TEXT)
    axes.set_ylabel("success rate (%), 100 evaluation episodes", fontsize=9.5, color=COLOR_OF_THE_TEXT)
    title = f"Rewards written by the agent ({training_steps / MILLION:.0f}M steps each)"
    axes.set_title(title, fontsize=11, color=COLOR_OF_THE_TEXT, loc="left")
    axes.legend(fontsize=8.5, frameon=False, loc="lower right")


def plot_comparison(axes: Axes, comparison_csv_path: Path) -> None:
    rows = read_rows(comparison_csv_path)
    for area, label, color, offset in AREA_STYLES:
        percents = []
        positions = []
        for position, (reward, _) in enumerate(REWARD_TICK_LABELS):
            for row in rows:
                if row["area"] == area and row["reward"] == reward:
                    percents.append(float(row["success_rate"]) * PERCENT)
                    positions.append(position + offset)
        axes.scatter(positions, percents, s=36, color=color, edgecolors="white", linewidths=0.7, label=label, zorder=3)
    plot_criterion_line(axes)
    axes.set_xticks(
        range(len(REWARD_TICK_LABELS)), [label for _, label in REWARD_TICK_LABELS], fontsize=9, color=COLOR_OF_THE_TEXT
    )
    axes.set_xlim(-0.6, len(REWARD_TICK_LABELS) - 0.4)
    axes.set_ylabel("success rate (%), 300 evaluation episodes", fontsize=9.5, color=COLOR_OF_THE_TEXT)
    axes.set_title("After 10M steps, one dot per policy", fontsize=11, color=COLOR_OF_THE_TEXT, loc="left")
    axes.legend(fontsize=8.5, frameon=False, loc="lower center")


def plot_adaptation(axes: Axes, directory: Path) -> None:
    max_trainings = 0
    for adaptation_csv_path in sorted(directory.glob("seed_*/adaptation.csv")):
        rows = read_rows(adaptation_csv_path)
        trainings = [int(row["completed_trainings"]) for row in rows]
        percents = [float(row["arm_success_rate"]) * PERCENT for row in rows]
        max_trainings = max(max_trainings, *trainings)
        axes.plot(trainings, percents, color=BLUE, linewidth=1.8, marker="o", markersize=5.5, markeredgecolor="white")
    plot_criterion_line(axes)
    axes.set_xticks(range(max_trainings + 1))
    axes.set_xlabel(
        "times the agent corrected the simulation\nand trained again", fontsize=9.5, color=COLOR_OF_THE_TEXT
    )
    axes.set_ylabel("success rate on the other arm (%)", fontsize=9.5, color=COLOR_OF_THE_TEXT)
    axes.set_title("Transfer to an arm with different motors", fontsize=11, color=COLOR_OF_THE_TEXT, loc="left")


def plot_criterion_line(axes: Axes) -> None:
    criterion_percent = MIN_SUCCESS_RATE * PERCENT
    axes.axhline(criterion_percent, color=COLOR_OF_THE_SECONDARY_TEXT, linestyle=(0, (4, 3)), linewidth=1.0)


def main() -> None:
    parser = argparse.ArgumentParser(description="에이전트가 한 실험의 결과를 그림 한 장에 그린다.")
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--figure", type=Path, required=True)
    arguments = parser.parse_args()
    figure = Figure(figsize=FIGURE_SIZE_IN, dpi=DOTS_PER_INCH)
    panels = figure.subplots(1, 3)
    plot_candidates(panels[0], arguments.results / "experiment/candidates.csv")
    plot_comparison(panels[1], arguments.results / "rewards_of_the_agent_and_a_person.csv")
    plot_adaptation(panels[2], arguments.results / "adaptation")
    for axes in panels:
        axes.set_ylim(-2.0, MAX_PANEL_PERCENT)
        axes.grid(axis="y", color=COLOR_OF_THE_GRID, linewidth=0.8)
        axes.set_axisbelow(True)
        axes.tick_params(colors=COLOR_OF_THE_SECONDARY_TEXT, labelsize=8.5)
        for name in ("top", "right"):
            axes.spines[name].set_visible(False)
        for name in ("left", "bottom"):
            axes.spines[name].set_color(COLOR_OF_THE_GRID)
    figure.tight_layout(w_pad=2.2)
    figure.savefig(arguments.figure)
    print(f"[그림] 저장: {arguments.figure}")


if __name__ == "__main__":
    main()
