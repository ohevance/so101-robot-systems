"""MuJoCo로 옮긴 걷기에서 조건을 하나씩 바꿀 때 넘어진 비율을 그린다.

칸마다 바꾼 것이 하나다: 미는 빠르기, 바닥의 마찰, 몸통의 무게, 행동이 늦게 닿는 시간. 회색 점선이 기준(5%)이다.
가운데가 비어 있는 점은 바꾸지 않은 모델이다. 0%에서 겹치는 선이 보이도록 로봇마다 조금씩 옆으로 옮겨 찍는다.

실행: python draw_the_walk_in_mujoco.py --table <walk_in_mujoco.csv> --picture <그림 파일.png>
"""

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as pyplot
from draw_the_arm_on_the_pictures import DOTS_PER_INCH, POINTS_OF_THE_SMALL_TEXT, use_a_korean_font
from locomotion_runs import MOST_PERCENT_OF_FALLS
from matplotlib.axes import Axes
from try_the_walk_in_mujoco import (
    FRICTIONS,
    ON_A_FIRM_FLOOR,
    SPEEDS_OF_THE_PUSHES,
    STEPS_OF_DELAY,
    WEIGHTS_OF_THE_TRUNK,
)
from walk_in_mujoco import SECONDS_OF_A_CONTROL_STEP
from walking_robots import UNITREE_G1, UNITREE_GO2, UNITREE_H1

MILLISECONDS_PER_SECOND = 1000.0
HIGHEST_PERCENT = 104.0
GRAY_OF_THE_LIMIT = "#8a9099"
NAMES_AND_COLORS = {
    UNITREE_H1.name: ("H1(휴머노이드)", "#257de0"),
    UNITREE_G1.name: ("G1(휴머노이드)", "#f47230"),
    UNITREE_GO2.name: ("Go2(네 발)", "#00b894"),
}
# Go2의 모델에는 발의 마찰이 0.8로 따로 적혀 있고, 바닥의 것보다 먼저 쓰인다. H1과 G1에서는 바닥과 같은 1.0이다.
FRICTION_OF_THE_FEET_OF_GO2 = 0.8
# 칸의 가로 너비를 1로 볼 때, 로봇마다 옆으로 옮겨 찍는 만큼.
SHIFTS_TO_THE_SIDE = {UNITREE_H1.name: -0.008, UNITREE_G1.name: 0.0, UNITREE_GO2.name: 0.008}


@dataclass(frozen=True)
class PanelOfAChange:
    """바꾼 것 하나. unchanged는 바꾸지 않은 모델의 값이다."""

    title: str
    words_below: str
    prefix: str
    values: tuple[float, ...]
    unchanged: float
    # 표의 값을 가로축의 값으로 바꾸는 곱.
    times: float = 1.0
    # Go2만 처음 값이 다를 때.
    unchanged_of_go2: float | None = None

    def place_without_the_change(self, robot: str) -> float:
        """바꾸지 않은 모델이 놓이는 가로축의 자리."""
        value = self.unchanged
        if robot == UNITREE_GO2.name and self.unchanged_of_go2 is not None:
            value = self.unchanged_of_go2
        return value * self.times


PANELS = (
    PanelOfAChange("걷는 도중에 밀기", "미는 빠르기(m/s까지)", "push", SPEEDS_OF_THE_PUSHES, 0.0),
    PanelOfAChange(
        "미끄러운 바닥", "마찰 계수", "friction", FRICTIONS, 1.0, unchanged_of_go2=FRICTION_OF_THE_FEET_OF_GO2
    ),
    PanelOfAChange("몸통의 무게", "처음 무게의 배수", "trunk", WEIGHTS_OF_THE_TRUNK, 1.0),
    PanelOfAChange(
        "행동이 늦게 닿기",
        "늦은 시간(ms)",
        "delay",
        STEPS_OF_DELAY,
        0.0,
        SECONDS_OF_A_CONTROL_STEP * MILLISECONDS_PER_SECOND,
    ),
)


def percents_of_falls(table: Path) -> dict[tuple[str, str], float]:
    with table.open(encoding="utf-8") as file:
        return {(row["robot"], row["condition"]): float(row["percent_of_falls"]) for row in csv.DictReader(file)}


def points_of(panel: PanelOfAChange, robot: str, percents: dict[tuple[str, str], float]) -> list[tuple[float, float]]:
    points = {}
    for value in panel.values:
        points[value * panel.times] = percents[(robot, f"{panel.prefix}_{value}")]
    points[panel.place_without_the_change(robot)] = percents[(robot, ON_A_FIRM_FLOOR)]
    return sorted(points.items())


def draw_a_panel(axes: Axes, panel: PanelOfAChange, percents: dict[tuple[str, str], float]) -> None:
    everything = [value * panel.times for value in (*panel.values, panel.unchanged)]
    width = max(everything) - min(everything)
    axes.axhline(MOST_PERCENT_OF_FALLS, color=GRAY_OF_THE_LIMIT, linewidth=1.0, linestyle="--")
    for robot, (name, color) in NAMES_AND_COLORS.items():
        points = points_of(panel, robot, percents)
        shift = SHIFTS_TO_THE_SIDE[robot] * width
        across = [place + shift for place, _ in points]
        heights = [percent for _, percent in points]
        axes.plot(across, heights, color=color, linewidth=2.0, marker="o", markersize=7, label=name)
        unchanged = panel.place_without_the_change(robot)
        axes.plot(
            [unchanged + shift],
            [dict(points)[unchanged]],
            "o",
            color=color,
            markersize=7,
            markerfacecolor="white",
            markeredgewidth=2.0,
        )
    axes.set_title(panel.title, fontsize=POINTS_OF_THE_SMALL_TEXT + 2)
    axes.set_xlabel(panel.words_below)
    axes.set_xticks(sorted(set(everything)))
    axes.set_ylim(-3.0, HIGHEST_PERCENT)
    axes.grid(axis="y", alpha=0.25)
    axes.spines[["top", "right"]].set_visible(False)


def main() -> None:
    parser = argparse.ArgumentParser(description="조건을 바꿀 때 넘어진 비율을 그린다.")
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--picture", type=Path, required=True)
    arguments = parser.parse_args()
    use_a_korean_font()
    percents = percents_of_falls(arguments.table)
    figure, panels = pyplot.subplots(1, len(PANELS), figsize=(13.0, 3.9), sharey=True)
    for axes, panel in zip(panels, PANELS, strict=True):
        draw_a_panel(axes, panel, percents)
    panels[0].set_ylabel("넘어져 끝난 비율(%)")
    handles, labels = panels[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncols=len(labels), frameon=False)
    figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.92))
    arguments.picture.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(arguments.picture, dpi=DOTS_PER_INCH)
    print(f"[그림] 저장: {arguments.picture}")


if __name__ == "__main__":
    main()
