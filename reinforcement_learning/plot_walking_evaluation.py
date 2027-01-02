"""MuJoCo에서 보행 정책을 평가한 결과를 그래프로 그린다. 조건을 하나씩 바꿨을 때 넘어진 비율이 어떻게 달라지는지 보인다.

칸마다 바꾼 조건이 하나다: 로봇을 미는 속도, 바닥의 마찰, 몸통의 무게, 명령(action)이 모터에 늦게 도착하는 시간.
회색 점선이 합격 기준(5%)이다. 가운데가 빈 점은 조건을 바꾸지 않은 모델이다. 0% 근처에서 선이 겹쳐도 보이도록,
로봇마다 점을 조금씩 옆으로 옮겨 그린다.

실행: python plot_walking_evaluation.py --table <walk_in_mujoco.csv> --figure <그림 파일.png>
"""

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as pyplot
from draw_the_arm_on_the_pictures import DOTS_PER_INCH, POINTS_OF_THE_SMALL_TEXT, use_a_korean_font
from evaluate_walking_in_mujoco import (
    EVALUATED_ACTION_DELAY_STEPS,
    FLOOR_FRICTIONS,
    PUSH_VELOCITIES_MPS,
    STIFF_CONTACT_CONDITION,
    TRUNK_MASS_SCALES,
)
from locomotion_runs import MAX_FALL_RATE_PERCENT
from matplotlib.axes import Axes
from mujoco_walking_simulation import CONTROL_TIMESTEP_S
from walking_robots import UNITREE_G1, UNITREE_GO2, UNITREE_H1

MILLISECONDS_PER_SECOND = 1000.0
MAX_PLOTTED_PERCENT = 104.0
THRESHOLD_LINE_COLOR = "#8a9099"
ROBOT_LABELS_AND_COLORS = {
    UNITREE_H1.name: ("H1(휴머노이드)", "#257de0"),
    UNITREE_G1.name: ("G1(휴머노이드)", "#f47230"),
    UNITREE_GO2.name: ("Go2(네 발 로봇)", "#00b894"),
}
# Go2 모델에는 발의 마찰이 0.8로 따로 적혀 있고, MuJoCo는 바닥의 마찰보다 이 값을 먼저 쓴다.
# H1과 G1은 바닥과 같은 1.0이다.
GO2_FOOT_FRICTION = 0.8
# 로봇마다 점을 옆으로 옮기는 정도. 칸의 가로 폭을 1로 봤을 때의 값이다.
HORIZONTAL_OFFSETS = {UNITREE_H1.name: -0.008, UNITREE_G1.name: 0.0, UNITREE_GO2.name: 0.008}


@dataclass(frozen=True)
class ConditionPanel:
    """그래프의 칸 하나. 조건 하나를 여러 값으로 바꾼 결과를 보인다.

    default_value는 조건을 바꾸지 않은 모델의 값이다.
    """

    title: str
    axis_label: str
    condition_prefix: str
    values: tuple[float, ...]
    default_value: float
    # 표에 적힌 값에 이 수를 곱하면 가로축의 값이 된다.
    axis_scale: float = 1.0
    # Go2만 바꾸지 않은 모델의 값이 다를 때 적는다.
    go2_default_value: float | None = None

    def default_position(self, robot_name: str) -> float:
        """조건을 바꾸지 않은 모델의 점이 놓일 가로축 위치."""
        value = self.default_value
        if robot_name == UNITREE_GO2.name and self.go2_default_value is not None:
            value = self.go2_default_value
        return value * self.axis_scale


PANELS = (
    ConditionPanel("걷는 도중에 로봇을 밀기", "미는 속도의 최댓값(m/s)", "push", PUSH_VELOCITIES_MPS, 0.0),
    ConditionPanel("미끄러운 바닥", "마찰 계수", "friction", FLOOR_FRICTIONS, 1.0, go2_default_value=GO2_FOOT_FRICTION),
    ConditionPanel("몸통의 무게", "원래 무게의 몇 배", "trunk", TRUNK_MASS_SCALES, 1.0),
    ConditionPanel(
        "명령이 모터에 늦게 도착",
        "지연(ms)",
        "delay",
        EVALUATED_ACTION_DELAY_STEPS,
        0.0,
        CONTROL_TIMESTEP_S * MILLISECONDS_PER_SECOND,
    ),
)


def load_fall_rates(table_path: Path) -> dict[tuple[str, str], float]:
    with table_path.open(encoding="utf-8") as file:
        return {(row["robot"], row["condition"]): float(row["fall_rate_percent"]) for row in csv.DictReader(file)}


def panel_points(
    panel: ConditionPanel, robot_name: str, fall_rates: dict[tuple[str, str], float]
) -> list[tuple[float, float]]:
    points = {}
    for value in panel.values:
        points[value * panel.axis_scale] = fall_rates[(robot_name, f"{panel.condition_prefix}_{value}")]
    points[panel.default_position(robot_name)] = fall_rates[(robot_name, STIFF_CONTACT_CONDITION)]
    return sorted(points.items())


def plot_panel(axes: Axes, panel: ConditionPanel, fall_rates: dict[tuple[str, str], float]) -> None:
    axis_values = [value * panel.axis_scale for value in (*panel.values, panel.default_value)]
    axis_range = max(axis_values) - min(axis_values)
    axes.axhline(MAX_FALL_RATE_PERCENT, color=THRESHOLD_LINE_COLOR, linewidth=1.0, linestyle="--")
    for robot_name, (robot_label, color) in ROBOT_LABELS_AND_COLORS.items():
        points = panel_points(panel, robot_name, fall_rates)
        offset = HORIZONTAL_OFFSETS[robot_name] * axis_range
        x_positions = [x_position + offset for x_position, _ in points]
        y_values = [fall_rate for _, fall_rate in points]
        axes.plot(x_positions, y_values, color=color, linewidth=2.0, marker="o", markersize=7, label=robot_label)
        default_x = panel.default_position(robot_name)
        axes.plot(
            [default_x + offset],
            [dict(points)[default_x]],
            "o",
            color=color,
            markersize=7,
            markerfacecolor="white",
            markeredgewidth=2.0,
        )
    axes.set_title(panel.title, fontsize=POINTS_OF_THE_SMALL_TEXT + 2)
    axes.set_xlabel(panel.axis_label)
    axes.set_xticks(sorted(set(axis_values)))
    axes.set_ylim(-3.0, MAX_PLOTTED_PERCENT)
    axes.grid(axis="y", alpha=0.25)
    axes.spines[["top", "right"]].set_visible(False)


def main() -> None:
    parser = argparse.ArgumentParser(description="조건을 바꿨을 때 넘어진 비율을 그래프로 그린다.")
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--figure", type=Path, required=True)
    arguments = parser.parse_args()
    use_a_korean_font()
    fall_rates = load_fall_rates(arguments.table)
    figure, all_axes = pyplot.subplots(1, len(PANELS), figsize=(13.0, 3.9), sharey=True)
    for axes, panel in zip(all_axes, PANELS, strict=True):
        plot_panel(axes, panel, fall_rates)
    all_axes[0].set_ylabel("넘어진 비율(%)")
    handles, labels = all_axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="upper center", ncols=len(labels), frameon=False)
    figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.92))
    arguments.figure.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(arguments.figure, dpi=DOTS_PER_INCH)
    print(f"[그림] 저장: {arguments.figure}")


if __name__ == "__main__":
    main()
