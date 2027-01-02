"""기록에서 추정한 책상을 위에서 본 그림과, 값을 하나씩 보정할 때마다 재생이 몇 번 성공했는지를 한 장에 그린다.

- 왼쪽: 팔을 아래쪽에 두고 위에서 본 책상. 점 하나가 시범 하나의 블록이다.
  색을 채운 점은 재생에서도 블록이 상자에 들어간 시범이고,
  빈 점은 들어가지 않은 시범이다. 회색은 측정하기 전에 가정했던 배치다.
- 오른쪽: 값을 하나씩 보정했을 때, 시범 49개 가운데 블록이 상자에 들어간 수.
  맨 아래 막대는 모터 값만 로봇 파일의 값으로 되돌린 경우다.

    python plot_recovered_table_scene.py --scene <estimate_scene_from_joint_records.py의 결과 폴더> \
        --figure <그림 파일>
"""

import argparse
import csv
import json
from pathlib import Path

from compare_the_reach_learning_of_ppo_and_sac import (
    COLOR_OF_THE_GRID,
    COLOR_OF_THE_SECONDARY_TEXT,
    COLOR_OF_THE_TEXT,
    DOTS_PER_INCH,
)
from estimate_scene_from_joint_records import (
    PARAMETER_EFFECT_CSV_NAME,
    REPLAY_CSV_NAME,
    SCENE_FILE_NAME,
)
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from so101_table_scene import (
    CENTER_OF_THE_BOX,
    INNER_LENGTH_OF_THE_BOX_ALONG_X,
    INNER_LENGTH_OF_THE_BOX_ALONG_Y,
    places_of_the_block,
)

CENTIMETERS_PER_METER = 100.0
FIGURE_SIZE_INCHES = (10.4, 5.0)
BLOCK_COLOR = "#257de0"
BOX_COLOR = "#00917a"
ROBOT_FILE_MOTORS_COLOR = "#f47230"
ARM_MARKER_SIDE_CM = 8.0
MAP_SIDEWAYS_LIMITS_CM = (-32.0, 30.0)
MAP_FORWARD_LIMITS_CM = (-6.0, 46.0)
PARAMETER_LABELS = {
    "nothing": "nothing corrected",
    "angles": "+ joint offsets",
    "angles and friction": "+ jaw friction",
    "angles, friction and block": "+ block position",
    "everything": "+ box position",
}
IDENTIFIED_MOTORS_NAME = "found in the records"
ROBOT_FILE_MOTORS_LABEL = "same scene, motors of\nthe robot file"


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8") as file:
        return list(csv.DictReader(file))


def convert_to_map_cm(forward_m: float, left_m: float) -> tuple[float, float]:
    """팔의 정면을 위쪽으로, 팔의 왼쪽을 왼쪽으로 둔 그림에서의 좌표(cm)."""
    return -left_m * CENTIMETERS_PER_METER, forward_m * CENTIMETERS_PER_METER


def make_box_outline(center_m: tuple[float, float], color: str, line_style: str) -> Rectangle:
    sideways_cm, forward_cm = convert_to_map_cm(*center_m)
    width_cm = INNER_LENGTH_OF_THE_BOX_ALONG_Y * CENTIMETERS_PER_METER
    depth_cm = INNER_LENGTH_OF_THE_BOX_ALONG_X * CENTIMETERS_PER_METER
    corner = (sideways_cm - width_cm / 2, forward_cm - depth_cm / 2)
    return Rectangle(corner, width_cm, depth_cm, fill=False, edgecolor=color, linestyle=line_style, linewidth=2.0)


def plot_scene_map(axes: Axes, directory: Path) -> None:
    contents = json.loads((directory / SCENE_FILE_NAME).read_text(encoding="utf-8"))
    half_side_cm = ARM_MARKER_SIDE_CM / 2
    axes.add_patch(
        Rectangle((-half_side_cm, -half_side_cm), 2 * half_side_cm, 2 * half_side_cm, color=COLOR_OF_THE_SECONDARY_TEXT)
    )
    axes.text(0.0, half_side_cm + 0.8, "arm", ha="center", fontsize=9, color=COLOR_OF_THE_TEXT)

    axes.add_patch(make_box_outline(CENTER_OF_THE_BOX, COLOR_OF_THE_SECONDARY_TEXT, "dashed"))
    assumed_positions_cm = [convert_to_map_cm(*position_cm) for position_cm in places_of_the_block().values()]
    axes.scatter(*zip(*assumed_positions_cm, strict=True), marker="x", s=36, color=COLOR_OF_THE_SECONDARY_TEXT)
    sideways_cm, forward_cm = convert_to_map_cm(*CENTER_OF_THE_BOX)
    axes.text(
        sideways_cm,
        forward_cm - 10.6,
        "assumed before measuring\n(box and block positions)",
        ha="center",
        fontsize=8.5,
        color=COLOR_OF_THE_SECONDARY_TEXT,
    )

    box_center_m = tuple(contents["box_center_m"])
    axes.add_patch(make_box_outline(box_center_m, BOX_COLOR, "solid"))
    sideways_cm, forward_cm = convert_to_map_cm(*box_center_m)
    axes.text(sideways_cm, forward_cm + 7.2, "box", ha="center", fontsize=9.5, color=COLOR_OF_THE_TEXT)

    succeeded_positions_cm: list[tuple[float, float]] = []
    failed_positions_cm: list[tuple[float, float]] = []
    for row in read_csv_rows(directory / REPLAY_CSV_NAME):
        if row["scene"] != "found":
            continue
        position_cm = convert_to_map_cm(float(row["forward_m"]), float(row["left_m"]))
        if row["is_in_box"] == "True":
            succeeded_positions_cm.append(position_cm)
        else:
            failed_positions_cm.append(position_cm)
    axes.scatter(
        *zip(*succeeded_positions_cm, strict=True),
        s=34,
        color=BLOCK_COLOR,
        edgecolors="white",
        linewidths=0.8,
        label=f"block, replay succeeds ({len(succeeded_positions_cm)})",
    )
    axes.scatter(
        *zip(*failed_positions_cm, strict=True),
        s=34,
        facecolors="white",
        edgecolors=BLOCK_COLOR,
        linewidths=1.4,
        label=f"block, replay fails ({len(failed_positions_cm)})",
    )
    axes.set_xlim(*MAP_SIDEWAYS_LIMITS_CM)
    axes.set_ylim(*MAP_FORWARD_LIMITS_CM)
    axes.set_aspect("equal")
    axes.set_xlabel("to the right of the arm (cm)", fontsize=9.5, color=COLOR_OF_THE_TEXT)
    axes.set_ylabel("in front of the arm (cm)", fontsize=9.5, color=COLOR_OF_THE_TEXT)
    axes.set_title("Table scene estimated from the joint records", fontsize=11.5, color=COLOR_OF_THE_TEXT, loc="left")
    axes.legend(fontsize=9, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncols=2)


def plot_parameter_effects(axes: Axes, directory: Path) -> None:
    rows = read_csv_rows(directory / PARAMETER_EFFECT_CSV_NAME)
    labels = []
    success_counts = []
    colors = []
    for row in rows:
        if row["motors"] == IDENTIFIED_MOTORS_NAME:
            labels.append(PARAMETER_LABELS[row["corrected_parameters"]])
            colors.append(BLOCK_COLOR)
        else:
            labels.append(ROBOT_FILE_MOTORS_LABEL)
            colors.append(ROBOT_FILE_MOTORS_COLOR)
        success_counts.append(int(row["success_count"]))
    bar_positions = list(range(len(labels)))
    axes.barh(bar_positions, success_counts, height=0.56, color=colors)
    for bar_position, count in zip(bar_positions, success_counts, strict=True):
        axes.text(count + 0.7, bar_position, str(count), va="center", fontsize=10, color=COLOR_OF_THE_TEXT)
    demonstration_count = int(rows[0]["demonstration_count"])
    axes.set_yticks(bar_positions, labels, fontsize=9.5, color=COLOR_OF_THE_TEXT)
    axes.invert_yaxis()
    axes.set_xlim(0, demonstration_count)
    axes.set_xlabel(
        f"replays that put the block in the box (of {demonstration_count})", fontsize=9.5, color=COLOR_OF_THE_TEXT
    )
    axes.set_title("Effect of each corrected parameter", fontsize=11.5, color=COLOR_OF_THE_TEXT, loc="left")


def main() -> None:
    parser = argparse.ArgumentParser(description="기록에서 추정한 책상을 그린다.")
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--figure", type=Path, required=True)
    arguments = parser.parse_args()
    figure = Figure(figsize=FIGURE_SIZE_INCHES, dpi=DOTS_PER_INCH, layout="constrained")
    left_axes, right_axes = figure.subplots(1, 2, width_ratios=(1.15, 1.0))
    plot_scene_map(left_axes, arguments.scene)
    plot_parameter_effects(right_axes, arguments.scene)
    for axes in (left_axes, right_axes):
        axes.set_axisbelow(True)
        axes.grid(visible=True, color=COLOR_OF_THE_GRID, linewidth=0.8)
        axes.spines[["top", "right"]].set_visible(False)
        axes.tick_params(labelsize=9, colors=COLOR_OF_THE_TEXT)
    right_axes.grid(visible=False, axis="y")
    arguments.figure.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(arguments.figure)
    print(f"[그림] 저장: {arguments.figure}")


if __name__ == "__main__":
    main()
