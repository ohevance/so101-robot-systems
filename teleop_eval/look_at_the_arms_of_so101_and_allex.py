"""SO-101의 팔과 ALLEX 모델의 오른팔을 나란히 놓고, 숫자와 그림으로 견준다.

하는 일은 네 가지다.
  1. 팔마다 관절의 이름과 움직이는 범위를 찍는다.
  2. 팔마다 네 점(어깨, 팔꿈치, 손목, 손)의 자리와 그 사이의 길이를 찍고, 두 팔의 길이의 비를 낸다.
  3. 무작위 자세에서 손이 어깨에서 얼마나 멀리, 얼마나 가까이 가는지 잰다.
  4. 그림 두 장을 저장한다: 두 로봇을 같은 방향에서 보고 네 점을 표시한 그림, 손이 닿는 자리의 그림.

화면 없이 그리는 방식은 환경 변수 MUJOCO_GL로 정한다(egl, osmesa, glfw).

사용:  MUJOCO_GL=egl python look_at_the_arms_of_so101_and_allex.py --output-folder <폴더>
"""

import argparse
import math
import os
from pathlib import Path

import matplotlib
import mujoco
import numpy
from arms_of_so101_and_allex import (
    ARM_OF_SO101,
    FOLDER_OF_THE_ALLEX_MODEL,
    FOLDER_OF_THE_SO101_MODEL,
    NAME_OF_THE_ALLEX_FILE,
    NAME_OF_THE_SCENE_FILE,
    NAME_OF_THE_SO101_FILE,
    RIGHT_ARM_OF_ALLEX,
    ArmToMeasure,
    FourPointsOfAnArm,
    LengthsOfAnArm,
    OutlineOfTheReach,
    ReachOfAnArm,
    anchor_and_axis_of_the_joint,
    four_points_in_the_zero_pose,
    four_points_of_the_arm,
    lengths_between_the_four_points,
    outline_of_the_reach,
    points_fixed_to_the_arm,
    reach_of_the_arm,
    read_the_model,
)
from PIL import Image, ImageDraw, ImageFont

matplotlib.use("Agg")  # 화면 없이 파일로만 그린다. pyplot을 불러오기 전에 정해야 한다.
from matplotlib import pyplot  # noqa: E402
from matplotlib.axes import Axes  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

CENTIMETERS_PER_METER = 100.0

NAME_OF_THE_PICTURE_OF_THE_ARMS = "arms_in_the_zero_pose.png"
NAME_OF_THE_PICTURE_OF_THE_REACH = "reach_of_the_two_arms.png"

# 두 로봇을 같은 방향에서 본다: 로봇의 오른쪽에 서서 왼쪽을 본다. 그림의 오른쪽이 로봇의 앞이다.
AZIMUTH_OF_THE_VIEW = 90.0
ELEVATION_OF_THE_VIEW = -8.0
# 보는 거리와 표시의 크기는 그 팔의 길이에 맞춘다. 그래서 두 팔이 그림에서 비슷한 크기로 보인다.
DISTANCE_OF_THE_VIEW_IN_ARM_LENGTHS = 3.2
RADIUS_OF_A_MARKER_IN_ARM_LENGTHS = 0.04
RADIUS_OF_A_ROD_IN_ARM_LENGTHS = 0.014
# 몸을 비쳐 보이게 그릴 때의 불투명도. 관절 속에 놓이는 표시가 보이도록 MuJoCo의 기본값(0.3)보다 낮춘다.
OPACITY_OF_THE_BODY = 0.15
WIDTH_OF_ONE_VIEW = 720
HEIGHT_OF_ONE_VIEW = 720
HEIGHT_OF_THE_BAND_OF_WORDS = 124
SIZE_OF_THE_TITLE_TEXT = 26
SIZE_OF_THE_SMALL_TEXT = 19
MARGIN_OF_THE_WORDS = 18
SIDE_OF_A_SWATCH = 16

# 네 점의 색은 그림마다 같다: 어깨, 팔꿈치, 손목, 손의 순서.
NAMES_OF_THE_FOUR_POINTS = ("shoulder", "elbow", "wrist", "hand")
COLORS_OF_THE_FOUR_POINTS = ("#257de0", "#f47230", "#00b894", "#f2a600")
COLOR_OF_THE_RODS = "#191919"
COLOR_OF_THE_PAPER = "#ffffff"

# 범례는 칸의 아래(가로축의 글 밑)에 둔다. 칸 안에 두면 점과 겹친다.
PLACE_OF_A_LEGEND_BELOW_ITS_PANEL = (0.5, -0.1)
SIZE_OF_THE_REACH_FIGURE_IN_INCHES = (12.0, 6.2)
DOTS_PER_INCH = 150
COLOR_OF_SO101 = "#f47230"
COLOR_OF_ALLEX = "#257de0"
COLOR_OF_THE_TEXT = "#191919"
COLOR_OF_THE_SECONDARY_TEXT = "#666666"
COLOR_OF_THE_GRID = "#e4e4e4"
NUMBER_OF_POINTS_IN_THE_REACH_FIGURE = 20_000
SIZE_OF_A_DOT = 1.5
OPACITY_OF_A_DOT = 0.25
WIDTH_OF_AN_OUTLINE = 2.0
OPACITY_OF_THE_FILLED_REACH = 0.18

LARGEST_VALUE_OF_A_COLOR_CHANNEL = 255.0
LENGTH_OF_A_COLOR_IN_HEXADECIMAL = 7


def parsed_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SO-101의 팔과 ALLEX 모델의 오른팔을 숫자와 그림으로 견준다.")
    parser.add_argument("--output-folder", type=Path, required=True, help="그림을 저장할 폴더")
    parser.add_argument("--so101-folder", type=Path, default=FOLDER_OF_THE_SO101_MODEL, help="so101.xml이 든 폴더")
    parser.add_argument("--allex-folder", type=Path, default=FOLDER_OF_THE_ALLEX_MODEL, help="ALLEX.xml이 든 폴더")
    parser.add_argument("--poses", type=int, default=200_000, help="닿는 거리를 잴 무작위 자세의 수")
    parser.add_argument("--seed", type=int, default=1, help="무작위 자세를 뽑는 시드")
    parser.add_argument("--numbers-only", action="store_true", help="숫자만 찍는다(그림은 건너뜀)")
    return parser.parse_args()


def centimeters(meters: float) -> float:
    return meters * CENTIMETERS_PER_METER


def words_of_a_point(point: numpy.ndarray) -> str:
    return f"({point[0]:8.4f}, {point[1]:8.4f}, {point[2]:8.4f})"


def print_the_joints(model: mujoco.MjModel, arm: ArmToMeasure) -> None:
    """팔의 관절마다 움직이는 범위(도)와, 모든 관절이 0인 자세에서 축이 향하는 방향을 찍는다."""
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    print(f"[관절] {arm.name_of_the_robot}: {len(arm.names_of_the_joints)}개(어깨에서 손목의 순서)")
    print("  이름                      가장 작은 각도  가장 큰 각도   축의 방향(앞, 왼쪽, 위)")
    for name in arm.names_of_the_joints:
        lower_limit, upper_limit = model.joint(name).range
        _, axis = anchor_and_axis_of_the_joint(model, data, name)
        print(
            f"  {name:24s} {math.degrees(lower_limit):10.1f}도 {math.degrees(upper_limit):10.1f}도"
            f"   ({axis[0]:5.2f}, {axis[1]:5.2f}, {axis[2]:5.2f})"
        )


def print_the_points_and_the_lengths(arm: ArmToMeasure, points: FourPointsOfAnArm, lengths: LengthsOfAnArm) -> None:
    print(f"[네 점] {arm.name_of_the_robot}: 모든 관절이 0인 자세에서의 자리(앞, 왼쪽, 위. 단위 m)")
    print(f"  어깨   {words_of_a_point(points.shoulder)}")
    print(f"  팔꿈치 {words_of_a_point(points.elbow)}")
    print(f"  손목   {words_of_a_point(points.wrist)}")
    print(f"  손     {words_of_a_point(points.hand)}")
    print(
        f"  길이: 위팔 {centimeters(lengths.upper_arm):.2f} cm | 아래팔 {centimeters(lengths.forearm):.2f} cm"
        f" | 손 {centimeters(lengths.hand):.2f} cm | 합 {centimeters(lengths.total()):.2f} cm"
    )


def print_the_reach(arm: ArmToMeasure, reach: ReachOfAnArm, lengths: LengthsOfAnArm) -> None:
    share_of_the_total = reach.farthest() / lengths.total()
    print(
        f"  {arm.name_of_the_robot:6s}: 가장 멀리 {centimeters(reach.farthest()):.2f} cm"
        f"(길이의 합의 {share_of_the_total:.1%}) | 가장 가까이 {centimeters(reach.nearest()):.2f} cm"
    )


def color_for_mujoco(color_in_hexadecimal: str) -> numpy.ndarray:
    """'#rrggbb'를 MuJoCo가 쓰는 0~1의 빨강, 초록, 파랑, 불투명도로 바꾼다."""
    if len(color_in_hexadecimal) != LENGTH_OF_A_COLOR_IN_HEXADECIMAL:
        message = f"색은 '#rrggbb'로 적습니다: {color_in_hexadecimal}"
        raise ValueError(message)
    red = int(color_in_hexadecimal[1:3], 16) / LARGEST_VALUE_OF_A_COLOR_CHANNEL
    green = int(color_in_hexadecimal[3:5], 16) / LARGEST_VALUE_OF_A_COLOR_CHANNEL
    blue = int(color_in_hexadecimal[5:7], 16) / LARGEST_VALUE_OF_A_COLOR_CHANNEL
    return numpy.array([red, green, blue, 1.0], dtype=numpy.float32)


def add_a_ball_to_the_scene(scene: mujoco.MjvScene, center: numpy.ndarray, radius: float, color: str) -> None:
    """그릴 장면에 공 하나를 더한다. 그림에만 있고 물리 계산에는 들어가지 않는다."""
    shape = scene.geoms[scene.ngeom]
    size = numpy.array([radius, 0.0, 0.0])
    mujoco.mjv_initGeom(
        shape, mujoco.mjtGeom.mjGEOM_SPHERE, size, center, numpy.eye(3).flatten(), color_for_mujoco(color)
    )
    scene.ngeom += 1


def add_a_rod_to_the_scene(
    scene: mujoco.MjvScene, start: numpy.ndarray, end: numpy.ndarray, radius: float, color: str
) -> None:
    """그릴 장면에 두 점을 잇는 막대 하나를 더한다."""
    shape = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(
        shape,
        mujoco.mjtGeom.mjGEOM_CAPSULE,
        numpy.zeros(3),
        numpy.zeros(3),
        numpy.eye(3).flatten(),
        color_for_mujoco(color),
    )
    mujoco.mjv_connector(shape, mujoco.mjtGeom.mjGEOM_CAPSULE, radius, start, end)
    scene.ngeom += 1


def view_of_the_arm(file_of_the_scene: Path, arm: ArmToMeasure) -> Image.Image:
    """로봇을 오른쪽에서 본 그림 한 장. 몸은 비쳐 보이게 그리고, 네 점을 공으로, 그 사이를 막대로 표시한다."""
    model = read_the_model(file_of_the_scene)
    # 화면 밖에서 그릴 그림의 크기는 모델에 적힌 값(기본 640x480)을 넘지 못한다. 읽은 모델에서만 키운다.
    model.vis.global_.offwidth = WIDTH_OF_ONE_VIEW
    model.vis.global_.offheight = HEIGHT_OF_ONE_VIEW
    model.vis.map.alpha = OPACITY_OF_THE_BODY
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    points = four_points_of_the_arm(model, data, arm, points_fixed_to_the_arm(model, arm))
    length_of_the_arm = lengths_between_the_four_points(points).total()

    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = (points.shoulder + points.hand) / 2.0
    camera.distance = DISTANCE_OF_THE_VIEW_IN_ARM_LENGTHS * length_of_the_arm
    camera.azimuth = AZIMUTH_OF_THE_VIEW
    camera.elevation = ELEVATION_OF_THE_VIEW
    how_to_draw = mujoco.MjvOption()
    how_to_draw.flags[mujoco.mjtVisFlag.mjVIS_TRANSPARENT] = True

    renderer = mujoco.Renderer(model, height=HEIGHT_OF_ONE_VIEW, width=WIDTH_OF_ONE_VIEW)
    renderer.update_scene(data, camera=camera, scene_option=how_to_draw)
    places = (points.shoulder, points.elbow, points.wrist, points.hand)
    radius_of_a_rod = RADIUS_OF_A_ROD_IN_ARM_LENGTHS * length_of_the_arm
    for start, end in zip(places[:-1], places[1:], strict=True):
        add_a_rod_to_the_scene(renderer.scene, start, end, radius_of_a_rod, COLOR_OF_THE_RODS)
    radius_of_a_marker = RADIUS_OF_A_MARKER_IN_ARM_LENGTHS * length_of_the_arm
    for place, color in zip(places, COLORS_OF_THE_FOUR_POINTS, strict=True):
        add_a_ball_to_the_scene(renderer.scene, place, radius_of_a_marker, color)
    picture = Image.fromarray(renderer.render())
    renderer.close()
    return picture


def words_of_the_lengths(arm: ArmToMeasure, lengths: LengthsOfAnArm) -> tuple[str, str]:
    title = f"{arm.name_of_the_robot}: arm {centimeters(lengths.total()):.1f} cm"
    details = (
        f"upper arm {centimeters(lengths.upper_arm):.1f} | forearm {centimeters(lengths.forearm):.1f}"
        f" | hand {centimeters(lengths.hand):.1f} cm"
    )
    return title, details


def draw_the_legend_of_the_four_points(
    pencil: ImageDraw.ImageDraw, left: int, top: int, font: ImageFont.FreeTypeFont
) -> None:
    """네 점의 색과 이름을 한 줄로 적는다."""
    position = left
    for name, color in zip(NAMES_OF_THE_FOUR_POINTS, COLORS_OF_THE_FOUR_POINTS, strict=True):
        pencil.rectangle((position, top + 3, position + SIDE_OF_A_SWATCH, top + 3 + SIDE_OF_A_SWATCH), fill=color)
        position += SIDE_OF_A_SWATCH + 8
        pencil.text((position, top), name, fill=COLOR_OF_THE_TEXT, font=font)
        position += round(pencil.textlength(name, font=font)) + 26


def save_the_picture_of_the_arms(
    folders: tuple[Path, Path], all_lengths: tuple[LengthsOfAnArm, LengthsOfAnArm], file_of_the_picture: Path
) -> None:
    """두 로봇의 그림을 옆으로 나란히 붙이고, 위에 이름과 길이와 네 점의 색을 적어 저장한다."""
    arms = (ARM_OF_SO101, RIGHT_ARM_OF_ALLEX)
    width = WIDTH_OF_ONE_VIEW * len(arms)
    paper = Image.new("RGB", (width, HEIGHT_OF_THE_BAND_OF_WORDS + HEIGHT_OF_ONE_VIEW), COLOR_OF_THE_PAPER)
    pencil = ImageDraw.Draw(paper)
    title_font = ImageFont.load_default(size=SIZE_OF_THE_TITLE_TEXT)
    small_font = ImageFont.load_default(size=SIZE_OF_THE_SMALL_TEXT)
    for number_of_the_view, arm in enumerate(arms):
        left = number_of_the_view * WIDTH_OF_ONE_VIEW
        view = view_of_the_arm(folders[number_of_the_view] / NAME_OF_THE_SCENE_FILE, arm)
        paper.paste(view, (left, HEIGHT_OF_THE_BAND_OF_WORDS))
        title, details = words_of_the_lengths(arm, all_lengths[number_of_the_view])
        pencil.text((left + MARGIN_OF_THE_WORDS, 14), title, fill=COLOR_OF_THE_TEXT, font=title_font)
        pencil.text((left + MARGIN_OF_THE_WORDS, 52), details, fill=COLOR_OF_THE_SECONDARY_TEXT, font=small_font)
        draw_the_legend_of_the_four_points(pencil, left + MARGIN_OF_THE_WORDS, 86, small_font)
    paper.save(file_of_the_picture)


def some_of_the_points(values: numpy.ndarray) -> numpy.ndarray:
    """그림에 찍을 만큼만 고르게 골라낸다."""
    step = max(1, len(values) // NUMBER_OF_POINTS_IN_THE_REACH_FIGURE)
    return values[::step]


def scatter_the_reach(panel: Axes, reach: ReachOfAnArm, scale: float, color: str) -> None:
    panel.scatter(
        centimeters(some_of_the_points(reach.horizontal_distances) * scale),
        centimeters(some_of_the_points(reach.heights) * scale),
        s=SIZE_OF_A_DOT,
        color=color,
        alpha=OPACITY_OF_A_DOT,
        linewidths=0,
        rasterized=True,
    )


def dress_the_panel(panel: Axes, title: str) -> None:
    panel.set_title(title, fontsize=12, color=COLOR_OF_THE_TEXT)
    panel.set_xlabel("horizontal distance from the shoulder point (cm)", fontsize=10, color=COLOR_OF_THE_TEXT)
    panel.set_ylabel("height from the shoulder point (cm)", fontsize=10, color=COLOR_OF_THE_TEXT)
    panel.set_aspect("equal")
    panel.grid(visible=True, color=COLOR_OF_THE_GRID, linewidth=0.8)
    panel.set_axisbelow(True)
    panel.tick_params(colors=COLOR_OF_THE_SECONDARY_TEXT, labelsize=9)
    for side in ("top", "right"):
        panel.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        panel.spines[side].set_color(COLOR_OF_THE_GRID)


def corners_of_the_outline(outline: OutlineOfTheReach, scale: float) -> tuple[numpy.ndarray, numpy.ndarray]:
    """테두리를 한 바퀴 도는 점들(cm). 먼 쪽을 아래에서 위로 간 뒤, 가까운 쪽을 위에서 아래로 돌아온다."""
    angles = numpy.radians(outline.angles_in_degrees)
    far_side_across = outline.farthest_distances * numpy.cos(angles)
    far_side_up = outline.farthest_distances * numpy.sin(angles)
    near_side_across = (outline.nearest_distances * numpy.cos(angles))[::-1]
    near_side_up = (outline.nearest_distances * numpy.sin(angles))[::-1]
    across = numpy.concatenate([far_side_across, near_side_across, far_side_across[:1]])
    upward = numpy.concatenate([far_side_up, near_side_up, far_side_up[:1]])
    return centimeters(across * scale), centimeters(upward * scale)


def mark_for_the_legend(color: str, name: str) -> Line2D:
    return Line2D([], [], marker="o", linestyle="none", markersize=7, color=color, label=name)


def line_for_the_legend(color: str, name: str) -> Line2D:
    return Line2D([], [], linewidth=WIDTH_OF_AN_OUTLINE, color=color, label=name)


def save_the_picture_of_the_reach(
    reach_of_so101: ReachOfAnArm, reach_of_allex: ReachOfAnArm, ratio_of_the_lengths: float, file_of_the_picture: Path
) -> None:
    """손이 닿는 자리를 옆에서 본 그림.

    왼쪽은 SO-101의 무작위 자세의 점과 그 테두리다. 오른쪽은 ALLEX의 테두리 안을 칠하고, 그 위에 길이의 비만큼 키운
    SO-101의 테두리를 선으로 얹는다. 오른쪽에 점을 찍지 않는 까닭은 outline_of_the_reach에 적었다.
    """
    outline_of_so101 = outline_of_the_reach(reach_of_so101)
    outline_of_allex = outline_of_the_reach(reach_of_allex)
    figure, (left, right) = pyplot.subplots(1, 2, figsize=SIZE_OF_THE_REACH_FIGURE_IN_INCHES)

    scatter_the_reach(left, reach_of_so101, 1.0, COLOR_OF_SO101)
    across, upward = corners_of_the_outline(outline_of_so101, 1.0)
    left.plot(across, upward, color=COLOR_OF_SO101, linewidth=WIDTH_OF_AN_OUTLINE)
    dress_the_panel(left, "SO-101: where the hand point can be")
    left.legend(
        handles=[
            mark_for_the_legend(COLOR_OF_SO101, "random poses"),
            line_for_the_legend(COLOR_OF_SO101, "nearest and farthest in each direction"),
        ],
        fontsize=9,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=PLACE_OF_A_LEGEND_BELOW_ITS_PANEL,
        ncol=2,
    )

    across, upward = corners_of_the_outline(outline_of_allex, 1.0)
    right.fill(across, upward, color=COLOR_OF_ALLEX, alpha=OPACITY_OF_THE_FILLED_REACH, linewidth=0)
    right.plot(across, upward, color=COLOR_OF_ALLEX, linewidth=WIDTH_OF_AN_OUTLINE)
    across, upward = corners_of_the_outline(outline_of_so101, ratio_of_the_lengths)
    right.plot(across, upward, color=COLOR_OF_SO101, linewidth=WIDTH_OF_AN_OUTLINE)
    dress_the_panel(right, f"ALLEX right arm, and SO-101 enlarged {ratio_of_the_lengths:.2f} times")
    right.legend(
        handles=[
            line_for_the_legend(COLOR_OF_ALLEX, "ALLEX right arm"),
            line_for_the_legend(COLOR_OF_SO101, f"SO-101 x {ratio_of_the_lengths:.2f}"),
        ],
        fontsize=9,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=PLACE_OF_A_LEGEND_BELOW_ITS_PANEL,
        ncol=2,
    )
    number_of_poses = len(reach_of_so101.distances)
    figure.text(
        0.5,
        0.012,
        f"{number_of_poses:,} random poses of each arm within the joint limits. Collisions are not checked.",
        ha="center",
        fontsize=9,
        color=COLOR_OF_THE_SECONDARY_TEXT,
    )
    figure.tight_layout(rect=(0.0, 0.03, 1.0, 1.0))
    figure.savefig(file_of_the_picture, dpi=DOTS_PER_INCH, facecolor=COLOR_OF_THE_PAPER)
    pyplot.close(figure)


def main() -> None:
    arguments = parsed_arguments()
    arguments.output_folder.mkdir(parents=True, exist_ok=True)
    so101 = read_the_model(arguments.so101_folder / NAME_OF_THE_SO101_FILE)
    allex = read_the_model(arguments.allex_folder / NAME_OF_THE_ALLEX_FILE)
    print(f"[모델] MuJoCo {mujoco.__version__}, 그리는 방식(MUJOCO_GL): {os.environ.get('MUJOCO_GL', '정하지 않음')}")
    print(f"  SO-101: 관절 {so101.njnt}개 가운데 팔의 관절 {len(ARM_OF_SO101.names_of_the_joints)}개를 잰다")
    print(f"  ALLEX : 관절 {allex.njnt}개 가운데 오른팔의 관절 {len(RIGHT_ARM_OF_ALLEX.names_of_the_joints)}개를 잰다")

    print_the_joints(so101, ARM_OF_SO101)
    print_the_joints(allex, RIGHT_ARM_OF_ALLEX)

    points_of_so101 = four_points_in_the_zero_pose(so101, ARM_OF_SO101)
    points_of_allex = four_points_in_the_zero_pose(allex, RIGHT_ARM_OF_ALLEX)
    lengths_of_so101 = lengths_between_the_four_points(points_of_so101)
    lengths_of_allex = lengths_between_the_four_points(points_of_allex)
    print_the_points_and_the_lengths(ARM_OF_SO101, points_of_so101, lengths_of_so101)
    print_the_points_and_the_lengths(RIGHT_ARM_OF_ALLEX, points_of_allex, lengths_of_allex)
    ratio_of_the_lengths = lengths_of_allex.total() / lengths_of_so101.total()
    print(
        f"[길이의 비] ALLEX의 오른팔은 SO-101의 팔의 {ratio_of_the_lengths:.3f}배"
        f"({centimeters(lengths_of_allex.total()):.2f} cm / {centimeters(lengths_of_so101.total()):.2f} cm)"
    )

    print(f"[닿는 거리] 팔마다 무작위 자세 {arguments.poses:,}개(시드 {arguments.seed}), 어깨의 점에서 손의 점까지")
    reach_of_so101 = reach_of_the_arm(so101, ARM_OF_SO101, arguments.poses, arguments.seed)
    reach_of_allex = reach_of_the_arm(allex, RIGHT_ARM_OF_ALLEX, arguments.poses, arguments.seed)
    print_the_reach(ARM_OF_SO101, reach_of_so101, lengths_of_so101)
    print_the_reach(RIGHT_ARM_OF_ALLEX, reach_of_allex, lengths_of_allex)
    print(f"  가장 먼 거리의 비: {reach_of_allex.farthest() / reach_of_so101.farthest():.3f}배")

    if arguments.numbers_only:
        return
    file_of_the_arms = arguments.output_folder / NAME_OF_THE_PICTURE_OF_THE_ARMS
    save_the_picture_of_the_arms(
        (arguments.so101_folder, arguments.allex_folder), (lengths_of_so101, lengths_of_allex), file_of_the_arms
    )
    print(f"[그림] 저장: {file_of_the_arms}")
    file_of_the_reach = arguments.output_folder / NAME_OF_THE_PICTURE_OF_THE_REACH
    save_the_picture_of_the_reach(reach_of_so101, reach_of_allex, ratio_of_the_lengths, file_of_the_reach)
    print(f"[그림] 저장: {file_of_the_reach}")


if __name__ == "__main__":
    main()
