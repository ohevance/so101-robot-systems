"""사람의 동작, 정책이 없는 G1, 학습한 G1을 나란히 보여 주는 영상을 만든다.

왼쪽은 모션 캡처로 기록한 사람이다(뼈만 그린다). 가운데와 오른쪽은 같은 로봇이고, 기준 동작도 같다. 다른 것은 하나다.
가운데는 동작의 관절 각도를 모터에 그대로 보내고, 오른쪽은 학습한 정책이 균형을 잡으면서 따라 한다.
마지막 화면의 숫자는 평가의 표(evaluate_tracking_policies.py가 만든 것)에서 읽는다.

실행: python render_tracking_video.py --human-motion <동작.bvh> --motion <동작.npz> --policy <정책.npz>
      --results-table <tracking_of_the_motions.csv> --title "걷다가 돌아서기" --output <영상.mp4> [--start-second 0]
"""

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy
from evaluate_tracking_policies import DISTURBED_CONDITION, OPEN_LOOP_CONDITION, UNDISTURBED_CONDITION
from explained_video import (
    BLUE,
    DARK,
    FRAMES_PER_SECOND,
    GREEN,
    HEIGHT_OF_THE_VIDEO,
    LESS_DARK,
    LIGHT_GRAY,
    RED,
    SECONDS_OF_THE_FIRST_CARD,
    SECONDS_OF_THE_LAST_CARD,
    WHITE,
    WIDTH_OF_THE_VIDEO,
    YELLOW,
    ExplainedVideo,
    RowOfACard,
    bold_font,
    card,
    draw_a_filled_label,
    regular_font,
)
from footstep_retargeting import resample_motion
from g1_tracking_policy import TrackingPolicy, load_policy
from g1_tracking_simulation import CONTROL_PERIOD_S, G1TrackingSimulation, load_reference_motion
from motion_capture_file import HumanMotion, read_motion_file
from mujoco_playground.robots.g1.sim import scene
from PIL import Image, ImageDraw

TOP_BAR_HEIGHT = 92
PANEL_WIDTH = 426
PANEL_HEIGHT = 500
BOTTOM_BAR_TOP = TOP_BAR_HEIGHT + PANEL_HEIGHT
PANEL_NAMES = ("사람(모션 캡처)", "정책 없이 각도만 보냄", "학습한 정책")
PANEL_NAME_HEIGHT = 34

FLOOR_GEOM_NAME = "terrain"
TILE_SIZE_M = 0.5
GEOM_GROUPS_WITHOUT_ROBOT = (1, 0, 0, 0, 0, 0)
GEOM_GROUPS_WITH_ROBOT = (1, 1, 1, 0, 0, 0)
ROBOT_CAMERA_DISTANCE_M = 3.3
HUMAN_CAMERA_DISTANCE_M = 4.4
ROBOT_LOOK_AT_HEIGHT_M = 0.72
HUMAN_LOOK_AT_HEIGHT_M = 0.95
CAMERA_ELEVATION_DEG = -14.0
CAMERA_AZIMUTH_DEG = 140.0
HUMAN_COLOR = (0.16, 0.45, 0.85, 1.0)
BONE_RADIUS_M = 0.035
END_HOLD_DURATION_S = 2.0
FALL_RECORDING_DURATION_S = 3.0

BONES = (
    ("Hips", "LeftUpLeg"),
    ("LeftUpLeg", "LeftLeg"),
    ("LeftLeg", "LeftFoot"),
    ("LeftFoot", "LeftToeBase"),
    ("Hips", "RightUpLeg"),
    ("RightUpLeg", "RightLeg"),
    ("RightLeg", "RightFoot"),
    ("RightFoot", "RightToeBase"),
    ("Hips", "Spine1"),
    ("Spine1", "Neck1"),
    ("Neck1", "Head"),
    ("Neck1", "LeftArm"),
    ("LeftArm", "LeftForeArm"),
    ("LeftForeArm", "LeftHand"),
    ("Neck1", "RightArm"),
    ("RightArm", "RightForeArm"),
    ("RightForeArm", "RightHand"),
)


@dataclass(frozen=True)
class RobotMotion:
    """로봇이 기준 동작을 따라 한 기록. deviated_frames는 손이나 발이 기준 동작에서 벗어난 프레임들이고, fall_frame은
    넘어진 프레임이다(넘어지지 않았으면 -1)."""

    poses: numpy.ndarray
    deviated_frames: frozenset[int]
    fall_frame: int


def make_model_with_tiled_floor(width: int = PANEL_WIDTH, height: int = PANEL_HEIGHT) -> mujoco.MjModel:
    """로봇이 움직이는 것이 보이도록 바닥에 무늬를 넣은 모델을 만든다. 주어진 크기의 이미지까지 그릴 수 있다."""
    specification = scene.g1_scene_spec()
    texture = specification.add_texture()
    texture.name = "tiles"
    texture.type = mujoco.mjtTexture.mjTEXTURE_2D
    texture.builtin = mujoco.mjtBuiltin.mjBUILTIN_CHECKER
    texture.rgb1 = (0.86, 0.87, 0.89)
    texture.rgb2 = (0.72, 0.75, 0.79)
    texture.width = 300
    texture.height = 300
    sky = specification.add_texture()
    sky.name = "sky"
    sky.type = mujoco.mjtTexture.mjTEXTURE_SKYBOX
    sky.builtin = mujoco.mjtBuiltin.mjBUILTIN_GRADIENT
    sky.rgb1 = (0.70, 0.80, 0.92)
    sky.rgb2 = (0.97, 0.98, 1.0)
    sky.width = 256
    sky.height = 256
    surface = specification.add_material()
    surface.name = "tiles"
    textures = list(surface.textures)
    textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "tiles"
    surface.textures = textures
    surface.texrepeat = (0.5 / TILE_SIZE_M, 0.5 / TILE_SIZE_M)
    surface.texuniform = True
    specification.geom(FLOOR_GEOM_NAME).material = "tiles"
    specification.visual.headlight.ambient = (0.35, 0.35, 0.35)
    specification.visual.headlight.diffuse = (0.45, 0.45, 0.45)
    specification.visual.global_.offwidth = width
    specification.visual.global_.offheight = height
    return specification.compile()


def record_robot_motion(simulation: G1TrackingSimulation, policy: TrackingPolicy | None) -> RobotMotion:
    """기준 동작을 끝까지 따라 하게 하고 기록한다. 넘어지면 3초 더 실행해서, 쓰러지는 모습까지 남긴다."""
    simulation.reset_to_frame(0)
    poses = [simulation.data.qpos.copy()]
    deviated_frames = set()
    fall_frame = -1
    while simulation.frame < simulation.reference.frame_count - 1:
        if policy is None:
            simulation.apply_joint_targets(simulation.reference.joint_angles_rad[simulation.frame])
        else:
            simulation.apply_action(policy.compute_action(simulation.build_observation()))
        poses.append(simulation.data.qpos.copy())
        if simulation.has_limb_deviated():
            deviated_frames.add(simulation.frame)
        if fall_frame < 0 and simulation.has_fallen():
            fall_frame = simulation.frame
        if 0 <= fall_frame < simulation.frame - FALL_RECORDING_DURATION_S / CONTROL_PERIOD_S:
            break
    return RobotMotion(numpy.array(poses), frozenset(deviated_frames), fall_frame)


class TrackingRenderer:
    """사람과 로봇을 같은 바닥 위에 그린다."""

    def __init__(self, model: mujoco.MjModel, width: int = PANEL_WIDTH, height: int = PANEL_HEIGHT) -> None:
        self.model = model
        self.data = mujoco.MjData(model)
        # 위치를 한 번 계산해야 바닥이 그려진다. 로봇보다 사람을 먼저 그리므로 여기에서 계산해 둔다.
        mujoco.mj_forward(self.model, self.data)
        self.renderer = mujoco.Renderer(model, height, width)
        self.camera = mujoco.MjvCamera()
        self.camera.elevation = CAMERA_ELEVATION_DEG
        self.camera.azimuth = CAMERA_AZIMUTH_DEG

    def point_camera_at(self, position_m: numpy.ndarray, height: float, distance: float) -> None:
        self.camera.lookat[:] = (position_m[0], position_m[1], height)
        self.camera.distance = distance

    def render_robot(self, pose: numpy.ndarray) -> Image.Image:
        self.point_camera_at(pose, ROBOT_LOOK_AT_HEIGHT_M, ROBOT_CAMERA_DISTANCE_M)
        self.place_robot_in_scene(pose)
        return self.render_image()

    def place_robot_in_scene(self, pose: numpy.ndarray) -> None:
        """주어진 자세의 로봇을 장면에 놓는다. 그 뒤에 막대를 더 그릴 수 있다."""
        self.data.qpos[:] = pose
        mujoco.mj_forward(self.model, self.data)
        self.renderer.update_scene(self.data, self.camera, self.make_visual_options(GEOM_GROUPS_WITH_ROBOT))

    def render_image(self) -> Image.Image:
        return Image.fromarray(self.renderer.render().copy())

    def render_human(self, motion: HumanMotion, frame: int) -> Image.Image:
        self.point_camera_at(motion.get_position_m("Hips")[frame], HUMAN_LOOK_AT_HEIGHT_M, HUMAN_CAMERA_DISTANCE_M)
        self.renderer.update_scene(self.data, self.camera, self.make_visual_options(GEOM_GROUPS_WITHOUT_ROBOT))
        for start_m, end_m in BONES:
            self.add_capsule(motion.get_position_m(start_m)[frame], motion.get_position_m(end_m)[frame])
        return self.render_image()

    def make_visual_options(self, groups: tuple[int, ...]) -> mujoco.MjvOption:
        options = mujoco.MjvOption()
        options.geomgroup[:] = groups
        return options

    def add_capsule(
        self,
        start_m: numpy.ndarray,
        end_m: numpy.ndarray,
        color: tuple[float, float, float, float] = HUMAN_COLOR,
        radius: float = BONE_RADIUS_M,
    ) -> None:
        """두 점을 잇는 막대를 장면에 그린다. 사람의 뼈와, 발이 미끄러진 자국을 그릴 때 쓴다."""
        render_scene = self.renderer.scene
        geom = render_scene.geoms[render_scene.ngeom]
        capsule = mujoco.mjtGeom.mjGEOM_CAPSULE
        rgba = numpy.array(color, dtype=numpy.float32)
        mujoco.mjv_initGeom(geom, capsule, numpy.zeros(3), numpy.zeros(3), numpy.zeros(9), rgba)
        mujoco.mjv_connector(geom, capsule, radius, start_m, end_m)
        render_scene.ngeom += 1

    def close(self) -> None:
        self.renderer.close()


def describe_robot_state(robot_motion: RobotMotion, frame: int) -> tuple[str, tuple[int, int, int]]:
    """로봇의 아래에 표시할 글과 색을 정한다. 나중에 넘어질 로봇은 아직 서 있어도 정상이라고 표시하지 않는다."""
    if 0 <= robot_motion.fall_frame <= frame:
        return f"문제: {robot_motion.fall_frame * CONTROL_PERIOD_S:.1f}초에 넘어짐", RED
    if frame in robot_motion.deviated_frames:
        return "문제: 손이나 발이 25cm 넘게 벗어남", RED
    if robot_motion.fall_frame >= 0:
        return "따라 하는 중", BLUE
    return "정상: 넘어지지 않고 따라 함", GREEN


def compose_video_frame(
    images: list[Image.Image], labels: list[tuple[str, tuple[int, int, int]]], heading: str, time_s: float
) -> numpy.ndarray:
    image = Image.new("RGB", (WIDTH_OF_THE_VIDEO, HEIGHT_OF_THE_VIDEO), DARK)
    draw = ImageDraw.Draw(image)
    draw.text((14, 10), heading, fill=WHITE, font=bold_font(28))
    draw.text(
        (14, 52),
        "볼 곳: 오른쪽 로봇이 왼쪽 사람과 같은 자세로, 넘어지지 않고 움직이는가",
        fill=YELLOW,
        font=regular_font(22),
    )
    draw.text((WIDTH_OF_THE_VIDEO - 14, 12), f"{time_s:.1f}초", fill=LIGHT_GRAY, font=bold_font(28), anchor="ra")
    for index, (panel_image, label) in enumerate(zip(images, labels, strict=True)):
        panel_left = index * (PANEL_WIDTH + 1)
        image.paste(panel_image, (panel_left, TOP_BAR_HEIGHT))
        top = TOP_BAR_HEIGHT + 8
        box = (panel_left + 8, top, panel_left + 290, top + PANEL_NAME_HEIGHT)
        draw_a_filled_label(draw, box, PANEL_NAMES[index], LESS_DARK, bold_font(21))
        text, color = label
        box = (panel_left + 8, BOTTOM_BAR_TOP + 24, panel_left + PANEL_WIDTH - 8, BOTTOM_BAR_TOP + 88)
        draw_a_filled_label(draw, box, text, color, bold_font(26))
    return numpy.asarray(image)


def load_summary_rows(table: Path, motion: str) -> dict[str, dict[str, str]]:
    rows = {}
    with table.open(encoding="utf-8") as file:
        for row in csv.DictReader(file):
            if row["motion"] == motion:
                rows[row["condition"]] = row
    return rows


def make_first_card_rows() -> list[RowOfACard]:
    return [
        RowOfACard("무엇", LESS_DARK, "휴머노이드 G1이 사람의 동작(모션 캡처)을 따라 합니다. MuJoCo 시뮬레이션입니다."),
        RowOfACard(
            "다른 점", BLUE, "가운데는 관절 각도를 모터에 그대로 보냅니다. 오른쪽은 학습한 정책이 균형을 잡습니다."
        ),
        RowOfACard("정상이면", GREEN, "오른쪽 로봇이 사람과 같은 자세로, 끝까지 넘어지지 않고 움직입니다."),
        RowOfACard("문제이면", RED, "오른쪽 로봇이 넘어지거나, 사람과 다른 자세로 움직입니다."),
    ]


def make_last_card_rows(rows: dict[str, dict[str, str]]) -> list[RowOfACard]:
    disturbed_row = rows[DISTURBED_CONDITION]
    color = RED
    if disturbed_row["verdict"] == "통과":
        color = GREEN
    undisturbed_row = rows[UNDISTURBED_CONDITION]
    open_loop_row = rows[OPEN_LOOP_CONDITION]
    policy_text = (
        f"밀고 바닥을 바꾼 에피소드 {disturbed_row['episode_count']}개 가운데 "
        f"{disturbed_row['completed_count']}개를 끝까지 따라 했습니다. "
        f"몸체 위치의 차이는 평균 {float(disturbed_row['body_position_error_cm']):.1f}cm입니다."
    )
    return [
        RowOfACard("정책", color, policy_text),
        RowOfACard(
            "밀지 않으면",
            LESS_DARK,
            f"몸체 위치의 차이가 {float(undisturbed_row['body_position_error_cm']):.1f}cm입니다.",
        ),
        RowOfACard("정책 없이", LESS_DARK, f"{float(open_loop_row['mean_duration_s']):.1f}초 만에 넘어졌습니다."),
        RowOfACard("합격 기준", BLUE, "100개 가운데 95개 이상 끝까지, 위치의 차이 평균 6cm 이하(학습하기 전에 정함)."),
    ]


def read_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="사람의 동작과 G1을 나란히 보여 주는 영상을 만든다.")
    parser.add_argument("--human-motion", type=Path, required=True)
    parser.add_argument("--motion", type=Path, required=True)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--results-table", type=Path, required=True)
    parser.add_argument("--title", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start-second", type=float, default=0.0, help="사람의 동작에서 쓴 구간의 시작(초)")
    return parser.parse_args()


def render_motion(video: ExplainedVideo, arguments: argparse.Namespace, model: mujoco.MjModel) -> None:
    human_motion = resample_motion(read_motion_file(arguments.human_motion))
    reference = load_reference_motion(arguments.motion)
    simulation = G1TrackingSimulation(reference, model)
    robot_motions = [
        record_robot_motion(simulation, None),
        record_robot_motion(simulation, load_policy(arguments.policy)),
    ]
    renderer = TrackingRenderer(model)
    first_frame = round(arguments.start_second / CONTROL_PERIOD_S)
    motion_duration_s = (reference.frame_count - 1) * CONTROL_PERIOD_S
    image = None
    for video_frame_index in range(int(motion_duration_s * FRAMES_PER_SECOND)):
        time_s = video_frame_index / FRAMES_PER_SECOND
        frame = min(round(time_s / CONTROL_PERIOD_S), reference.frame_count - 1)
        images = [renderer.render_human(human_motion, first_frame + frame)]
        labels = [("따라 할 동작", LESS_DARK)]
        for robot_motion in robot_motions:
            images.append(renderer.render_robot(robot_motion.poses[min(frame, len(robot_motion.poses) - 1)]))
            labels.append(describe_robot_state(robot_motion, frame))
        heading = f"G1이 사람의 동작 따라 하기: {arguments.title}"
        image = compose_video_frame(images, labels, heading, time_s)
        video.add(image)
    video.add(image, END_HOLD_DURATION_S)
    renderer.close()


def main() -> None:
    arguments = read_arguments()
    video = ExplainedVideo(arguments.output)
    heading = f"휴머노이드가 사람의 동작 따라 하기: {arguments.title}"
    video.add(card(heading, make_first_card_rows()), duration_s=SECONDS_OF_THE_FIRST_CARD)
    render_motion(video, arguments, make_model_with_tiled_floor())
    rows = load_summary_rows(arguments.results_table, arguments.motion.stem)
    video.add(card(f"결과: {arguments.title}", make_last_card_rows(rows)), duration_s=SECONDS_OF_THE_LAST_CARD)
    video.close()


if __name__ == "__main__":
    main()
