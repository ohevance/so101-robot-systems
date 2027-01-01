"""사람의 동작, 정책 없는 G1, 학습한 G1을 나란히 보이는 영상을 만든다.

왼쪽은 모션 캡처로 기록한 사람이다(뼈만 그림). 가운데와 오른쪽은 같은 기준 동작을 받은 같은 로봇이고, 다른 것은 하나다.
가운데는 동작의 관절 각도를 모터에 그대로 보내고, 오른쪽은 학습한 정책이 균형을 잡으며 따라 한다.
마지막 화면의 숫자는 시험의 표(try_the_tracking_policies.py가 만든 것)에서 읽는다.

실행: python make_the_video_of_the_tracking.py --person <동작.bvh> --motion <동작.npz> --policy <정책.npz>
      --table <tracking_of_the_motions.csv> --name "걷다가 돌아서기" --output <영상.mp4> [--first-second 0]
"""

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy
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
from footsteps_of_a_person import at_even_times
from g1_that_tracks_a_motion import SECONDS_OF_ONE_ACTION, G1ThatTracksAMotion, load_the_reference
from motion_capture_file import MotionOfAPerson, read_the_motion
from mujoco_playground.robots.g1.sim import scene
from PIL import Image, ImageDraw
from tracking_policy_of_the_g1 import TrackingPolicy, load_the_policy
from try_the_tracking_policies import AS_IT_IS, WHILE_PUSHED, WITHOUT_A_POLICY

HEIGHT_OF_THE_TOP_STRIP = 92
WIDTH_OF_A_PANEL = 426
HEIGHT_OF_A_PANEL = 500
TOP_OF_THE_BOTTOM_STRIP = HEIGHT_OF_THE_TOP_STRIP + HEIGHT_OF_A_PANEL
NAMES_OF_THE_PANELS = ("사람(모션 캡처)", "정책 없이 각도만 보냄", "학습한 정책")
HEIGHT_OF_THE_NAME_OF_A_PANEL = 34

NAME_OF_THE_FLOOR = "terrain"
SIDE_OF_A_TILE = 0.5
GROUPS_THAT_HIDE_THE_ROBOT = (1, 0, 0, 0, 0, 0)
GROUPS_THAT_SHOW_THE_ROBOT = (1, 1, 1, 0, 0, 0)
DISTANCE_TO_THE_ROBOT = 3.3
DISTANCE_TO_THE_PERSON = 4.4
HEIGHT_TO_LOOK_AT_ON_THE_ROBOT = 0.72
HEIGHT_TO_LOOK_AT_ON_THE_PERSON = 0.95
ELEVATION_OF_THE_CAMERA = -14.0
AZIMUTH_OF_THE_CAMERA = 140.0
COLOR_OF_THE_PERSON = (0.16, 0.45, 0.85, 1.0)
RADIUS_OF_A_BONE = 0.035
SECONDS_TO_HOLD_THE_END = 2.0
SECONDS_TO_KEEP_FALLING = 3.0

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
class MovesOfARobot:
    """한 번 돌린 로봇의 자세들, 손발이 기준에서 벗어나 있던 프레임들, 넘어진 프레임(넘어지지 않았으면 -1)."""

    poses: numpy.ndarray
    frames_without_a_hand_or_a_foot: frozenset[int]
    frame_of_the_fall: int


def model_with_a_tiled_floor(width: int = WIDTH_OF_A_PANEL, height: int = HEIGHT_OF_A_PANEL) -> mujoco.MjModel:
    """로봇이 움직이는 것이 보이게 바닥에 무늬를 깐 모델. 그 크기의 그림까지 그릴 수 있다."""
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
    surface.texrepeat = (0.5 / SIDE_OF_A_TILE, 0.5 / SIDE_OF_A_TILE)
    surface.texuniform = True
    specification.geom(NAME_OF_THE_FLOOR).material = "tiles"
    specification.visual.headlight.ambient = (0.35, 0.35, 0.35)
    specification.visual.headlight.diffuse = (0.45, 0.45, 0.45)
    specification.visual.global_.offwidth = width
    specification.visual.global_.offheight = height
    return specification.compile()


def moves_of(robot: G1ThatTracksAMotion, policy: TrackingPolicy | None) -> MovesOfARobot:
    """끝까지 돌린다. 넘어지면 3초 더 돌려, 쓰러지는 모습까지 남긴다."""
    robot.stand_at(0)
    poses = [robot.data.qpos.copy()]
    lost = set()
    frame_of_the_fall = -1
    while robot.frame < robot.reference.number_of_frames - 1:
        if policy is None:
            robot.go_to(robot.reference.joints[robot.frame])
        else:
            robot.act(policy.action_for(robot.observation()))
        poses.append(robot.data.qpos.copy())
        if robot.has_lost_a_hand_or_a_foot():
            lost.add(robot.frame)
        if frame_of_the_fall < 0 and robot.has_fallen():
            frame_of_the_fall = robot.frame
        if 0 <= frame_of_the_fall < robot.frame - SECONDS_TO_KEEP_FALLING / SECONDS_OF_ONE_ACTION:
            break
    return MovesOfARobot(numpy.array(poses), frozenset(lost), frame_of_the_fall)


class PainterOfTheTracking:
    """사람과 로봇을 같은 바닥 위에 그린다."""

    def __init__(self, model: mujoco.MjModel, width: int = WIDTH_OF_A_PANEL, height: int = HEIGHT_OF_A_PANEL) -> None:
        self.model = model
        self.data = mujoco.MjData(model)
        # 자리를 한 번 셈해 두어야 바닥이 그려진다. 첫 그림은 로봇보다 사람이 먼저다.
        mujoco.mj_forward(self.model, self.data)
        self.renderer = mujoco.Renderer(model, height, width)
        self.camera = mujoco.MjvCamera()
        self.camera.elevation = ELEVATION_OF_THE_CAMERA
        self.camera.azimuth = AZIMUTH_OF_THE_CAMERA

    def look_at(self, place: numpy.ndarray, height: float, distance: float) -> None:
        self.camera.lookat[:] = (place[0], place[1], height)
        self.camera.distance = distance

    def robot(self, pose: numpy.ndarray) -> Image.Image:
        self.look_at(pose, HEIGHT_TO_LOOK_AT_ON_THE_ROBOT, DISTANCE_TO_THE_ROBOT)
        self.start_with_the_robot(pose)
        return self.finished_picture()

    def start_with_the_robot(self, pose: numpy.ndarray) -> None:
        """그 자세의 로봇을 장면에 놓는다. 그 뒤에 막대를 더할 수 있다."""
        self.data.qpos[:] = pose
        mujoco.mj_forward(self.model, self.data)
        self.renderer.update_scene(self.data, self.camera, self.options_that_show(GROUPS_THAT_SHOW_THE_ROBOT))

    def finished_picture(self) -> Image.Image:
        return Image.fromarray(self.renderer.render().copy())

    def person(self, motion: MotionOfAPerson, frame: int) -> Image.Image:
        self.look_at(motion.place_of("Hips")[frame], HEIGHT_TO_LOOK_AT_ON_THE_PERSON, DISTANCE_TO_THE_PERSON)
        self.renderer.update_scene(self.data, self.camera, self.options_that_show(GROUPS_THAT_HIDE_THE_ROBOT))
        for start, end in BONES:
            self.add_a_stick(motion.place_of(start)[frame], motion.place_of(end)[frame])
        return self.finished_picture()

    def options_that_show(self, groups: tuple[int, ...]) -> mujoco.MjvOption:
        options = mujoco.MjvOption()
        options.geomgroup[:] = groups
        return options

    def add_a_stick(
        self,
        start: numpy.ndarray,
        end: numpy.ndarray,
        color: tuple[float, float, float, float] = COLOR_OF_THE_PERSON,
        radius: float = RADIUS_OF_A_BONE,
    ) -> None:
        """두 점을 잇는 막대를 장면에 더한다. 사람의 뼈와 바닥의 자국을 이것으로 그린다."""
        shapes = self.renderer.scene
        shape = shapes.geoms[shapes.ngeom]
        capsule = mujoco.mjtGeom.mjGEOM_CAPSULE
        rgba = numpy.array(color, dtype=numpy.float32)
        mujoco.mjv_initGeom(shape, capsule, numpy.zeros(3), numpy.zeros(3), numpy.zeros(9), rgba)
        mujoco.mjv_connector(shape, capsule, radius, start, end)
        shapes.ngeom += 1

    def close(self) -> None:
        self.renderer.close()


def label_of(moves: MovesOfARobot, frame: int) -> tuple[str, tuple[int, int, int]]:
    """로봇의 아래에 적을 말과 색. 곧 넘어질 로봇은 아직 서 있어도 정상이라고 하지 않는다."""
    if 0 <= moves.frame_of_the_fall <= frame:
        return f"문제: {moves.frame_of_the_fall * SECONDS_OF_ONE_ACTION:.1f}초에 넘어짐", RED
    if frame in moves.frames_without_a_hand_or_a_foot:
        return "문제: 손발이 25cm 넘게 벗어남", RED
    if moves.frame_of_the_fall >= 0:
        return "따라 하는 중", BLUE
    return "정상: 넘어지지 않고 따라 함", GREEN


def frame_of_the_video(
    pictures: list[Image.Image], labels: list[tuple[str, tuple[int, int, int]]], heading: str, seconds: float
) -> numpy.ndarray:
    picture = Image.new("RGB", (WIDTH_OF_THE_VIDEO, HEIGHT_OF_THE_VIDEO), DARK)
    pen = ImageDraw.Draw(picture)
    pen.text((14, 10), heading, fill=WHITE, font=bold_font(28))
    pen.text(
        (14, 52),
        "볼 곳: 오른쪽 로봇이 왼쪽 사람과 같은 자세로, 넘어지지 않고 움직이는가",
        fill=YELLOW,
        font=regular_font(22),
    )
    pen.text((WIDTH_OF_THE_VIDEO - 14, 12), f"{seconds:.1f}초", fill=LIGHT_GRAY, font=bold_font(28), anchor="ra")
    for index, (panel, label) in enumerate(zip(pictures, labels, strict=True)):
        left = index * (WIDTH_OF_A_PANEL + 1)
        picture.paste(panel, (left, HEIGHT_OF_THE_TOP_STRIP))
        top = HEIGHT_OF_THE_TOP_STRIP + 8
        box = (left + 8, top, left + 290, top + HEIGHT_OF_THE_NAME_OF_A_PANEL)
        draw_a_filled_label(pen, box, NAMES_OF_THE_PANELS[index], LESS_DARK, bold_font(21))
        text, color = label
        box = (left + 8, TOP_OF_THE_BOTTOM_STRIP + 24, left + WIDTH_OF_A_PANEL - 8, TOP_OF_THE_BOTTOM_STRIP + 88)
        draw_a_filled_label(pen, box, text, color, bold_font(26))
    return numpy.asarray(picture)


def rows_of_the_table(table: Path, motion: str) -> dict[str, dict[str, str]]:
    rows = {}
    with table.open(encoding="utf-8") as file:
        for row in csv.DictReader(file):
            if row["motion"] == motion:
                rows[row["condition"]] = row
    return rows


def rows_of_the_first_card() -> list[RowOfACard]:
    return [
        RowOfACard("무엇", LESS_DARK, "사람의 동작(모션 캡처)을 휴머노이드 G1이 따라 합니다. MuJoCo 시뮬레이션입니다."),
        RowOfACard(
            "다른 점", BLUE, "가운데는 동작의 관절 각도를 모터에 그대로 보내고, 오른쪽은 학습한 정책이 균형을 잡습니다."
        ),
        RowOfACard("정상이면", GREEN, "오른쪽 로봇이 사람과 같은 자세로 끝까지 서서 움직임"),
        RowOfACard("문제이면", RED, "오른쪽 로봇이 넘어지거나, 사람과 다른 자세로 움직임"),
    ]


def rows_of_the_last_card(rows: dict[str, dict[str, str]]) -> list[RowOfACard]:
    pushed = rows[WHILE_PUSHED]
    color = RED
    if pushed["passes"] == "통과":
        color = GREEN
    alone = rows[AS_IT_IS]
    without = rows[WITHOUT_A_POLICY]
    words_of_the_policy = (
        f"밀고 바닥을 바꾼 {pushed['trials']}번 가운데 {pushed['reached_the_end']}번 끝까지 따라 함. "
        f"몸체의 자리 어긋남 평균 {float(pushed['error_of_the_places_in_centimeters']):.1f}cm."
    )
    return [
        RowOfACard("정책", color, words_of_the_policy),
        RowOfACard(
            "밀지 않으면", LESS_DARK, f"자리 어긋남 {float(alone['error_of_the_places_in_centimeters']):.1f}cm."
        ),
        RowOfACard("정책 없이", LESS_DARK, f"{float(without['average_seconds']):.1f}초 만에 넘어짐."),
        RowOfACard("기준", BLUE, "100번 가운데 95번 이상 끝까지, 자리 어긋남 평균 6cm 이하면 통과(학습 전에 정함)."),
    ]


def read_the_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="사람의 동작과 G1을 나란히 보이는 영상을 만듭니다.")
    parser.add_argument("--person", type=Path, required=True)
    parser.add_argument("--motion", type=Path, required=True)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--first-second", type=float, default=0.0, help="사람의 동작에서 쓴 구간의 처음(초)")
    return parser.parse_args()


def film_the_motion(film: ExplainedVideo, arguments: argparse.Namespace, model: mujoco.MjModel) -> None:
    person = at_even_times(read_the_motion(arguments.person))
    reference = load_the_reference(arguments.motion)
    robot = G1ThatTracksAMotion(reference, model)
    both_moves = [moves_of(robot, None), moves_of(robot, load_the_policy(arguments.policy))]
    painter = PainterOfTheTracking(model)
    first_frame = round(arguments.first_second / SECONDS_OF_ONE_ACTION)
    seconds_of_the_motion = (reference.number_of_frames - 1) * SECONDS_OF_ONE_ACTION
    picture = None
    for number in range(int(seconds_of_the_motion * FRAMES_PER_SECOND)):
        seconds = number / FRAMES_PER_SECOND
        frame = min(round(seconds / SECONDS_OF_ONE_ACTION), reference.number_of_frames - 1)
        pictures = [painter.person(person, first_frame + frame)]
        labels = [("따라 할 동작", LESS_DARK)]
        for moves in both_moves:
            pictures.append(painter.robot(moves.poses[min(frame, len(moves.poses) - 1)]))
            labels.append(label_of(moves, frame))
        heading = f"G1이 사람의 동작 따라 하기: {arguments.name}"
        picture = frame_of_the_video(pictures, labels, heading, seconds)
        film.add(picture)
    film.add(picture, SECONDS_TO_HOLD_THE_END)
    painter.close()


def main() -> None:
    arguments = read_the_arguments()
    film = ExplainedVideo(arguments.output)
    heading = f"휴머노이드가 사람의 동작 따라 하기: {arguments.name}"
    film.add(card(heading, rows_of_the_first_card()), seconds=SECONDS_OF_THE_FIRST_CARD)
    film_the_motion(film, arguments, model_with_a_tiled_floor())
    rows = rows_of_the_table(arguments.table, arguments.motion.stem)
    film.add(card(f"결과: {arguments.name}", rows_of_the_last_card(rows)), seconds=SECONDS_OF_THE_LAST_CARD)
    film.close()


if __name__ == "__main__":
    main()
