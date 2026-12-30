"""팔 뻗기의 정책 하나를 정해 둔 목표로 다시 돌리면서, 지금 정상인지 문제인지를 가리고 장면에 표시한다.

판정의 말은 셋이다.
  정상  손끝이 목표에서 1.5cm 안에 있다(과제의 성공 기준).
  문제  1.5cm 밖인데, 0.5초 동안 목표까지의 거리가 1cm도 줄지 않았다. 멈춘 것이다.
  가는 중  그 밖.
목표 하나의 결과는 목표가 바뀌기 직전(4초)의 거리로 정한다. 평가의 규칙과 같다.
"""

from collections import deque
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy
from explained_video import BLUE, GREEN, LIGHT_GREEN, LIGHT_RED, RED, WHITE, bold_font
from look_at_one_episode_of_the_reach_evaluation import joints_at_the_end_of_their_range, pairs_in_contact
from motors_of_the_so101 import MotorsOfTheTraining, load_the_motors
from PIL import Image, ImageDraw
from so101_reach_environment import KEY_OF_THE_TARGETS_IN_THE_OPTIONS
from so101_reach_policy import (
    NAME_OF_THE_POLICY_FILE,
    environment_for_the_policy_of,
    environment_on_another_arm,
    load_the_policy,
    targets_of_the_evaluation,
)
from so101_table_environment import CONTROL_STEPS_PER_SECOND

EPISODES_OF_THE_EVALUATION = 100
CENTIMETERS_PER_METER = 100.0
CONTROL_STEPS_TO_SEE_A_STOP = CONTROL_STEPS_PER_SECOND // 2
LEAST_PROGRESS_IN_CENTIMETERS = 1.0

STATE_NORMAL = "정상"
STATE_PROBLEM = "문제"
STATE_ON_THE_WAY = "가는 중"
COLORS_OF_THE_STATES = {STATE_NORMAL: GREEN, STATE_PROBLEM: RED, STATE_ON_THE_WAY: BLUE}
LIGHT_COLORS_OF_THE_STATES = {STATE_NORMAL: LIGHT_GREEN, STATE_PROBLEM: LIGHT_RED, STATE_ON_THE_WAY: WHITE}

KOREAN_NAMES_OF_THE_PARTS = {
    "base": "받침",
    "shoulder": "어깨",
    "upper_arm": "위팔",
    "lower_arm": "아래팔",
    "wrist": "손목",
    "gripper": "집게",
    "moving_jaw_so101_v1": "움직이는 집게",
    "camera_mount": "카메라 받침",
    "desk": "책상",
}
KOREAN_NAMES_OF_THE_JOINTS = {
    "shoulder_pan": "어깨 돌림",
    "shoulder_lift": "어깨 들기",
    "elbow_flex": "팔꿈치",
    "wrist_flex": "손목 굽힘",
    "wrist_roll": "손목 돌림",
}

WIDTH_OF_A_VIEW = 640
HEIGHT_OF_A_VIEW = 480
POINT_BOTH_VIEWS_LOOK_AT = (0.17, 0.02, 0.12)
DISTANCE_OF_THE_VIEW_FROM_THE_SIDE = 0.68
ANGLE_OF_THE_VIEW_FROM_THE_SIDE = 135.0
ELEVATION_OF_THE_VIEW_FROM_THE_SIDE = -30.0
DISTANCE_OF_THE_VIEW_FROM_ABOVE = 0.72
ANGLE_OF_THE_VIEW_FROM_ABOVE = 0.0
ELEVATION_OF_THE_VIEW_FROM_ABOVE = -90.0
RADIUS_OF_THE_RING_AROUND_THE_TARGET = 17
RADIUS_OF_THE_POINT_OF_THE_GRIPPER = 6
RADIUS_OF_THE_RING_AROUND_A_CONTACT = 26


@dataclass(frozen=True)
class ResultOfATarget:
    """목표 하나의 끝: 남은 거리와, 멈춘 까닭으로 보이는 것(닿은 곳, 범위 끝의 관절)."""

    distance_in_centimeters: float
    is_success: bool
    what_was_seen: str


def view_from_the_side() -> mujoco.MjvCamera:
    camera = mujoco.MjvCamera()
    camera.lookat[:] = POINT_BOTH_VIEWS_LOOK_AT
    camera.distance = DISTANCE_OF_THE_VIEW_FROM_THE_SIDE
    camera.azimuth = ANGLE_OF_THE_VIEW_FROM_THE_SIDE
    camera.elevation = ELEVATION_OF_THE_VIEW_FROM_THE_SIDE
    return camera


def view_from_above() -> mujoco.MjvCamera:
    camera = mujoco.MjvCamera()
    camera.lookat[:] = POINT_BOTH_VIEWS_LOOK_AT
    camera.distance = DISTANCE_OF_THE_VIEW_FROM_ABOVE
    camera.azimuth = ANGLE_OF_THE_VIEW_FROM_ABOVE
    camera.elevation = ELEVATION_OF_THE_VIEW_FROM_ABOVE
    return camera


def place_on_the_picture(scene: mujoco.MjvScene, point: numpy.ndarray) -> tuple[float, float]:
    """세계의 한 점이 그림의 어느 화소에 그려지는지. 그리는 눈은 두 눈의 가운데다."""
    left_eye = scene.camera[0]
    right_eye = scene.camera[1]
    position = (numpy.array(left_eye.pos) + numpy.array(right_eye.pos)) / 2.0
    forward = numpy.array(left_eye.forward)
    upward = numpy.array(left_eye.up)
    sideways = numpy.cross(forward, upward)
    offset = numpy.asarray(point) - position
    depth = float(offset @ forward)
    half_height = float(left_eye.frustum_top)
    half_width = half_height * WIDTH_OF_A_VIEW / HEIGHT_OF_A_VIEW
    scale = float(left_eye.frustum_near) / depth
    across = float(offset @ sideways) * scale / half_width
    above = float(offset @ upward) * scale / half_height
    return (across + 1.0) / 2.0 * WIDTH_OF_A_VIEW, (1.0 - above) / 2.0 * HEIGHT_OF_A_VIEW


def korean_name_of_a_pair(pair: str) -> str:
    names = []
    for name in pair.split(" - "):
        names.append(KOREAN_NAMES_OF_THE_PARTS.get(name, name))
    return "·".join(names)


class ReplayOfAPolicy:
    """정책 하나의 에피소드를 한 스텝씩 돌린다. 지금의 판정과 목표마다의 결과를 갖고 있다."""

    def __init__(self, folder_of_the_policy: Path, file_of_the_motors: Path | None = None) -> None:
        """file_of_the_motors를 주면 정책이 배운 팔이 아니라, 그 모터를 단 팔에서 돌린다(실제 팔을 흉내 낸 시험)."""
        self.policy, self.facts_of_the_training = load_the_policy(folder_of_the_policy / NAME_OF_THE_POLICY_FILE)
        self.environment = environment_for_the_policy_of(self.facts_of_the_training)
        if file_of_the_motors is not None:
            motors = MotorsOfTheTraining(load_the_motors(file_of_the_motors))
            self.environment = environment_on_another_arm(self.facts_of_the_training, motors, joints_are_measured=True)
        self.data_to_draw = mujoco.MjData(self.environment.model)
        self.renderer = mujoco.Renderer(self.environment.model, height=HEIGHT_OF_A_VIEW, width=WIDTH_OF_A_VIEW)
        self.results: list[ResultOfATarget] = []
        self.start_the_episode(0)

    def start_the_episode(self, number_of_the_episode: int) -> None:
        targets = targets_of_the_evaluation(EPISODES_OF_THE_EVALUATION)[number_of_the_episode]
        self.observation, _ = self.environment.reset(options={KEY_OF_THE_TARGETS_IN_THE_OPTIONS: targets})
        self.targets = targets
        self.number_of_the_target = 0
        self.distances = []
        self.recent_distances: deque[float] = deque(maxlen=CONTROL_STEPS_TO_SEE_A_STOP + 1)
        self.state = STATE_ON_THE_WAY
        self.results = []
        self.pairs_that_touch: list[str] = []
        self.points_that_touch: list[numpy.ndarray] = []
        self.target_is_over = False
        self.episode_is_over = False

    def step(self) -> None:
        if self.target_is_over:
            self.recent_distances.clear()
        action = self.policy.action_without_noise(self.observation)
        self.observation, _, terminated, truncated, information = self.environment.step(action)
        self.episode_is_over = terminated or truncated
        self.number_of_the_target = int(information["number_of_the_target"])
        self.target_is_over = bool(information["time_for_this_target_is_over"])
        distance = float(information["distance_in_meters"]) * CENTIMETERS_PER_METER
        self.distances.append(distance)
        self.recent_distances.append(distance)
        self.note_what_touches()
        self.state = self.state_of_now(is_success=bool(information["is_success"]))
        if self.target_is_over:
            result = ResultOfATarget(distance, bool(information["is_success"]), self.what_is_seen())
            self.results.append(result)

    def note_what_touches(self) -> None:
        self.pairs_that_touch = pairs_in_contact(self.environment)
        self.points_that_touch = []
        for index in range(self.environment.data.ncon):
            contact = self.environment.data.contact[index]
            if contact.dist <= 0.0:
                self.points_that_touch.append(numpy.array(contact.pos))

    def state_of_now(self, *, is_success: bool) -> str:
        if is_success:
            return STATE_NORMAL
        long_enough = len(self.recent_distances) > CONTROL_STEPS_TO_SEE_A_STOP
        progress = self.recent_distances[0] - self.recent_distances[-1]
        if long_enough and progress < LEAST_PROGRESS_IN_CENTIMETERS:
            return STATE_PROBLEM
        return STATE_ON_THE_WAY

    def what_is_seen(self) -> str:
        """닿은 곳이 있으면 그것, 없으면 범위 끝에 간 관절, 그것도 없으면 접촉이 없다는 말."""
        if self.pairs_that_touch:
            names = [korean_name_of_a_pair(pair) for pair in self.pairs_that_touch]
            return "서로 닿음: " + ", ".join(names)
        joints = joints_at_the_end_of_their_range(self.environment)
        if joints:
            names = [KOREAN_NAMES_OF_THE_JOINTS[name] for name in joints]
            return "관절이 범위 끝에 감: " + ", ".join(names)
        return "닿은 곳 없음"

    def picture(self, camera: mujoco.MjvCamera) -> Image.Image:
        """지금의 장면에 목표(고리), 손끝(점), 둘 사이의 선, 문제일 때 닿은 곳(고리)을 그린 그림.

        환경은 마지막 스텝 뒤에 공을 다음 목표로 옮긴다. 그림에는 이 스텝이 향하던 목표를 그린다.
        """
        environment = self.environment
        target = self.targets[self.number_of_the_target]
        mujoco.mj_copyData(self.data_to_draw, environment.model, environment.data)
        self.data_to_draw.mocap_pos[environment.index_of_the_target_ball] = target
        mujoco.mj_kinematics(environment.model, self.data_to_draw)
        self.renderer.update_scene(self.data_to_draw, camera=camera)
        # 그림자를 그리면 바닥에 줄무늬가 생기고 표시가 덜 보인다. 그래서 끈다.
        self.renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
        picture = Image.fromarray(self.renderer.render().copy())
        pen = ImageDraw.Draw(picture)
        scene = self.renderer.scene
        color = LIGHT_COLORS_OF_THE_STATES[self.state]
        place_of_the_target = place_on_the_picture(scene, target)
        place_of_the_gripper = place_on_the_picture(scene, self.position_of_the_gripper())
        pen.line([place_of_the_gripper, place_of_the_target], fill=COLORS_OF_THE_STATES[self.state], width=4)
        pen.circle(place_of_the_target, RADIUS_OF_THE_RING_AROUND_THE_TARGET, outline=(0, 120, 50), width=4)
        pen.circle(place_of_the_gripper, RADIUS_OF_THE_POINT_OF_THE_GRIPPER, fill=(225, 0, 160), outline=color)
        self.write_beside(pen, place_of_the_target, "목표", (0, 100, 40), above=True)
        self.write_beside(pen, place_of_the_gripper, "손끝", (190, 0, 130), above=False)
        if self.state == STATE_PROBLEM and self.points_that_touch:
            middle = place_on_the_picture(scene, numpy.mean(self.points_that_touch, axis=0))
            pen.circle(middle, RADIUS_OF_THE_RING_AROUND_A_CONTACT, outline=RED, width=6)
            self.write_beside(pen, middle, "여기가 닿음", RED, above=False)
        return picture

    def position_of_the_gripper(self) -> numpy.ndarray:
        return numpy.array(self.environment.information()["position_of_the_gripper"])

    @staticmethod
    def write_beside(
        pen: ImageDraw.ImageDraw, place: tuple[float, float], text: str, color: tuple[int, int, int], *, above: bool
    ) -> None:
        """표시의 위나 아래에 흰 테두리를 두른 글을 쓴다."""
        across, down = place
        shift = 38
        if above:
            shift = -38
        pen.text(
            (across, down + shift), text, fill=color, font=bold_font(22), anchor="mm", stroke_width=3, stroke_fill=WHITE
        )

    def close(self) -> None:
        self.renderer.close()
        self.environment.close()
