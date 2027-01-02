"""팔 뻗기 정책 하나를 미리 정한 목표로 다시 실행하면서, 지금 정상인지 문제인지 판정하고 장면에 표시한다.

판정은 3가지다.
  정상  손끝이 목표에서 1.5cm 안에 있다(과제의 합격 기준).
  문제  1.5cm 밖인데, 0.5초 동안 목표까지의 거리가 1cm도 줄지 않았다. 멈춘 것이다.
  가는 중  그 밖의 경우.
목표 하나의 결과는 목표가 바뀌기 직전(4초)의 거리로 정한다. 평가의 규칙과 같다.
"""

from collections import deque
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy
from explained_video import BLUE, GREEN, LIGHT_GREEN, LIGHT_RED, RED, WHITE, bold_font
from inspect_reach_episode import find_contact_pairs, find_joints_at_limits
from motors_of_the_so101 import TrainingMotors, load_the_motors
from PIL import Image, ImageDraw
from so101_reach_environment import TARGETS_OPTION_KEY
from so101_reach_policy import (
    NAME_OF_THE_POLICY_FILE,
    environment_for_the_policy_of,
    load_the_policy,
    make_environment_for_other_arm,
    targets_of_the_evaluation,
)
from so101_table_environment import CONTROL_STEPS_PER_SECOND

EVALUATION_EPISODE_COUNT = 100
CENTIMETERS_PER_METER = 100.0
STOP_DETECTION_STEPS = CONTROL_STEPS_PER_SECOND // 2
MIN_PROGRESS_CM = 1.0

STATE_NORMAL = "정상"
STATE_PROBLEM = "문제"
STATE_MOVING = "가는 중"
STATE_COLORS = {STATE_NORMAL: GREEN, STATE_PROBLEM: RED, STATE_MOVING: BLUE}
LIGHT_STATE_COLORS = {STATE_NORMAL: LIGHT_GREEN, STATE_PROBLEM: LIGHT_RED, STATE_MOVING: WHITE}

KOREAN_PART_NAMES = {
    "base": "밑동",
    "shoulder": "어깨",
    "upper_arm": "위팔",
    "lower_arm": "아래팔",
    "wrist": "손목",
    "gripper": "집게",
    "moving_jaw_so101_v1": "움직이는 집게",
    "camera_mount": "카메라 밑동",
    "desk": "책상",
}
KOREAN_JOINT_NAMES = {
    "shoulder_pan": "어깨 실행함",
    "shoulder_lift": "어깨 들기",
    "elbow_flex": "팔꿈치",
    "wrist_flex": "손목 굽힘",
    "wrist_roll": "손목 실행함",
}

VIEW_WIDTH_PX = 640
VIEW_HEIGHT_PX = 480
VIEW_LOOK_AT_POINT = (0.17, 0.02, 0.12)
SIDE_VIEW_DISTANCE_M = 0.68
SIDE_VIEW_AZIMUTH_DEG = 135.0
SIDE_VIEW_ELEVATION_DEG = -30.0
TOP_VIEW_DISTANCE_M = 0.72
TOP_VIEW_AZIMUTH_DEG = 0.0
TOP_VIEW_ELEVATION_DEG = -90.0
TARGET_RING_RADIUS_PX = 17
GRIPPER_POINT_RADIUS_PX = 6
CONTACT_RING_RADIUS_PX = 26


@dataclass(frozen=True)
class ReplayTargetResult:
    """목표 하나의 결과: 남은 거리와, 멈춘 이유로 보이는 것(닿은 곳, 범위 끝에 간 관절)."""

    distance_cm: float
    is_success: bool
    previous_view_states: str


def make_side_view() -> mujoco.MjvCamera:
    camera = mujoco.MjvCamera()
    camera.lookat[:] = VIEW_LOOK_AT_POINT
    camera.distance = SIDE_VIEW_DISTANCE_M
    camera.azimuth = SIDE_VIEW_AZIMUTH_DEG
    camera.elevation = SIDE_VIEW_ELEVATION_DEG
    return camera


def make_top_view() -> mujoco.MjvCamera:
    camera = mujoco.MjvCamera()
    camera.lookat[:] = VIEW_LOOK_AT_POINT
    camera.distance = TOP_VIEW_DISTANCE_M
    camera.azimuth = TOP_VIEW_AZIMUTH_DEG
    camera.elevation = TOP_VIEW_ELEVATION_DEG
    return camera


def project_to_image(scene: mujoco.MjvScene, point: numpy.ndarray) -> tuple[float, float]:
    """공간의 한 점이 이미지의 어느 픽셀에 그려지는지 계산한다. 카메라의 위치는 두 눈 위치의 가운데다."""
    left_eye = scene.camera[0]
    right_eye = scene.camera[1]
    position = (numpy.array(left_eye.pos) + numpy.array(right_eye.pos)) / 2.0
    forward = numpy.array(left_eye.forward)
    upward = numpy.array(left_eye.up)
    sideways = numpy.cross(forward, upward)
    offset = numpy.asarray(point) - position
    depth = float(offset @ forward)
    half_height = float(left_eye.frustum_top)
    half_width = half_height * VIEW_WIDTH_PX / VIEW_HEIGHT_PX
    scale = float(left_eye.frustum_near) / depth
    across = float(offset @ sideways) * scale / half_width
    above = float(offset @ upward) * scale / half_height
    return (across + 1.0) / 2.0 * VIEW_WIDTH_PX, (1.0 - above) / 2.0 * VIEW_HEIGHT_PX


def format_contact_pair(pair: str) -> str:
    names = []
    for name in pair.split(" - "):
        names.append(KOREAN_PART_NAMES.get(name, name))
    return "·".join(names)


class PolicyReplay:
    """정책 하나의 에피소드를 한 스텝씩 실행한다. 지금의 판정과 목표마다의 결과를 저장한다."""

    def __init__(self, policy_directory: Path, motor_file: Path | None = None) -> None:
        """motor_file을 주면 정책을 학습한 팔이 아니라, 그 모터 값을 적용한 팔에서 실행한다(실제 팔을 본뜬 시험)."""
        self.policy, self.training_facts = load_the_policy(policy_directory / NAME_OF_THE_POLICY_FILE)
        self.environment = environment_for_the_policy_of(self.training_facts)
        if motor_file is not None:
            motors = TrainingMotors(load_the_motors(motor_file))
            self.environment = make_environment_for_other_arm(self.training_facts, motors, joints_are_measured=True)
        self.drawing_data = mujoco.MjData(self.environment.model)
        self.renderer = mujoco.Renderer(self.environment.model, height=VIEW_HEIGHT_PX, width=VIEW_WIDTH_PX)
        self.results: list[ReplayTargetResult] = []
        self.start_episode(0)

    def start_episode(self, episode_index: int) -> None:
        targets = targets_of_the_evaluation(EVALUATION_EPISODE_COUNT)[episode_index]
        self.observation, _ = self.environment.reset(options={TARGETS_OPTION_KEY: targets})
        self.targets = targets
        self.target_index = 0
        self.distances = []
        self.recent_distances: deque[float] = deque(maxlen=STOP_DETECTION_STEPS + 1)
        self.state = STATE_MOVING
        self.results = []
        self.find_contact_pairs: list[str] = []
        self.find_contact_points: list[numpy.ndarray] = []
        self.target_is_over = False
        self.episode_is_over = False

    def step(self) -> None:
        if self.target_is_over:
            self.recent_distances.clear()
        action = self.policy.action_without_noise(self.observation)
        self.observation, _, terminated, truncated, information = self.environment.step(action)
        self.episode_is_over = terminated or truncated
        self.target_index = int(information["target_index"])
        self.target_is_over = bool(information["time_for_this_target_is_over"])
        distance = float(information["distance_m"]) * CENTIMETERS_PER_METER
        self.distances.append(distance)
        self.recent_distances.append(distance)
        self.update_contacts()
        self.state = self.get_current_state(is_success=bool(information["is_success"]))
        if self.target_is_over:
            result = ReplayTargetResult(distance, bool(information["is_success"]), self.get_view_state())
            self.results.append(result)

    def update_contacts(self) -> None:
        self.find_contact_pairs = find_contact_pairs(self.environment)
        self.find_contact_points = []
        for index in range(self.environment.data.ncon):
            contact = self.environment.data.contact[index]
            if contact.dist <= 0.0:
                self.find_contact_points.append(numpy.array(contact.pos))

    def get_current_state(self, *, is_success: bool) -> str:
        if is_success:
            return STATE_NORMAL
        long_enough = len(self.recent_distances) > STOP_DETECTION_STEPS
        progress = self.recent_distances[0] - self.recent_distances[-1]
        if long_enough and progress < MIN_PROGRESS_CM:
            return STATE_PROBLEM
        return STATE_MOVING

    def get_view_state(self) -> str:
        """닿은 곳이 있으면 닿은 곳을, 없으면 범위 끝에 간 관절을, 그것도 없으면 접촉이 없다는 글을 돌려준다."""
        if self.find_contact_pairs:
            names = [format_contact_pair(pair) for pair in self.find_contact_pairs]
            return "서로 닿음: " + ", ".join(names)
        joints = find_joints_at_limits(self.environment)
        if joints:
            names = [KOREAN_JOINT_NAMES[name] for name in joints]
            return "관절이 범위 끝에 감: " + ", ".join(names)
        return "닿은 곳 없음"

    def render_image(self, camera: mujoco.MjvCamera) -> Image.Image:
        """지금의 장면에 목표(고리), 손끝(점), 둘 사이의 선, 문제일 때 닿은 곳(고리)을 그린 이미지.

        환경은 마지막 스텝 뒤에 공을 다음 목표로 옮긴다. 이미지에는 이 스텝이 향하던 목표를 그린다.
        """
        environment = self.environment
        target = self.targets[self.target_index]
        mujoco.mj_copyData(self.drawing_data, environment.model, environment.data)
        self.drawing_data.mocap_pos[environment.index_of_the_target_ball] = target
        mujoco.mj_kinematics(environment.model, self.drawing_data)
        self.renderer.update_scene(self.drawing_data, camera=camera)
        # 그림자를 그리면 바닥에 줄무늬가 생겨 표시가 잘 보이지 않는다. 그래서 끈다.
        self.renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
        image = Image.fromarray(self.renderer.render().copy())
        pen = ImageDraw.Draw(image)
        scene = self.renderer.scene
        color = LIGHT_STATE_COLORS[self.state]
        target_position = project_to_image(scene, target)
        gripper_position = project_to_image(scene, self.get_gripper_position())
        pen.line([gripper_position, target_position], fill=STATE_COLORS[self.state], width=4)
        pen.circle(target_position, TARGET_RING_RADIUS_PX, outline=(0, 120, 50), width=4)
        pen.circle(gripper_position, GRIPPER_POINT_RADIUS_PX, fill=(225, 0, 160), outline=color)
        self.write_beside(pen, target_position, "목표", (0, 100, 40), above=True)
        self.write_beside(pen, gripper_position, "손끝", (190, 0, 130), above=False)
        if self.state == STATE_PROBLEM and self.find_contact_points:
            image_center = project_to_image(scene, numpy.mean(self.find_contact_points, axis=0))
            pen.circle(image_center, CONTACT_RING_RADIUS_PX, outline=RED, width=6)
            self.write_beside(pen, image_center, "여기가 닿음", RED, above=False)
        return image

    def get_gripper_position(self) -> numpy.ndarray:
        return numpy.array(self.environment.make_information()["gripper_position"])

    @staticmethod
    def write_beside(
        pen: ImageDraw.ImageDraw, position: tuple[float, float], text: str, color: tuple[int, int, int], *, above: bool
    ) -> None:
        """표시의 위나 아래에 흰 테두리를 두른 글을 쓴다."""
        across, down = position
        shift = 38
        if above:
            shift = -38
        pen.text(
            (across, down + shift), text, fill=color, font=bold_font(22), anchor="mm", stroke_width=3, stroke_fill=WHITE
        )

    def close(self) -> None:
        self.renderer.close()
        self.environment.close()
