"""손끝을 목표 좌표로 보내는 과제(팔 뻗기)의 Gymnasium 환경.

위층이 준 좌표로 손끝(로봇 파일의 gripperframe)을 보내고 거기에 머무는 저수준 정책을 학습하는 데 쓴다.
책상 장면(so101_table_scene.py)에서 블록과 상자를 빼고, 목표를 보여 주는 공 하나를 더한 장면이다.

- 목표: 팔 앞의 상자 모양 범위 안에서 무작위로 정한 좌표 하나다. 한 에피소드는 12초이고 목표는 4초마다 바뀐다(목표 3개).
  팔은 앞의 목표에 가 있던 자세에서 다음 목표로 간다.
- 행동: 팔 관절 5개의 목표 각도를 옮기는 양이다. -1에서 1 사이의 값 5개로 받고, 1이면 그 관절의 목표를 0.05rad 올린다.
  목표는 앞 스텝의 목표에서 이어지고 관절의 범위를 넘지 않는다. 집게는 시작 자세의 값으로 둔다.
- 관측: 관절 각도 5개(rad), 관절 속도 5개(rad/s), 관절 목표와 관절 각도의 차이 5개(rad), 목표의 좌표 3개(m),
  손끝에서 목표까지의 벡터 3개(m).
- 보상: 스텝마다 -(손끝에서 목표까지의 거리) + (목표에 가까울수록 커지는 값) x 0.5
  - (행동의 제곱) x 0.025 - (관절 속도의 제곱) x 0.0005.
- 끝: 12초가 지나면 끝난다(truncated). 중간에 끝나는 일(terminated)은 없다.
- 제어 주기: 과제 환경과 같다. 1초에 30번이고, 계산 간격 1/300초로 명령 하나에 10스텝을 계산한다.

보상의 가중치, 행동의 뜻, 관측에 넣는 것은 SettingsOfTheReachTask로 바꿀 수 있다(학습을 견줄 때 쓴다). 위에 적은 것이
기본값이다. 목표의 범위와 성공의 기준은 바꾸지 않으므로, 무엇을 바꿔 학습해도 같은 평가로 견줄 수 있다.

실제 팔로 옮길 정책은 두 가지를 더 바꿔 배운다. 팔의 모터(motors)를 실제 팔의 기록에서 찾은 값으로 하고 에피소드마다
조금씩 바꾼다. 관절의 값(joints_are_measured_as_on_the_real_arm)은 실제 팔에서 읽을 수 있는 것만 준다.
"""

from dataclasses import dataclass
from typing import Protocol

import gymnasium
import mujoco
import numpy
from motors_of_the_so101 import (
    MOTORS_OF_THE_ROBOT_FILE,
    RADIANS_OF_ONE_TICK_OF_THE_ANGLE_SENSOR,
    MotorsOfTheTraining,
    MotorValues,
    move_with_a_delay,
    put_the_motors_into,
)
from so101_table_environment import (
    CONTROL_STEPS_PER_SECOND,
    HIGHEST_ACTION,
    LOWEST_ACTION,
    PHYSICS_STEPS_PER_CONTROL_STEP,
    SECONDS_OF_ONE_PHYSICS_STEP,
    START_POSE_OF_THE_ARM_IN_RADIANS,
)
from so101_table_scene import (
    FILE_OF_THE_SO101_MODEL,
    NAME_OF_THE_GRIPPER_SITE,
    NAME_OF_THE_TOP_CAMERA,
    NAMES_OF_THE_ARM_JOINTS,
    NUMBER_OF_POSITION_VALUES,
    SIDE_OF_THE_BLOCK,
    add_the_desk,
    add_the_light,
    add_the_top_camera,
)

# 팔 뻗기에서 정책이 움직이는 관절. 집게(gripper)는 손끝의 자리를 바꾸지 않으므로 뺀다.
NAME_OF_THE_GRIPPER_JOINT = "gripper"
NAMES_OF_THE_REACHING_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
NUMBER_OF_REACHING_JOINTS = len(NAMES_OF_THE_REACHING_JOINTS)

# 한 스텝(1/30초)에 관절 목표를 옮길 수 있는 가장 큰 폭(rad). 행동 1이 이만큼이다(1초에 1.5rad).
# 이 모델의 구동기는 목표가 지금 각도에서 0.003rad만 벗어나도 힘이 한도에 걸린다. 목표를 관절 범위 안의 자리로 바로 주면
# 탐색 잡음만으로 늘 한도에 걸려, 정책이 목표를 범위의 양 끝으로 번갈아 내며 떨게 된다.
# 그래서 목표를 조금씩 옮기게 한다.
LARGEST_CHANGE_OF_A_JOINT_TARGET_IN_ONE_STEP = 0.05

# 목표 하나에 주는 시간과 한 에피소드의 목표 수. Isaac Lab의 reach 과제가 쓰는 값이다
# (목표를 4초마다 바꾸고 한 에피소드는 12초).
SECONDS_FOR_ONE_TARGET = 4
NUMBER_OF_TARGETS_IN_ONE_EPISODE = 3
CONTROL_STEPS_FOR_ONE_TARGET = SECONDS_FOR_ONE_TARGET * CONTROL_STEPS_PER_SECOND
CONTROL_STEPS_OF_ONE_EPISODE = NUMBER_OF_TARGETS_IN_ONE_EPISODE * CONTROL_STEPS_FOR_ONE_TARGET

# 목표를 뽑는 범위(m). 팔의 받침이 원점이고 x는 팔의 앞, y는 팔의 왼쪽, z는 책상에서의 높이다.
# 블록 자리 다섯 곳과 상자의 가운데를 포함한다. 가장 낮은 높이는 책상 위에 놓인 블록의 가운데 높이(1.5cm)다.
# 범위 안의 격자점 모두에 손끝이 아무것에도 닿지 않고 닿는 것을 확인한 값이다.
LOWEST_POSITION_OF_A_TARGET = (0.15, -0.15, 0.015)
HIGHEST_POSITION_OF_A_TARGET = (0.30, 0.25, 0.18)

# 기준 오차(m). 목표에 준 시간이 끝났을 때 손끝이 목표에서 이 거리 안에 있으면 그 목표는 성공이다.
# 블록(한 변 3cm)의 반 폭이다. 블록의 가운데를 목표로 줬을 때 손끝이 블록 안에 들어와 있는 거리다.
LARGEST_ERROR_OF_A_SUCCESS_IN_METERS = SIDE_OF_THE_BLOCK / 2

# 보상의 가중치. 거리 1m가 -1이다. 행동의 크기와 관절 속도는 Isaac Lab reach 과제의 비율
# (거리 0.2, 행동의 크기 0.005, 관절 속도 0.0001)을 거리 1에 맞춘 값이다.
WEIGHT_OF_THE_DISTANCE = 1.0
# 목표에 가까울수록 커지는 항: 1 - tanh(거리 / 0.05). 목표에서 5cm 안쪽에서 가파르게 커져, 마지막 몇 cm를 줄이게 한다.
# Isaac Lab의 보상 함수 position_command_error_tanh와 같은 식이다.
WEIGHT_OF_BEING_NEAR = 0.5
DISTANCE_WHERE_BEING_NEAR_STARTS_TO_COUNT = 0.05
WEIGHT_OF_THE_SIZE_OF_THE_ACTION = 0.025
WEIGHT_OF_THE_JOINT_SPEED = 0.0005

# 목표의 범위를 넓혀 가며 학습할 때, 맨 처음의 범위. 전체 범위의 각 변의 이 비율에서 시작한다.
FIRST_SHARE_OF_THE_RANGE_OF_THE_TARGETS = 0.1
WHOLE_RANGE_OF_THE_TARGETS = 1.0
INDEX_OF_THE_WORLD_BODY = 0


@dataclass(frozen=True)
class SettingsOfTheReachTask:
    """과제의 설정값: 보상의 가중치, 행동의 뜻, 관측에 넣는 것, 목표의 범위를 넓혀 가는 빠르기."""

    weight_of_the_distance: float = WEIGHT_OF_THE_DISTANCE
    weight_of_being_near: float = WEIGHT_OF_BEING_NEAR
    weight_of_the_size_of_the_action: float = WEIGHT_OF_THE_SIZE_OF_THE_ACTION
    weight_of_the_joint_speed: float = WEIGHT_OF_THE_JOINT_SPEED
    # 손끝이 기준 오차(1.5cm) 안에 있는 스텝마다 더하는 값.
    weight_of_a_success: float = 0.0
    # 팔이 책상에 닿아 있는 스텝마다 빼는 값.
    weight_of_touching_the_desk: float = 0.0
    # 참이면 행동이 관절 목표를 옮기는 양이다.
    # 거짓이면 관절 목표의 자리 그 자체다(-1이 가장 작은 각도, 1이 가장 큰 각도).
    action_moves_the_joint_targets: bool = True
    largest_change_of_a_joint_target_in_one_step: float = LARGEST_CHANGE_OF_A_JOINT_TARGET_IN_ONE_STEP
    observation_has_the_joint_speeds: bool = True
    observation_has_the_vector_to_the_target: bool = True
    # 지금 목표에 남은 시간(1이면 방금 바뀜, 0이면 곧 바뀜).
    observation_has_the_time_left: bool = False
    # 참이면 관측의 관절 값을 실제 팔에서 읽을 수 있는 것으로 바꾼다. 각도는 센서의 한 칸(0.088도)으로 반올림하고,
    # 속도는 앞 스텝에서 잰 각도와의 차이로 셈하고, 손끝의 자리는 잰 각도로 셈한다. 거짓이면 시뮬레이터의 값 그대로다.
    joints_are_measured_as_on_the_real_arm: bool = False
    # 참이면 안전 장치의 '틈 지키기'(keeper_of_the_gaps.py)를 학습할 때도 켠다. 행동이 만든 목표가 팔을 책상이나 제 몸에
    # 너무 가깝게 하면, 팔에는 고친 목표가 간다. 정책은 고쳐지지 않는 길을 배운다.
    gaps_are_kept: bool = False
    # 안전 장치가 목표를 고친 만큼 스텝마다 빼는 값. 고친 양은 행동의 크기로 셈해 관절 다섯을 더한 것이다.
    weight_of_being_corrected: float = 0.0
    # 학습의 이 비율까지 목표의 범위를 시작 자세의 손끝 가까이에서 전체로 넓혀 간다. 0이면 처음부터 전체다.
    fraction_of_the_training_that_widens_the_targets: float = 0.0


DEFAULT_TASK = SettingsOfTheReachTask()


def number_of_observed_values(settings: SettingsOfTheReachTask) -> int:
    """관측의 값의 수. 언제나 넣는 것은 관절 각도, 관절 목표와 각도의 차이, 목표의 좌표다."""
    number = NUMBER_OF_REACHING_JOINTS + NUMBER_OF_REACHING_JOINTS + NUMBER_OF_POSITION_VALUES
    if settings.observation_has_the_joint_speeds:
        number += NUMBER_OF_REACHING_JOINTS
    if settings.observation_has_the_vector_to_the_target:
        number += NUMBER_OF_POSITION_VALUES
    if settings.observation_has_the_time_left:
        number += 1
    return number


NUMBER_OF_OBSERVED_VALUES = number_of_observed_values(DEFAULT_TASK)

# 목표를 보여 주는 공. 보이기만 하고 아무것과도 부딪히지 않는다.
NAME_OF_THE_TARGET = "target"
RADIUS_OF_THE_TARGET_BALL = 0.01
COLOR_OF_THE_TARGET_BALL = (0.10, 0.75, 0.20, 0.7)
CONTACT_TYPE_OF_A_THING_THAT_TOUCHES_NOTHING = 0

LARGEST_DIFFERENCE_OF_THE_PHYSICS_STEP_IN_SECONDS = 1e-12
KEY_OF_THE_TARGETS_IN_THE_OPTIONS = "positions_of_the_targets"
RENDER_MODE_THAT_RETURNS_A_PICTURE = "rgb_array"
WIDTH_OF_A_PICTURE = 640
HEIGHT_OF_A_PICTURE = 480


class KeeperOfTheTargets(Protocol):
    """관절 목표를 팔에 보내기 전에 고치는 것. 안전 장치의 틈 지키기(keeper_of_the_gaps.py)가 이 셋을 갖고 있다.

    각도와 목표는 집게까지 관절 여섯의 것이고 단위는 rad다.
    """

    def forget(self) -> None:
        """에피소드가 바뀌면 배운 것을 잊는다."""

    def learn_the_sag(self, angles_before: numpy.ndarray, angles: numpy.ndarray, targets: numpy.ndarray) -> None:
        """팔이 거의 멈춰 있으면, 목표에서 얼마나 처져 있는지를 배운다."""

    def choose(
        self, angles: numpy.ndarray, targets_now: numpy.ndarray, wanted_targets: numpy.ndarray
    ) -> tuple[str, numpy.ndarray]:
        """까닭과, 팔에 보낼 목표를 돌려준다."""


@dataclass(frozen=True)
class PartsOfAnObservation:
    """관측을 만드는 재료. 각도와 속도는 행동으로 움직이는 관절 다섯의 것이고, 단위는 rad, rad/s, m다."""

    angles: numpy.ndarray
    speeds: numpy.ndarray
    targets_of_the_joints: numpy.ndarray
    position_of_the_target: numpy.ndarray
    position_of_the_gripper: numpy.ndarray
    share_of_the_time_left: float


def observation_from(parts: PartsOfAnObservation, settings: SettingsOfTheReachTask) -> numpy.ndarray:
    """재료를 차례로 이어 관측 하나로 만든다. 학습하는 환경과 팔에서 돌리는 코드가 이 함수를 함께 쓴다.

    순서: 관절 각도 5, 관절 속도 5, 관절 목표와 각도의 차이 5, 목표의 좌표 3, 손끝에서 목표까지의 벡터 3,
    (더하는 설정이면) 지금 목표에 남은 시간 1.
    """
    values = [parts.angles]
    if settings.observation_has_the_joint_speeds:
        values.append(parts.speeds)
    values.append(parts.targets_of_the_joints - parts.angles)
    values.append(parts.position_of_the_target)
    if settings.observation_has_the_vector_to_the_target:
        values.append(parts.position_of_the_target - parts.position_of_the_gripper)
    if settings.observation_has_the_time_left:
        values.append(numpy.array([parts.share_of_the_time_left]))
    return numpy.concatenate(values).astype(numpy.float32)


def add_the_target_ball(world: mujoco.MjsBody) -> None:
    """목표의 자리를 보여 주는 공을 더한다. 물리 계산과 상관없이 자리를 옮길 수 있는 몸체(mocap)다."""
    target = world.add_body()
    target.name = NAME_OF_THE_TARGET
    target.mocap = True
    ball = target.add_geom()
    ball.name = NAME_OF_THE_TARGET
    ball.type = mujoco.mjtGeom.mjGEOM_SPHERE
    ball.size = (RADIUS_OF_THE_TARGET_BALL, 0.0, 0.0)
    ball.rgba = COLOR_OF_THE_TARGET_BALL
    ball.contype = CONTACT_TYPE_OF_A_THING_THAT_TOUCHES_NOTHING
    ball.conaffinity = CONTACT_TYPE_OF_A_THING_THAT_TOUCHES_NOTHING


def build_the_model_of_the_reach_environment() -> mujoco.MjModel:
    """로봇 파일에 책상, 조명, 위쪽 카메라, 목표의 공을 더하고 계산 간격을 1/300초로 바꾼 모델을 만든다."""
    if not FILE_OF_THE_SO101_MODEL.is_file():
        message = f"SO-101 모델이 없습니다: {FILE_OF_THE_SO101_MODEL}. 먼저 fetch_so101_model.sh를 실행하세요."
        raise FileNotFoundError(message)
    specification = mujoco.MjSpec.from_file(str(FILE_OF_THE_SO101_MODEL))
    world = specification.worldbody
    add_the_desk(specification)
    add_the_light(world)
    add_the_top_camera(world)
    add_the_target_ball(world)
    model = specification.compile()
    model.opt.timestep = SECONDS_OF_ONE_PHYSICS_STEP
    return model


def random_position_of_a_target(random_numbers: numpy.random.Generator) -> numpy.ndarray:
    """목표를 뽑는 범위 안에서 고르게 좌표 하나를 뽑는다."""
    return random_numbers.uniform(LOWEST_POSITION_OF_A_TARGET, HIGHEST_POSITION_OF_A_TARGET)


def range_of_the_targets_around(position: numpy.ndarray, share: float) -> tuple[numpy.ndarray, numpy.ndarray]:
    """전체 범위 안에서 position에 가장 가까운 점을 남기고, 각 변을 share배로 줄인 범위의 두 끝."""
    lowest = numpy.asarray(LOWEST_POSITION_OF_A_TARGET)
    highest = numpy.asarray(HIGHEST_POSITION_OF_A_TARGET)
    nearest_point = numpy.clip(position, lowest, highest)
    return nearest_point + share * (lowest - nearest_point), nearest_point + share * (highest - nearest_point)


def reward_of_a_step(
    distance_in_meters: float,
    action: numpy.ndarray,
    speeds_of_the_joints: numpy.ndarray,
    settings: SettingsOfTheReachTask = DEFAULT_TASK,
    *,
    touches_the_desk: bool = False,
    size_of_the_correction: float = 0.0,
) -> float:
    """한 스텝의 보상. 거리가 멀수록, 행동이 클수록, 관절이 빨리 돌수록 작아지고, 목표 가까이에서 커진다.

    행동은 자르기 전의 값으로 잰다. -1에서 1을 넘는 행동은 목표를 더 옮기지는 못하면서 벌점만 커진다.
    """
    penalty_for_the_distance = settings.weight_of_the_distance * distance_in_meters
    nearness = 1.0 - float(numpy.tanh(distance_in_meters / DISTANCE_WHERE_BEING_NEAR_STARTS_TO_COUNT))
    reward_for_being_near = settings.weight_of_being_near * nearness
    penalty_for_the_action = settings.weight_of_the_size_of_the_action * float(numpy.sum(numpy.asarray(action) ** 2))
    penalty_for_the_speed = settings.weight_of_the_joint_speed * float(numpy.sum(speeds_of_the_joints**2))
    reward = reward_for_being_near - (penalty_for_the_distance + penalty_for_the_action + penalty_for_the_speed)
    if distance_in_meters <= LARGEST_ERROR_OF_A_SUCCESS_IN_METERS:
        reward += settings.weight_of_a_success
    if touches_the_desk:
        reward -= settings.weight_of_touching_the_desk
    return reward - settings.weight_of_being_corrected * size_of_the_correction


def with_the_jaw(values_of_the_reaching_joints: numpy.ndarray) -> numpy.ndarray:
    """행동으로 움직이는 관절 다섯의 목표에, 시작 자세에 그대로 있는 집게의 목표를 붙인다."""
    return numpy.append(values_of_the_reaching_joints, START_POSE_OF_THE_ARM_IN_RADIANS[NUMBER_OF_REACHING_JOINTS:])


class So101ReachEnvironment(gymnasium.Env):
    """팔 뻗기의 한 에피소드를 돌린다. 모델은 build_the_model_of_the_reach_environment로 만들어 넣어 준다.

    motors를 주면 팔의 모터를 그 값으로 바꾼다. 폭이 1보다 크면 에피소드마다 새로 뽑는다.
    주지 않으면 로봇 파일의 모터 그대로다.
    keeper는 gaps_are_kept를 켰을 때만 쓴다.
    """

    metadata = {"render_modes": [RENDER_MODE_THAT_RETURNS_A_PICTURE], "render_fps": CONTROL_STEPS_PER_SECOND}

    def __init__(
        self,
        model: mujoco.MjModel,
        render_mode: str | None = None,
        settings: SettingsOfTheReachTask = DEFAULT_TASK,
        motors: MotorsOfTheTraining | None = None,
        keeper: KeeperOfTheTargets | None = None,
    ) -> None:
        super().__init__()
        self.settings = settings
        difference_of_the_physics_step = abs(model.opt.timestep - SECONDS_OF_ONE_PHYSICS_STEP)
        if difference_of_the_physics_step > LARGEST_DIFFERENCE_OF_THE_PHYSICS_STEP_IN_SECONDS:
            message = f"모델의 계산 간격이 {SECONDS_OF_ONE_PHYSICS_STEP}초가 아닙니다: {model.opt.timestep}"
            raise ValueError(message)

        if settings.gaps_are_kept and keeper is None:
            message = "gaps_are_kept를 켜려면 틈을 지키는 것(keeper)도 넣어야 합니다."
            raise ValueError(message)

        self.model = model
        self.keeper = keeper
        self.motors = motors
        self.physics_steps_of_the_delay = MOTORS_OF_THE_ROBOT_FILE.physics_steps_of_the_delay
        if motors is not None:
            self.use_the_motors(motors.center)
        self.data = mujoco.MjData(model)
        # 잰 각도로 손끝의 자리를 셈할 때 쓴다. 물리 계산의 상태는 건드리지 않는다.
        self.data_of_the_measured_arm = mujoco.MjData(model)
        self.render_mode = render_mode
        self.renderer: mujoco.Renderer | None = None

        self.indices_of_all_actuators = [model.actuator(name).id for name in NAMES_OF_THE_ARM_JOINTS]
        self.indices_of_the_actuators = [model.actuator(name).id for name in NAMES_OF_THE_REACHING_JOINTS]
        self.addresses_of_all_joint_positions = [int(model.joint(name).qposadr[0]) for name in NAMES_OF_THE_ARM_JOINTS]
        self.addresses_of_the_joint_positions = [
            int(model.joint(name).qposadr[0]) for name in NAMES_OF_THE_REACHING_JOINTS
        ]
        self.addresses_of_the_joint_velocities = [
            int(model.joint(name).dofadr[0]) for name in NAMES_OF_THE_REACHING_JOINTS
        ]
        self.lowest_targets = model.actuator_ctrlrange[self.indices_of_the_actuators, 0].copy()
        self.highest_targets = model.actuator_ctrlrange[self.indices_of_the_actuators, 1].copy()
        self.index_of_the_target_ball = int(model.body(NAME_OF_THE_TARGET).mocapid[0])
        self.start_pose_of_the_reaching_joints = numpy.asarray(
            START_POSE_OF_THE_ARM_IN_RADIANS[:NUMBER_OF_REACHING_JOINTS], dtype=numpy.float64
        )
        self.action_that_keeps_the_targets = numpy.zeros(NUMBER_OF_REACHING_JOINTS, dtype=numpy.float32)
        if not settings.action_moves_the_joint_targets:
            width_of_the_ranges = self.highest_targets - self.lowest_targets
            place_in_the_ranges = (self.start_pose_of_the_reaching_joints - self.lowest_targets) / width_of_the_ranges
            self.action_that_keeps_the_targets = (2.0 * place_in_the_ranges - 1.0).astype(numpy.float32)
        self.share_of_the_range_of_the_targets = WHOLE_RANGE_OF_THE_TARGETS

        self.action_space = gymnasium.spaces.Box(
            low=LOWEST_ACTION, high=HIGHEST_ACTION, shape=(NUMBER_OF_REACHING_JOINTS,), dtype=numpy.float32
        )
        self.observation_space = gymnasium.spaces.Box(
            low=-numpy.inf, high=numpy.inf, shape=(number_of_observed_values(settings),), dtype=numpy.float32
        )

        self.positions_of_the_targets = numpy.zeros((NUMBER_OF_TARGETS_IN_ONE_EPISODE, NUMBER_OF_POSITION_VALUES))
        self.number_of_control_steps_done = 0
        self.targets_of_the_joints = self.start_pose_of_the_reaching_joints.copy()
        self.start_an_episode_with(self.positions_of_the_targets)
        self.position_of_the_gripper_at_the_start = self.data.site(NAME_OF_THE_GRIPPER_SITE).xpos.copy()

    def use_the_motors(self, motors: MotorValues) -> None:
        """팔의 모터를 그 값으로 바꾼다. 다음 스텝부터 그 값으로 움직인다."""
        put_the_motors_into(self.model, motors)
        self.physics_steps_of_the_delay = motors.physics_steps_of_the_delay

    def start_an_episode_with(self, positions_of_the_targets: numpy.ndarray) -> None:
        """팔을 시작 자세로 되돌리고, 주어진 목표들로 새 에피소드를 시작한다."""
        targets = numpy.asarray(positions_of_the_targets, dtype=numpy.float64)
        if targets.shape != (NUMBER_OF_TARGETS_IN_ONE_EPISODE, NUMBER_OF_POSITION_VALUES):
            message = f"목표는 좌표 3개짜리 {NUMBER_OF_TARGETS_IN_ONE_EPISODE}개여야 합니다: 받은 모양 {targets.shape}"
            raise ValueError(message)
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self.addresses_of_all_joint_positions] = START_POSE_OF_THE_ARM_IN_RADIANS
        self.data.ctrl[self.indices_of_all_actuators] = START_POSE_OF_THE_ARM_IN_RADIANS
        self.positions_of_the_targets = targets.copy()
        self.number_of_control_steps_done = 0
        self.targets_of_the_joints = self.start_pose_of_the_reaching_joints.copy()
        self.show_the_target_ball()
        mujoco.mj_forward(self.model, self.data)
        self.angles_measured_one_step_before = self.measured_angles_of_the_joints()
        self.all_angles_measured_one_step_before = self.measured_angles_of_all_joints()
        if self.settings.gaps_are_kept:
            self.keeper.forget()

    def targets_asked_by(self, options: dict[str, object] | None) -> numpy.ndarray:
        """reset의 options에 목표들이 있으면 그것을, 없으면 무작위로 뽑은 목표 3개를 돌려준다."""
        if options is not None and KEY_OF_THE_TARGETS_IN_THE_OPTIONS in options:
            return numpy.asarray(options[KEY_OF_THE_TARGETS_IN_THE_OPTIONS], dtype=numpy.float64)
        if self.share_of_the_range_of_the_targets >= WHOLE_RANGE_OF_THE_TARGETS:
            targets = [random_position_of_a_target(self.np_random) for _ in range(NUMBER_OF_TARGETS_IN_ONE_EPISODE)]
            return numpy.asarray(targets)
        lowest, highest = range_of_the_targets_around(
            self.position_of_the_gripper_at_the_start, self.share_of_the_range_of_the_targets
        )
        return self.np_random.uniform(lowest, highest, size=(NUMBER_OF_TARGETS_IN_ONE_EPISODE, len(lowest)))

    def reset(
        self, *, seed: int | None = None, options: dict[str, object] | None = None
    ) -> tuple[numpy.ndarray, dict[str, object]]:
        """새 에피소드를 시작한다. options의 positions_of_the_targets로 목표 3개를 정할 수 있고, 없으면 무작위다."""
        super().reset(seed=seed)
        if self.motors is not None and self.motors.are_random():
            self.use_the_motors(self.motors.random_motors(self.np_random))
        self.start_an_episode_with(self.targets_asked_by(options))
        return self.observation(), self.information()

    def number_of_the_current_target(self) -> int:
        """지금 향하고 있는 목표의 번호(0, 1, 2). 에피소드가 끝난 뒤에는 마지막 목표의 번호다."""
        number = self.number_of_control_steps_done // CONTROL_STEPS_FOR_ONE_TARGET
        return min(number, NUMBER_OF_TARGETS_IN_ONE_EPISODE - 1)

    def position_of_the_current_target(self) -> numpy.ndarray:
        return self.positions_of_the_targets[self.number_of_the_current_target()]

    def show_the_target_ball(self) -> None:
        """목표의 공을 지금 향하는 목표의 자리로 옮긴다."""
        self.data.mocap_pos[self.index_of_the_target_ball] = self.position_of_the_current_target()

    def distance_to_the_current_target(self) -> float:
        """손끝에서 지금 향하는 목표까지의 거리(m)."""
        position_of_the_gripper = self.data.site(NAME_OF_THE_GRIPPER_SITE).xpos
        return float(numpy.linalg.norm(position_of_the_gripper - self.position_of_the_current_target()))

    def arm_touches_the_desk(self) -> bool:
        """팔의 어느 몸체든 책상에 닿아 있으면(파고든 깊이가 0 이상이면) 참."""
        for index in range(self.data.ncon):
            contact = self.data.contact[index]
            if contact.dist > 0.0:
                continue
            first_is_the_desk = int(self.model.geom_bodyid[contact.geom1]) == INDEX_OF_THE_WORLD_BODY
            second_is_the_desk = int(self.model.geom_bodyid[contact.geom2]) == INDEX_OF_THE_WORLD_BODY
            if first_is_the_desk != second_is_the_desk:
                return True
        return False

    def move_the_targets_of_the_joints(self, action: numpy.ndarray) -> None:
        """행동만큼 관절 목표를 옮긴다. 목표는 한 스텝에 0.05rad보다 많이 움직이지 않고 관절의 범위를 넘지 않는다.

        행동이 자리 그 자체인 설정이면, 관절 범위 안에서 행동이 가리키는 자리가 바로 목표가 된다.
        """
        values = numpy.asarray(action, dtype=numpy.float64)
        if values.shape != (NUMBER_OF_REACHING_JOINTS,):
            message = f"행동은 값 {NUMBER_OF_REACHING_JOINTS}개여야 합니다: 받은 모양 {values.shape}"
            raise ValueError(message)
        if not numpy.all(numpy.isfinite(values)):
            message = f"행동에 유한하지 않은 값이 있습니다: {values}"
            raise ValueError(message)
        values_inside_the_range = numpy.clip(values, LOWEST_ACTION, HIGHEST_ACTION)
        if not self.settings.action_moves_the_joint_targets:
            place_in_the_ranges = (values_inside_the_range + 1.0) / 2.0
            width_of_the_ranges = self.highest_targets - self.lowest_targets
            self.targets_of_the_joints = self.lowest_targets + place_in_the_ranges * width_of_the_ranges
            return
        change_asked = values_inside_the_range * self.settings.largest_change_of_a_joint_target_in_one_step
        new_targets = numpy.clip(self.targets_of_the_joints + change_asked, self.lowest_targets, self.highest_targets)
        self.targets_of_the_joints = new_targets

    def keep_the_gaps(self, targets_before: numpy.ndarray) -> float:
        """행동이 만든 목표를, 안전 장치가 팔에 보낼 목표로 바꾼다. 팔에서 돌릴 때와 같은 차례로 부른다.

        고친 양을 행동의 크기로 셈해 돌려준다. 관절 하나를 한 스텝의 가장 큰 폭(0.05rad)만큼 고쳤으면 1이다.
        """
        angles = self.measured_angles_of_all_joints()
        all_targets_before = with_the_jaw(targets_before)
        self.keeper.learn_the_sag(self.all_angles_measured_one_step_before, angles, all_targets_before)
        wanted_targets = self.targets_of_the_joints
        _, targets = self.keeper.choose(angles, all_targets_before, with_the_jaw(wanted_targets))
        self.targets_of_the_joints = targets[:NUMBER_OF_REACHING_JOINTS]
        self.all_angles_measured_one_step_before = angles
        changes = numpy.abs(self.targets_of_the_joints - wanted_targets)
        return float(numpy.sum(changes)) / self.settings.largest_change_of_a_joint_target_in_one_step

    def step(self, action: numpy.ndarray) -> tuple[numpy.ndarray, float, bool, bool, dict[str, object]]:
        """팔 관절 5개의 목표를 행동만큼 옮기고 1/30초를 계산한다."""
        self.angles_measured_one_step_before = self.measured_angles_of_the_joints()
        targets_before = self.targets_of_the_joints
        self.move_the_targets_of_the_joints(action)
        size_of_the_correction = 0.0
        if self.settings.gaps_are_kept:
            size_of_the_correction = self.keep_the_gaps(targets_before)
        move_with_a_delay(
            self.model,
            self.data,
            self.indices_of_the_actuators,
            self.targets_of_the_joints,
            self.physics_steps_of_the_delay,
            PHYSICS_STEPS_PER_CONTROL_STEP,
        )

        # 보상과 오차는 이 스텝이 향하던 목표로 잰다. 스텝 수를 올리는 것은 그 뒤다.
        distance_in_meters = self.distance_to_the_current_target()
        number_of_the_target = self.number_of_the_current_target()
        speeds_of_the_joints = self.data.qvel[self.addresses_of_the_joint_velocities]
        touches_the_desk = self.settings.weight_of_touching_the_desk > 0.0 and self.arm_touches_the_desk()
        reward = reward_of_a_step(
            distance_in_meters,
            action,
            speeds_of_the_joints,
            self.settings,
            touches_the_desk=touches_the_desk,
            size_of_the_correction=size_of_the_correction,
        )

        self.number_of_control_steps_done += 1
        time_for_this_target_is_over = self.number_of_control_steps_done % CONTROL_STEPS_FOR_ONE_TARGET == 0
        truncated = self.number_of_control_steps_done >= CONTROL_STEPS_OF_ONE_EPISODE
        self.show_the_target_ball()
        mujoco.mj_forward(self.model, self.data)

        information = self.information()
        information["distance_in_meters"] = distance_in_meters
        information["number_of_the_target"] = number_of_the_target
        information["time_for_this_target_is_over"] = time_for_this_target_is_over
        information["is_success"] = distance_in_meters <= LARGEST_ERROR_OF_A_SUCCESS_IN_METERS
        terminated = False
        return self.observation(), reward, terminated, truncated, information

    def measured_angles_of_the_joints(self) -> numpy.ndarray:
        """관측에 넣을 관절 각도. 실제 팔처럼 재는 설정이면 센서의 한 칸으로 반올림한다."""
        return self.measured(self.data.qpos[self.addresses_of_the_joint_positions])

    def measured_angles_of_all_joints(self) -> numpy.ndarray:
        """집게까지 관절 여섯의 각도. 안전 장치가 쓴다."""
        return self.measured(self.data.qpos[self.addresses_of_all_joint_positions])

    def measured(self, angles: numpy.ndarray) -> numpy.ndarray:
        if not self.settings.joints_are_measured_as_on_the_real_arm:
            return angles.copy()
        ticks = numpy.round(angles / RADIANS_OF_ONE_TICK_OF_THE_ANGLE_SENSOR)
        return ticks * RADIANS_OF_ONE_TICK_OF_THE_ANGLE_SENSOR

    def measured_speeds_of_the_joints(self) -> numpy.ndarray:
        """관측에 넣을 관절 속도. 실제 팔처럼 재는 설정이면 앞 스텝에서 잰 각도와의 차이로 셈한다."""
        if not self.settings.joints_are_measured_as_on_the_real_arm:
            return self.data.qvel[self.addresses_of_the_joint_velocities]
        change = self.measured_angles_of_the_joints() - self.angles_measured_one_step_before
        return change * CONTROL_STEPS_PER_SECOND

    def measured_position_of_the_gripper(self) -> numpy.ndarray:
        """관측에 넣을 손끝의 자리. 실제 팔처럼 재는 설정이면 잰 각도로 셈한다(정기구학)."""
        if not self.settings.joints_are_measured_as_on_the_real_arm:
            return self.data.site(NAME_OF_THE_GRIPPER_SITE).xpos
        self.data_of_the_measured_arm.qpos[:] = self.data.qpos
        self.data_of_the_measured_arm.qpos[self.addresses_of_the_joint_positions] = self.measured_angles_of_the_joints()
        mujoco.mj_kinematics(self.model, self.data_of_the_measured_arm)
        return self.data_of_the_measured_arm.site(NAME_OF_THE_GRIPPER_SITE).xpos

    def observation(self) -> numpy.ndarray:
        """값 21개를 돌려준다(설정에 따라 빼거나 더한다). 순서는 observation_from에 있다."""
        steps_with_this_target = self.number_of_control_steps_done % CONTROL_STEPS_FOR_ONE_TARGET
        parts = PartsOfAnObservation(
            angles=self.measured_angles_of_the_joints(),
            speeds=self.measured_speeds_of_the_joints(),
            targets_of_the_joints=self.targets_of_the_joints,
            position_of_the_target=self.position_of_the_current_target(),
            position_of_the_gripper=self.measured_position_of_the_gripper(),
            share_of_the_time_left=1.0 - steps_with_this_target / CONTROL_STEPS_FOR_ONE_TARGET,
        )
        return observation_from(parts, self.settings)

    def information(self) -> dict[str, object]:
        """손끝의 자리, 지금 목표의 자리, 지난 시간, 가장 빨리 도는 관절의 속도를 사전으로 돌려준다."""
        position_of_the_gripper = self.data.site(NAME_OF_THE_GRIPPER_SITE).xpos
        speeds_of_the_joints = self.data.qvel[self.addresses_of_the_joint_velocities]
        return {
            "position_of_the_gripper": tuple(float(value) for value in position_of_the_gripper),
            "position_of_the_target": tuple(float(value) for value in self.position_of_the_current_target()),
            "seconds_of_this_episode": self.number_of_control_steps_done / CONTROL_STEPS_PER_SECOND,
            "largest_speed_of_a_joint": float(numpy.max(numpy.abs(speeds_of_the_joints))),
        }

    def picture_from_the_camera(self, camera: str | mujoco.MjvCamera) -> numpy.ndarray:
        """주어진 카메라에서 본 장면의 그림(높이 480, 폭 640, RGB)을 돌려준다."""
        if self.renderer is None:
            self.renderer = mujoco.Renderer(self.model, height=HEIGHT_OF_A_PICTURE, width=WIDTH_OF_A_PICTURE)
        self.renderer.update_scene(self.data, camera=camera)
        return self.renderer.render()

    def render(self) -> numpy.ndarray | None:
        """render_mode가 rgb_array이면 위쪽 카메라의 그림을 돌려준다. 아니면 None이다."""
        if self.render_mode != RENDER_MODE_THAT_RETURNS_A_PICTURE:
            return None
        return self.picture_from_the_camera(NAME_OF_THE_TOP_CAMERA)

    def close(self) -> None:
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None
