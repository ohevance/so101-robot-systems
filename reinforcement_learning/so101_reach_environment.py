"""손끝을 목표 좌표로 보내는 과제(팔 뻗기)의 Gymnasium 환경.

상위 모델이 준 좌표로 손끝(로봇 모델의 gripperframe)을 보내고 거기에 머무는 하위 계층의 정책을 학습하는 데 쓴다.
책상 장면(so101_table_scene.py)에서 블록과 상자를 빼고, 목표를 보여 주는 공 하나를 더한 장면이다.

- 목표: 팔 앞의 상자 모양 범위 안에서 무작위로 정한 좌표 하나다. 한 에피소드는 12초이고 목표는 4초마다 바뀐다(목표 3개).
  팔은 직전 목표에 가 있던 자세에서 다음 목표로 간다.
- 명령: 팔 관절 5개의 목표 각도를 옮기는 양이다. -1에서 1 사이의 값 5개로 받고, 1이면 그 관절의 목표를 0.05rad 올린다.
  목표는 직전 스텝의 목표에 이어서 바뀌고 관절의 범위를 넘지 않는다. 집게는 시작 자세의 각도로 둔다.
- 관측: 관절 각도 5개(rad), 관절 속도 5개(rad/s), 관절 목표와 관절 각도의 차이 5개(rad), 목표의 좌표 3개(m),
  손끝에서 목표까지의 벡터 3개(m).
- 보상: 스텝마다 -(손끝에서 목표까지의 거리) + (목표에 가까울수록 커지는 값) x 0.5
  - (명령의 제곱) x 0.025 - (관절 속도의 제곱) x 0.0005.
- 끝: 12초가 지나면 끝난다(truncated). 중간에 끝나는 일(terminated)은 없다.
- 제어 주기: 과제 환경과 같다. 1초에 30번이고, 계산 간격 1/300초로 명령 하나에 10스텝을 계산한다.

보상의 가중치, 명령의 뜻, 관측에 넣는 값은 ReachTaskSettings로 바꿀 수 있다(설정을 바꾼 학습을 비교할 때 쓴다). 위에
적은 것이 기본값이다. 목표의 범위와 합격 기준은 바꾸지 않으므로, 무엇을 바꿔 학습해도 같은 평가로 비교할 수 있다.

실제 팔에서 쓸 정책은 두 가지를 더 바꿔 학습한다. 팔의 모터(motors)를 실제 팔의 기록에서 찾은 값으로 하고 에피소드마다
조금씩 바꾼다. 관절의 값(is_joint_measurement_realistic)은 실제 팔에서 읽을 수 있는 것만 준다.
"""

from dataclasses import dataclass
from typing import Protocol

import gymnasium
import mujoco
import numpy
from motors_of_the_so101 import (
    RADIANS_PER_TICK,
    ROBOT_FILE_MOTORS,
    MotorValues,
    TrainingMotors,
    put_the_motors_into,
    step_with_delay,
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
    NAME_OF_THE_GRIPPER_SITE,
    NAME_OF_THE_TOP_CAMERA,
    NAMES_OF_THE_ARM_JOINTS,
    NUMBER_OF_POSITION_VALUES,
    SIDE_OF_THE_BLOCK,
    SO101_MODEL_FILE,
    add_desk,
    add_light,
    add_top_camera,
)

# 팔 뻗기에서 정책이 움직이는 관절. 집게(gripper)는 손끝의 위치를 바꾸지 않으므로 뺀다.
GRIPPER_JOINT_NAME = "gripper"
REACHING_JOINT_NAMES = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
REACHING_JOINT_COUNT = len(REACHING_JOINT_NAMES)

# 한 스텝(1/30초)에 관절 목표를 옮길 수 있는 최대 폭(rad). 명령의 값 1이 이만큼이다(1초에 1.5rad).
# 이 모델의 구동기는 목표가 지금 각도에서 0.003rad만 벗어나도 최대 힘을 낸다. 관절 범위 안의 각도를 목표로 바로 주면
# 탐색 잡음만으로도 항상 최대 힘을 내게 되어, 정책이 범위의 양 끝을 번갈아 목표로 내면서 팔이 떨린다.
# 그래서 목표를 조금씩 옮기게 한다.
MAX_JOINT_TARGET_CHANGE_PER_STEP_RAD = 0.05

# 목표 하나에 주는 시간과 한 에피소드의 목표 수. Isaac Lab의 reach 과제가 쓰는 값이다
# (목표를 4초마다 바꾸고 한 에피소드는 12초).
TARGET_DURATION_S = 4
NUMBER_OF_TARGETS_IN_ONE_EPISODE = 3
CONTROL_STEPS_PER_TARGET = TARGET_DURATION_S * CONTROL_STEPS_PER_SECOND
CONTROL_STEPS_PER_EPISODE = NUMBER_OF_TARGETS_IN_ONE_EPISODE * CONTROL_STEPS_PER_TARGET

# 목표를 무작위로 고르는 범위(m). 팔의 밑동이 원점이고 x는 팔의 앞, y는 팔의 왼쪽, z는 책상에서의 높이다.
# 블록 위치 다섯 곳과 상자의 가운데를 포함한다. 가장 낮은 높이는 책상 위에 놓인 블록의 가운데 높이(1.5cm)다.
# 범위 안의 격자점마다, 손끝이 다른 것에 부딪히지 않고 도달할 수 있는지 확인해서 정한 값이다.
MIN_TARGET_POSITION = (0.15, -0.15, 0.015)
MAX_TARGET_POSITION = (0.30, 0.25, 0.18)

# 합격 기준(m). 목표에 준 시간이 끝났을 때 손끝이 목표에서 이 거리 안에 있으면 그 목표는 성공이다.
# 블록(한 변 3cm)의 절반이다. 블록의 가운데를 목표로 주면 손끝이 블록 안에 들어와 있는 거리다.
SUCCESS_THRESHOLD_M = SIDE_OF_THE_BLOCK / 2

# 보상의 가중치. 거리 1m가 -1이다. 명령의 크기와 관절 속도는 Isaac Lab reach 과제의 비율
# (거리 0.2, 명령의 크기 0.005, 관절 속도 0.0001)을 거리 1을 기준으로 바꾼 값이다.
DISTANCE_WEIGHT = 1.0
# 목표에 가까울수록 커지는 항: 1 - tanh(거리 / 0.05). 목표에서 5cm 안쪽에서 급하게 커져서, 마지막 몇 cm를 줄이게 한다.
# Isaac Lab의 보상 함수 position_command_error_tanh와 같은 식이다.
NEARNESS_WEIGHT = 0.5
NEARNESS_SCALE_M = 0.05
ACTION_SIZE_WEIGHT = 0.025
JOINT_SPEED_WEIGHT = 0.0005

# 목표의 범위를 넓혀 가며 학습할 때의 첫 범위. 전체 범위에서 각 변의 이 비율로 시작한다.
INITIAL_TARGET_RANGE_FRACTION = 0.1
FULL_TARGET_RANGE_FRACTION = 1.0
WORLD_BODY_ID = 0


@dataclass(frozen=True)
class ReachTaskSettings:
    """과제의 설정값: 보상의 가중치, 명령의 뜻, 관측에 넣는 값, 목표의 범위를 넓혀 가는 속도."""

    distance_weight: float = DISTANCE_WEIGHT
    nearness_weight: float = NEARNESS_WEIGHT
    action_size_weight: float = ACTION_SIZE_WEIGHT
    joint_speed_weight: float = JOINT_SPEED_WEIGHT
    # 손끝이 합격 기준(1.5cm) 안에 있는 스텝마다 더하는 값.
    success_weight: float = 0.0
    # 팔이 책상에 닿아 있는 스텝마다 빼는 값.
    desk_contact_weight: float = 0.0
    # 참이면 명령이 관절 목표를 옮기는 양이다.
    # 거짓이면 관절 목표의 각도 그 자체다(-1이 가장 작은 각도, 1이 가장 큰 각도).
    is_action_relative: bool = True
    max_joint_target_change_per_step_rad: float = MAX_JOINT_TARGET_CHANGE_PER_STEP_RAD
    has_joint_speed_observation: bool = True
    has_target_vector_observation: bool = True
    # 지금 목표에 남은 시간(1이면 방금 바뀐 것, 0이면 곧 바뀌는 것).
    has_remaining_time_observation: bool = False
    # 참이면 관측의 관절 값을 실제 팔에서 읽을 수 있는 것으로 바꾼다. 각도는 센서의 최소 단위(0.088도)로 반올림하고,
    # 속도는 직전 스텝에서 측정한 각도와의 차이로 계산하고, 손끝의 위치는 측정한 각도로 계산한다. 거짓이면
    # 시뮬레이터의 값 그대로다.
    is_joint_measurement_realistic: bool = False
    # 참이면 안전 장치에서 틈을 지키는 부분(gap_keeper.py)을 학습할 때도 켠다. 정책이 낸 목표가 팔을 책상이나 자기
    # 몸에 너무 가깝게 하면, 팔에는 고친 목표를 보낸다. 정책은 안전 장치가 고치지 않아도 되는 길을 학습한다.
    is_gap_keeping_enabled: bool = False
    # 안전 장치가 목표를 고친 만큼 스텝마다 빼는 값. 고친 양은 명령의 크기로 바꿔 관절 5개를 더한 것이다.
    correction_weight: float = 0.0
    # 학습의 이 비율까지 목표의 범위를 시작 자세의 손끝 근처에서 전체로 넓혀 간다. 0이면 처음부터 전체다.
    target_widening_fraction: float = 0.0


DEFAULT_TASK = ReachTaskSettings()


def observation_size(settings: ReachTaskSettings) -> int:
    """관측에 들어 있는 값의 수. 항상 넣는 것은 관절 각도, 관절 목표와 각도의 차이, 목표의 좌표다."""
    index = REACHING_JOINT_COUNT + REACHING_JOINT_COUNT + NUMBER_OF_POSITION_VALUES
    if settings.has_joint_speed_observation:
        index += REACHING_JOINT_COUNT
    if settings.has_target_vector_observation:
        index += NUMBER_OF_POSITION_VALUES
    if settings.has_remaining_time_observation:
        index += 1
    return index


OBSERVATION_SIZE = observation_size(DEFAULT_TASK)

# 목표를 보여 주는 공. 보이기만 하고 아무것과도 부딪히지 않는다.
NAME_OF_THE_TARGET = "target"
TARGET_BALL_RADIUS_M = 0.01
TARGET_BALL_COLOR = (0.10, 0.75, 0.20, 0.7)
NO_CONTACT_TYPE = 0

MAX_PHYSICS_STEP_DIFFERENCE_S = 1e-12
TARGETS_OPTION_KEY = "positions_of_the_targets"
RGB_ARRAY_RENDER_MODE = "rgb_array"
IMAGE_WIDTH_PX = 640
IMAGE_HEIGHT_PX = 480


class JointTargetFilter(Protocol):
    """관절 목표를 팔에 보내기 전에 고치는 기능. 안전 장치에서 틈을 지키는 부분(gap_keeper.py)에 이 함수 3개가 있다.

    각도와 목표는 집게까지 관절 6개의 값이고 단위는 rad다.
    """

    def forget(self) -> None:
        """에피소드가 바뀌면 지금까지 반영한 처짐을 0으로 되돌린다."""

    def learn_sag(self, angles_before: numpy.ndarray, angles: numpy.ndarray, targets: numpy.ndarray) -> None:
        """팔이 거의 멈춰 있으면, 목표에서 얼마나 처져 있는지를 조금씩 반영한다."""

    def choose(
        self, angles: numpy.ndarray, current_targets: numpy.ndarray, requested_targets: numpy.ndarray
    ) -> tuple[str, numpy.ndarray]:
        """이유와, 팔에 보낼 목표를 돌려준다."""


@dataclass(frozen=True)
class ObservationParts:
    """관측을 만드는 데 쓰는 값들. 각도와 속도는 명령으로 움직이는 관절 5개의 값이고, 단위는 rad, rad/s, m다."""

    angles: numpy.ndarray
    speeds: numpy.ndarray
    joint_targets: numpy.ndarray
    target_position: numpy.ndarray
    gripper_position: numpy.ndarray
    remaining_time_fraction: float


def make_observation(parts: ObservationParts, settings: ReachTaskSettings) -> numpy.ndarray:
    """값들을 순서대로 이어 관측 하나로 만든다. 학습하는 환경과, 팔에서 정책을 실행하는 코드가 이 함수를 함께 쓴다.

    순서: 관절 각도 5, 관절 속도 5, 관절 목표와 각도의 차이 5, 목표의 좌표 3, 손끝에서 목표까지의 벡터 3,
    (더하는 설정이면) 지금 목표에 남은 시간 1.
    """
    values = [parts.angles]
    if settings.has_joint_speed_observation:
        values.append(parts.speeds)
    values.append(parts.joint_targets - parts.angles)
    values.append(parts.target_position)
    if settings.has_target_vector_observation:
        values.append(parts.target_position - parts.gripper_position)
    if settings.has_remaining_time_observation:
        values.append(numpy.array([parts.remaining_time_fraction]))
    return numpy.concatenate(values).astype(numpy.float32)


def add_target_ball(world: mujoco.MjsBody) -> None:
    """목표의 위치를 보여 주는 공을 더한다. 물리 계산과 상관없이 위치를 옮길 수 있는 몸체(mocap)다."""
    target = world.add_body()
    target.name = NAME_OF_THE_TARGET
    target.mocap = True
    ball = target.add_geom()
    ball.name = NAME_OF_THE_TARGET
    ball.type = mujoco.mjtGeom.mjGEOM_SPHERE
    ball.size = (TARGET_BALL_RADIUS_M, 0.0, 0.0)
    ball.rgba = TARGET_BALL_COLOR
    ball.contype = NO_CONTACT_TYPE
    ball.conaffinity = NO_CONTACT_TYPE


def build_the_model_of_the_reach_environment() -> mujoco.MjModel:
    """로봇 모델에 책상, 조명, 위쪽 카메라, 목표의 공을 더하고 계산 간격을 1/300초로 바꾼 모델을 만든다."""
    if not SO101_MODEL_FILE.is_file():
        message = f"SO-101 모델이 없습니다: {SO101_MODEL_FILE}. 먼저 fetch_so101_model.sh를 실행하세요."
        raise FileNotFoundError(message)
    specification = mujoco.MjSpec.from_file(str(SO101_MODEL_FILE))
    world = specification.worldbody
    add_desk(specification)
    add_light(world)
    add_top_camera(world)
    add_target_ball(world)
    model = specification.compile()
    model.opt.timestep = SECONDS_OF_ONE_PHYSICS_STEP
    return model


def sample_target_position(random_generator: numpy.random.Generator) -> numpy.ndarray:
    """목표를 고르는 범위 안에서 좌표 하나를 무작위로 고른다."""
    return random_generator.uniform(MIN_TARGET_POSITION, MAX_TARGET_POSITION)


def compute_target_range(position: numpy.ndarray, fraction: float) -> tuple[numpy.ndarray, numpy.ndarray]:
    """전체 범위 안에서 position에 가장 가까운 점을 남기고, 각 변을 fraction배로 줄인 범위의 양 끝."""
    min_position = numpy.asarray(MIN_TARGET_POSITION)
    max_position = numpy.asarray(MAX_TARGET_POSITION)
    nearest_point = numpy.clip(position, min_position, max_position)
    return nearest_point + fraction * (min_position - nearest_point), nearest_point + fraction * (
        max_position - nearest_point
    )


def compute_step_reward(
    distance_m: float,
    action: numpy.ndarray,
    joint_speeds: numpy.ndarray,
    settings: ReachTaskSettings = DEFAULT_TASK,
    *,
    is_touching_desk: bool = False,
    correction_size: float = 0.0,
) -> float:
    """한 스텝의 보상. 거리가 멀수록, 명령이 클수록, 관절이 빠르게 회전할수록 작아지고, 목표 가까이에서 커진다.

    명령은 -1에서 1 사이로 제한하기 전의 값으로 계산한다. 범위를 넘는 명령은 목표를 더 옮기지는 못하면서 벌점만
    커진다.
    """
    distance_penalty = settings.distance_weight * distance_m
    nearness = 1.0 - float(numpy.tanh(distance_m / NEARNESS_SCALE_M))
    nearness_reward = settings.nearness_weight * nearness
    action_penalty = settings.action_size_weight * float(numpy.sum(numpy.asarray(action) ** 2))
    speed_penalty = settings.joint_speed_weight * float(numpy.sum(joint_speeds**2))
    reward = nearness_reward - (distance_penalty + action_penalty + speed_penalty)
    if distance_m <= SUCCESS_THRESHOLD_M:
        reward += settings.success_weight
    if is_touching_desk:
        reward -= settings.desk_contact_weight
    return reward - settings.correction_weight * correction_size


def append_jaw_value(reaching_joint_values: numpy.ndarray) -> numpy.ndarray:
    """명령으로 움직이는 관절 5개의 목표에, 시작 자세에 그대로 있는 집게의 목표를 붙인다."""
    return numpy.append(reaching_joint_values, START_POSE_OF_THE_ARM_IN_RADIANS[REACHING_JOINT_COUNT:])


class So101ReachEnvironment(gymnasium.Env):
    """팔 뻗기의 한 에피소드를 실행한다. 모델은 build_the_model_of_the_reach_environment로 만들어서 넘긴다.

    motors를 주면 팔의 모터를 그 값으로 바꾼다. 값을 바꾸는 범위가 1보다 크면 에피소드마다 새로 무작위로 고른다.
    주지 않으면 로봇 모델의 모터 값을 그대로 쓴다.
    keeper는 is_gap_keeping_enabled를 켰을 때만 쓴다.
    """

    metadata = {"render_modes": [RGB_ARRAY_RENDER_MODE], "render_fps": CONTROL_STEPS_PER_SECOND}

    def __init__(
        self,
        model: mujoco.MjModel,
        render_mode: str | None = None,
        settings: ReachTaskSettings = DEFAULT_TASK,
        motors: TrainingMotors | None = None,
        gap_keeper: JointTargetFilter | None = None,
    ) -> None:
        super().__init__()
        self.settings = settings
        physics_step_difference_s = abs(model.opt.timestep - SECONDS_OF_ONE_PHYSICS_STEP)
        if physics_step_difference_s > MAX_PHYSICS_STEP_DIFFERENCE_S:
            message = f"모델의 계산 간격이 {SECONDS_OF_ONE_PHYSICS_STEP}초가 아닙니다: {model.opt.timestep}"
            raise ValueError(message)

        if settings.is_gap_keeping_enabled and gap_keeper is None:
            message = "is_gap_keeping_enabled를 켜려면 틈을 지키는 부분(keeper)도 넣어야 합니다."
            raise ValueError(message)

        self.model = model
        self.keeper = gap_keeper
        self.motors = motors
        self.delay_physics_steps = ROBOT_FILE_MOTORS.delay_physics_steps
        if motors is not None:
            self.apply_motors(motors.center)
        self.data = mujoco.MjData(model)
        # 측정한 각도로 손끝의 위치를 계산할 때 쓴다. 물리 계산의 상태는 바꾸지 않는다.
        self.measured_arm_data = mujoco.MjData(model)
        self.render_mode = render_mode
        self.renderer: mujoco.Renderer | None = None

        self.all_actuator_indices = [model.actuator(name).id for name in NAMES_OF_THE_ARM_JOINTS]
        self.indices_of_the_actuators = [model.actuator(name).id for name in REACHING_JOINT_NAMES]
        self.all_joint_position_addresses = [int(model.joint(name).qposadr[0]) for name in NAMES_OF_THE_ARM_JOINTS]
        self.addresses_of_the_joint_positions = [int(model.joint(name).qposadr[0]) for name in REACHING_JOINT_NAMES]
        self.addresses_of_the_joint_velocities = [int(model.joint(name).dofadr[0]) for name in REACHING_JOINT_NAMES]
        self.lowest_targets = model.actuator_ctrlrange[self.indices_of_the_actuators, 0].copy()
        self.highest_targets = model.actuator_ctrlrange[self.indices_of_the_actuators, 1].copy()
        self.index_of_the_target_ball = int(model.body(NAME_OF_THE_TARGET).mocapid[0])
        self.reaching_joint_start_pose = numpy.asarray(
            START_POSE_OF_THE_ARM_IN_RADIANS[:REACHING_JOINT_COUNT], dtype=numpy.float64
        )
        self.make_hold_action = numpy.zeros(REACHING_JOINT_COUNT, dtype=numpy.float32)
        if not settings.is_action_relative:
            range_widths = self.highest_targets - self.lowest_targets
            normalized_positions = (self.reaching_joint_start_pose - self.lowest_targets) / range_widths
            self.make_hold_action = (2.0 * normalized_positions - 1.0).astype(numpy.float32)
        self.target_range_fraction = FULL_TARGET_RANGE_FRACTION

        self.action_space = gymnasium.spaces.Box(
            low=LOWEST_ACTION, high=HIGHEST_ACTION, shape=(REACHING_JOINT_COUNT,), dtype=numpy.float32
        )
        self.observation_space = gymnasium.spaces.Box(
            low=-numpy.inf, high=numpy.inf, shape=(observation_size(settings),), dtype=numpy.float32
        )

        self.target_positions = numpy.zeros((NUMBER_OF_TARGETS_IN_ONE_EPISODE, NUMBER_OF_POSITION_VALUES))
        self.control_step_count = 0
        self.joint_targets = self.reaching_joint_start_pose.copy()
        self.start_episode_with(self.target_positions)
        self.initial_gripper_position = self.data.site(NAME_OF_THE_GRIPPER_SITE).xpos.copy()

    def apply_motors(self, motors: MotorValues) -> None:
        """팔의 모터를 그 값으로 바꾼다. 다음 스텝부터 그 값으로 움직인다."""
        put_the_motors_into(self.model, motors)
        self.delay_physics_steps = motors.delay_physics_steps

    def start_episode_with(self, target_positions: numpy.ndarray) -> None:
        """팔을 시작 자세로 되돌리고, 주어진 목표들로 새 에피소드를 시작한다."""
        targets = numpy.asarray(target_positions, dtype=numpy.float64)
        if targets.shape != (NUMBER_OF_TARGETS_IN_ONE_EPISODE, NUMBER_OF_POSITION_VALUES):
            message = f"목표는 좌표 3개짜리 {NUMBER_OF_TARGETS_IN_ONE_EPISODE}개여야 합니다: 받은 형태 {targets.shape}"
            raise ValueError(message)
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self.all_joint_position_addresses] = START_POSE_OF_THE_ARM_IN_RADIANS
        self.data.ctrl[self.all_actuator_indices] = START_POSE_OF_THE_ARM_IN_RADIANS
        self.target_positions = targets.copy()
        self.control_step_count = 0
        self.joint_targets = self.reaching_joint_start_pose.copy()
        self.show_target_ball()
        mujoco.mj_forward(self.model, self.data)
        self.previous_measured_reaching_positions = self.measure_joint_positions()
        self.previous_measured_positions = self.measure_all_joint_positions()
        if self.settings.is_gap_keeping_enabled:
            self.keeper.forget()

    def get_requested_targets(self, options: dict[str, object] | None) -> numpy.ndarray:
        """reset의 options에 목표들이 있으면 그것을, 없으면 무작위로 고른 목표 3개를 돌려준다."""
        if options is not None and TARGETS_OPTION_KEY in options:
            return numpy.asarray(options[TARGETS_OPTION_KEY], dtype=numpy.float64)
        if self.target_range_fraction >= FULL_TARGET_RANGE_FRACTION:
            targets = [sample_target_position(self.np_random) for _ in range(NUMBER_OF_TARGETS_IN_ONE_EPISODE)]
            return numpy.asarray(targets)
        min_position, max_position = compute_target_range(self.initial_gripper_position, self.target_range_fraction)
        return self.np_random.uniform(
            min_position, max_position, size=(NUMBER_OF_TARGETS_IN_ONE_EPISODE, len(min_position))
        )

    def reset(
        self, *, seed: int | None = None, options: dict[str, object] | None = None
    ) -> tuple[numpy.ndarray, dict[str, object]]:
        """새 에피소드를 시작한다. options의 positions_of_the_targets로 목표 3개를 정할 수 있고, 없으면 무작위다."""
        super().reset(seed=seed)
        if self.motors is not None and self.motors.are_random():
            self.apply_motors(self.motors.sample_motors(self.np_random))
        self.start_episode_with(self.get_requested_targets(options))
        return self.observation(), self.make_information()

    def compute_current_target_index(self) -> int:
        """지금 가고 있는 목표의 번호(0, 1, 2). 에피소드가 끝난 뒤에는 마지막 목표의 번호다."""
        index = self.control_step_count // CONTROL_STEPS_PER_TARGET
        return min(index, NUMBER_OF_TARGETS_IN_ONE_EPISODE - 1)

    def get_target_position(self) -> numpy.ndarray:
        return self.target_positions[self.compute_current_target_index()]

    def show_target_ball(self) -> None:
        """목표의 공을 지금 가고 있는 목표의 위치로 옮긴다."""
        self.data.mocap_pos[self.index_of_the_target_ball] = self.get_target_position()

    def compute_distance_to_target(self) -> float:
        """손끝에서 지금 가고 있는 목표까지의 거리(m)."""
        gripper_position = self.data.site(NAME_OF_THE_GRIPPER_SITE).xpos
        return float(numpy.linalg.norm(gripper_position - self.get_target_position()))

    def is_arm_touching_desk(self) -> bool:
        """팔의 어느 부분이든 책상에 닿아 있으면(파고든 깊이가 0 이상이면) 참."""
        for index in range(self.data.ncon):
            contact = self.data.contact[index]
            if contact.dist > 0.0:
                continue
            is_first_geom_desk = int(self.model.geom_bodyid[contact.geom1]) == WORLD_BODY_ID
            is_second_geom_desk = int(self.model.geom_bodyid[contact.geom2]) == WORLD_BODY_ID
            if is_first_geom_desk != is_second_geom_desk:
                return True
        return False

    def move_the_targets_of_the_joints(self, action: numpy.ndarray) -> None:
        """명령만큼 관절 목표를 옮긴다. 목표는 한 스텝에 0.05rad보다 많이 움직이지 않고 관절의 범위를 넘지 않는다.

        명령이 각도 그 자체인 설정이면, 관절 범위 안에서 명령이 가리키는 각도가 바로 목표가 된다.
        """
        values = numpy.asarray(action, dtype=numpy.float64)
        if values.shape != (REACHING_JOINT_COUNT,):
            message = f"명령은 값 {REACHING_JOINT_COUNT}개여야 합니다: 받은 형태 {values.shape}"
            raise ValueError(message)
        if not numpy.all(numpy.isfinite(values)):
            message = f"명령에 유한하지 않은 값이 있습니다: {values}"
            raise ValueError(message)
        clipped_values = numpy.clip(values, LOWEST_ACTION, HIGHEST_ACTION)
        if not self.settings.is_action_relative:
            normalized_positions = (clipped_values + 1.0) / 2.0
            range_widths = self.highest_targets - self.lowest_targets
            self.joint_targets = self.lowest_targets + normalized_positions * range_widths
            return
        requested_change = clipped_values * self.settings.max_joint_target_change_per_step_rad
        new_targets = numpy.clip(self.joint_targets + requested_change, self.lowest_targets, self.highest_targets)
        self.joint_targets = new_targets

    def keep_gaps(self, targets_before: numpy.ndarray) -> float:
        """정책의 명령으로 만든 목표를, 안전 장치가 팔에 보낼 목표로 바꾼다. 팔에서 실행할 때와 같은 순서로 호출한다.

        고친 양을 명령의 크기로 바꿔 돌려준다. 관절 하나를 한 스텝의 최대 폭(0.05rad)만큼 고쳤으면 1이다.
        """
        angles = self.measure_all_joint_positions()
        previous_targets = append_jaw_value(targets_before)
        self.keeper.learn_sag(self.previous_measured_positions, angles, previous_targets)
        requested_targets = self.joint_targets
        _, targets = self.keeper.choose(angles, previous_targets, append_jaw_value(requested_targets))
        self.joint_targets = targets[:REACHING_JOINT_COUNT]
        self.previous_measured_positions = angles
        target_corrections = numpy.abs(self.joint_targets - requested_targets)
        return float(numpy.sum(target_corrections)) / self.settings.max_joint_target_change_per_step_rad

    def step(self, action: numpy.ndarray) -> tuple[numpy.ndarray, float, bool, bool, dict[str, object]]:
        """팔 관절 5개의 목표를 명령만큼 옮기고 1/30초를 계산한다."""
        self.previous_measured_reaching_positions = self.measure_joint_positions()
        targets_before = self.joint_targets
        self.move_the_targets_of_the_joints(action)
        correction_size = 0.0
        if self.settings.is_gap_keeping_enabled:
            correction_size = self.keep_gaps(targets_before)
        step_with_delay(
            self.model,
            self.data,
            self.indices_of_the_actuators,
            self.joint_targets,
            self.delay_physics_steps,
            PHYSICS_STEPS_PER_CONTROL_STEP,
        )

        # 보상과 오차는 이 스텝에 가고 있던 목표로 계산한다. 스텝 수는 그 뒤에 올린다.
        distance_m = self.compute_distance_to_target()
        target_index = self.compute_current_target_index()
        joint_speeds = self.data.qvel[self.addresses_of_the_joint_velocities]
        is_touching_desk = self.settings.desk_contact_weight > 0.0 and self.is_arm_touching_desk()
        reward = compute_step_reward(
            distance_m,
            action,
            joint_speeds,
            self.settings,
            is_touching_desk=is_touching_desk,
            correction_size=correction_size,
        )

        self.control_step_count += 1
        is_target_time_over = self.control_step_count % CONTROL_STEPS_PER_TARGET == 0
        truncated = self.control_step_count >= CONTROL_STEPS_PER_EPISODE
        self.show_target_ball()
        mujoco.mj_forward(self.model, self.data)

        information = self.make_information()
        information["distance_m"] = distance_m
        information["target_index"] = target_index
        information["time_for_this_target_is_over"] = is_target_time_over
        information["is_success"] = distance_m <= SUCCESS_THRESHOLD_M
        terminated = False
        return self.observation(), reward, terminated, truncated, information

    def measure_joint_positions(self) -> numpy.ndarray:
        """관측에 넣을 관절 각도. 실제 팔처럼 측정하는 설정이면 센서의 최소 단위로 반올림한다."""
        return self.simulate_sensor_reading(self.data.qpos[self.addresses_of_the_joint_positions])

    def measure_all_joint_positions(self) -> numpy.ndarray:
        """집게까지 관절 6개의 각도. 안전 장치가 쓴다."""
        return self.simulate_sensor_reading(self.data.qpos[self.all_joint_position_addresses])

    def simulate_sensor_reading(self, angles: numpy.ndarray) -> numpy.ndarray:
        if not self.settings.is_joint_measurement_realistic:
            return angles.copy()
        ticks = numpy.round(angles / RADIANS_PER_TICK)
        return ticks * RADIANS_PER_TICK

    def measure_joint_speeds(self) -> numpy.ndarray:
        """관측에 넣을 관절 속도. 실제 팔처럼 측정하는 설정이면 직전 스텝에서 측정한 각도와의 차이로 계산한다."""
        if not self.settings.is_joint_measurement_realistic:
            return self.data.qvel[self.addresses_of_the_joint_velocities]
        change = self.measure_joint_positions() - self.previous_measured_reaching_positions
        return change * CONTROL_STEPS_PER_SECOND

    def measure_gripper_position(self) -> numpy.ndarray:
        """관측에 넣을 손끝의 위치. 실제 팔처럼 측정하는 설정이면 측정한 각도로 계산한다(정기구학)."""
        if not self.settings.is_joint_measurement_realistic:
            return self.data.site(NAME_OF_THE_GRIPPER_SITE).xpos
        self.measured_arm_data.qpos[:] = self.data.qpos
        self.measured_arm_data.qpos[self.addresses_of_the_joint_positions] = self.measure_joint_positions()
        mujoco.mj_kinematics(self.model, self.measured_arm_data)
        return self.measured_arm_data.site(NAME_OF_THE_GRIPPER_SITE).xpos

    def observation(self) -> numpy.ndarray:
        """값 21개를 돌려준다(설정에 따라 빼거나 더한다). 순서는 make_observation에 있다."""
        target_step_count = self.control_step_count % CONTROL_STEPS_PER_TARGET
        parts = ObservationParts(
            angles=self.measure_joint_positions(),
            speeds=self.measure_joint_speeds(),
            joint_targets=self.joint_targets,
            target_position=self.get_target_position(),
            gripper_position=self.measure_gripper_position(),
            remaining_time_fraction=1.0 - target_step_count / CONTROL_STEPS_PER_TARGET,
        )
        return make_observation(parts, self.settings)

    def make_information(self) -> dict[str, object]:
        """손끝의 위치, 지금 목표의 위치, 지난 시간, 가장 빠른 관절의 속도를 사전으로 돌려준다."""
        gripper_position = self.data.site(NAME_OF_THE_GRIPPER_SITE).xpos
        joint_speeds = self.data.qvel[self.addresses_of_the_joint_velocities]
        return {
            "gripper_position": tuple(float(value) for value in gripper_position),
            "target_position": tuple(float(value) for value in self.get_target_position()),
            "episode_time_s": self.control_step_count / CONTROL_STEPS_PER_SECOND,
            "max_joint_speed_radps": float(numpy.max(numpy.abs(joint_speeds))),
        }

    def render_camera_image(self, camera: str | mujoco.MjvCamera) -> numpy.ndarray:
        """주어진 카메라에서 본 장면의 이미지(높이 480, 폭 640, RGB)을 돌려준다."""
        if self.renderer is None:
            self.renderer = mujoco.Renderer(self.model, height=IMAGE_HEIGHT_PX, width=IMAGE_WIDTH_PX)
        self.renderer.update_scene(self.data, camera=camera)
        return self.renderer.render()

    def render(self) -> numpy.ndarray | None:
        """render_mode가 rgb_array이면 위쪽 카메라의 이미지를 돌려준다. 아니면 None이다."""
        if self.render_mode != RGB_ARRAY_RENDER_MODE:
            return None
        return self.render_camera_image(NAME_OF_THE_TOP_CAMERA)

    def close(self) -> None:
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None
