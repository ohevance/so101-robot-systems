"""블록을 집어 상자에 넣는 과제를 환경 여러 개로 한꺼번에 실행하는 학습용 환경.

과제의 장면(so101_table_scene.py)과 판정(so101_table_judgment.py)은 과제 환경(so101_table_environment.py)과 같다.
학습을 위해 다르게 정한 것은 스텝마다의 보상, 명령의 뜻, 블록을 놓는 범위, 한 에피소드의 길이다.

여러 환경을 한꺼번에 계산하는 데 MuJoCo의 rollout을 쓴다. 환경마다의 상태를 주면 CPU 코어들이 나눠서 계산한다.
접촉과 위치는 센서로 읽는다. 센서의 값은 마지막 물리 계산이 시작될 때의 값이라서 1/300초 늦다.

- 명령: 관절 6개의 목표 각도를 옮기는 양이다. -1에서 1 사이의 값 6개로 받는다.
  1이면 팔의 관절은 0.05rad, 집게는 0.15rad다.
- 관측(값 38개): 관절 각도 6, 관절 속도 6, 관절 목표와 각도의 차이 6, 집게 끝의 위치 3, 블록의 위치 3, 블록의 방향 6
  (회전 행렬의 앞 두 열), 집게 끝에서 블록까지 3, 블록에서 상자 위까지 3, 집게의 두 턱이 블록에 닿았는지 2.
  블록의 위치와 방향, 닿았는지는 시뮬레이션에서만 알 수 있는 값이다.
- 보상: 5단계다. 뒤의 단계가 앞의 단계보다 크다(PickTaskRewards).
- 끝: 한 에피소드는 정해진 시간(10초)이 지나면 끝난다. 상자에 넣어도 끝내지 않는다.
  넣은 뒤에는 스텝마다 최대 보상을 받으므로, 블록을 든 채로 버티는 것보다 빨리 넣는 것이 항상 낫다.
"""

import copy
import os
from dataclasses import dataclass

import mujoco
import numpy
from motors_of_the_so101 import ROBOT_FILE_MOTORS, TrainingMotors, put_the_motors_into
from mujoco import rollout
from so101_table_environment import (
    ARM_BASE_NAME,
    CONTROL_STEPS_PER_SECOND,
    PHYSICS_STEPS_PER_CONTROL_STEP,
    SECONDS_OF_ONE_PHYSICS_STEP,
    START_POSE_OF_THE_ARM_IN_RADIANS,
)
from so101_table_judgment import BOX_RIM_HEIGHT_M, compute_box_inner_limits
from so101_table_scene import (
    CENTER_OF_THE_BOX,
    NAME_OF_THE_BLOCK,
    NAME_OF_THE_BOX,
    NAME_OF_THE_GRIPPER_SITE,
    NAMES_OF_THE_ARM_JOINTS,
    SIDE_OF_THE_BLOCK,
    make_table_scene_specification,
    places_of_the_block,
)

NUMBER_OF_JOINTS = len(NAMES_OF_THE_ARM_JOINTS)
FIXED_JAW_BODY_NAME = "gripper"
MOVING_JAW_BODY_NAME = "moving_jaw_so101_v1"

# 한 스텝(1/30초)에 관절 목표를 옮길 수 있는 최대 폭(rad). 팔의 관절은 팔 뻗기와 같은 값이다.
LARGEST_CHANGES_OF_THE_TARGETS_IN_ONE_STEP = (0.05, 0.05, 0.05, 0.05, 0.05, 0.15)

JAW_INDEX = NAMES_OF_THE_ARM_JOINTS.index("gripper")
ELBOW_JOINT_INDEX = NAMES_OF_THE_ARM_JOINTS.index("elbow_flex")
# 집게를 이만큼(rad) 벌리면 다 벌린 것으로 본다. 집게를 닫은 정도를 0에서 1로 계산하는 데 쓴다.
OPEN_JAW_ANGLE_RAD = 1.2

EPISODE_DURATION_S = 10
CONTROL_STEPS_PER_EPISODE = EPISODE_DURATION_S * CONTROL_STEPS_PER_SECOND

# 학습할 때 블록을 놓는 범위: 블록 위치 5곳을 모두 포함하고, 사방으로 이만큼 넓다. 방향은 이 각도 안에서 회전시킨다.
POSITION_MARGIN_M = 0.015
MAX_TRAINING_BLOCK_YAW_RAD = numpy.deg2rad(20.0)
MIN_BLOCK_DESK_GAP_M = 0.0005

BLOCK_REST_HEIGHT_M = SIDE_OF_THE_BLOCK / 2
# 블록이 이 높이만큼 올라가면 들었다고 본다(책상에 놓였을 때보다 1.5cm 위).
LIFTED_BLOCK_HEIGHT_M = BLOCK_REST_HEIGHT_M + 0.015
# 든 블록을 옮길 때의 목표: 상자의 가운데에서, 블록의 아래 면이 벽 윗면보다 3cm 높은 위치.
CARRY_HEIGHT_M = BOX_RIM_HEIGHT_M + SIDE_OF_THE_BLOCK / 2 + 0.03
POSITION_ABOVE_BOX = (*CENTER_OF_THE_BOX, CARRY_HEIGHT_M)

LOWEST_ACTION = -1.0
HIGHEST_ACTION = 1.0
OBSERVATION_SIZE = 38

# 접촉 센서가 내는 값: 1이면 '닿은 곳의 수' 하나만 낸다.
CONTACT_COUNT_ONLY = 1
NO_CONTACT_REDUCTION = 0
ONE_CONTACT = 1


@dataclass(frozen=True)
class PickTaskRewards:
    """스텝마다의 보상. 한 단계를 마치면 다음 단계의 보상이 더해진다."""

    # 1. 다가가기: 집게 끝이 블록에 가까울수록 크다. 1 - tanh(거리 / 0.1)에 곱한다.
    approaching_weight: float = 1.0
    approaching_distance_m: float = 0.1
    # 2. 잡기: 집게 끝이 블록의 가운데에 있을 때 집게를 닫을수록, 그리고 두 턱이 모두 블록에 닿아 있으면 더한다.
    # 집게를 닫는 것에 보상이 없으면, 집게를 벌린 채 블록 앞에서 멈추는 정책을 학습한다(500만 스텝에서 한 번도 쥐지
    # 않았다).
    closing_weight: float = 1.0
    closing_distance_m: float = 0.015
    grasping_weight: float = 1.0
    # 3. 들기: 두 턱이 닿은 채로 블록이 올라갈수록 크다. 책상에서 1.5cm 올라가면 최대로 준다.
    # 옮기는 높이까지 계속 높이에 보상을 주면, 팔을 뒤로 접어 높이만 얻고 멈추는 정책을 학습한다.
    lifting_weight: float = 2.0
    # 4. 옮기기: 든 블록이 상자 위의 위치에 가까울수록 크다. 1 - tanh(거리 / 0.2)에 곱한다.
    carrying_weight: float = 4.0
    carrying_distance_m: float = 0.2
    # 5. 놓기: 블록이 상자의 네 벽 사이(또는 그 위)에 있으면, 앞의 네 단계를 모두 최대로 받은 값(9)에 집게를 벌릴수록
    #    더한다.
    # 놓는 순간 앞 단계의 보상이 끊기면, 블록을 든 채 상자 위에서 버티는 정책을 학습한다(1,000만 스텝에서 한 번도 놓지
    # 않았다).
    opening_weight: float = 3.0
    # 끝. 블록이 상자 안에 있고 팔이 블록에 닿아 있지 않으면(판정과 같은 세 조건) 준다. 앞의 것을 모두 더한 값(12)보다
    # 크다.
    success_weight: float = 15.0
    # 벌점.
    action_size_weight: float = 0.01
    joint_speed_weight: float = 0.0005


DEFAULT_REWARDS = PickTaskRewards()


@dataclass(frozen=True)
class TaskTable:
    """책상 위의 배치와 팔의 조건. 기본값은 실제 책상을 측정하기 전에 쓰던 값이고, 과제 환경과 같다."""

    box_center_m: tuple[float, float] = CENTER_OF_THE_BOX
    start_joint_positions_rad: tuple[float, ...] = START_POSE_OF_THE_ARM_IN_RADIANS
    episode_length_steps: int = CONTROL_STEPS_PER_EPISODE
    # 아래 세 값이 None이면 로봇 모델의 값을 쓴다.
    gripper_max_torque_nm: float | None = None
    jaw_friction: float | None = None
    folded_elbow_limit_rad: float | None = None

    def get_position_above_box(self) -> numpy.ndarray:
        """블록을 들고 옮길 때 손이 향하는 목표 위치(상자 위)."""
        return numpy.array([*self.box_center_m, CARRY_HEIGHT_M])


DEFAULT_TASK_TABLE = TaskTable()


@dataclass(frozen=True)
class StartingStates:
    """에피소드를 시작할 수 있는 과제의 중간 상태들과, 그때의 관절 목표. 첫 번째 축이 상태다."""

    states: numpy.ndarray
    joint_targets: numpy.ndarray


@dataclass(frozen=True)
class SensorReadings:
    """환경마다 센서로 읽은 값. 첫 번째 축이 환경이다."""

    gripper_positions: numpy.ndarray
    block_positions: numpy.ndarray
    block_quaternions: numpy.ndarray
    is_fixed_jaw_touching: numpy.ndarray
    is_moving_jaw_touching: numpy.ndarray
    arm_touches: numpy.ndarray


@dataclass(frozen=True)
class ParallelStepResult:
    """한 스텝의 결과. 첫 번째 축이 환경이다."""

    rewards: numpy.ndarray
    is_episode_ended: numpy.ndarray
    final_observations: numpy.ndarray
    is_grasped: numpy.ndarray
    is_lifted: numpy.ndarray
    is_in_box: numpy.ndarray


def add_position_sensor(
    specification: mujoco.MjSpec, name: str, sensor_kind: int, object_kind: int, object_name: str
) -> None:
    sensor = specification.add_sensor()
    sensor.name = name
    sensor.type = sensor_kind
    sensor.objtype = object_kind
    sensor.objname = object_name


def add_block_contact_sensor(
    specification: mujoco.MjSpec,
    name: str,
    object_kind: int,
    object_name: str,
    block_name: str = NAME_OF_THE_BLOCK,
) -> None:
    """그 몸체(또는 그 몸체에 연결된 것 전부)와 블록이 닿은 곳의 수를 내는 센서."""
    sensor = specification.add_sensor()
    sensor.name = name
    sensor.type = mujoco.mjtSensor.mjSENS_CONTACT
    sensor.objtype = object_kind
    sensor.objname = object_name
    sensor.reftype = mujoco.mjtObj.mjOBJ_BODY
    sensor.refname = block_name
    sensor.intprm[0] = CONTACT_COUNT_ONLY
    sensor.intprm[1] = NO_CONTACT_REDUCTION
    sensor.intprm[2] = ONE_CONTACT


def build_scene_specification_with_sensors() -> mujoco.MjSpec:
    """책상 장면에 센서를 추가한다. 아직 모델로 만들기 전이어서 블록이나 센서를 더 추가할 수 있다."""
    specification = make_table_scene_specification()
    objects = mujoco.mjtObj
    add_position_sensor(
        specification,
        "gripper_position",
        mujoco.mjtSensor.mjSENS_FRAMEPOS,
        objects.mjOBJ_SITE,
        NAME_OF_THE_GRIPPER_SITE,
    )
    add_position_sensor(
        specification,
        "block_position",
        mujoco.mjtSensor.mjSENS_FRAMEPOS,
        objects.mjOBJ_XBODY,
        NAME_OF_THE_BLOCK,
    )
    add_position_sensor(
        specification,
        "block_quaternion",
        mujoco.mjtSensor.mjSENS_FRAMEQUAT,
        objects.mjOBJ_XBODY,
        NAME_OF_THE_BLOCK,
    )
    add_block_contact_sensor(specification, "fixed_jaw_touches", objects.mjOBJ_BODY, FIXED_JAW_BODY_NAME)
    add_block_contact_sensor(specification, "moving_jaw_touches", objects.mjOBJ_BODY, MOVING_JAW_BODY_NAME)
    add_block_contact_sensor(specification, "arm_touches", objects.mjOBJ_XBODY, ARM_BASE_NAME)
    return specification


def build_pick_model(*, has_visual_geometry: bool = False) -> mujoco.MjModel:
    """센서를 추가한 책상 장면을 모델로 만든다. 계산 간격은 과제 환경과 같은 1/300초다.

    has_visual_geometry가 참이면 눈에 보이기만 하고 접촉하지 않는 도형을 뺀다. 모델 하나의 메모리가 63MB에서 2MB로
    줄어서, 환경마다 모델을 따로 둘 수 있다. 물리 계산은 달라지지 않는다.
    """
    specification = build_scene_specification_with_sensors()
    specification.compiler.discardvisual = has_visual_geometry
    model = specification.compile()
    model.opt.timestep = SECONDS_OF_ONE_PHYSICS_STEP
    return model


def apply_task_table(model: mujoco.MjModel, task_table: TaskTable) -> None:
    """상자를 옮기고, 집게의 최대 토크, 집게 턱의 마찰, 팔꿈치를 다 접었을 때 멈추는 각도를 바꾼다."""
    model.body(NAME_OF_THE_BOX).pos[:2] = task_table.box_center_m
    if task_table.gripper_max_torque_nm is not None:
        max_torque_nm = task_table.gripper_max_torque_nm
        model.actuator(NAMES_OF_THE_ARM_JOINTS[JAW_INDEX]).forcerange[:] = (-max_torque_nm, max_torque_nm)
    if task_table.jaw_friction is not None:
        for name in (FIXED_JAW_BODY_NAME, MOVING_JAW_BODY_NAME):
            is_jaw_geom = model.geom_bodyid == model.body(name).id
            model.geom_friction[is_jaw_geom, 0] = task_table.jaw_friction
    if task_table.folded_elbow_limit_rad is not None:
        model.joint(NAMES_OF_THE_ARM_JOINTS[ELBOW_JOINT_INDEX]).range[1] = task_table.folded_elbow_limit_rad


def get_rotation_first_two_columns(quaternions: numpy.ndarray) -> numpy.ndarray:
    """쿼터니언(w, x, y, z)마다 회전 행렬의 앞 두 열을 한 줄(값 6개)로 돌려준다."""
    scalar, along_x, along_y, along_z = quaternions.T
    return numpy.stack(
        [
            1.0 - 2.0 * (along_y * along_y + along_z * along_z),
            2.0 * (along_x * along_y + scalar * along_z),
            2.0 * (along_x * along_z - scalar * along_y),
            2.0 * (along_x * along_y - scalar * along_z),
            1.0 - 2.0 * (along_x * along_x + along_z * along_z),
            2.0 * (along_y * along_z + scalar * along_x),
        ],
        axis=1,
    )


@dataclass(frozen=True)
class ObservationInputs:
    """정책의 관측을 만드는 데 쓰는 값들. 첫 번째 축이 환경이다.

    block_rotation_columns는 블록의 방향이다(회전 행렬의 앞쪽 열 2개).
    """

    joint_positions: numpy.ndarray
    joint_velocities: numpy.ndarray
    joint_targets: numpy.ndarray
    gripper_positions: numpy.ndarray
    block_positions: numpy.ndarray
    block_rotation_columns: numpy.ndarray
    jaw_contacts: numpy.ndarray


def build_observations(inputs: ObservationInputs, position_above_box: numpy.ndarray) -> numpy.ndarray:
    """관측 38개를 만든다. 학습 환경과, 카메라 이미지에서 블록을 검출하는 하위 계층(lower_layers.py)이 함께 쓴다."""
    return numpy.concatenate(
        [
            inputs.joint_positions,
            inputs.joint_velocities,
            inputs.joint_targets - inputs.joint_positions,
            inputs.gripper_positions,
            inputs.block_positions,
            inputs.block_rotation_columns,
            inputs.block_positions - inputs.gripper_positions,
            position_above_box - inputs.block_positions,
            inputs.jaw_contacts,
        ],
        axis=1,
    ).astype(numpy.float32)


class So101PickEnvironments:
    """같은 과제를 환경 여러 개로 한꺼번에 실행한다. 에피소드가 끝난 환경은 바로 새 에피소드를 시작한다."""

    def __init__(
        self,
        environment_count: int,
        seed: int,
        rewards: PickTaskRewards = DEFAULT_REWARDS,
        thread_count: int | None = None,
        motors: TrainingMotors | None = None,
        task_table: TaskTable = DEFAULT_TASK_TABLE,
    ) -> None:
        if motors is None:
            motors = TrainingMotors(ROBOT_FILE_MOTORS)
        self.motors = motors
        self.model = self.build_model()
        self.set_task_table(task_table)
        if motors.center != ROBOT_FILE_MOTORS:
            put_the_motors_into(self.model, motors.center)
        # 모터 값이 에피소드마다 다르면 환경마다 모델을 따로 둔다. 같으면 모델 하나를 함께 쓴다.
        self.models: mujoco.MjModel | list[mujoco.MjModel] = self.model
        if motors.are_random():
            self.models = [copy.copy(self.model) for _ in range(environment_count)]
        self.delay_physics_steps = numpy.full(environment_count, motors.center.delay_physics_steps)
        self.environment_count = environment_count
        self.rewards = rewards
        self.random_generator = numpy.random.default_rng(seed)
        # 과제의 중간 상태에서 시작하는 에피소드의 비율. 0이면 항상 시작 자세와 책상 위의 블록에서 시작한다.
        self.starting_states: StartingStates | None = None
        self.mid_task_start_fraction = 0.0
        if thread_count is None:
            thread_count = len(os.sched_getaffinity(0))
        self.thread_data = [mujoco.MjData(self.model) for _ in range(thread_count)]
        self.state_kind = mujoco.mjtState.mjSTATE_FULLPHYSICS
        state_size = mujoco.mj_stateSize(self.model, self.state_kind)
        self.states = numpy.zeros((environment_count, state_size))
        self.joint_targets = numpy.zeros((environment_count, NUMBER_OF_JOINTS))
        self.completed_steps = numpy.zeros(environment_count, dtype=numpy.int64)

        actuator_indices = [self.model.actuator(name).id for name in NAMES_OF_THE_ARM_JOINTS]
        if actuator_indices != list(range(self.model.nu)):
            raise ValueError("모델의 구동기의 순서가 관절의 순서와 다릅니다.")
        self.lowest_targets = self.model.actuator_ctrlrange[:, 0].copy()
        self.highest_targets = self.model.actuator_ctrlrange[:, 1].copy()
        # 상태의 배열은 [시간, qpos, qvel, ...]의 순서다.
        first_position = 1
        first_velocity = first_position + self.model.nq
        self.joint_position_columns = [
            first_position + int(self.model.joint(name).qposadr[0]) for name in NAMES_OF_THE_ARM_JOINTS
        ]
        self.joint_velocity_columns = [
            first_velocity + int(self.model.joint(name).dofadr[0]) for name in NAMES_OF_THE_ARM_JOINTS
        ]
        self.block_first_column = first_position + int(self.model.joint(NAME_OF_THE_BLOCK).qposadr[0])
        self.initial_state = self.make_arm_start_state()
        self.seen = self.start_again(numpy.arange(environment_count))
        # 모든 환경이 동시에 끝나지 않게, 첫 에피소드는 환경마다 다른 길이로 끝낸다. 그러지 않으면 한 번에 모은 경험이
        # 모두 에피소드의 같은 시점(앞부분이나 뒷부분)의 것이 된다.
        self.completed_steps = self.random_generator.integers(0, task_table.episode_length_steps, environment_count)

    def build_model(self) -> mujoco.MjModel:
        """이 환경이 계산에 쓸 모델을 만든다. 블록이 여러 개인 환경에서는 이 메서드를 다시 정의해서 다른 모델을 쓴다."""
        return build_pick_model(has_visual_geometry=self.motors.are_random())

    def set_task_table(self, task_table: TaskTable) -> None:
        """책상 위의 배치와 팔의 조건을 바꾼다.

        에피소드마다 모터 값을 바꾸는 학습에서는 환경을 만들 때 준 값만 쓴다.
        """
        self.task_table = task_table
        self.position_above_box = task_table.get_position_above_box()
        self.box_limits = compute_box_inner_limits(task_table.box_center_m)
        apply_task_table(self.model, task_table)

    def make_arm_start_state(self) -> numpy.ndarray:
        data = self.thread_data[0]
        mujoco.mj_resetData(self.model, data)
        state = numpy.zeros(self.states.shape[1])
        mujoco.mj_getState(self.model, data, state, self.state_kind)
        state[self.joint_position_columns] = self.task_table.start_joint_positions_rad
        return state

    def sample_block_positions(self, environment_count: int) -> tuple[numpy.ndarray, numpy.ndarray]:
        """학습할 때의 블록 위치(x, y)와 방향(rad)."""
        positions = numpy.array(list(places_of_the_block().values()))
        min_position = positions.min(axis=0) - POSITION_MARGIN_M
        max_position = positions.max(axis=0) + POSITION_MARGIN_M
        yaws = self.random_generator.uniform(-MAX_TRAINING_BLOCK_YAW_RAD, MAX_TRAINING_BLOCK_YAW_RAD, environment_count)
        return self.random_generator.uniform(min_position, max_position, (environment_count, 2)), yaws

    def place_blocks(self, indices: numpy.ndarray, positions: numpy.ndarray, yaws: numpy.ndarray) -> None:
        """그 환경들을 처음 상태로 되돌리고 블록을 책상 위의 그 위치와 방향에 놓는다."""
        self.states[indices] = self.initial_state
        self.joint_targets[indices] = self.task_table.start_joint_positions_rad
        self.completed_steps[indices] = 0
        first = self.block_first_column
        height = BLOCK_REST_HEIGHT_M + MIN_BLOCK_DESK_GAP_M
        self.states[indices, first : first + 2] = positions
        self.states[indices, first + 2] = height
        self.states[indices, first + 3 : first + 7] = 0.0
        self.states[indices, first + 3] = numpy.cos(yaws / 2)
        self.states[indices, first + 6] = numpy.sin(yaws / 2)

    def set_arm_joint_positions(self, indices: numpy.ndarray, joint_positions: numpy.ndarray) -> None:
        """indices의 환경에서 팔의 관절을 joint_positions로 옮기고, 멈춘 상태로 둔다."""
        self.states[indices[:, None], self.joint_position_columns] = joint_positions
        self.states[indices[:, None], self.joint_velocity_columns] = 0.0
        self.joint_targets[indices] = joint_positions

    def randomize_motors(self, indices: numpy.ndarray) -> None:
        """그 환경들의 모터 값을 새로 무작위로 고른다."""
        for index in indices:
            motors = self.motors.sample_motors(self.random_generator)
            put_the_motors_into(self.models[index], motors)
            self.delay_physics_steps[index] = motors.delay_physics_steps

    def start_again(self, indices: numpy.ndarray) -> SensorReadings:
        """그 환경들의 새 에피소드를 시작한다. 센서의 값은 모든 환경의 것을 돌려준다."""
        if self.motors.are_random():
            self.randomize_motors(indices)
        positions, yaws = self.sample_block_positions(len(indices))
        self.place_blocks(indices, positions, yaws)
        if self.starting_states is not None:
            is_mid_task_start = self.random_generator.random(len(indices)) < self.mid_task_start_fraction
            chosen = self.random_generator.integers(0, len(self.starting_states.states), int(is_mid_task_start.sum()))
            self.states[indices[is_mid_task_start]] = self.starting_states.states[chosen]
            self.joint_targets[indices[is_mid_task_start]] = self.starting_states.joint_targets[chosen]
        return self.read_sensors_without_moving()

    def read_sensors_without_moving(self) -> SensorReadings:
        """상태는 그대로 두고, 지금 상태에서 센서의 값만 읽는다."""
        _, sensors = rollout.rollout(
            self.models,
            self.thread_data,
            self.states,
            self.joint_targets[:, None, :],
            nstep=1,
            persistent_pool=True,
        )
        return self.parse_sensor_readings(sensors[:, -1])

    def get_sensor_values(self, sensors: numpy.ndarray, name: str) -> numpy.ndarray:
        sensor = self.model.sensor(name)
        first = int(sensor.adr[0])
        return sensors[:, first : first + int(sensor.dim[0])]

    def parse_sensor_readings(self, sensors: numpy.ndarray) -> SensorReadings:
        return SensorReadings(
            gripper_positions=self.get_sensor_values(sensors, "gripper_position"),
            block_positions=self.get_sensor_values(sensors, "block_position"),
            block_quaternions=self.get_sensor_values(sensors, "block_quaternion"),
            is_fixed_jaw_touching=self.get_sensor_values(sensors, "fixed_jaw_touches")[:, 0] > 0,
            is_moving_jaw_touching=self.get_sensor_values(sensors, "moving_jaw_touches")[:, 0] > 0,
            arm_touches=self.get_sensor_values(sensors, "arm_touches")[:, 0] > 0,
        )

    def make_observations(self) -> numpy.ndarray:
        observed = self.seen
        inputs = ObservationInputs(
            joint_positions=self.states[:, self.joint_position_columns],
            joint_velocities=self.states[:, self.joint_velocity_columns],
            joint_targets=self.joint_targets,
            gripper_positions=observed.gripper_positions,
            block_positions=observed.block_positions,
            block_rotation_columns=get_rotation_first_two_columns(observed.block_quaternions),
            jaw_contacts=numpy.stack([observed.is_fixed_jaw_touching, observed.is_moving_jaw_touching], axis=1),
        )
        return build_observations(inputs, self.position_above_box)

    def are_blocks_between_walls(self, observed: SensorReadings) -> numpy.ndarray:
        """위에서 볼 때 블록의 가운데가 상자의 네 벽 사이에 있는지 판단한다(높이는 보지 않는다)."""
        forward, left, _ = observed.block_positions.T
        limits = self.box_limits
        return (forward > limits.min_x) & (forward < limits.max_x) & (left > limits.min_y) & (left < limits.max_y)

    def are_blocks_in_box(self, observed: SensorReadings) -> numpy.ndarray:
        """so101_table_judgment.py의 세 조건을 환경마다 확인한다: 벽 사이에 있음, 벽 윗면보다 낮음, 팔이 닿아 있지
        않음."""
        is_below_rim = observed.block_positions[:, 2] < BOX_RIM_HEIGHT_M
        return self.are_blocks_between_walls(observed) & is_below_rim & ~observed.arm_touches

    def make_delayed_controls(self, targets_before: numpy.ndarray) -> numpy.ndarray:
        """물리 계산마다 모터가 따라가는 목표. 새 목표는 환경마다의 지연만큼 늦게 도착한다."""
        physics_steps = numpy.arange(PHYSICS_STEPS_PER_CONTROL_STEP)
        has_arrived = physics_steps[None, :] >= self.delay_physics_steps[:, None]
        return numpy.where(has_arrived[:, :, None], self.joint_targets[:, None, :], targets_before[:, None, :])

    def step(self, actions: numpy.ndarray) -> ParallelStepResult:
        """환경마다 명령 하나를 주고 1/30초를 계산한다."""
        actions_inside = numpy.clip(actions, LOWEST_ACTION, HIGHEST_ACTION)
        targets_before = self.joint_targets
        self.joint_targets = numpy.clip(
            self.joint_targets + actions_inside * LARGEST_CHANGES_OF_THE_TARGETS_IN_ONE_STEP,
            self.lowest_targets,
            self.highest_targets,
        )
        controls = self.make_delayed_controls(targets_before)
        states, sensors = rollout.rollout(self.models, self.thread_data, self.states, controls, persistent_pool=True)
        self.states = states[:, -1].copy()
        self.seen = self.parse_sensor_readings(sensors[:, -1])
        self.completed_steps += 1

        weights = self.rewards
        observed = self.seen
        height = observed.block_positions[:, 2]
        is_grasped = observed.is_fixed_jaw_touching & observed.is_moving_jaw_touching
        is_lifted = is_grasped & (height > LIFTED_BLOCK_HEIGHT_M)
        is_in_box = self.are_blocks_in_box(observed)

        block_distances = numpy.linalg.norm(observed.block_positions - observed.gripper_positions, axis=1)
        approach_reward = 1.0 - numpy.tanh(block_distances / weights.approaching_distance_m)
        is_around_block = block_distances < weights.closing_distance_m
        jaw_angles = self.states[:, self.joint_position_columns[JAW_INDEX]]
        opening_fraction = numpy.clip(jaw_angles / OPEN_JAW_ANGLE_RAD, 0.0, 1.0)
        closing_fraction = 1.0 - opening_fraction
        # 이미 쥐었으면 집게를 닫는 보상을 최대로 준다. 더 닫아도 얻을 것이 없어야 블록을 밀어내지 않는다.
        closing_fraction = numpy.where(is_grasped, 1.0, closing_fraction)
        remaining_height = LIFTED_BLOCK_HEIGHT_M - BLOCK_REST_HEIGHT_M
        height_fraction = numpy.clip((height - BLOCK_REST_HEIGHT_M) / remaining_height, 0.0, 1.0)
        box_distances = numpy.linalg.norm(self.position_above_box - observed.block_positions, axis=1)
        carrying = 1.0 - numpy.tanh(box_distances / weights.carrying_distance_m)
        reward_before_success = (
            weights.approaching_weight * approach_reward
            + weights.closing_weight * is_around_block * closing_fraction
            + weights.grasping_weight * is_grasped
            + weights.lifting_weight * is_grasped * height_fraction
            + weights.carrying_weight * is_lifted * carrying
        )
        first_four_stages_reward = (
            weights.approaching_weight
            + weights.closing_weight
            + weights.grasping_weight
            + weights.lifting_weight
            + weights.carrying_weight
        )
        reward_above_box = first_four_stages_reward + weights.opening_weight * opening_fraction
        rewards = numpy.where(self.are_blocks_between_walls(observed), reward_above_box, reward_before_success)
        rewards = numpy.where(is_in_box, weights.success_weight, rewards)
        rewards = rewards - weights.action_size_weight * numpy.sum(actions_inside**2, axis=1)
        speeds = self.states[:, self.joint_velocity_columns]
        rewards = rewards - weights.joint_speed_weight * numpy.sum(speeds**2, axis=1)

        truncated_final_observations = self.make_observations()
        is_episode_ended = self.completed_steps >= self.task_table.episode_length_steps
        ended_indices = numpy.flatnonzero(is_episode_ended)
        if len(ended_indices) > 0:
            self.seen = self.start_again(ended_indices)
        return ParallelStepResult(
            rewards=rewards,
            is_episode_ended=is_episode_ended,
            final_observations=truncated_final_observations,
            is_grasped=is_grasped,
            is_lifted=is_lifted,
            is_in_box=is_in_box,
        )
