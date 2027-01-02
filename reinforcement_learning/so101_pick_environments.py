"""블록을 집어 상자에 넣는 과제를 여러 벌 한꺼번에 돌리는 학습용 환경.

과제의 장면(so101_table_scene.py)과 판정(so101_table_judgment.py)은 과제 환경(so101_table_environment.py)과 같다.
다른 것은 배우기 위한 것들이다: 스텝마다의 보상, 행동의 뜻, 블록을 놓는 범위, 한 에피소드의 길이.

여러 벌을 한꺼번에 계산하는 데 MuJoCo의 rollout을 쓴다. 벌마다의 상태를 주면 CPU의 코어들이 나눠서 계산한다.
접촉과 자리는 센서로 읽는다. 센서의 값은 마지막 물리 계산이 시작될 때의 것이라 1/300초 늦다.

- 행동: 관절 6개의 목표 각도를 옮기는 양이다. -1에서 1 사이의 값 6개로 받는다.
  1이면 팔의 관절은 0.05rad, 집게는 0.15rad다.
- 관측(값 38개): 관절 각도 6, 관절 속도 6, 관절 목표와 각도의 차이 6, 집게 끝의 자리 3, 블록의 자리 3, 블록의 방향 6
  (회전 행렬의 앞 두 열), 집게 끝에서 블록까지 3, 블록에서 상자 위까지 3, 두 턱이 블록에 닿았는지 2.
  블록의 자리와 방향, 닿았는지는 시뮬레이션에서만 알 수 있는 값이다.
- 보상: 다섯 단계다. 뒤의 단계가 앞의 단계보다 크다(RewardsOfThePickTask).
- 끝: 한 에피소드는 정해 둔 시간(10초)이 지나면 끝난다. 상자에 넣어도 끝내지 않는다.
  넣은 뒤에는 스텝마다 가장 큰 보상을 받으므로, 블록을 든 채 버티는 것보다 빨리 넣는 것이 언제나 낫다.
"""

import copy
import os
from dataclasses import dataclass

import mujoco
import numpy
from motors_of_the_so101 import MOTORS_OF_THE_ROBOT_FILE, MotorsOfTheTraining, put_the_motors_into
from mujoco import rollout
from so101_table_environment import (
    CONTROL_STEPS_PER_SECOND,
    NAME_OF_THE_BASE_OF_THE_ARM,
    PHYSICS_STEPS_PER_CONTROL_STEP,
    SECONDS_OF_ONE_PHYSICS_STEP,
    START_POSE_OF_THE_ARM_IN_RADIANS,
)
from so101_table_judgment import HEIGHT_OF_THE_RIM_OF_THE_BOX, inner_limits_of_the_box
from so101_table_scene import (
    CENTER_OF_THE_BOX,
    NAME_OF_THE_BLOCK,
    NAME_OF_THE_BOX,
    NAME_OF_THE_GRIPPER_SITE,
    NAMES_OF_THE_ARM_JOINTS,
    SIDE_OF_THE_BLOCK,
    places_of_the_block,
    specification_of_the_table_scene,
)

NUMBER_OF_JOINTS = len(NAMES_OF_THE_ARM_JOINTS)
NAME_OF_THE_BODY_WITH_THE_FIXED_JAW = "gripper"
NAME_OF_THE_BODY_WITH_THE_MOVING_JAW = "moving_jaw_so101_v1"

# 한 스텝(1/30초)에 관절 목표를 옮길 수 있는 가장 큰 폭(rad). 팔의 관절은 팔 뻗기와 같은 값이다.
LARGEST_CHANGES_OF_THE_TARGETS_IN_ONE_STEP = (0.05, 0.05, 0.05, 0.05, 0.05, 0.15)

INDEX_OF_THE_JAW = NAMES_OF_THE_ARM_JOINTS.index("gripper")
ELBOW_JOINT_INDEX = NAMES_OF_THE_ARM_JOINTS.index("elbow_flex")
# 이만큼 벌리면(rad) 다 벌린 것으로 본다. 오므린 정도를 0에서 1로 재는 데 쓴다.
ANGLE_OF_AN_OPEN_JAW = 1.2

SECONDS_OF_ONE_EPISODE = 10
CONTROL_STEPS_OF_ONE_EPISODE = SECONDS_OF_ONE_EPISODE * CONTROL_STEPS_PER_SECOND

# 학습할 때 블록을 놓는 범위: 자리 다섯 곳을 모두 품고, 사방으로 이만큼 넓다. 방향은 이 각도 안에서 튼다.
MARGIN_AROUND_THE_PLACES = 0.015
LARGEST_TURN_OF_THE_BLOCK_IN_TRAINING = numpy.deg2rad(20.0)
SMALLEST_GAP_BETWEEN_THE_BLOCK_AND_THE_DESK = 0.0005

HEIGHT_OF_THE_BLOCK_ON_THE_DESK = SIDE_OF_THE_BLOCK / 2
# 이 높이만큼 뜨면 들었다고 본다(책상에 놓였을 때보다 1.5cm 위).
HEIGHT_OF_A_LIFTED_BLOCK = HEIGHT_OF_THE_BLOCK_ON_THE_DESK + 0.015
# 든 블록을 옮길 때의 목표: 상자의 가운데에서, 블록의 아래 면이 벽 윗면을 3cm 넘는 높이.
HEIGHT_TO_CARRY_THE_BLOCK = HEIGHT_OF_THE_RIM_OF_THE_BOX + SIDE_OF_THE_BLOCK / 2 + 0.03
PLACE_ABOVE_THE_BOX = (*CENTER_OF_THE_BOX, HEIGHT_TO_CARRY_THE_BLOCK)

LOWEST_ACTION = -1.0
HIGHEST_ACTION = 1.0
NUMBER_OF_OBSERVED_VALUES = 38

# 접촉 센서가 내는 값: 1이면 '닿은 곳의 수' 하나만 낸다.
ONLY_THE_NUMBER_OF_CONTACTS = 1
NO_REDUCTION_OF_THE_CONTACTS = 0
ONE_CONTACT = 1


@dataclass(frozen=True)
class RewardsOfThePickTask:
    """스텝마다의 보상. 한 단계를 마치면 다음 단계의 보상이 더해진다."""

    # 1. 다가가기: 집게 끝이 블록에 가까울수록. 1 - tanh(거리 / 0.1)에 곱한다.
    weight_of_coming_near: float = 1.0
    distance_where_coming_near_counts: float = 0.1
    # 2. 잡기: 집게 끝이 블록의 가운데에 있을 때 집게를 오므릴수록, 그리고 두 턱이 모두 블록에 닿아 있으면.
    # 오므리는 값이 없으면, 집게를 벌린 채 블록을 감싸고 멈추는 정책을 배운다(500만 스텝에서 한 번도 쥐지 않았다).
    weight_of_closing: float = 1.0
    distance_where_closing_counts: float = 0.015
    weight_of_grasping: float = 1.0
    # 3. 들기: 두 턱이 닿은 채로 블록이 올라갈수록. 책상에서 1.5cm 뜨면 다 준다.
    # 옮기는 높이까지 높이에 값을 주면, 팔을 뒤로 접어 높이만 얻고 멈추는 정책을 배운다.
    weight_of_lifting: float = 2.0
    # 4. 옮기기: 든 블록이 상자 위의 자리에 가까울수록. 1 - tanh(거리 / 0.2)에 곱한다.
    weight_of_carrying: float = 4.0
    distance_where_carrying_counts: float = 0.2
    # 5. 놓기: 블록이 상자의 네 벽 사이(또는 그 위)에 있으면 앞의 네 단계를 다 준 값(9)에, 집게를 벌릴수록 더한다.
    # 놓는 순간 앞의 점수가 끊기면, 블록을 든 채 상자 위에서 버티는 정책을 배운다(1,000만 스텝에서 한 번도 놓지 않았다).
    weight_of_opening: float = 3.0
    # 끝. 블록이 상자 안에 있고 팔이 떨어져 있으면(판정과 같은 세 조건). 앞의 것을 모두 더한 값(12)보다 크다.
    weight_of_a_success: float = 15.0
    # 빼는 것.
    weight_of_the_size_of_the_action: float = 0.01
    weight_of_the_joint_speed: float = 0.0005


DEFAULT_REWARDS = RewardsOfThePickTask()


@dataclass(frozen=True)
class TaskTable:
    """책상 위의 배치와 팔의 조건. 기본값은 실제 책상을 측정하기 전에 쓰던 값이고, 과제 환경과 같다."""

    box_center_m: tuple[float, float] = CENTER_OF_THE_BOX
    start_joint_positions_rad: tuple[float, ...] = START_POSE_OF_THE_ARM_IN_RADIANS
    episode_length_steps: int = CONTROL_STEPS_OF_ONE_EPISODE
    # 아래 세 값이 None이면 로봇 파일의 값을 쓴다.
    gripper_max_torque_nm: float | None = None
    jaw_friction: float | None = None
    folded_elbow_limit_rad: float | None = None

    def get_position_above_box(self) -> numpy.ndarray:
        """블록을 들고 옮길 때 손이 향하는 목표 위치(상자 위)."""
        return numpy.array([*self.box_center_m, HEIGHT_TO_CARRY_THE_BLOCK])


DEFAULT_TASK_TABLE = TaskTable()


@dataclass(frozen=True)
class StartingStates:
    """에피소드를 시작할 수 있는 중간 상태들과, 그때의 관절 목표. 첫 축이 상태다."""

    states: numpy.ndarray
    targets_of_the_joints: numpy.ndarray


@dataclass(frozen=True)
class WhatTheSensorsSaw:
    """벌마다 센서로 읽은 것. 첫 축이 벌이다."""

    places_of_the_gripper: numpy.ndarray
    places_of_the_block: numpy.ndarray
    quaternions_of_the_block: numpy.ndarray
    fixed_jaw_touches: numpy.ndarray
    moving_jaw_touches: numpy.ndarray
    arm_touches: numpy.ndarray


@dataclass(frozen=True)
class StepOfAllEnvironments:
    """한 스텝의 결과. 첫 축이 벌이다."""

    rewards: numpy.ndarray
    episode_ended: numpy.ndarray
    last_observations: numpy.ndarray
    is_grasped: numpy.ndarray
    is_lifted: numpy.ndarray
    is_in_the_box: numpy.ndarray


def add_a_sensor_of_a_place(
    specification: mujoco.MjSpec, name: str, kind_of_the_sensor: int, kind_of_the_thing: int, name_of_the_thing: str
) -> None:
    sensor = specification.add_sensor()
    sensor.name = name
    sensor.type = kind_of_the_sensor
    sensor.objtype = kind_of_the_thing
    sensor.objname = name_of_the_thing


def add_a_sensor_of_the_contacts_with_the_block(
    specification: mujoco.MjSpec,
    name: str,
    kind_of_the_thing: int,
    name_of_the_thing: str,
    block_name: str = NAME_OF_THE_BLOCK,
) -> None:
    """그 몸체(또는 그 몸체에서 뻗은 것 전부)와 블록이 닿은 곳의 수를 내는 센서."""
    sensor = specification.add_sensor()
    sensor.name = name
    sensor.type = mujoco.mjtSensor.mjSENS_CONTACT
    sensor.objtype = kind_of_the_thing
    sensor.objname = name_of_the_thing
    sensor.reftype = mujoco.mjtObj.mjOBJ_BODY
    sensor.refname = block_name
    sensor.intprm[0] = ONLY_THE_NUMBER_OF_CONTACTS
    sensor.intprm[1] = NO_REDUCTION_OF_THE_CONTACTS
    sensor.intprm[2] = ONE_CONTACT


def build_scene_specification_with_sensors() -> mujoco.MjSpec:
    """책상 장면에 센서를 추가한다. 아직 모델로 만들기 전이어서 블록이나 센서를 더 추가할 수 있다."""
    specification = specification_of_the_table_scene()
    objects = mujoco.mjtObj
    add_a_sensor_of_a_place(
        specification,
        "place_of_the_gripper",
        mujoco.mjtSensor.mjSENS_FRAMEPOS,
        objects.mjOBJ_SITE,
        NAME_OF_THE_GRIPPER_SITE,
    )
    add_a_sensor_of_a_place(
        specification,
        "place_of_the_block",
        mujoco.mjtSensor.mjSENS_FRAMEPOS,
        objects.mjOBJ_XBODY,
        NAME_OF_THE_BLOCK,
    )
    add_a_sensor_of_a_place(
        specification,
        "quaternion_of_the_block",
        mujoco.mjtSensor.mjSENS_FRAMEQUAT,
        objects.mjOBJ_XBODY,
        NAME_OF_THE_BLOCK,
    )
    add_a_sensor_of_the_contacts_with_the_block(
        specification, "fixed_jaw_touches", objects.mjOBJ_BODY, NAME_OF_THE_BODY_WITH_THE_FIXED_JAW
    )
    add_a_sensor_of_the_contacts_with_the_block(
        specification, "moving_jaw_touches", objects.mjOBJ_BODY, NAME_OF_THE_BODY_WITH_THE_MOVING_JAW
    )
    add_a_sensor_of_the_contacts_with_the_block(
        specification, "arm_touches", objects.mjOBJ_XBODY, NAME_OF_THE_BASE_OF_THE_ARM
    )
    return specification


def build_the_model_of_the_pick_environments(*, without_the_looks: bool = False) -> mujoco.MjModel:
    """센서를 추가한 책상 장면을 모델로 만든다. 계산 간격은 과제 환경과 같은 1/300초다.

    without_the_looks가 참이면 보이기만 하고 닿지 않는 모양을 뺀다. 모델 하나가 63MB에서 2MB로 줄어, 벌마다 모델을
    따로 둘 수 있다. 물리 계산은 달라지지 않는다.
    """
    specification = build_scene_specification_with_sensors()
    specification.compiler.discardvisual = without_the_looks
    model = specification.compile()
    model.opt.timestep = SECONDS_OF_ONE_PHYSICS_STEP
    return model


def apply_task_table(model: mujoco.MjModel, task_table: TaskTable) -> None:
    """상자를 옮기고, 집게의 최대 토크, 집게 턱의 마찰, 팔꿈치를 다 접었을 때 멈추는 각도를 바꾼다."""
    model.body(NAME_OF_THE_BOX).pos[:2] = task_table.box_center_m
    if task_table.gripper_max_torque_nm is not None:
        max_torque_nm = task_table.gripper_max_torque_nm
        model.actuator(NAMES_OF_THE_ARM_JOINTS[INDEX_OF_THE_JAW]).forcerange[:] = (-max_torque_nm, max_torque_nm)
    if task_table.jaw_friction is not None:
        for name in (NAME_OF_THE_BODY_WITH_THE_FIXED_JAW, NAME_OF_THE_BODY_WITH_THE_MOVING_JAW):
            is_jaw_geom = model.geom_bodyid == model.body(name).id
            model.geom_friction[is_jaw_geom, 0] = task_table.jaw_friction
    if task_table.folded_elbow_limit_rad is not None:
        model.joint(NAMES_OF_THE_ARM_JOINTS[ELBOW_JOINT_INDEX]).range[1] = task_table.folded_elbow_limit_rad


def first_two_columns_of_the_rotations(quaternions: numpy.ndarray) -> numpy.ndarray:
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
    """같은 과제를 여러 벌 한꺼번에 돌린다. 에피소드가 끝난 벌은 바로 새 에피소드를 시작한다."""

    def __init__(
        self,
        number_of_environments: int,
        seed: int,
        rewards: RewardsOfThePickTask = DEFAULT_REWARDS,
        number_of_threads: int | None = None,
        motors: MotorsOfTheTraining | None = None,
        task_table: TaskTable = DEFAULT_TASK_TABLE,
    ) -> None:
        if motors is None:
            motors = MotorsOfTheTraining(MOTORS_OF_THE_ROBOT_FILE)
        self.motors = motors
        self.model = self.build_model()
        self.set_task_table(task_table)
        if motors.center != MOTORS_OF_THE_ROBOT_FILE:
            put_the_motors_into(self.model, motors.center)
        # 모터가 에피소드마다 다르면 벌마다 모델을 따로 둔다. 같으면 모델 하나를 함께 쓴다.
        self.models: mujoco.MjModel | list[mujoco.MjModel] = self.model
        if motors.are_random():
            self.models = [copy.copy(self.model) for _ in range(number_of_environments)]
        self.physics_steps_of_the_delays = numpy.full(number_of_environments, motors.center.physics_steps_of_the_delay)
        self.number_of_environments = number_of_environments
        self.rewards = rewards
        self.random_numbers = numpy.random.default_rng(seed)
        # 중간 상태에서 시작하는 에피소드의 몫. 0이면 언제나 시작 자세와 책상 위의 블록에서 시작한다.
        self.starting_states: StartingStates | None = None
        self.share_of_the_starts_in_the_middle = 0.0
        if number_of_threads is None:
            number_of_threads = len(os.sched_getaffinity(0))
        self.scratch_of_the_threads = [mujoco.MjData(self.model) for _ in range(number_of_threads)]
        self.kind_of_the_state = mujoco.mjtState.mjSTATE_FULLPHYSICS
        size_of_the_state = mujoco.mj_stateSize(self.model, self.kind_of_the_state)
        self.states = numpy.zeros((number_of_environments, size_of_the_state))
        self.targets_of_the_joints = numpy.zeros((number_of_environments, NUMBER_OF_JOINTS))
        self.steps_done = numpy.zeros(number_of_environments, dtype=numpy.int64)

        indices_of_the_actuators = [self.model.actuator(name).id for name in NAMES_OF_THE_ARM_JOINTS]
        if indices_of_the_actuators != list(range(self.model.nu)):
            raise ValueError("모델의 구동기의 순서가 관절의 순서와 다릅니다.")
        self.lowest_targets = self.model.actuator_ctrlrange[:, 0].copy()
        self.highest_targets = self.model.actuator_ctrlrange[:, 1].copy()
        # 상태의 배열은 [시간, qpos, qvel, ...]의 순서다.
        first_position = 1
        first_velocity = first_position + self.model.nq
        self.columns_of_the_angles = [
            first_position + int(self.model.joint(name).qposadr[0]) for name in NAMES_OF_THE_ARM_JOINTS
        ]
        self.columns_of_the_speeds = [
            first_velocity + int(self.model.joint(name).dofadr[0]) for name in NAMES_OF_THE_ARM_JOINTS
        ]
        self.first_column_of_the_block = first_position + int(self.model.joint(NAME_OF_THE_BLOCK).qposadr[0])
        self.state_at_the_start = self.state_with_the_arm_at_the_start()
        self.seen = self.start_again(numpy.arange(number_of_environments))
        # 모든 벌이 같은 때에 끝나지 않게, 첫 에피소드는 저마다 다른 길이로 끝낸다. 그러지 않으면 한 번에 모은 경험이
        # 모두 에피소드의 같은 때(앞이나 뒤)의 것이 된다.
        self.steps_done = self.random_numbers.integers(0, task_table.episode_length_steps, number_of_environments)

    def build_model(self) -> mujoco.MjModel:
        """이 환경이 계산에 쓸 모델을 만든다. 블록이 여러 개인 환경에서는 이 메서드를 다시 정의해서 다른 모델을 쓴다."""
        return build_the_model_of_the_pick_environments(without_the_looks=self.motors.are_random())

    def set_task_table(self, task_table: TaskTable) -> None:
        """책상 위의 배치와 팔의 조건을 바꾼다.

        에피소드마다 모터 값을 바꾸는 학습에서는 환경을 만들 때 준 값만 쓴다.
        """
        self.task_table = task_table
        self.position_above_box = task_table.get_position_above_box()
        self.limits_of_the_box = inner_limits_of_the_box(task_table.box_center_m)
        apply_task_table(self.model, task_table)

    def state_with_the_arm_at_the_start(self) -> numpy.ndarray:
        data = self.scratch_of_the_threads[0]
        mujoco.mj_resetData(self.model, data)
        state = numpy.zeros(self.states.shape[1])
        mujoco.mj_getState(self.model, data, state, self.kind_of_the_state)
        state[self.columns_of_the_angles] = self.task_table.start_joint_positions_rad
        return state

    def random_places_of_the_block(self, number: int) -> tuple[numpy.ndarray, numpy.ndarray]:
        """학습할 때의 블록 자리(x, y)와 방향(rad)."""
        places = numpy.array(list(places_of_the_block().values()))
        lowest = places.min(axis=0) - MARGIN_AROUND_THE_PLACES
        highest = places.max(axis=0) + MARGIN_AROUND_THE_PLACES
        turns = self.random_numbers.uniform(
            -LARGEST_TURN_OF_THE_BLOCK_IN_TRAINING, LARGEST_TURN_OF_THE_BLOCK_IN_TRAINING, number
        )
        return self.random_numbers.uniform(lowest, highest, (number, 2)), turns

    def put_the_blocks(self, indices: numpy.ndarray, places: numpy.ndarray, turns: numpy.ndarray) -> None:
        """그 벌들을 처음 상태로 돌리고 블록을 책상 위의 그 자리와 방향에 놓는다."""
        self.states[indices] = self.state_at_the_start
        self.targets_of_the_joints[indices] = self.task_table.start_joint_positions_rad
        self.steps_done[indices] = 0
        first = self.first_column_of_the_block
        height = HEIGHT_OF_THE_BLOCK_ON_THE_DESK + SMALLEST_GAP_BETWEEN_THE_BLOCK_AND_THE_DESK
        self.states[indices, first : first + 2] = places
        self.states[indices, first + 2] = height
        self.states[indices, first + 3 : first + 7] = 0.0
        self.states[indices, first + 3] = numpy.cos(turns / 2)
        self.states[indices, first + 6] = numpy.sin(turns / 2)

    def set_arm_joint_positions(self, indices: numpy.ndarray, joint_positions: numpy.ndarray) -> None:
        """indices의 환경에서 팔의 관절을 joint_positions로 옮기고, 멈춘 상태로 둔다."""
        self.states[indices[:, None], self.columns_of_the_angles] = joint_positions
        self.states[indices[:, None], self.columns_of_the_speeds] = 0.0
        self.targets_of_the_joints[indices] = joint_positions

    def change_the_motors(self, indices: numpy.ndarray) -> None:
        """그 벌들의 모터를 새로 뽑는다."""
        for index in indices:
            motors = self.motors.random_motors(self.random_numbers)
            put_the_motors_into(self.models[index], motors)
            self.physics_steps_of_the_delays[index] = motors.physics_steps_of_the_delay

    def start_again(self, indices: numpy.ndarray) -> WhatTheSensorsSaw:
        """그 벌들의 새 에피소드를 시작한다. 센서의 값은 모든 벌의 것을 돌려준다."""
        if self.motors.are_random():
            self.change_the_motors(indices)
        places, turns = self.random_places_of_the_block(len(indices))
        self.put_the_blocks(indices, places, turns)
        if self.starting_states is not None:
            in_the_middle = self.random_numbers.random(len(indices)) < self.share_of_the_starts_in_the_middle
            chosen = self.random_numbers.integers(0, len(self.starting_states.states), int(in_the_middle.sum()))
            self.states[indices[in_the_middle]] = self.starting_states.states[chosen]
            self.targets_of_the_joints[indices[in_the_middle]] = self.starting_states.targets_of_the_joints[chosen]
        return self.sensors_without_moving()

    def sensors_without_moving(self) -> WhatTheSensorsSaw:
        """상태는 그대로 두고, 지금 상태에서의 센서의 값만 읽는다."""
        _, sensors = rollout.rollout(
            self.models,
            self.scratch_of_the_threads,
            self.states,
            self.targets_of_the_joints[:, None, :],
            nstep=1,
            persistent_pool=True,
        )
        return self.what_the_sensors_saw(sensors[:, -1])

    def values_of(self, sensors: numpy.ndarray, name: str) -> numpy.ndarray:
        sensor = self.model.sensor(name)
        first = int(sensor.adr[0])
        return sensors[:, first : first + int(sensor.dim[0])]

    def what_the_sensors_saw(self, sensors: numpy.ndarray) -> WhatTheSensorsSaw:
        return WhatTheSensorsSaw(
            places_of_the_gripper=self.values_of(sensors, "place_of_the_gripper"),
            places_of_the_block=self.values_of(sensors, "place_of_the_block"),
            quaternions_of_the_block=self.values_of(sensors, "quaternion_of_the_block"),
            fixed_jaw_touches=self.values_of(sensors, "fixed_jaw_touches")[:, 0] > 0,
            moving_jaw_touches=self.values_of(sensors, "moving_jaw_touches")[:, 0] > 0,
            arm_touches=self.values_of(sensors, "arm_touches")[:, 0] > 0,
        )

    def observations(self) -> numpy.ndarray:
        seen = self.seen
        inputs = ObservationInputs(
            joint_positions=self.states[:, self.columns_of_the_angles],
            joint_velocities=self.states[:, self.columns_of_the_speeds],
            joint_targets=self.targets_of_the_joints,
            gripper_positions=seen.places_of_the_gripper,
            block_positions=seen.places_of_the_block,
            block_rotation_columns=first_two_columns_of_the_rotations(seen.quaternions_of_the_block),
            jaw_contacts=numpy.stack([seen.fixed_jaw_touches, seen.moving_jaw_touches], axis=1),
        )
        return build_observations(inputs, self.position_above_box)

    def blocks_between_the_walls(self, seen: WhatTheSensorsSaw) -> numpy.ndarray:
        """위에서 볼 때 블록의 가운데가 상자의 네 벽 사이에 있는가(높이는 보지 않는다)."""
        forward, left, _ = seen.places_of_the_block.T
        limits = self.limits_of_the_box
        return (
            (forward > limits.lowest_x)
            & (forward < limits.highest_x)
            & (left > limits.lowest_y)
            & (left < limits.highest_y)
        )

    def blocks_in_the_box(self, seen: WhatTheSensorsSaw) -> numpy.ndarray:
        """so101_table_judgment.py의 세 조건을 벌마다 본다: 벽 사이, 벽 윗면 아래, 팔이 떨어져 있음."""
        below_the_rim = seen.places_of_the_block[:, 2] < HEIGHT_OF_THE_RIM_OF_THE_BOX
        return self.blocks_between_the_walls(seen) & below_the_rim & ~seen.arm_touches

    def controls_with_the_delays(self, targets_before: numpy.ndarray) -> numpy.ndarray:
        """물리 계산마다 모터가 따라가는 목표. 새 목표는 벌마다의 지연만큼 늦게 닿는다."""
        physics_steps = numpy.arange(PHYSICS_STEPS_PER_CONTROL_STEP)
        has_arrived = physics_steps[None, :] >= self.physics_steps_of_the_delays[:, None]
        return numpy.where(has_arrived[:, :, None], self.targets_of_the_joints[:, None, :], targets_before[:, None, :])

    def step(self, actions: numpy.ndarray) -> StepOfAllEnvironments:
        """벌마다 행동 하나를 주고 1/30초를 계산한다."""
        actions_inside = numpy.clip(actions, LOWEST_ACTION, HIGHEST_ACTION)
        targets_before = self.targets_of_the_joints
        self.targets_of_the_joints = numpy.clip(
            self.targets_of_the_joints + actions_inside * LARGEST_CHANGES_OF_THE_TARGETS_IN_ONE_STEP,
            self.lowest_targets,
            self.highest_targets,
        )
        controls = self.controls_with_the_delays(targets_before)
        states, sensors = rollout.rollout(
            self.models, self.scratch_of_the_threads, self.states, controls, persistent_pool=True
        )
        self.states = states[:, -1].copy()
        self.seen = self.what_the_sensors_saw(sensors[:, -1])
        self.steps_done += 1

        weights = self.rewards
        seen = self.seen
        height = seen.places_of_the_block[:, 2]
        is_grasped = seen.fixed_jaw_touches & seen.moving_jaw_touches
        is_lifted = is_grasped & (height > HEIGHT_OF_A_LIFTED_BLOCK)
        is_in_the_box = self.blocks_in_the_box(seen)

        distance_to_the_block = numpy.linalg.norm(seen.places_of_the_block - seen.places_of_the_gripper, axis=1)
        coming_near = 1.0 - numpy.tanh(distance_to_the_block / weights.distance_where_coming_near_counts)
        is_around_the_block = distance_to_the_block < weights.distance_where_closing_counts
        angles_of_the_jaw = self.states[:, self.columns_of_the_angles[INDEX_OF_THE_JAW]]
        share_of_the_opening = numpy.clip(angles_of_the_jaw / ANGLE_OF_AN_OPEN_JAW, 0.0, 1.0)
        share_of_the_closing = 1.0 - share_of_the_opening
        # 이미 쥐었으면 오므린 값을 다 준다. 더 오므려 얻을 것이 없어야 블록을 밀어내지 않는다.
        share_of_the_closing = numpy.where(is_grasped, 1.0, share_of_the_closing)
        height_to_gain = HEIGHT_OF_A_LIFTED_BLOCK - HEIGHT_OF_THE_BLOCK_ON_THE_DESK
        share_of_the_height = numpy.clip((height - HEIGHT_OF_THE_BLOCK_ON_THE_DESK) / height_to_gain, 0.0, 1.0)
        distance_to_the_box = numpy.linalg.norm(self.position_above_box - seen.places_of_the_block, axis=1)
        carrying = 1.0 - numpy.tanh(distance_to_the_box / weights.distance_where_carrying_counts)
        reward_before_the_success = (
            weights.weight_of_coming_near * coming_near
            + weights.weight_of_closing * is_around_the_block * share_of_the_closing
            + weights.weight_of_grasping * is_grasped
            + weights.weight_of_lifting * is_grasped * share_of_the_height
            + weights.weight_of_carrying * is_lifted * carrying
        )
        reward_of_the_first_four_stages = (
            weights.weight_of_coming_near
            + weights.weight_of_closing
            + weights.weight_of_grasping
            + weights.weight_of_lifting
            + weights.weight_of_carrying
        )
        reward_over_the_box = reward_of_the_first_four_stages + weights.weight_of_opening * share_of_the_opening
        rewards = numpy.where(self.blocks_between_the_walls(seen), reward_over_the_box, reward_before_the_success)
        rewards = numpy.where(is_in_the_box, weights.weight_of_a_success, rewards)
        rewards = rewards - weights.weight_of_the_size_of_the_action * numpy.sum(actions_inside**2, axis=1)
        speeds = self.states[:, self.columns_of_the_speeds]
        rewards = rewards - weights.weight_of_the_joint_speed * numpy.sum(speeds**2, axis=1)

        last_observations = self.observations()
        episode_ended = self.steps_done >= self.task_table.episode_length_steps
        indices_of_the_ended = numpy.flatnonzero(episode_ended)
        if len(indices_of_the_ended) > 0:
            self.seen = self.start_again(indices_of_the_ended)
        return StepOfAllEnvironments(
            rewards=rewards,
            episode_ended=episode_ended,
            last_observations=last_observations,
            is_grasped=is_grasped,
            is_lifted=is_lifted,
            is_in_the_box=is_in_the_box,
        )
