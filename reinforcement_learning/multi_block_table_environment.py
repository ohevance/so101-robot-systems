"""블록 여러 개가 놓인 책상의 시뮬레이션 환경. 상위 모델이 고른 블록 하나를 하위 계층의 정책이 집는다.

책상 위의 배치와 모터 값은 실제 팔의 기록에서 추정한 것이다(real_table_environment.py). 블록만 3개로 늘렸다.
정책은 블록이 하나뿐인 책상에서 학습했으므로, 관측에는 집으려는 블록 하나의 값만 넣는다.
나머지 블록은 정책의 입력에 들어가지 않는다.
"""

from dataclasses import dataclass, replace

import mujoco
import numpy
from demonstration_replay import BlockPose
from motors_of_the_so101 import MotorsOfTheTraining, MotorValues
from real_table_environment import RealTable
from so101_pick_environments import (
    NAME_OF_THE_BASE_OF_THE_ARM,
    NAME_OF_THE_BODY_WITH_THE_FIXED_JAW,
    NAME_OF_THE_BODY_WITH_THE_MOVING_JAW,
    SECONDS_OF_ONE_PHYSICS_STEP,
    So101PickEnvironments,
    StepOfAllEnvironments,
    WhatTheSensorsSaw,
    add_a_sensor_of_a_place,
    add_a_sensor_of_the_contacts_with_the_block,
    build_scene_specification_with_sensors,
)
from so101_table_environment import CONTROL_STEPS_THE_BLOCK_MUST_STAY_IN_THE_BOX
from so101_table_judgment import HEIGHT_OF_THE_RIM_OF_THE_BOX
from so101_table_scene import (
    COLOR_OF_THE_BLOCK,
    NAME_OF_THE_BLOCK,
    NAME_OF_THE_TOP_CAMERA,
    PLACE_TWO_OF_THE_BLOCK,
    add_block,
)

# 블록 중심 사이의 최소 거리와, 블록 중심에서 상자의 벽까지의 최소 거리(m).
# 벌린 집게의 턱이 옆의 블록에 부딪히지 않게 하려는 것이다.
MIN_BLOCK_SPACING_M = 0.08
MIN_DISTANCE_TO_BOX_M = 0.045
MAX_LAYOUT_SAMPLING_ATTEMPTS = 10_000
UNLIMITED_EPISODE_LENGTH_STEPS = 10**9
SINGLE_ENVIRONMENT_INDICES = numpy.array([0])
# 위쪽 카메라 이미지의 크기. 이 크기에서 블록 하나가 약 43×43픽셀로 보인다.
OVERHEAD_IMAGE_WIDTH_PX = 1280
OVERHEAD_IMAGE_HEIGHT_PX = 960
BLOCK_MATERIAL_NAME = "block_surface"
INITIAL_BLOCK_SPACING_M = 0.045


@dataclass(frozen=True)
class BlockDefinition:
    """블록 하나의 정의. body_name은 MuJoCo 모델 안에서의 이름이고, label은 사람이 부르는 이름이다."""

    body_name: str
    label: str
    rgba: tuple[float, float, float, float]


BLOCKS = (
    BlockDefinition(NAME_OF_THE_BLOCK, "빨간 블록", COLOR_OF_THE_BLOCK),
    BlockDefinition("blue_block", "파란 블록", (0.10, 0.30, 0.85, 1.0)),
    BlockDefinition("purple_block", "보라색 블록", (0.50, 0.12, 0.62, 1.0)),
)


@dataclass(frozen=True)
class TableLayout:
    """블록 3개를 놓는 위치와 방향(BLOCKS의 순서), 그리고 팔의 시작 자세의 번호(시범의 순서)."""

    block_poses: tuple[BlockPose, ...]
    start_pose_index: int


def compute_distance_to_box_m(real_table: RealTable, forward_m: float, left_m: float) -> float:
    """위에서 보았을 때 블록의 중심에서 상자의 안쪽 벽까지의 거리(m)를 계산한다. 블록이 상자 안에 있으면 0이다."""
    box_limits = real_table.get_box_limits()
    excess_forward_m = max(box_limits.lowest_x - forward_m, 0.0, forward_m - box_limits.highest_x)
    excess_left_m = max(box_limits.lowest_y - left_m, 0.0, left_m - box_limits.highest_y)
    return float(numpy.hypot(excess_forward_m, excess_left_m))


def is_pose_free(real_table: RealTable, block_pose: BlockPose, other_poses: list[BlockPose]) -> bool:
    if compute_distance_to_box_m(real_table, block_pose.forward_m, block_pose.left_m) < MIN_DISTANCE_TO_BOX_M:
        return False
    for other_pose in other_poses:
        distance_m = numpy.hypot(block_pose.forward_m - other_pose.forward_m, block_pose.left_m - other_pose.left_m)
        if distance_m < MIN_BLOCK_SPACING_M:
            return False
    return True


def sample_layout(real_table: RealTable, random_generator: numpy.random.Generator) -> TableLayout:
    """시범에서 블록이 놓였던 위치들 사이에, 블록 3개를 서로 떨어뜨려 놓는 배치를 무작위로 고른다.

    블록이 하나일 때의 평가(wide)에서 블록을 놓는 범위와 같다.
    """
    block_poses: list[BlockPose] = []
    for _ in range(MAX_LAYOUT_SAMPLING_ATTEMPTS):
        forward_m, left_m, yaw_rad = real_table.sample_poses_between_demonstrations(1, random_generator)[0]
        block_pose = BlockPose(float(forward_m), float(left_m), float(yaw_rad))
        if is_pose_free(real_table, block_pose, block_poses):
            block_poses.append(block_pose)
        if len(block_poses) == len(BLOCKS):
            return TableLayout(
                tuple(block_poses), int(random_generator.integers(0, len(real_table.start_joint_positions)))
            )
    raise ValueError("블록 3개를 서로 떨어뜨려 놓을 위치를 찾지 못했습니다.")


def make_contact_sensor_name(base_name: str, body_name: str) -> str:
    """접촉을 감지하는 센서의 이름을 만든다.

    첫 번째 블록의 센서는 블록이 하나뿐인 책상에도 있으므로 이름을 바꾸지 않는다.
    """
    if body_name == NAME_OF_THE_BLOCK:
        return base_name
    return f"{base_name}_of_the_{body_name}"


def add_block_sensors(specification: mujoco.MjSpec, body_name: str) -> None:
    """그 블록의 위치와 방향을 측정하는 센서와, 집게의 두 턱과 팔이 그 블록에 닿았는지 감지하는 센서를 추가한다."""
    object_types = mujoco.mjtObj
    position_sensor_type, quaternion_sensor_type = mujoco.mjtSensor.mjSENS_FRAMEPOS, mujoco.mjtSensor.mjSENS_FRAMEQUAT
    add_a_sensor_of_a_place(
        specification, f"place_of_the_{body_name}", position_sensor_type, object_types.mjOBJ_XBODY, body_name
    )
    add_a_sensor_of_a_place(
        specification, f"quaternion_of_the_{body_name}", quaternion_sensor_type, object_types.mjOBJ_XBODY, body_name
    )
    for base_name, object_type, object_name in (
        ("fixed_jaw_touches", object_types.mjOBJ_BODY, NAME_OF_THE_BODY_WITH_THE_FIXED_JAW),
        ("moving_jaw_touches", object_types.mjOBJ_BODY, NAME_OF_THE_BODY_WITH_THE_MOVING_JAW),
        ("arm_touches", object_types.mjOBJ_XBODY, NAME_OF_THE_BASE_OF_THE_ARM),
    ):
        add_a_sensor_of_the_contacts_with_the_block(
            specification, make_contact_sensor_name(base_name, body_name), object_type, object_name, body_name
        )


def build_multi_block_model() -> mujoco.MjModel:
    """블록이 하나뿐인 책상 장면에 블록 2개와 그 센서를 추가해서 모델을 만든다."""
    specification = build_scene_specification_with_sensors()
    specification.visual.global_.offwidth = OVERHEAD_IMAGE_WIDTH_PX
    specification.visual.global_.offheight = OVERHEAD_IMAGE_HEIGHT_PX
    # 표면이 빛을 반사하면, 카메라 바로 아래에 있는 블록이 하얗게 보여서 다른 색으로 검출된다.
    material = specification.add_material()
    material.name = BLOCK_MATERIAL_NAME
    material.specular = 0.0
    material.shininess = 0.0
    for block_index, block in enumerate(BLOCKS):
        body_name = block.body_name
        if body_name != NAME_OF_THE_BLOCK:
            # 배치를 적용하기 전에 임시로 두는 위치다. 첫 번째 블록과 상자 사이에 둔다. 더 멀리 두면 MuJoCo가 계산하는
            # 장면의 크기가 달라져서, 책상에 그림자가 줄무늬로 그려진다.
            position_m = (PLACE_TWO_OF_THE_BLOCK[0], PLACE_TWO_OF_THE_BLOCK[1] + INITIAL_BLOCK_SPACING_M * block_index)
            add_block(specification.worldbody, body_name, position_m, block.rgba)
            add_block_sensors(specification, body_name)
        specification.geom(body_name).material = BLOCK_MATERIAL_NAME
    model = specification.compile()
    model.opt.timestep = SECONDS_OF_ONE_PHYSICS_STEP
    return model


class MultiBlockTableEnvironment(So101PickEnvironments):
    """책상 하나, 팔 하나, 블록 3개로 된 환경. 블록의 번호는 BLOCKS의 순서다."""

    def __init__(self, real_table: RealTable, motors: MotorValues) -> None:
        self.real_table = real_table
        super().__init__(
            number_of_environments=1,
            seed=0,
            number_of_threads=1,
            motors=MotorsOfTheTraining(motors),
            task_table=replace(real_table.task_table, episode_length_steps=UNLIMITED_EPISODE_LENGTH_STEPS),
        )
        self.render_data = mujoco.MjData(self.model)
        self.consecutive_steps_in_box = numpy.zeros(len(BLOCKS), dtype=numpy.int64)

    def build_model(self) -> mujoco.MjModel:
        return build_multi_block_model()

    def reset_to_layout(self, layout: TableLayout) -> None:
        """블록 3개를 배치에 적힌 위치와 방향으로 놓고, 팔을 배치에 적힌 시작 자세로 둔다."""
        first_pose = layout.block_poses[0]
        self.put_the_blocks(
            SINGLE_ENVIRONMENT_INDICES,
            numpy.array([[first_pose.forward_m, first_pose.left_m]]),
            numpy.array([first_pose.yaw_rad]),
        )
        height_m = self.states[0, self.get_block_state_offset(0) + 2]
        for block_index, block_pose in enumerate(layout.block_poses):
            state_offset = self.get_block_state_offset(block_index)
            half_yaw_rad = block_pose.yaw_rad / 2
            self.states[0, state_offset : state_offset + 3] = (block_pose.forward_m, block_pose.left_m, height_m)
            self.states[0, state_offset + 3 : state_offset + 7] = (
                numpy.cos(half_yaw_rad),
                0.0,
                0.0,
                numpy.sin(half_yaw_rad),
            )
        self.set_arm_joint_positions(
            SINGLE_ENVIRONMENT_INDICES, self.real_table.start_joint_positions[layout.start_pose_index][None, :]
        )
        self.consecutive_steps_in_box[:] = 0
        self.seen = self.sensors_without_moving()

    def get_block_state_offset(self, block_index: int) -> int:
        """상태 배열에서 그 블록의 위치(x)가 들어 있는 칸의 번호를 돌려준다."""
        return 1 + int(self.model.joint(BLOCKS[block_index].body_name).qposadr[0])

    def what_the_sensors_saw(self, sensor_values: numpy.ndarray) -> WhatTheSensorsSaw:
        """센서 값을 정리한다. 접촉은 '어느 블록에든 닿았는가'로 합친다. 실제 집게가 알 수 있는 것도 그것뿐이다.

        여기에 들어 있는 블록의 위치(첫 번째 블록의 값)는 하위 계층에서 쓰지 않는다.
        """
        self.latest_sensor_values = sensor_values
        return WhatTheSensorsSaw(
            places_of_the_gripper=self.values_of(sensor_values, "place_of_the_gripper"),
            places_of_the_block=self.values_of(sensor_values, "place_of_the_block"),
            quaternions_of_the_block=self.values_of(sensor_values, "quaternion_of_the_block"),
            fixed_jaw_touches=self.detect_any_block_contact(sensor_values, "fixed_jaw_touches"),
            moving_jaw_touches=self.detect_any_block_contact(sensor_values, "moving_jaw_touches"),
            arm_touches=self.detect_any_block_contact(sensor_values, "arm_touches"),
        )

    def detect_any_block_contact(self, sensor_values: numpy.ndarray, base_name: str) -> numpy.ndarray:
        has_contact = numpy.zeros(len(sensor_values), dtype=bool)
        for block in BLOCKS:
            sensor_name = make_contact_sensor_name(base_name, block.body_name)
            has_contact = has_contact | (self.values_of(sensor_values, sensor_name)[:, 0] > 0)
        return has_contact

    def step(self, actions: numpy.ndarray) -> StepOfAllEnvironments:
        step_result = super().step(actions)
        is_in_box = numpy.array([self.is_block_in_box(block_index) for block_index in range(len(BLOCKS))])
        self.consecutive_steps_in_box = numpy.where(is_in_box, self.consecutive_steps_in_box + 1, 0)
        return step_result

    def get_block_position(self, block_index: int) -> numpy.ndarray:
        """시뮬레이터가 알고 있는 그 블록의 실제 위치를 돌려준다.

        성공 판정과 오차 측정에만 쓰고, 어느 계층에도 주지 않는다.
        """
        body_name = BLOCKS[block_index].body_name
        return self.values_of(self.latest_sensor_values, f"place_of_the_{body_name}")[0].copy()

    def get_block_quaternion(self, block_index: int) -> numpy.ndarray:
        body_name = BLOCKS[block_index].body_name
        return self.values_of(self.latest_sensor_values, f"quaternion_of_the_{body_name}")[0].copy()

    def is_block_in_box(self, block_index: int) -> bool:
        """블록이 상자 안에 있는지 판정한다. 블록이 하나인 과제와 같은 조건 3개를 쓴다.

        네 벽 사이에 있고, 벽의 윗면보다 낮고, 팔이 닿아 있지 않아야 한다.
        """
        forward_m, left_m, height_m = self.get_block_position(block_index)
        box_limits = self.limits_of_the_box
        is_inside_along_x = box_limits.lowest_x < forward_m < box_limits.highest_x
        is_inside_along_y = box_limits.lowest_y < left_m < box_limits.highest_y
        is_below_rim = height_m < HEIGHT_OF_THE_RIM_OF_THE_BOX
        sensor_name = make_contact_sensor_name("arm_touches", BLOCKS[block_index].body_name)
        has_arm_contact = self.values_of(self.latest_sensor_values, sensor_name)[0, 0] > 0
        return bool(is_inside_along_x and is_inside_along_y and is_below_rim and not has_arm_contact)

    def is_block_settled_in_box(self, block_index: int) -> bool:
        """블록이 상자 안에 1초 동안 연속으로 있었는지 확인한다."""
        consecutive_steps = self.consecutive_steps_in_box[block_index]
        return bool(consecutive_steps >= CONTROL_STEPS_THE_BLOCK_MUST_STAY_IN_THE_BOX)

    def render_overhead_image(self, renderer: mujoco.Renderer) -> numpy.ndarray:
        """위쪽 카메라로 현재 상태를 렌더링한 이미지(RGB)를 돌려준다."""
        mujoco.mj_setState(self.model, self.render_data, self.states[0], self.kind_of_the_state)
        mujoco.mj_forward(self.model, self.render_data)
        renderer.update_scene(self.render_data, camera=NAME_OF_THE_TOP_CAMERA)
        return renderer.render().copy()
