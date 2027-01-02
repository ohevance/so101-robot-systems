"""실제 팔로 보인 시범을 시뮬레이션의 책상에서 재생한다(Real2Sim).

시범의 기록(joint_records_of_the_follower.py)에는 관절에 보낸 명령과 관절의 각도만 있다.
블록과 상자가 어디에 있었는지는 기록에 없다.
그래서 장면(블록과 상자의 위치, 관절의 영점)을 추정해야 한다. 방법은 둘이다.

1. 관절의 기록에서 추정한다(SceneFromJointRecords, 첫 번째 방법).
   - 블록의 위치: 집게가 블록을 쥔 순간에 손이 있던 위치.
   - 상자의 중심: 블록을 놓은 순간들에 손이 있던 위치의 평균에서 조금 옮긴 곳.
   - 관절 각도의 보정값: 어깨와 팔꿈치의 각도에 몇 도를 더한다. 재생이 가장 많이 성공하는 값으로 고른다.
2. 카메라 사진에서 측정한다(SceneFromImages, 두 번째 방법).
   - 카메라 사진 101장에 시뮬레이션의 팔을 겹쳐서, 관절마다의 영점과 블록과 상자의 위치를 측정한다
     (find_the_camera_and_the_zeros.py). 이 방법은 재생이 성공하는지를 보지 않고 값을 정한다.

기록의 한 스텝을 환경의 한 스텝(1/30초)으로 재생한다.
재생하는 도중에 블록을 옮겨 주거나 팔을 실제 각도로 되돌리지 않는다.
"""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Protocol

import mujoco
import numpy
from joint_records_of_the_follower import (
    INDEX_OF_THE_JAW,
    LIMITS_OF_THE_REAL_JAW,
    JointRecord,
    records_of_the_real_arm,
)
from motors_of_the_so101 import NUMBER_OF_MOTORS, MotorsOfTheTraining, MotorValues
from replay_of_the_joint_records import ANGLE_WHERE_THE_FOLDED_ELBOW_STOPS
from so101_pick_environments import (
    ELBOW_JOINT_INDEX,
    HIGHEST_ACTION,
    LARGEST_CHANGES_OF_THE_TARGETS_IN_ONE_STEP,
    LOWEST_ACTION,
    So101PickEnvironments,
    TaskTable,
)
from so101_table_environment import CONTROL_STEPS_THE_BLOCK_MUST_STAY_IN_THE_BOX
from so101_table_scene import NAME_OF_THE_GRIPPER_SITE

# 실제 집게가 내는 힘. LeRobot은 집게 모터의 최대 힘만 절반으로 낮춰 둔다(500/1000). 정지 토크는 2.94Nm다.
REAL_GRIPPER_MAX_TORQUE_NM = 2.94 * 500 / 1000

SHOULDER_LIFT_INDEX = 1

# 집게에 보낸 명령이 실제 각도보다 이 값(rad) 이상 더 닫혀 있으면, 집게가 무엇인가를 쥐고 있는 것이다.
HOLDING_JAW_GAP_RAD = 0.15
# 쥐고 있는 동안의 각도에 이 값(rad) 안으로 가까워지면 쥐었다고 본다.
HOLDING_ANGLE_TOLERANCE_RAD = 0.03
# 팔에 보낸 명령이 처음 값에서 이 값(rad) 넘게 달라지면 움직이기 시작한 것이다.
# 그 전에 가만히 있던 시간은 조금만 남긴다.
MOVEMENT_THRESHOLD_RAD = 0.05
STEPS_KEPT_BEFORE_FIRST_MOVEMENT = 10
STEPS_AFTER_LAST_COMMAND = CONTROL_STEPS_THE_BLOCK_MUST_STAY_IN_THE_BOX


@dataclass(frozen=True)
class DemonstrationKeySteps:
    """시범 하나에서 팔이 움직이기 시작한 스텝, 블록을 쥔 스텝, 블록을 놓은 스텝."""

    first_movement_step: int
    grasp_step: int
    release_step: int


@dataclass(frozen=True)
class BlockPose:
    """책상 위에 있는 블록의 중심 위치(m)와 방향(rad)."""

    forward_m: float
    left_m: float
    yaw_rad: float


@dataclass(frozen=True)
class HandPose:
    """어느 시범의 어느 순간에 손끝이 있던 위치(m)와, 손의 세 축(한 열이 축 하나).

    첫째 축은 집게 턱이 뻗은 방향이고, 셋째 축은 집게가 벌어지는 방향(고정된 턱에서 움직이는 턱 쪽)이다.
    """

    episode_index: int
    position_m: numpy.ndarray
    axes: numpy.ndarray

    def compute_heading_rad(self) -> float:
        """위에서 볼 때 집게 턱이 뻗은 방향이, 팔의 정면에서 왼쪽으로 회전한 각도(rad)."""
        axis_forward, axis_left, _ = self.axes[:, 0]
        return float(numpy.arctan2(axis_left, axis_forward))


class DemonstrationScene(Protocol):
    """시범을 재생하는 데 필요한 장면의 값들. 추정한 방법이 달라도 같은 함수를 갖는다."""

    jaw_friction: float

    def get_joint_offsets_rad(self) -> numpy.ndarray:
        """기록된 관절 각도에 더할 보정값(관절 6개, rad)."""

    def get_block_poses(self, grasp_hand_poses: Sequence[HandPose]) -> list[BlockPose]:
        """시범마다 블록이 처음에 있던 위치와 방향."""

    def get_box_center(self, release_hand_poses: Sequence[HandPose]) -> tuple[float, float]:
        """상자의 중심 위치(m)."""


@dataclass(frozen=True)
class SceneFromJointRecords:
    """관절의 기록에서 추정한 장면의 값들."""

    shoulder_lift_offset_deg: float
    elbow_offset_deg: float
    jaw_friction: float
    # 블록의 중심이, 블록을 쥔 순간의 손에서 손이 향한 방향(책상 면 위에서)으로 얼마나 앞에 있는지(m).
    block_ahead_of_hand_m: float
    # 상자의 중심이, 블록을 놓은 순간들의 손 위치 평균에서 얼마나 떨어져 있는지(m). 팔의 정면 방향과 왼쪽 방향.
    box_offset_from_releases_m: tuple[float, float]

    def get_joint_offsets_rad(self) -> numpy.ndarray:
        joint_offsets = numpy.zeros(NUMBER_OF_MOTORS)
        joint_offsets[SHOULDER_LIFT_INDEX] = numpy.deg2rad(self.shoulder_lift_offset_deg)
        joint_offsets[ELBOW_JOINT_INDEX] = numpy.deg2rad(self.elbow_offset_deg)
        return joint_offsets

    def get_block_poses(self, grasp_hand_poses: Sequence[HandPose]) -> list[BlockPose]:
        block_poses = []
        for hand_pose in grasp_hand_poses:
            ahead_m, heading_rad = self.block_ahead_of_hand_m, hand_pose.compute_heading_rad()
            forward_m = float(hand_pose.position_m[0] + ahead_m * numpy.cos(heading_rad))
            left_m = float(hand_pose.position_m[1] + ahead_m * numpy.sin(heading_rad))
            block_poses.append(BlockPose(forward_m, left_m, heading_rad))
        return block_poses

    def get_box_center(self, release_hand_poses: Sequence[HandPose]) -> tuple[float, float]:
        mean_release_position = numpy.mean([hand_pose.position_m[:2] for hand_pose in release_hand_poses], axis=0)
        forward_m, left_m = mean_release_position + numpy.asarray(self.box_offset_from_releases_m)
        return float(forward_m), float(left_m)


@dataclass(frozen=True)
class SceneFromImages:
    """카메라 사진에서 측정한 장면의 값들.

    joint_zero_offsets_rad는 관절마다 기록된 각도에 더할 보정값(rad)이다.

    첫 사진에 블록이 찍히지 않은 시범이 있다. 그 블록의 위치는, 블록을 쥔 순간의 손에서 본 블록의 위치가
    다른 시범들의 중앙값과 같다고 보고 정한다.
    """

    joint_zero_offsets_rad: tuple[float, ...]
    jaw_friction: float
    box_center_m: tuple[float, float]
    block_poses_in_images: dict[int, BlockPose]

    def get_joint_offsets_rad(self) -> numpy.ndarray:
        return numpy.array(self.joint_zero_offsets_rad)

    def get_block_poses(self, grasp_hand_poses: Sequence[HandPose]) -> list[BlockPose]:
        offsets_in_hand_frame = []
        for hand_pose in grasp_hand_poses:
            block_pose = self.block_poses_in_images.get(hand_pose.episode_index)
            if block_pose is not None:
                offset_from_hand_m = numpy.array([block_pose.forward_m, block_pose.left_m]) - hand_pose.position_m[:2]
                offsets_in_hand_frame.append(hand_pose.axes[:2, [0, 2]].T @ offset_from_hand_m)
        median_offset = numpy.median(offsets_in_hand_frame, axis=0)
        block_poses = []
        for hand_pose in grasp_hand_poses:
            block_pose = self.block_poses_in_images.get(hand_pose.episode_index)
            if block_pose is None:
                forward_m, left_m = hand_pose.position_m[:2] + hand_pose.axes[:2, [0, 2]] @ median_offset
                block_pose = BlockPose(float(forward_m), float(left_m), 0.0)
            block_poses.append(block_pose)
        return block_poses

    def get_box_center(self, release_hand_poses: Sequence[HandPose]) -> tuple[float, float]:
        return self.box_center_m


@dataclass(frozen=True)
class ReplayResult:
    """시범들을 재생한 결과. 배열의 앞 두 축은 (스텝, 시범)이다.

    시범마다 길이가 다르므로, 각 시범의 길이를 넘는 스텝의 값은 쓰지 않는다.

    states와 applied_targets는 스텝을 시작하는 순간의 시뮬레이션 상태와 관절 목표다.
    이 두 값이 있으면 그 스텝에서 시뮬레이션을 다시 시작할 수 있다.
    """

    states: numpy.ndarray
    applied_targets: numpy.ndarray
    observations: numpy.ndarray
    desired_targets: numpy.ndarray
    block_positions: numpy.ndarray
    is_lifted: numpy.ndarray
    is_in_box: numpy.ndarray
    length_steps: numpy.ndarray

    def was_lifted(self) -> numpy.ndarray:
        """시범마다, 블록을 한 번이라도 들어 올렸는지."""
        return self.is_lifted.any(axis=0)

    def has_succeeded(self) -> numpy.ndarray:
        """시범마다, 블록이 상자 안에 1초 동안 연속으로 있었는지(과제의 성공 판정과 같다)."""
        consecutive_steps = numpy.zeros(self.is_in_box.shape[1], dtype=numpy.int64)
        max_consecutive_steps = numpy.zeros_like(consecutive_steps)
        for is_in_box in self.is_in_box:
            consecutive_steps = numpy.where(is_in_box, consecutive_steps + 1, 0)
            max_consecutive_steps = numpy.maximum(max_consecutive_steps, consecutive_steps)
        return max_consecutive_steps >= CONTROL_STEPS_THE_BLOCK_MUST_STAY_IN_THE_BOX


def load_real_arm_demonstrations() -> list[JointRecord]:
    """시범 49개를 읽는다. 집게의 각도는 실제 집게가 움직이는 범위로 바꾼 값이다."""
    return records_of_the_real_arm(LIMITS_OF_THE_REAL_JAW)


def find_longest_true_run(is_true: numpy.ndarray) -> tuple[int, int]:
    """참인 값이 가장 길게 이어진 구간의 첫 스텝과, 그 구간이 끝난 바로 다음 스텝."""
    best_start, best_end = 0, 0
    run_start = 0
    for step, value in enumerate([*is_true, False]):
        if value:
            continue
        if step - run_start > best_end - best_start:
            best_start, best_end = run_start, step
        run_start = step + 1
    return best_start, best_end


def find_key_steps(record: JointRecord) -> DemonstrationKeySteps:
    """블록을 쥐고 있던 가장 긴 구간의 처음과 끝에서, 쥔 순간과 놓은 순간을 찾는다.

    쥐려다가 놓친 구간은 짧아서 선택되지 않는다.
    """
    jaw_angles_rad = record.measured[:, INDEX_OF_THE_JAW]
    is_holding = jaw_angles_rad - record.commands[:, INDEX_OF_THE_JAW] > HOLDING_JAW_GAP_RAD
    hold_start, hold_end = find_longest_true_run(is_holding)
    if hold_end == hold_start:
        raise ValueError(f"시범 {record.number_of_the_episode}번에는 블록을 쥔 순간이 없습니다.")
    holding_angle_rad = numpy.median(jaw_angles_rad[hold_start:hold_end])
    is_near_holding_angle = jaw_angles_rad[hold_start:hold_end] < holding_angle_rad + HOLDING_ANGLE_TOLERANCE_RAD
    grasp_step = hold_start + int(numpy.argmax(is_near_holding_angle))
    arm_commands = record.commands[:, :INDEX_OF_THE_JAW]
    has_moved = numpy.abs(arm_commands - arm_commands[0]).max(axis=1) > MOVEMENT_THRESHOLD_RAD
    first_movement_step = max(int(numpy.argmax(has_moved)) - STEPS_KEPT_BEFORE_FIRST_MOVEMENT, 0)
    return DemonstrationKeySteps(first_movement_step, grasp_step, hold_end)


class DemonstrationReplayer:
    """장면의 값을 바꿔 가며 시범들을 재생한다. 시범 하나를 환경 하나에서 재생한다."""

    def __init__(self, records: list[JointRecord], motors: MotorValues, thread_count: int | None = None) -> None:
        self.records = records
        self.key_steps = [find_key_steps(record) for record in records]
        self.environment = So101PickEnvironments(
            len(records), seed=0, number_of_threads=thread_count, motors=MotorsOfTheTraining(motors)
        )
        self.data = mujoco.MjData(self.environment.model)

    def compute_hand_pose(self, record: JointRecord, step: int, scene: DemonstrationScene) -> HandPose:
        """그 시범의 그 스텝에서 기록된 관절 각도로 계산한 손의 위치와 방향."""
        joint_positions = record.measured[step] + scene.get_joint_offsets_rad()
        self.data.qpos[: len(joint_positions)] = joint_positions
        mujoco.mj_kinematics(self.environment.model, self.data)
        gripper_site = self.data.site(NAME_OF_THE_GRIPPER_SITE)
        return HandPose(record.number_of_the_episode, gripper_site.xpos.copy(), gripper_site.xmat.reshape(3, 3).copy())

    def compute_grasp_hand_poses(self, scene: DemonstrationScene) -> list[HandPose]:
        hand_poses = []
        for record, key_steps in zip(self.records, self.key_steps, strict=True):
            hand_poses.append(self.compute_hand_pose(record, key_steps.grasp_step, scene))
        return hand_poses

    def get_block_poses(self, scene: DemonstrationScene) -> list[BlockPose]:
        return scene.get_block_poses(self.compute_grasp_hand_poses(scene))

    def compute_grasp_heights_m(self, scene: DemonstrationScene) -> numpy.ndarray:
        """블록을 쥔 순간마다, 책상 면에서 손끝까지의 높이(m)."""
        return numpy.array([hand_pose.position_m[2] for hand_pose in self.compute_grasp_hand_poses(scene)])

    def get_box_center(self, scene: DemonstrationScene) -> tuple[float, float]:
        hand_poses = []
        for record, key_steps in zip(self.records, self.key_steps, strict=True):
            hand_poses.append(self.compute_hand_pose(record, key_steps.release_step, scene))
        return scene.get_box_center(hand_poses)

    def make_task_table(self, scene: DemonstrationScene) -> TaskTable:
        # 영점 보정값을 더하면 실제 팔꿈치가 멈추는 각도도 그만큼 달라진다.
        # 시범은 모두 팔꿈치를 그 각도까지 접고 쉬는 자세에서 시작한다.
        elbow_stop_rad = ANGLE_WHERE_THE_FOLDED_ELBOW_STOPS + scene.get_joint_offsets_rad()[ELBOW_JOINT_INDEX]
        return TaskTable(
            box_center_m=self.get_box_center(scene),
            gripper_max_torque_nm=REAL_GRIPPER_MAX_TORQUE_NM,
            jaw_friction=scene.jaw_friction,
            folded_elbow_limit_rad=float(elbow_stop_rad),
        )

    def get_recorded_targets(self, scene: DemonstrationScene) -> tuple[numpy.ndarray, numpy.ndarray]:
        """(스텝, 시범)마다의 관절 목표와, 시범마다의 스텝 수. 기록이 끝난 뒤의 스텝은 마지막 명령으로 채운다."""
        joint_offsets = scene.get_joint_offsets_rad()
        command_paths = []
        for record, key_steps in zip(self.records, self.key_steps, strict=True):
            command_paths.append(record.commands[key_steps.first_movement_step :] + joint_offsets)
        length_steps = numpy.array([len(command_path) + STEPS_AFTER_LAST_COMMAND for command_path in command_paths])
        targets = numpy.zeros((int(length_steps.max()), len(command_paths), NUMBER_OF_MOTORS))
        for index, command_path in enumerate(command_paths):
            targets[: len(command_path), index] = command_path
            targets[len(command_path) :, index] = command_path[-1]
        return numpy.clip(targets, self.environment.lowest_targets, self.environment.highest_targets), length_steps

    def get_initial_joint_positions(self, scene: DemonstrationScene) -> numpy.ndarray:
        """시범마다, 팔이 움직이기 시작할 때의 관절 각도."""
        joint_offsets = scene.get_joint_offsets_rad()
        initial_joint_positions = []
        for record, key_steps in zip(self.records, self.key_steps, strict=True):
            initial_joint_positions.append(record.measured[key_steps.first_movement_step] + joint_offsets)
        return numpy.clip(initial_joint_positions, self.environment.lowest_targets, self.environment.highest_targets)

    def reset(
        self,
        scene: DemonstrationScene,
        block_poses: list[BlockPose],
        initial_joint_positions: numpy.ndarray,
        step_count: int,
    ) -> None:
        """환경마다 팔을 주어진 관절 각도로 두고, 블록을 주어진 위치에 놓는다."""
        environment = self.environment
        # 재생하는 도중에 에피소드가 끝나서 초기 상태로 돌아가지 않도록, 한 에피소드의 길이를 재생보다 길게 둔다.
        environment.set_task_table(replace(self.make_task_table(scene), episode_length_steps=step_count + 1))
        all_ids = numpy.arange(len(self.records))
        block_centers = numpy.array([(block_pose.forward_m, block_pose.left_m) for block_pose in block_poses])
        yaws_rad = numpy.array([block_pose.yaw_rad for block_pose in block_poses])
        environment.put_the_blocks(all_ids, block_centers, yaws_rad)
        environment.set_arm_joint_positions(all_ids, initial_joint_positions)
        environment.seen = environment.sensors_without_moving()

    def replay(
        self,
        scene: DemonstrationScene,
        block_poses: list[BlockPose] | None = None,
        initial_joint_positions: numpy.ndarray | None = None,
    ) -> ReplayResult:
        """시범에 기록된 명령을 처음부터 끝까지 실행한다.

        블록의 위치와 처음 관절 각도를 주지 않으면 기록에서 추정한 값을 쓴다.
        """
        if block_poses is None:
            block_poses = self.get_block_poses(scene)
        if initial_joint_positions is None:
            initial_joint_positions = self.get_initial_joint_positions(scene)
        desired_targets, length_steps = self.get_recorded_targets(scene)
        self.reset(scene, block_poses, initial_joint_positions, len(desired_targets))
        environment = self.environment
        states = []
        applied_targets = []
        observations = []
        block_positions = []
        is_lifted = []
        is_in_box = []
        for step, targets in enumerate(desired_targets):
            states.append(environment.states.copy())
            applied_targets.append(environment.targets_of_the_joints.copy())
            observations.append(environment.observations())
            result = environment.step(compute_actions_toward(targets, environment.targets_of_the_joints))
            is_within_demonstration = step < length_steps
            block_positions.append(environment.seen.places_of_the_block.copy())
            is_lifted.append(result.is_lifted & is_within_demonstration)
            is_in_box.append(result.is_in_the_box & is_within_demonstration)
        return ReplayResult(
            states=numpy.array(states),
            applied_targets=numpy.array(applied_targets),
            observations=numpy.array(observations),
            desired_targets=desired_targets,
            block_positions=numpy.array(block_positions),
            is_lifted=numpy.array(is_lifted),
            is_in_box=numpy.array(is_in_box),
            length_steps=length_steps,
        )


def compute_actions_toward(desired_targets: numpy.ndarray, current_targets: numpy.ndarray) -> numpy.ndarray:
    """지금의 관절 목표를 desired_targets 쪽으로 옮기는 명령(action).

    한 스텝에 옮길 수 있는 최대 폭을 넘으면 최대 폭만큼만 옮긴다.
    """
    changes = (desired_targets - current_targets) / numpy.asarray(LARGEST_CHANGES_OF_THE_TARGETS_IN_ONE_STEP)
    return numpy.clip(changes, LOWEST_ACTION, HIGHEST_ACTION)
