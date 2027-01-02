"""하위 두 계층(블록 검출과 정책): 상위 모델이 고른 블록 하나를 집어서 상자에 넣는다.

  상위 모델이 고른 블록 → [검출] 카메라 이미지에서 위치와 방향 → [정책] 관절 목표 → 모터
                          1초에 10번                              1초에 30번

정책은 두 가지 가운데 하나를 쓴다. 하나는 로봇 파운데이션 모델을 대신해서 쓴 모방학습 정책(ACT)의 출력에,
강화학습으로 학습한 보정을 더한 정책이다. 다른 하나는 강화학습만으로 학습한 정책이다.
둘 다 같은 인터페이스(EvaluatedPolicy)를 따르므로 서로 바꿔 쓸 수 있다.

정책을 학습할 때는 시뮬레이터가 블록의 위치를 알려 줬다. 여기서는 카메라 이미지와 손의 위치로 블록의 위치를 추정한다.
- 블록이 책상 위에 있을 때: 위쪽 카메라의 이미지에서 검출한다. 팔에 가려지면 마지막으로 검출한 위치를 그대로 쓴다.
- 블록을 쥐고 있을 때: 집게의 두 턱이 모두 블록에 닿으면 쥔 것으로 보고, 손의 위치에서 블록의 위치를 계산한다.
  쥔 블록은 손을 기준으로 항상 거의 같은 위치에 있다.
- 블록을 놓은 뒤: 놓은 위치에서 책상(또는 상자의 바닥)까지 수직으로 떨어졌다고 본다.
"""

from collections.abc import Callable
from dataclasses import dataclass

import mujoco
import numpy
from block_detector import BlockDetector, BlockNotDetectedError, DetectedBlock, build_overhead_camera
from multi_block_table_environment import (
    OVERHEAD_IMAGE_HEIGHT_PX,
    OVERHEAD_IMAGE_WIDTH_PX,
    MultiBlockTableEnvironment,
)
from real_table_environment import EvaluatedPolicy
from so101_pick_environments import (
    HIGHEST_ACTION,
    LARGEST_CHANGES_OF_THE_TARGETS_IN_ONE_STEP,
    LOWEST_ACTION,
    ObservationInputs,
    build_observations,
)
from so101_table_environment import CONTROL_STEPS_PER_SECOND
from so101_table_scene import NAME_OF_THE_GRIPPER_SITE, NAMES_OF_THE_ARM_JOINTS, SIDE_OF_THE_BLOCK

STEPS_PER_DETECTION = 3
MAX_PICK_DURATION_S = 20.0
# 블록의 윗면이 이 비율 이상 보일 때만 새로 검출한 위치를 쓴다. 팔에 절반쯤 가려진 블록은 중심이 실제와 다르게 검출된다.
MIN_VISIBLE_FRACTION = 0.85
# 쥔 블록의 중심이 손의 기준점(gripperframe)에서 떨어져 있는 위치(m). 시뮬레이션에서 블록을 쥐고 있던 스텝들의 평균이다.
BLOCK_OFFSET_IN_GRIPPER_M = numpy.array([0.014, 0.0, -0.010])
RELEASE_CONFIRMATION_STEPS = 3
POST_RELEASE_DURATION_S = 0.7
QUARTER_TURN_RAD = numpy.pi / 2

# 블록 하나를 옮긴 뒤 처음 자세로 돌아가는 순서: 먼저 손을 들어 올려 상자의 벽을 넘기고, 그다음 처음 자세로 돌아간다.
LIFT_JOINT_OFFSETS_RAD = numpy.array([0.0, -0.45, 0.10, 0.20, 0.0, 0.0])
LIFT_DURATION_S = 0.7
RETURN_DURATION_S = 1.6
SETTLE_DURATION_S = 0.4

OUTCOME_RELEASED_OVER_BOX = "상자 위에서 놓음"
OUTCOME_RELEASED_ELSEWHERE = "다른 곳에서 놓침"
OUTCOME_TIMED_OUT = "시간이 다 됨"

StepCallback = Callable[["LowerLayers"], None]


@dataclass(frozen=True)
class PickResult:
    """집기 한 번의 결과. 하위 계층이 추정한 것만 기록한다. 블록이 실제로 상자에 들어갔는지는 새 이미지에서 확인한다."""

    outcome: str
    duration_s: float


class GripperKinematics:
    """측정한 관절 각도에서 손의 위치와 방향을 계산한다."""

    def __init__(self, model: mujoco.MjModel) -> None:
        self.model = model
        self.data = mujoco.MjData(model)
        self.joint_position_indices = [
            int(model.joint(joint_name).qposadr[0]) for joint_name in NAMES_OF_THE_ARM_JOINTS
        ]

    def compute_gripper_pose(self, joint_positions: numpy.ndarray) -> tuple[numpy.ndarray, numpy.ndarray]:
        self.data.qpos[self.joint_position_indices] = joint_positions
        mujoco.mj_kinematics(self.model, self.data)
        gripper_site = self.data.site(NAME_OF_THE_GRIPPER_SITE)
        return gripper_site.xpos.copy(), gripper_site.xmat.reshape(3, 3).copy()


def make_yaw_rotation_matrix(yaw_rad: float) -> numpy.ndarray:
    cosine, sine = numpy.cos(yaw_rad), numpy.sin(yaw_rad)
    return numpy.array([[cosine, -sine, 0.0], [sine, cosine, 0.0], [0.0, 0.0, 1.0]])


def wrap_yaw_to_training_range(yaw_rad: float, forward_m: float, left_m: float) -> float:
    """블록의 방향을 학습할 때와 같은 범위의 각도로 바꾼다.

    정육면체는 90도 회전시키면 같은 모양이다. 그래서 팔의 받침에서 블록을 향하는 방향을 기준으로,
    ±45도 안에 있는 각도로 바꾼다.
    """
    direction_rad = numpy.arctan2(left_m, forward_m)
    return float(
        (yaw_rad - direction_rad + QUARTER_TURN_RAD / 2) % QUARTER_TURN_RAD - QUARTER_TURN_RAD / 2 + direction_rad
    )


class BlockTracker:
    """집으려는 블록의 현재 위치와 방향을 추적한다."""

    def __init__(self, detector: BlockDetector, detection: DetectedBlock) -> None:
        self.detector = detector
        self.last_detection = detection
        self.is_held = False
        self.was_held = False
        self.steps_without_contact = 0
        self.rotation_in_gripper = numpy.eye(3)
        self.position_m = numpy.zeros(3)
        self.rotation = numpy.eye(3)
        self.update_from_detection(detection)

    def update_from_detection(self, detection: DetectedBlock) -> None:
        self.last_detection = detection
        self.position_m = numpy.array([detection.forward_m, detection.left_m, SIDE_OF_THE_BLOCK / 2])
        self.rotation = make_yaw_rotation_matrix(
            wrap_yaw_to_training_range(detection.yaw_rad, detection.forward_m, detection.left_m)
        )

    def update_from_image(self, image: numpy.ndarray) -> None:
        """새 이미지에서 블록이 충분히 보이면 위치와 방향을 새로 검출한 값으로 바꾼다.

        블록을 쥐고 있을 때는 호출하지 않는다.
        """
        try:
            detection = self.detector.detect_block_near(image, self.last_detection)
        except BlockNotDetectedError:
            return
        if detection.visible_fraction >= MIN_VISIBLE_FRACTION:
            self.update_from_detection(detection)

    def update_from_gripper(
        self, gripper_position_m: numpy.ndarray, gripper_rotation: numpy.ndarray, *, has_both_jaw_contacts: bool
    ) -> None:
        """집게의 두 턱이 모두 블록에 닿아 있으면, 블록이 손과 함께 움직인다고 보고 위치와 방향을 계산한다."""
        if has_both_jaw_contacts:
            if not self.is_held:
                self.rotation_in_gripper = gripper_rotation.T @ self.rotation
            self.is_held = True
            self.was_held = True
            self.steps_without_contact = 0
            self.position_m = gripper_position_m + gripper_rotation @ BLOCK_OFFSET_IN_GRIPPER_M
            self.rotation = gripper_rotation @ self.rotation_in_gripper
            return
        self.steps_without_contact += 1
        if self.is_held and self.steps_without_contact >= RELEASE_CONFIRMATION_STEPS:
            self.is_held = False
            self.position_m[2] = SIDE_OF_THE_BLOCK / 2


class LowerLayers:
    """블록 하나를 집어서 상자에 넣는 동작을 끝까지 실행하고, 팔을 처음 자세로 되돌린다."""

    def __init__(
        self,
        environment: MultiBlockTableEnvironment,
        policy: EvaluatedPolicy,
        renderer: mujoco.Renderer,
        detector: BlockDetector | None = None,
    ) -> None:
        self.environment = environment
        self.policy = policy
        self.renderer = renderer
        if detector is None:
            camera = build_overhead_camera(environment.model, OVERHEAD_IMAGE_WIDTH_PX, OVERHEAD_IMAGE_HEIGHT_PX)
            detector = BlockDetector(camera)
        self.detector = detector
        self.kinematics = GripperKinematics(environment.model)
        self.start_joint_targets = environment.targets_of_the_joints[0].copy()
        self.tracker: BlockTracker | None = None

    def capture_image(self) -> numpy.ndarray:
        return self.environment.render_overhead_image(self.renderer)

    def locate_block(self, previous_detection: DetectedBlock | None) -> DetectedBlock | None:
        """전에 검출한 블록을 새 이미지에서 다시 찾는다. 전에도 검출하지 못했거나 지금 보이지 않으면 None을 돌려준다."""
        if previous_detection is None:
            return None
        try:
            return self.detector.find_same_block(self.capture_image(), previous_detection)
        except BlockNotDetectedError:
            return None

    def is_in_box(self, detection: DetectedBlock | None) -> bool:
        """검출한 위치가 상자의 네 벽 사이에 있는지 확인한다. 검출하지 못한 블록(None)은 상자 밖에 있다고 본다."""
        if detection is None:
            return False
        box_limits = self.environment.limits_of_the_box
        is_inside_along_x = box_limits.lowest_x < detection.forward_m < box_limits.highest_x
        return is_inside_along_x and box_limits.lowest_y < detection.left_m < box_limits.highest_y

    def build_observation(self, tracker: BlockTracker) -> numpy.ndarray:
        """학습할 때와 같은 관측 38개를 만든다. 블록의 위치와 방향만 시뮬레이터의 값 대신 추적한 값을 쓴다."""
        environment = self.environment
        joint_positions = environment.states[:, environment.columns_of_the_angles]
        gripper_position_m, _ = self.kinematics.compute_gripper_pose(joint_positions[0])
        inputs = ObservationInputs(
            joint_positions=joint_positions,
            joint_velocities=environment.states[:, environment.columns_of_the_speeds],
            joint_targets=environment.targets_of_the_joints,
            gripper_positions=gripper_position_m[None, :],
            block_positions=tracker.position_m[None, :],
            block_rotation_columns=numpy.concatenate([tracker.rotation[:, 0], tracker.rotation[:, 1]])[None, :],
            jaw_contacts=numpy.stack([environment.seen.fixed_jaw_touches, environment.seen.moving_jaw_touches], axis=1),
        )
        return build_observations(inputs, environment.position_above_box)

    def pick(self, detection: DetectedBlock, on_step: StepCallback | None = None) -> PickResult:
        """검출한 블록을 집어서 상자 위에서 놓을 때까지 정책을 실행한다. 블록을 놓았거나 제한 시간이 지나면 끝난다."""
        tracker = BlockTracker(self.detector, detection)
        self.tracker = tracker
        self.policy.reset(numpy.array([True]))
        steps_after_release = 0
        for step in range(int(MAX_PICK_DURATION_S * CONTROL_STEPS_PER_SECOND)):
            if step % STEPS_PER_DETECTION == 0 and not tracker.is_held:
                tracker.update_from_image(self.capture_image())
            self.step_policy(tracker)
            if on_step is not None:
                on_step(self)
            if tracker.was_held and not tracker.is_held:
                steps_after_release += 1
            else:
                steps_after_release = 0
            if steps_after_release >= POST_RELEASE_DURATION_S * CONTROL_STEPS_PER_SECOND:
                duration_s = (step + 1) / CONTROL_STEPS_PER_SECOND
                return PickResult(self.describe_release(tracker), duration_s)
        return PickResult(OUTCOME_TIMED_OUT, MAX_PICK_DURATION_S)

    def step_policy(self, tracker: BlockTracker) -> None:
        environment = self.environment
        actions = self.policy.select_actions(self.build_observation(tracker), environment.targets_of_the_joints)
        environment.step(actions)
        joint_positions = environment.states[0, environment.columns_of_the_angles]
        has_both_jaw_contacts = bool(environment.seen.fixed_jaw_touches[0] and environment.seen.moving_jaw_touches[0])
        tracker.update_from_gripper(
            *self.kinematics.compute_gripper_pose(joint_positions), has_both_jaw_contacts=has_both_jaw_contacts
        )

    def describe_release(self, tracker: BlockTracker) -> str:
        box_limits = self.environment.limits_of_the_box
        forward_m, left_m, _ = tracker.position_m
        if (
            box_limits.lowest_x < forward_m < box_limits.highest_x
            and box_limits.lowest_y < left_m < box_limits.highest_y
        ):
            return OUTCOME_RELEASED_OVER_BOX
        return OUTCOME_RELEASED_ELSEWHERE

    def return_to_start(self, on_step: StepCallback | None = None) -> None:
        """손을 들어 올려 상자의 벽을 넘긴 뒤, 처음 자세로 돌아가서 멈춘다."""
        current_joint_targets = self.environment.targets_of_the_joints[0].copy()
        lifted_joint_targets = current_joint_targets + LIFT_JOINT_OFFSETS_RAD
        self.move_joints_to(lifted_joint_targets, LIFT_DURATION_S, on_step)
        self.move_joints_to(self.start_joint_targets, RETURN_DURATION_S, on_step)
        self.move_joints_to(self.start_joint_targets, SETTLE_DURATION_S, on_step)

    def move_joints_to(self, joint_targets: numpy.ndarray, duration_s: float, on_step: StepCallback | None) -> None:
        environment = self.environment
        start_joint_targets = environment.targets_of_the_joints[0].copy()
        clipped_joint_targets = numpy.clip(joint_targets, environment.lowest_targets, environment.highest_targets)
        step_count = int(duration_s * CONTROL_STEPS_PER_SECOND)
        max_target_changes = numpy.asarray(LARGEST_CHANGES_OF_THE_TARGETS_IN_ONE_STEP)
        for step in range(1, step_count + 1):
            interpolated_joint_targets = (
                start_joint_targets + (clipped_joint_targets - start_joint_targets) * step / step_count
            )
            actions = numpy.clip(
                (interpolated_joint_targets - environment.targets_of_the_joints[0]) / max_target_changes,
                LOWEST_ACTION,
                HIGHEST_ACTION,
            )
            environment.step(actions[None, :])
            if on_step is not None:
                on_step(self)
