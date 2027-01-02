"""틈을 지키는 부분: 정책이 낸 목표에 가장 가까우면서, 팔이 책상과 자기 몸에 너무 가까워지지 않는 목표를 고른다.

고르는 방법
  1. 지금 각도에서 새 목표로 가는 길의 세 곳에서, 팔과 책상 사이의 틈과 팔의 두 부분 사이의 틈을 계산한다. 팔은 무게
     때문에 목표보다 조금 처진 자세로 멈춘다. 처지는 각도는 기록에서 찾은 버티는 힘(강성)으로 계산하고, 그보다 더
     처지면 측정한 만큼을 더한다. 지금 속도로 두 스텝 더 움직인 자세에서도 틈을 계산한다. 빠르게 움직이는 팔은 새
     목표를 받아도 바로 멈추지 못한다.
  2. 목표를 조금 옮기면 틈이 얼마나 바뀌는지를 직선으로 근사한다. 그러면 '틈을 5mm 남긴다'가 목표에 대한 조건식이
     된다.
  3. 조건을 모두 지키는 목표 가운데 정책이 낸 목표에 가장 가까운 것을 찾는다.
정책이 낸 목표가 이미 조건을 지키면 그대로 돌려준다. 그래서 정책이 잘 움직이고 있을 때는 개입하지 않는다.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy
from arm_shape import ArmShape, Gap
from guard_limits import GAP_UNCHANGED, HOLD_GAP_KEEPING, STOP_GAP_TOO_SMALL, GuardLimits
from so101_table_scene import NAMES_OF_THE_ARM_JOINTS

# 지금 각도에서 도달할 자세까지 가는 길에서 틈을 계산하는 위치들. 길의 중간이 끝보다 책상에 가까울 수 있다.
PATH_FRACTIONS = (0.3, 0.6, 1.0)
# 목표를 1만큼 옮기면, 두 스텝 뒤에 관절은 이만큼 움직여 있다(기록에 맞춘 팔에서 0.29~0.35).
LOOK_AHEAD_CHANGE_FRACTION = 0.3
# 틈이 직선으로 바뀐다고 근사해서 목표를 고르므로, 고른 뒤에 다시 계산한 틈은 이만큼(m) 부족할 수 있다.
LINEARIZATION_ERROR_M = 0.001
# 이미 좁은 틈은 한 스텝에 이만큼(m)씩 넓힌다.
RANGE_WIDENING_PER_STEP_RAD = 0.001
# 멈춰 있는 스텝마다, 측정한 처짐과 지금까지 반영한 처짐의 차이에서 이만큼을 더 반영한다. 반영하는 처짐은
# 0.06rad까지다.
SAG_LEARNING_RATE = 0.1
MAX_LEARNED_SAG_RAD = 0.06
MAX_PROJECTION_ITERATIONS = 100
# 조건에서 이만큼(틈은 m, 각도는 rad) 부족한 것은 지킨 것으로 본다.
CONSTRAINT_TOLERANCE = 1e-5
# 관절을 회전시켜도 바뀌지 않는 틈(기울기의 제곱합이 1mm²/rad²보다 작은 것)은 이 방법으로 넓힐 수 없다.
MIN_GRADIENT_NORM = 1e-6
NUMBER_OF_JOINTS = len(NAMES_OF_THE_ARM_JOINTS)


@dataclass(frozen=True)
class PredictedPose:
    """틈을 계산할 자세 하나. 목표를 1만큼 옮기면 이 자세의 각도는 target_fraction만큼 움직인다."""

    angles: numpy.ndarray
    target_fraction: float


@dataclass(frozen=True)
class Conditions:
    """목표가 지켜야 하는 조건들. 조건 하나는 slopes의 한 줄이고, (그 줄) x (목표)가 min_values 이상이면 지킨
    것이다."""

    slopes: numpy.ndarray
    min_values: numpy.ndarray

    def are_satisfied_by(self, targets: numpy.ndarray) -> bool:
        return bool(numpy.all(self.slopes @ targets >= self.min_values - CONSTRAINT_TOLERANCE))

    def limit_targets(self, others: "Conditions") -> "Conditions":
        return Conditions(
            numpy.vstack([self.slopes, others.slopes]), numpy.concatenate([self.min_values, others.min_values])
        )


def make_gap_constraints(
    gaps: Sequence[Gap], current_targets: numpy.ndarray, target_fraction: float, min_gap_m: float
) -> Conditions:
    """틈마다 min_gap_m 이상을 남기라는 조건. 이미 그보다 좁으면 한 스텝에 1mm씩 넓히라는 조건이 된다.

    gaps는 목표를 1만큼 옮기면 target_fraction(0~1)만큼 움직이는 자세에서 계산한 틈이다. 한 스텝에 목표가 조금만
    움직이므로 틈은 직선으로 바뀐다고 본다.
        새 틈 = 지금 틈 + 비율 x 기울기 x (새 목표 - 지금 목표)
    관절을 회전시켜도 바뀌지 않는 틈은 뺀다.
    """
    all_gradients = []
    min_values = []
    for gap in gaps:
        slopes = target_fraction * gap.slopes
        if float(slopes @ slopes) > MIN_GRADIENT_NORM:
            required_gap_m = min(min_gap_m, gap.distance + RANGE_WIDENING_PER_STEP_RAD)
            all_gradients.append(slopes)
            min_values.append(required_gap_m - gap.distance + float(slopes @ current_targets))
    return Conditions(numpy.array(all_gradients).reshape(-1, len(current_targets)), numpy.array(min_values))


def make_range_constraints(min_targets: numpy.ndarray, max_targets: numpy.ndarray) -> Conditions:
    """목표가 관절마다 두 값 사이에 있어야 한다는 조건."""
    joint_axes = numpy.eye(len(min_targets))
    return Conditions(numpy.vstack([joint_axes, -joint_axes]), numpy.concatenate([min_targets, -max_targets]))


def find_nearest_feasible_targets(constraints: Conditions, requested_targets: numpy.ndarray) -> numpy.ndarray:
    """조건을 모두 지키는 목표 가운데 requested_targets에 가장 가까운 것을 찾는다(이차 계획 문제).

    지키지 못한 조건 쪽으로 목표를 옮기고, 너무 옮긴 만큼 되돌리는 일을 조건마다 반복하면 답에 가까워진다(힐드레스의
    방법).
    """
    targets = requested_targets.copy()
    pushes = numpy.zeros(len(constraints.min_values))
    for _ in range(MAX_PROJECTION_ITERATIONS):
        if constraints.are_satisfied_by(targets):
            break
        for index, (slopes, min_value) in enumerate(zip(constraints.slopes, constraints.min_values, strict=True)):
            push = max(float(min_value - slopes @ targets) / float(slopes @ slopes), -pushes[index])
            pushes[index] += push
            targets = targets + push * slopes
    return targets


class GapKeeper:
    """지금까지 반영한 처짐(unexpected_sag)과 직전 스텝에 움직인 각도(last_step_change)를 저장한다.

    둘 다 관절마다 값이 하나이고 단위는 rad이며, 처음에는 0이다.
    """

    def __init__(self, limits: GuardLimits, shape: ArmShape) -> None:
        self.limits = limits
        self.shape = shape
        ranges = numpy.array([shape.model.actuator(name).ctrlrange for name in NAMES_OF_THE_ARM_JOINTS])
        self.lowest_targets = ranges[:, 0]
        self.highest_targets = ranges[:, 1]
        self.forget()

    def forget(self) -> None:
        """반영한 처짐과 속도를 0으로 되돌린다. 학습에서 에피소드마다 다른 팔로 바꿀 때 쓴다."""
        self.unexpected_sag = numpy.zeros(NUMBER_OF_JOINTS)
        self.last_step_change = numpy.zeros(NUMBER_OF_JOINTS)

    def update_speed(self, angles_before: numpy.ndarray, angles: numpy.ndarray) -> None:
        self.last_step_change = angles - angles_before

    def learn_sag(self, angles_before: numpy.ndarray, angles: numpy.ndarray, targets: numpy.ndarray) -> None:
        """팔이 거의 멈춰 있을 때, 계산한 자세보다 얼마나 더 처져 있는지를 조금씩 반영한다.

        모터가 기록에서 찾은 값보다 약하거나 무거운 것을 들고 있으면 더 처진다. 다음 자세를 계산할 때 이만큼을 함께
        뺀다.
        """
        if float(numpy.max(numpy.abs(angles - angles_before))) >= self.limits.min_progress_rad:
            return
        measured_sag = self.shape.compute_resting_angles(targets) - angles
        sag_update = numpy.clip(measured_sag, -MAX_LEARNED_SAG_RAD, MAX_LEARNED_SAG_RAD)
        self.unexpected_sag += SAG_LEARNING_RATE * (sag_update - self.unexpected_sag)

    def compute_step_range(self, current_targets: numpy.ndarray) -> tuple[numpy.ndarray, numpy.ndarray]:
        """이 스텝에 보낼 수 있는 목표의 최솟값과 최댓값: 직전 목표에서 0.05rad 안이고 관절의 범위 안이다."""
        max_change = self.limits.max_target_change_rad
        min_targets = numpy.maximum(current_targets - max_change, self.lowest_targets)
        max_targets = numpy.minimum(current_targets + max_change, self.highest_targets)
        return min_targets, max_targets

    def make_predicted_poses(
        self, angles: numpy.ndarray, current_targets: numpy.ndarray, targets: numpy.ndarray
    ) -> list[PredictedPose]:
        """직전 목표(current_targets)를 이 목표(targets)로 바꾸면 팔이 지나갈 자세들.

        지금 각도에서 도달할 자세까지의 길에서 세 곳과, 지금 속도로 두 스텝 더 움직인 곳이다.
        """
        path_end = self.shape.compute_resting_angles(targets) - self.unexpected_sag
        poses = [
            PredictedPose(angles + path_fraction * (path_end - angles), path_fraction)
            for path_fraction in PATH_FRACTIONS
        ]
        if self.limits.look_ahead_steps > 0:
            predicted_positions = angles + self.limits.look_ahead_steps * self.last_step_change
            predicted_positions = predicted_positions + LOOK_AHEAD_CHANGE_FRACTION * (targets - current_targets)
            poses.append(PredictedPose(predicted_positions, LOOK_AHEAD_CHANGE_FRACTION))
        return poses

    def compute_gaps_along_path(
        self, angles: numpy.ndarray, current_targets: numpy.ndarray, targets: numpy.ndarray
    ) -> numpy.ndarray:
        """팔이 지나갈 자세마다 가장 좁은 틈(m)."""
        poses = self.make_predicted_poses(angles, current_targets, targets)
        return numpy.array([self.shape.compute_min_gap(pose.angles) for pose in poses])

    def make_gap_constraints(self, angles: numpy.ndarray, current_targets: numpy.ndarray) -> Conditions:
        constraints = Conditions(numpy.zeros((0, NUMBER_OF_JOINTS)), numpy.zeros(0))
        for pose in self.make_predicted_poses(angles, current_targets, current_targets):
            pose_constraints = make_gap_constraints(
                self.shape.compute_gaps(pose.angles), current_targets, pose.target_fraction, self.limits.min_gap_m
            )
            constraints = constraints.limit_targets(pose_constraints)
        return constraints

    def choose(
        self, angles: numpy.ndarray, current_targets: numpy.ndarray, requested_targets: numpy.ndarray
    ) -> tuple[str, numpy.ndarray]:
        """이유와 보낼 목표를 돌려준다. 틈을 남기는 목표를 찾지 못하면 직전 목표(current_targets)를 그대로
        돌려준다."""
        min_targets, max_targets = self.compute_step_range(current_targets)
        clipped_targets = numpy.clip(requested_targets, min_targets, max_targets)
        gap_constraints = self.make_gap_constraints(angles, current_targets)
        if gap_constraints.are_satisfied_by(clipped_targets):
            return GAP_UNCHANGED, clipped_targets
        constraints = gap_constraints.limit_targets(make_range_constraints(min_targets, max_targets))
        targets = numpy.clip(find_nearest_feasible_targets(constraints, clipped_targets), min_targets, max_targets)
        current_gaps = self.compute_gaps_along_path(angles, current_targets, current_targets)
        required_gaps_m = numpy.minimum(self.limits.min_gap_m, current_gaps) - LINEARIZATION_ERROR_M
        if numpy.all(self.compute_gaps_along_path(angles, current_targets, targets) >= required_gaps_m):
            return HOLD_GAP_KEEPING, targets
        return STOP_GAP_TOO_SMALL, current_targets
